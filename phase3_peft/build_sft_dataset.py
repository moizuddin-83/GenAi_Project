"""Phase 3.1 - Curate a domain instruction dataset (300-800 examples) for citation-faithful RAG.

Every example is (system + context excerpts + question) -> assistant answer, formatted with
phase2_rag.prompts.build_messages, i.e. EXACTLY the prompt the RAG pipeline uses at inference.

Example types
  qa        : question about one chunk; contexts = the retriever's real top-5 for that question
              (gold chunk inserted if retrieval missed it) -> answer whose sentences end with the
              gold chunk's [PaperID, Section] tag
  synthesis : related-work request; contexts = chunks from 3 papers (+ distractors)
              -> paragraph citing each paper
  refusal   : (a) paper-specific question whose source paper is absent from the contexts,
              (b) off-topic question -> the exact fallback sentence

Questions/answers are drafted by a teacher LLM (Qwen2.5-7B-Instruct) from the chunk text;
citations are attached by code (always correct); automatic filters drop ungrounded drafts
(content-word recall, number check, format). Chunks used as gold evidence in the test
benchmark (and their neighbours) are excluded -> no test leakage. The validation split is
exported as CSV for MANUAL verification (fill the `verified` column).

Run: python phase3_peft/build_sft_dataset.py --target 600
"""
import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from common.io import save_json, write_jsonl  # noqa: E402
from common.paths import OUT_DIR, ensure  # noqa: E402
from phase2_rag.chunker import split_sentences  # noqa: E402
from phase2_rag.citations import _append_tag, attribute, parse_citations, split_claims, strip_citations  # noqa: E402
from phase2_rag.eval.gold import load_benchmark, resolve_gold  # noqa: E402
from phase2_rag.index import index_dir  # noqa: E402
from phase2_rag.llm import ChatLLM  # noqa: E402
from phase2_rag.prompts import FALLBACK, build_messages, citation_tag  # noqa: E402
from phase2_rag.retriever import Retriever  # noqa: E402
from phase2_rag.verifier import content_words, numbers  # noqa: E402

OFF_TOPIC = [
    "What is the capital of Canada?", "How do I make a cup of masala chai?", "Who painted the Mona Lisa?",
    "What is the recommended daily intake of vitamin D?", "How many players are on a cricket team?",
    "What is the exchange rate between the euro and the dollar today?", "How do vaccines train the immune system?",
    "What is the plot of the novel 1984?", "How tall is Mount Everest?", "What causes the seasons on Earth?",
    "How do I file my income tax return?", "What are the symptoms of dengue fever?",
    "Which planet has the most moons?", "What is the best way to learn the guitar?",
    "Who was the first person to walk on the Moon?", "How does a nuclear reactor generate electricity?",
    "What is the population of Lahore?", "How do I fix a leaking kitchen tap?",
    "What is the history of the Mughal Empire?", "How do I train for a marathon?",
    "What is photosynthesis?", "What are the rules of chess castling?", "How do I invest in index funds?",
    "What is the chemical formula of table salt?", "Which team won the 2019 Cricket World Cup?",
    "How long should I boil an egg?", "What is the speed of light in vacuum?",
    "What are the main causes of inflation?", "How do I renew my passport?", "Who composed the Moonlight Sonata?",
    "What does the BERT paper report about stock market prediction?",
    "Which hyperparameters does the LoRA paper use for image segmentation on Cityscapes?",
    "What does the DPO paper say about protein folding?", "How does FlashAttention affect battery life on phones?",
    "What speech recognition results does ColBERT report?",
]

QA_PROMPT = """Paper: {title} ({short}) - section: {section_raw}
Excerpt:
\"\"\"{text}\"\"\"

Write ONE question a researcher might ask about this paper that is fully answered by the excerpt, and its answer.
Rules:
- The question must name the paper or method (for example "In {short}, ...") so it makes sense without the excerpt.
- Prefer questions about the method, baselines, datasets, results/numbers or limitations.
- The answer must be 1-3 sentences, use ONLY facts stated in the excerpt and copy numbers exactly.
- Do not mention "the excerpt" or "the passage".
Return only JSON: {{"question": "...", "answer": "..."}}"""

SYN_PROMPT = """Excerpts from three different papers (each starts with its citation tag):

{blocks}

Write a related-work paragraph of exactly 4 sentences that compares these papers:
- Sentences 1-3: one sentence per excerpt, in the order given, stating that paper's main idea with
  wording taken from the excerpt, ending with that excerpt's tag.
- Sentence 4: one sentence contrasting the approaches, ending with the tags of the excerpts it uses.
Rules: use ONLY facts from the excerpts; refer to each paper by its name, never as "we";
put tags at the END of the sentence, before the full stop, copied exactly, e.g. "{name} ... {example}."
Also give a topic phrase of 4-10 words describing the paragraph.
Return only JSON: {{"topic": "...", "paragraph": "..."}}"""


_BAD_ESCAPE = re.compile(r'\\(["\\/bfnrtu])|\\')


def parse_json(text, keys):
    """Teacher output -> dict holding every key in `keys` (string values), or None.

    The 7B teacher often splits the object in two ({"question": ...} then {"answer": ...} on the next
    line; 80% of QA drafts in the first full run), writes LaTeX escapes such as \\( that JSON rejects,
    or leaves quotes inside a value unescaped. So: merge every JSON object in the text, retry with
    invalid backslashes doubled, and finally fall back to reading each key's value with a regex."""
    text = re.sub(r"```(?:json)?", "", text)
    for t in (text, _BAD_ESCAPE.sub(lambda m: m.group(0) if m.group(1) else r"\\", text)):
        out, dec, i = {}, json.JSONDecoder(), t.find("{")
        while i != -1:
            try:
                obj, end = dec.raw_decode(t, i)
            except json.JSONDecodeError:
                i = t.find("{", i + 1)
                continue
            if isinstance(obj, dict):
                out.update(obj)
            i = t.find("{", end)
        if all(isinstance(out.get(k), str) for k in keys):
            return out
    out, alt = {}, "|".join(map(re.escape, keys))
    for k in keys:
        m = re.search(rf'"{re.escape(k)}"\s*:\s*"(.*?)"\s*(?:,\s*"(?:{alt})"\s*:|\}})', text, re.S)
        if m:
            try:
                out[k] = json.loads(f'"{m.group(1)}"')
            except json.JSONDecodeError:
                out[k] = m.group(1).replace('\\"', '"')
    return out if all(k in out for k in keys) else None


TAG_RE = r"\[[^\[\]]*\d{4}\.\d{4,5}[^\[\]]*\]"
LEADING_TAGS = re.compile(rf"^((?:\s*{TAG_RE}\s*[,;]?)+)\s*")


def _with_tags(sentence, tags):
    s = sentence.strip()
    end = s[-1] if s and s[-1] in ".!?" else "."
    tags = list(dict.fromkeys(parse_citations(s) + tags))
    body = strip_citations(s).rstrip(".!?").rstrip()
    return f"{body} [{'; '.join(f'{p}, {sec}' for p, sec in tags)}]{end}"


def tags_to_end(para, short_of):
    """The teacher often opens a sentence with its tag ("[2106.09685, Method] proposes ...") although the
    prompt asks for it at the end; split_claims would then hand each tag to the previous sentence.
    Move leading tags to the end of their sentence, put the paper's name where the tag was the subject
    (or the sentence said "We"/"Our"), and attach a trailing tag-only fragment to the sentence before it."""
    out = []
    for s in split_sentences(para):
        m = LEADING_TAGS.match(s)
        tags = parse_citations(m.group(1)) if m else []
        if not tags:
            out.append(s)
            continue
        body = s[m.end():].strip()
        if not re.search(r"[A-Za-z]{2}", body):          # tags alone, after the last sentence
            if out:
                out[-1] = _with_tags(out[-1], tags)
            continue
        names = list(dict.fromkeys(short_of.get(p, p) for p, _ in tags))
        name = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
        if body[0].islower():                              # "[id, Sec] proposes ..." -> "LoRA proposes ..."
            body = f"{name} {body}"
        elif len(names) == 1:
            body = re.sub(r"^We\b", f"The {name} authors", body)
            body = re.sub(r"^Our\b", f"{name}'s", body)
        out.append(_with_tags(body, tags))
    return " ".join(out)


def grounded(answer, source_text, min_recall=0.6):
    cw = content_words(answer)
    recall = len(cw & content_words(source_text)) / max(1, len(cw))
    return recall >= min_recall and numbers(answer) <= numbers(source_text)


def cite_sentences(answer, tag):
    out = []
    for s in split_sentences(answer.strip()):
        s = s.strip()
        end = s[-1] if s[-1] in ".!?" else "."
        out.append(f"{s.rstrip('.!?').rstrip()} {tag}{end}")
    return " ".join(out)


def load_teacher(name):
    big = torch.cuda.is_available() and sum(torch.cuda.get_device_properties(i).total_memory
                                            for i in range(torch.cuda.device_count())) > 28e9
    four_bit = torch.cuda.is_available() and not big and "7B" in name
    print(f"teacher: {name} ({'4-bit' if four_bit else 'fp16'}, {'multi-GPU' if big else 'single GPU'})")
    return ChatLLM(name, load_in_4bit=four_bit, device_map="auto" if big else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="w200")
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--target", type=int, default=600, help="total examples (300-800)")
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = ensure(OUT_DIR / "phase3" / "sft")

    retriever = Retriever(index_dir(args.index))
    chunks = retriever.chunks
    by_id = {c["chunk_id"]: c for c in chunks}
    # ---------------------------------------------------------- leakage guard
    gold = {cid for it in resolve_gold(load_benchmark(), chunks) for cid in it["gold_chunk_ids"]}
    banned = set(gold)
    for cid in gold:
        pid, n = cid.rsplit("_c", 1)
        for d in (-1, 1):
            banned.add(f"{pid}_c{int(n) + d:03d}")
    eligible = [c for c in chunks if c["chunk_id"] not in banned and c["n_words"] >= 80
                and c["section"] not in ("Appendix", "Body")]
    print(f"{len(chunks)} chunks, {len(banned)} banned (benchmark gold + neighbours), {len(eligible)} eligible")

    n_syn = int(args.target * 0.20)
    n_ref = int(args.target * 0.15)
    n_qa = args.target - n_syn - n_ref
    teacher = load_teacher(args.teacher)

    # ---------------------------------------------------------- QA drafts
    per_paper = defaultdict(list)
    for c in eligible:
        per_paper[c["paper_id"]].append(c)
    for v in per_paper.values():
        rng.shuffle(v)
    seeds, papers = [], list(per_paper)
    while len(seeds) < int(n_qa * 2.0) and any(per_paper.values()):
        for p in papers:
            if per_paper[p]:
                seeds.append(per_paper[p].pop())
    prompts = [[{"role": "system", "content": "You write precise exam questions about research papers."},
                {"role": "user", "content": QA_PROMPT.format(**c)}] for c in seeds]
    drafts = teacher.generate(prompts, max_new_tokens=220, batch_size=16, temperature=0.6)

    qa, rejects, seen_q = [], Counter(), set()
    rejected = []  # sample of rejected teacher drafts with the reason (written to rejected_drafts.jsonl)

    def reject(reason, draft, source):
        rejects[reason] += 1
        if sum(1 for r in rejected if r["reason"] == reason) < 15:
            rejected.append({"reason": reason, "source_chunk": source, "draft": draft})
    for c, raw in zip(seeds, drafts):
        d = parse_json(raw, ("question", "answer"))
        if not d:
            reject("bad_json", raw, c["chunk_id"])
            continue
        q, a = d["question"].strip(), d["answer"].strip()
        if not q.endswith("?") or not (6 <= len(q.split()) <= 45) or not (5 <= len(a.split()) <= 90):
            reject("length/format", raw, c["chunk_id"])
            continue
        if re.search(r"\b(excerpt|passage|the text)\b", a + q, re.I) or q.lower() in seen_q:
            reject("meta/duplicate", raw, c["chunk_id"])
            continue
        if not grounded(a, c["text"]):
            reject("ungrounded", raw, c["chunk_id"])
            continue
        seen_q.add(q.lower())
        hits, _ = retriever.search(q, k=args.k)
        ctx = [h for h in hits if h["chunk_id"] != c["chunk_id"]][: args.k - 1]
        ctx.insert(rng.randrange(len(ctx) + 1), c)          # gold always present, random position
        target = cite_sentences(a, citation_tag(c))
        qa.append({"type": "qa", "query": q, "task": "qa", "contexts": ctx, "answer": target,
                   "source_chunk": c["chunk_id"], "paper_id": c["paper_id"]})
        if len(qa) >= n_qa + n_syn:  # spare QA examples back-fill a synthesis shortfall below
            break
    print(f"QA: kept {len(qa)} / {len(seeds)} drafts; rejected {dict(rejects)}")

    # ---------------------------------------------------------- synthesis drafts
    syn_items, syn_prompts = [], []
    starters = [c for c in eligible if c["section"] in ("Abstract", "Introduction", "Method")]
    rng.shuffle(starters)
    for s in starters[: int(n_syn * 2.0)]:
        hits, _ = retriever.search(" ".join(s["text"].split()[:60]), k=25, route=False)
        chosen, used = [s], {s["paper_id"]}
        for h in hits:
            if h["paper_id"] not in used and h["chunk_id"] not in banned and len(chosen) < 3:
                chosen.append(h)
                used.add(h["paper_id"])
        if len(chosen) < 3:
            continue
        distract = [h for h in hits if h["paper_id"] not in used and h["chunk_id"] not in banned][:3]
        blocks = "\n\n".join(f"{citation_tag(c)} {c['short']} - {c['section_raw']}\n{c['text']}" for c in chosen)
        syn_items.append((chosen, distract))
        syn_prompts.append([{"role": "system", "content": "You are an expert scientific writer."},
                            {"role": "user", "content": SYN_PROMPT.format(blocks=blocks, example=citation_tag(chosen[0]),
                                                                            name=chosen[0]["short"])}])
    syn_drafts = teacher.generate(syn_prompts, max_new_tokens=380, batch_size=8, temperature=0.6)
    syn = []
    for (chosen, distract), raw in zip(syn_items, syn_drafts):
        d = parse_json(raw, ("topic", "paragraph"))
        if not d:
            reject("syn_bad_json", raw, [c["chunk_id"] for c in chosen])
            continue
        para = tags_to_end(d["paragraph"].strip(), {c["paper_id"]: c["short"] for c in chosen})
        topic = d["topic"].strip().rstrip(".")
        allowed = {(c["paper_id"], c["section"]) for c in chosen}
        text_of = defaultdict(str)
        for c in chosen:
            text_of[(c["paper_id"], c["section"])] += " " + c["text"]
        claims, bad, dropped = [], None, 0
        sentences = split_claims(para)
        for cl in sentences:
            ci = set(parse_citations(cl)) & allowed
            if not ci:  # uncited or wrongly cited sentence: attribute it, else drop it
                tag = attribute(cl, chosen, min_recall=0.5)
                if tag is None:
                    dropped += 1
                    continue
                cl, ci = _append_tag(strip_citations(cl), tag), {tag}
            elif set(parse_citations(cl)) - allowed:  # drop invented tags, keep the valid ones
                base = strip_citations(cl).rstrip()
                end = base[-1] if base and base[-1] in ".!?" else "."
                cl = f"{base.rstrip('.!?').rstrip()} [{'; '.join(f'{p}, {sec}' for p, sec in sorted(ci))}]{end}"
            if not grounded(strip_citations(cl), " ".join(text_of[t] for t in ci), 0.45):
                dropped += 1
                continue
            claims.append(cl)
        if dropped > 0.5 * max(1, len(sentences)):
            bad = "syn_too_many_unsupported_sentences"
        if bad is None and len(claims) < 3:
            bad = "syn_too_short"
        if bad is None and len({p for cl in claims for p, _ in parse_citations(cl)}) < 2:
            bad = "syn_single_paper"
        if bad:
            reject(bad, raw, [c["chunk_id"] for c in chosen])
            continue
        ctx = chosen + distract
        rng.shuffle(ctx)
        syn.append({"type": "synthesis", "query": topic, "task": "related_work", "contexts": ctx,
                    "answer": " ".join(claims), "source_chunk": [c["chunk_id"] for c in chosen]})
        if len(syn) >= n_syn:
            break
    print(f"synthesis: kept {len(syn)} / {len(syn_items)}")
    qa = qa[: n_qa + max(0, n_syn - len(syn))]
    print(f"QA used: {len(qa)} (back-fills {max(0, n_syn - len(syn))} missing synthesis examples)")

    # ---------------------------------------------------------- refusals
    # keep refusals at ~15% of the final set even if the teacher under-delivers: in the first full run
    # they reached 37% and the adapter learned to refuse 22% of answerable benchmark questions
    n_ref = min(n_ref, round((len(qa) + len(syn)) * 0.15 / 0.85))
    refusals = []
    paper_specific = [x for x in qa if retriever.detect_papers(x["query"]) == [x["paper_id"]]]
    rng.shuffle(paper_specific)
    for x in paper_specific[: int(n_ref * 0.6)]:
        short = retriever.short[x["paper_id"]].lower()
        hits, _ = retriever.search(x["query"], k=20, route=False)
        ctx = [h for h in hits if h["paper_id"] != x["paper_id"] and short not in h["text"].lower()][: args.k]
        refusals.append({"type": "refusal_missing_paper", "query": x["query"], "task": "qa", "contexts": ctx,
                         "answer": FALLBACK, "source_chunk": x["source_chunk"]})
    for q in OFF_TOPIC[: n_ref - len(refusals)]:
        hits, _ = retriever.search(q, k=args.k)
        refusals.append({"type": "refusal_off_topic", "query": q, "task": "qa", "contexts": hits,
                         "answer": FALLBACK, "source_chunk": None})
    print(f"refusals: {len(refusals)}")

    # ---------------------------------------------------------- format + split
    examples = qa + syn + refusals
    rows = []
    for i, ex in enumerate(examples):
        msgs = build_messages(ex["query"], ex["contexts"], ex["task"]) + [{"role": "assistant", "content": ex["answer"]}]
        rows.append({"id": f"sft{i:04d}", "type": ex["type"], "messages": msgs, "query": ex["query"],
                     "answer": ex["answer"], "context_tags": [citation_tag(c) for c in ex["contexts"]],
                     "source_chunk": ex["source_chunk"]})
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    train, val = [], []
    for t, rs in by_type.items():
        rng.shuffle(rs)
        n_val = max(1, round(len(rs) * args.val_frac))
        val += rs[:n_val]
        train += rs[n_val:]
    rng.shuffle(train)
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "val.jsonl", val)
    with open(out / "val_for_manual_review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "type", "question", "context_tags", "target_answer", "source_chunk", "verified (y/n)", "notes"])
        for r in val:
            w.writerow([r["id"], r["type"], r["query"], " ".join(r["context_tags"]), r["answer"],
                        r["source_chunk"], "", ""])
    stats = {"total": len(rows), "train": len(train), "val": len(val), "per_type": dict(Counter(r["type"] for r in rows)),
             "teacher": args.teacher, "rejections": dict(rejects), "banned_chunks": len(banned),
             "qa_drafts": len(seeds), "synthesis_drafts": len(syn_items)}
    save_json(out / "stats.json", stats)
    write_jsonl(out / "rejected_drafts.jsonl", rejected)
    print(json.dumps(stats, indent=1))
    if len(rows) < 300:
        print(f"WARNING: only {len(rows)} examples (handout asks for 300-800); see rejected_drafts.jsonl")
    for r in train[:3]:
        print(f"\n--- {r['type']} | {r['query']}\n{r['answer']}")


if __name__ == "__main__":
    main()
