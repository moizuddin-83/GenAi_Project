"""End-to-end generation evaluation on the benchmark (used for Base RAG and for LoRA RAG).

Model level (RAW LLM output - what Phase 3 is meant to improve), per answerable question
  format_ok           : raw output is a refusal, or every sentence carries a well-formed [PaperID, Section]
  citation_validity   : share of citations that point to a retrieved excerpt (no invented sources)
  citation_precision  : share of cited (paper, section) pairs that are gold        (section-level)
  paper_precision     : share of cited papers that are gold papers
  citation_recall     : share of gold papers that are cited
  claim_support       : share of claims supported by their cited excerpt (ClaimVerifier) = faithfulness proxy
  conflation          : share of claims attributed to the wrong paper (cross-paper conflation)
System level (FINAL answer after the citation guardrail - what the user sees)
  rougeL              : ROUGE-L F1 against the reference answer
  final_citation_prec : citation precision of the final answer (after out-of-context citations are
                        removed and uncited sentences are attributed or dropped)
  repaired            : the guardrail had to attach at least one citation post hoc
  false_refusal       : the system refused although the answer is in the corpus
Per out-of-scope question
  correct_refusal     : the system answered with the fallback (via threshold or model refusal)

Run: python phase2_rag/eval/eval_generation.py --tag base
     python phase2_rag/eval/eval_generation.py --tag lora --adapter outputs/phase3/adapter
"""
import argparse
import sys
import time
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.io import md_table, save_json, write_jsonl  # noqa: E402
from common.paths import OUT_DIR, ensure  # noqa: E402
from common.text_metrics import rouge_l  # noqa: E402
from phase2_rag.citations import parse_citations, strip_citations  # noqa: E402
from phase2_rag.eval.gold import load_benchmark, resolution_report, resolve_gold  # noqa: E402
from phase2_rag.index import index_dir  # noqa: E402
from phase2_rag.llm import ChatLLM  # noqa: E402
from phase2_rag.pipeline import ResearchCopilot  # noqa: E402


def score_item(item, rec):
    cc = rec["citation_check"]
    s = {"id": item["id"], "type": item["type"], "answerable": item["answerable"],
         "refused": rec["refused"], "fallback": rec["fallback"], "format_ok": cc["format_ok"],
         "confidence": rec["confidence"]}
    if not item["answerable"]:
        s["correct_refusal"] = rec["refused"]
        return s
    gold_secs = {tuple(x) for x in item["gold_sections"]}
    gold_papers = set(item["gold_papers"])
    cited = [tuple(c) for c in cc["cited"]]
    s["false_refusal"] = rec["refused"]
    s["rougeL"] = rouge_l(strip_citations(rec["answer"]), item["reference_answer"])
    if not rec["refused"]:
        final = set(parse_citations(rec["answer"]))
        s["final_citation_precision"] = sum(c in gold_secs for c in final) / len(final) if final else 0.0
        s["repaired"] = bool(rec.get("citations_repaired"))
    s["raw_refused"] = cc["refusal"]
    if not cc["refusal"]:
        s["citation_validity"] = cc["n_valid_citations"] / cc["n_citations"] if cc["n_citations"] else 0.0
        if cited:
            s["citation_precision"] = sum(c in gold_secs for c in cited) / len(cited)
            cited_p = {p for p, _ in cited}
            s["paper_precision"] = len(cited_p & gold_papers) / len(cited_p)
        else:
            s["citation_precision"] = s["paper_precision"] = 0.0
        s["citation_recall"] = len({p for p, _ in cited} & gold_papers) / max(1, len(gold_papers))
        v = rec.get("verification") or {}
        if v.get("n_claims"):
            s["claim_support"] = v["support_rate"]
            s["conflation"] = v["conflation_rate"]
    return s


def aggregate(scores):
    ans = [s for s in scores if s["answerable"]]
    una = [s for s in scores if not s["answerable"]]
    answered = [s for s in ans if not s["refused"]]         # system answered (final answer)
    raw_answered = [s for s in ans if not s["raw_refused"]]  # the LLM itself attempted an answer

    def m(rows, key):
        vals = [r[key] for r in rows if key in r]
        return mean(vals) if vals else float("nan")
    return {
        "n_questions": len(scores), "n_answerable": len(ans), "n_unanswerable": len(una),
        "format_compliance": mean(s["format_ok"] for s in scores),
        "citation_validity": m(raw_answered, "citation_validity"),
        "citation_precision": m(raw_answered, "citation_precision"),
        "paper_precision": m(raw_answered, "paper_precision"),
        "citation_recall": m(raw_answered, "citation_recall"),
        "claim_support": m(raw_answered, "claim_support"),
        "conflation_rate": m(raw_answered, "conflation"),
        "final_citation_precision": m(answered, "final_citation_precision"),
        "repair_rate": m(answered, "repaired"),
        "rougeL": m(ans, "rougeL"),
        "false_refusal_rate": m(ans, "false_refusal"),
        "refusal_accuracy_out_of_scope": m(una, "correct_refusal"),
        "threshold_fallback_rate": mean(s["fallback"] == "low_similarity" for s in scores),
    }


def compact(rec):
    keep = ("query", "task", "raw_answer", "answer", "confidence", "threshold", "fallback", "refused", "citations_repaired",
            "routed_papers", "routed_sections", "citation_check", "verification")
    out = {k: rec.get(k) for k in keep}
    out["contexts"] = [{k: h[k] for k in ("chunk_id", "paper_id", "short", "section", "section_raw",
                                          "page_start", "dense", "text")} for h in rec["contexts"]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="base")
    ap.add_argument("--index", default="w200")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--bertscore", action="store_true")
    args = ap.parse_args()
    out = ensure(OUT_DIR / "eval" / args.tag)

    llm = ChatLLM(args.model, adapter_path=args.adapter)
    bot = ResearchCopilot(index_dir(args.index), llm=llm, top_k=args.k)
    items = resolve_gold(load_benchmark(), bot.retriever.chunks)
    if args.limit:  # smoke tests: keep a few answerable AND a few out-of-scope questions
        items = items[: max(1, args.limit - 3)] + items[-3:]
    print(resolution_report(items))
    print(f"[{args.tag}] {llm.name} | threshold {bot.threshold:.3f} | {len(items)} questions")

    t0 = time.time()
    records = {}
    for task in ("qa", "related_work"):
        group = [it for it in items if it["task"] == task]
        if group:
            for it, rec in zip(group, bot.run([it["question"] for it in group], task=task)):
                records[it["id"]] = rec
    secs = (time.time() - t0) / max(1, len(items))

    scores = [score_item(it, records[it["id"]]) for it in items]
    metrics = aggregate(scores) | {"model": llm.name, "tag": args.tag, "seconds_per_query": secs,
                                   "threshold": bot.threshold, "top_k": args.k}
    if args.bertscore:
        try:
            from bert_score import score as bscore
            ans = [(records[i["id"]]["answer"], i["reference_answer"]) for i in items if i["answerable"]]
            _, _, f1 = bscore([a for a, _ in ans], [r for _, r in ans], model_type="distilbert-base-uncased",
                              lang="en", verbose=False)
            metrics["bertscore_f1"] = float(f1.mean())
        except Exception as exc:  # optional dependency
            print(f"BERTScore skipped: {exc}")

    rows = []
    for it, s in zip(items, scores):
        rec = records[it["id"]]
        rows.append({"id": it["id"], "type": it["type"], "task": it["task"], "answerable": it["answerable"],
                     "question": it["question"], "reference_answer": it["reference_answer"],
                     "gold_sections": it["gold_sections"], "gold_chunk_ids": it["gold_chunk_ids"],
                     "scores": s, **compact(rec)})
    write_jsonl(out / "generations.jsonl", rows)
    save_json(out / "metrics.json", metrics)
    keys = [k for k in metrics if isinstance(metrics[k], float)]
    (out / "metrics.md").write_text(f"# Generation metrics - {llm.name}\n\n"
                                    + md_table([{"metric": k, "value": metrics[k]} for k in keys], ["metric", "value"]),
                                    encoding="utf-8")
    for k in keys:
        print(f"  {k:<32} {metrics[k]:.3f}")
    for r in rows[:3] + [r for r in rows if not r["answerable"]][:2]:
        print(f"\n[{r['id']}] {r['question']}\n  -> {r['answer'][:400]}")


if __name__ == "__main__":
    main()
