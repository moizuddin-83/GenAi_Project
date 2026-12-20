"""LLM-as-a-judge faithfulness scoring for one or more evaluated systems.

A larger open model (default Qwen2.5-7B-Instruct) reads the retrieved excerpts, the question
and a system's answer and returns JSON scores on a 1-5 scale:
  faithfulness      : every claim is supported by the excerpts (no outside facts / invented numbers)
  citation_accuracy : citations point to the excerpts that actually support each claim
  relevance         : the answer addresses the question
The same judge scores every system, so the comparison is like-for-like. Limitation: the judge
belongs to the same model family as the generator and the data teacher (possible self-preference).

Run: python phase2_rag/eval/judge.py --tags base lora
"""
import argparse
import json
import re
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from common.io import load_json, read_jsonl, save_json, write_jsonl  # noqa: E402
from common.paths import OUT_DIR  # noqa: E402
from phase2_rag.llm import ChatLLM  # noqa: E402

JUDGE_SYSTEM = ("You are a strict evaluator of retrieval-augmented answers about research papers. "
                "Judge ONLY against the provided excerpts. Respond with a single JSON object.")
JUDGE_USER = """Excerpts (each header shows its citation tag):
{context}

Question: {question}

Answer to evaluate:
{answer}

Score the answer from 1 (worst) to 5 (best) on:
- "faithfulness": are ALL statements supported by the excerpts (no outside facts, no invented numbers)?
- "citation_accuracy": does each cited [PaperID, Section] tag point to an excerpt that supports the statement?
- "relevance": does it answer the question?
Return JSON: {{"faithfulness": int, "citation_accuracy": int, "relevance": int, "unsupported_claims": [short strings]}}"""


def build(row):
    ctx = "\n\n".join(f"[{c['paper_id']}, {c['section']}] ({c['short']}) {c['text']}" for c in row["contexts"])
    return [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": JUDGE_USER.format(context=ctx, question=row["question"], answer=row["raw_answer"])}]


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            return {k: int(d[k]) for k in ("faithfulness", "citation_accuracy", "relevance") if k in d} | \
                {"unsupported_claims": d.get("unsupported_claims", [])}
        except (ValueError, TypeError, KeyError):
            pass
    nums = {k: int(v) for k, v in re.findall(r'"?(faithfulness|citation_accuracy|relevance)"?\s*:\s*(\d)', text)}
    return nums


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["base", "lora"])
    ap.add_argument("--judge", default="Qwen/Qwen2.5-7B-Instruct")
    args = ap.parse_args()
    big = torch.cuda.is_available() and sum(torch.cuda.get_device_properties(i).total_memory
                                            for i in range(torch.cuda.device_count())) > 28e9
    judge = ChatLLM(args.judge, load_in_4bit=not big, device_map="auto" if big else None)
    for tag in args.tags:
        path = OUT_DIR / "eval" / tag / "generations.jsonl"
        if not path.exists():
            print(f"skip {tag}: {path} missing")
            continue
        rows = [r for r in read_jsonl(path) if r["answerable"] and not r["refused"]]
        outs = judge.generate([build(r) for r in rows], max_new_tokens=160, batch_size=4)
        scored = [{"id": r["id"], **parse(o), "raw": o} for r, o in zip(rows, outs)]
        write_jsonl(OUT_DIR / "eval" / tag / "judge.jsonl", scored)
        metrics = load_json(OUT_DIR / "eval" / tag / "metrics.json")
        for k in ("faithfulness", "citation_accuracy", "relevance"):
            vals = [s[k] for s in scored if k in s]
            metrics[f"judge_{k}"] = mean(vals) if vals else float("nan")
        metrics["judge_model"] = args.judge
        metrics["judge_n"] = len(scored)
        save_json(OUT_DIR / "eval" / tag / "metrics.json", metrics)
        print(f"[{tag}] judge faithfulness {metrics['judge_faithfulness']:.2f}  "
              f"citation {metrics['judge_citation_accuracy']:.2f}  relevance {metrics['judge_relevance']:.2f} "
              f"(n={len(scored)})")


if __name__ == "__main__":
    main()
