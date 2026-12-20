"""Phase 3.3 - Before-vs-after ablation: Base LLM + RAG  vs  QLoRA-adapted LLM + RAG.

Reads outputs/eval/{base,lora}/metrics.json + generations.jsonl (same 46-question benchmark,
same retriever, same threshold) and writes:
  outputs/phase3/comparison.md / .csv / .tex   side-by-side table
  outputs/phase3/comparison.png                grouped bar chart
  outputs/phase3/error_analysis.md             failure cases of both systems, grouped by error type
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common.io import load_json, read_jsonl  # noqa: E402
from common.paths import OUT_DIR, ensure  # noqa: E402

ROWS = [  # (metric key, label, higher is better)
    ("format_compliance", "Citation format compliance (raw LLM output)", True),
    ("citation_validity", "Citation validity (cites retrieved excerpts)", True),
    ("citation_precision", "[PaperID, Sec] citation precision", True),
    ("paper_precision", "Paper-level citation precision", True),
    ("citation_recall", "Gold-paper citation recall", True),
    ("claim_support", "Claim support rate (verifier faithfulness)", True),
    ("conflation_rate", "Cross-paper conflation rate", False),
    ("final_citation_precision", "Final-answer citation precision (after guardrail)", True),
    ("repair_rate", "Answers needing post-hoc citation repair", False),
    ("rougeL", "ROUGE-L vs reference", True),
    ("bertscore_f1", "BERTScore F1", True),
    ("judge_faithfulness", "LLM-judge faithfulness (1-5)", True),
    ("judge_citation_accuracy", "LLM-judge citation accuracy (1-5)", True),
    ("judge_relevance", "LLM-judge relevance (1-5)", True),
    ("false_refusal_rate", "False refusal rate (answerable)", False),
    ("refusal_accuracy_out_of_scope", "Refusal accuracy (out-of-scope)", True),
    ("seconds_per_query", "Latency (s / query)", False),
]


def fmt(v):
    return "-" if v is None or v != v else (f"{v:.3f}" if isinstance(v, float) else str(v))


def error_cases(tag, rows):
    out = [f"## {tag}"]
    cats = {
        "False refusal (answer was in the corpus)": [r for r in rows if r["answerable"] and r["refused"]],
        "Missed refusal (out-of-scope question answered)": [r for r in rows if not r["answerable"] and not r["refused"]],
        "Citation format violations": [r for r in rows if not r["scores"]["format_ok"]],
        "Wrong section/paper cited": [r for r in rows if r["answerable"] and not r["refused"]
                                       and r["scores"].get("citation_precision", 1) < 0.5],
        "Unsupported claims (verifier)": [r for r in rows if (r.get("verification") or {}).get("support_rate") is not None
                                          and r["verification"]["support_rate"] < 0.5],
        "Cross-paper conflation": [r for r in rows if (r.get("verification") or {}).get("conflation_rate")],
    }
    for name, items in cats.items():
        out.append(f"\n### {name}: {len(items)}")
        for r in items[:3]:
            gold = ", ".join(f"[{p}, {s}]" for p, s in r["gold_sections"]) or "none (out of scope)"
            ctx = ", ".join(f"[{c['paper_id']}, {c['section']}]" for c in r["contexts"])
            out.append(f"- **{r['id']}** {r['question']}\n  - gold: {gold}\n  - retrieved: {ctx} "
                       f"(confidence {r['confidence']:.3f})\n  - raw answer: {r['raw_answer'][:500]}")
            v = r.get("verification") or {}
            bad = [c for c in v.get("claims", []) if not c["supported"]]
            for c in bad[:2]:
                out.append(f"  - unsupported claim: \"{c['claim'][:200]}\" cites {c['cited']} "
                           f"(support {c['cited_support']:.2f}, best evidence {c['best_context']})")
    return "\n".join(out)


def main():
    out = ensure(OUT_DIR / "phase3")
    tags = [t for t in ("base", "lora") if (OUT_DIR / "eval" / t / "metrics.json").exists()]
    metrics = {t: load_json(OUT_DIR / "eval" / t / "metrics.json") for t in tags}
    rows = []
    for key, label, higher in ROWS:
        vals = {t: metrics[t].get(key) for t in tags}
        if all(v is None for v in vals.values()):
            continue
        delta = ""
        if len(tags) == 2 and all(isinstance(v, (int, float)) and v == v for v in vals.values()):
            d = vals["lora"] - vals["base"]
            better = (d > 0) == higher if abs(d) > 1e-9 else None
            delta = f"{d:+.3f}" + ("" if better is None else (" (better)" if better else " (worse)"))
        rows.append({"metric": label, **{t: fmt(vals[t]) for t in tags}, "delta": delta})

    names = {t: metrics[t].get("model", t) for t in tags}
    head = "| Metric | " + " | ".join(f"{t.upper()}: {names[t]}" for t in tags) + " | Δ (LoRA - Base) |"
    md = [head, "|---|" + "---|" * len(tags) + "---|"]
    md += ["| " + " | ".join([r["metric"]] + [r[t] for t in tags] + [r["delta"]]) + " |" for r in rows]
    (out / "comparison.md").write_text("# Base RAG vs QLoRA RAG (same benchmark, retriever and threshold)\n\n"
                                       + "\n".join(md), encoding="utf-8")
    with open(out / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["metric"] + tags + ["delta"])
        w.writeheader()
        w.writerows(rows)
    tex = ["\\begin{table}[t]", "\\centering", "\\caption{Base RAG vs. QLoRA RAG on the 46-question benchmark}",
           "\\label{tab:ablation}", "\\begin{tabular}{l" + "c" * len(tags) + "}", "\\hline",
           "Metric & " + " & ".join(t.capitalize() for t in tags) + " \\\\", "\\hline"]
    tex += [f"{r['metric']} & " + " & ".join(r[t] for t in tags) + " \\\\" for r in rows]
    tex += ["\\hline", "\\end{tabular}", "\\end{table}"]
    (out / "comparison.tex").write_text("\n".join(tex).replace("%", "\\%"), encoding="utf-8")
    print("\n".join(md))

    keys = [k for k, _, _ in ROWS if k not in ("seconds_per_query",) and not k.startswith("judge")
            and all(isinstance(metrics[t].get(k), float) and metrics[t].get(k) == metrics[t].get(k) for t in tags)]
    fig, ax = plt.subplots(figsize=(11, 4))
    width = 0.8 / max(1, len(tags))
    for j, t in enumerate(tags):
        ax.bar([i + j * width for i in range(len(keys))], [metrics[t][k] for k in keys], width,
               label=names[t], color=["#4C72B0", "#55A868"][j])
    ax.set_xticks([i + width * (len(tags) - 1) / 2 for i in range(len(keys))])
    ax.set_xticklabels([k.replace("_", "\n") for k in keys], fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.set_title("Base vs QLoRA-adapted generator inside the same RAG pipeline")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=150)
    plt.close(fig)

    parts = ["# Error analysis (automatically collected failure cases)\n"]
    for t in tags:
        parts.append(error_cases(t, read_jsonl(OUT_DIR / "eval" / t / "generations.jsonl")))
    (out / "error_analysis.md").write_text("\n\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    main()
