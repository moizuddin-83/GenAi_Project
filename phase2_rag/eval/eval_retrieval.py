"""Retrieval evaluation and ablations (chunk size, retriever type, routing, embedding model).

Metrics over the answerable benchmark items, k in {1, 3, 5, 10}:
  section Recall@k : fraction of evidence groups whose gold (paper, section) appears in the top-k
                     (the Track 1 "section-level Recall@k")
  chunk Recall@k   : fraction of evidence groups with >= 1 gold chunk in the top-k
  paper Recall@k   : fraction of evidence groups whose paper appears in the top-k
  MRR              : 1 / rank of the first gold chunk within the top-10 (0 if absent)
Multi-paper (synthesis) questions have one evidence group per paper, so partial credit is possible.

Run: python phase2_rag/eval/eval_retrieval.py --indexes w200,w120,w320,w200_minilm
"""
import argparse
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common.io import load_json, md_table, save_json, write_jsonl  # noqa: E402
from common.paths import OUT_DIR, ensure  # noqa: E402
from phase2_rag.embedder import Embedder  # noqa: E402
from phase2_rag.eval.gold import load_benchmark, resolution_report, resolve_gold  # noqa: E402
from phase2_rag.index import index_dir  # noqa: E402
from phase2_rag.retriever import Retriever  # noqa: E402

KS = (1, 3, 5, 10)


def evaluate_config(retriever, items, mode, route, boost):
    per_item = []
    for it in items:
        groups = [g for g in it["evidence_groups"] if g["status"] != "unresolved"]
        if not it["answerable"] or not groups:
            continue
        hits, _ = retriever.search(it["question"], k=max(KS), mode=mode, route=route, section_boost=boost)
        ids = [h["chunk_id"] for h in hits]
        secs = [(h["paper_id"], h["section"]) for h in hits]
        pids = [h["paper_id"] for h in hits]
        rec = {"id": it["id"], "type": it["type"]}
        for k in KS:
            rec[f"section@{k}"] = mean(any((g["paper_id"], s) in secs[:k] for s in g["sections"]) for g in groups)
            rec[f"chunk@{k}"] = mean(any(c in ids[:k] for c in g["chunk_ids"]) for g in groups)
            rec[f"paper@{k}"] = mean(g["paper_id"] in pids[:k] for g in groups)
        gold = set(it["gold_chunk_ids"])
        first = next((r + 1 for r, c in enumerate(ids) if c in gold), None)
        rec["mrr"] = 1.0 / first if first else 0.0
        rec["top1"] = f"{secs[0][0]}/{secs[0][1]}" if secs else ""
        per_item.append(rec)
    keys = [k for k in per_item[0] if k not in ("id", "type", "top1")]
    return {k: mean(r[k] for r in per_item) for k in keys} | {"n": len(per_item)}, per_item


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indexes", default="w200,w120,w320,w200_minilm")
    ap.add_argument("--default", default="w200")
    args = ap.parse_args()
    out = ensure(OUT_DIR / "phase2")
    names = [n for n in args.indexes.split(",") if (index_dir(n) / "index.faiss").exists()]
    embedders = {}
    benchmark = load_benchmark()

    # (index, mode, paper routing, section boost); the boost only acts when routing is on
    plan = []
    for name in names:
        if name == args.default:
            for m in ("dense", "bm25", "hybrid"):
                plan += [(name, m, False, 0.0), (name, m, True, 0.0), (name, m, True, 0.25)]
            plan += [(name, "hybrid", True, 0.05)]  # weaker section boost (ablation)
        else:
            plan += [(name, "dense", False, 0.0), (name, "hybrid", True, 0.25)]

    rows, all_items, retrievers = [], [], {}
    for name, mode, route, boost in plan:
        if name not in retrievers:

            model = load_json(index_dir(name) / "meta.json")["embedding_model"]
            embedders.setdefault(model, Embedder(model))
            retrievers[name] = Retriever(index_dir(name), embedder=embedders[model])
            items = resolve_gold(benchmark, retrievers[name].chunks)
            retrievers[name].items = items
            print(f"[{name}] " + resolution_report(items))
        r = retrievers[name]
        agg, per_item = evaluate_config(r, r.items, mode, route, boost)
        label = f"{name} | {mode}" + (" + papers" if route else "") + (f" + sections x{1 + boost:.2f}" if route and boost else "")
        rows.append({"config": label, "index": name, "mode": mode, "routing": route, "section_boost": boost,
                     "chunks": len(r.chunks), **agg})
        for p in per_item:
            all_items.append({"config": label, **p})
        print(f"{label:<44} section@5={agg['section@5']:.3f} chunk@5={agg['chunk@5']:.3f} MRR={agg['mrr']:.3f}")

    cols = ["config", "chunks", "section@1", "section@3", "section@5", "section@10", "chunk@1", "chunk@5",
            "chunk@10", "paper@5", "mrr"]
    table = md_table(rows, cols)
    (out / "retrieval_ablation.md").write_text("# Retrieval evaluation and ablations\n\n" + table, encoding="utf-8")
    save_json(out / "retrieval_eval.json", rows)
    write_jsonl(out / "retrieval_per_item.jsonl", all_items)
    print("\n" + table)

    # Recall@k curves for the most informative configurations
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for row in rows:
        default_shown = not row["routing"] or (row["mode"] == "hybrid" and row["section_boost"] == 0.25)
        if not (default_shown if row["index"] == args.default else row["routing"]):
            continue
        for ax, kind in zip(axes, ("section", "chunk")):
            ax.plot(KS, [row[f"{kind}@{k}"] for k in KS], "o-", label=row["config"])
    for ax, kind in zip(axes, ("section-level", "chunk-level")):
        ax.set_xlabel("k")
        ax.set_ylabel(f"{kind} Recall@k")
        ax.set_xticks(KS)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7, loc="lower right")
    fig.suptitle("Retrieval Recall@k on the 40 answerable benchmark questions")
    fig.tight_layout()
    fig.savefig(out / "recall_at_k.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
