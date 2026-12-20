"""Calibrate the similarity threshold of the "Insufficient evidence" fallback.

The threshold is chosen on a separate development set (dev_questions.json: in-scope vs
out-of-scope questions) as the value that best separates the two groups by retrieval
confidence (max dense cosine of the retrieved chunks), maximising balanced accuracy and
taking the midpoint of the best interval for margin. The test benchmark is only used
afterwards to REPORT the resulting fallback rates (no tuning on test).

Run: python phase2_rag/eval/calibrate_threshold.py --index w200
Output: outputs/phase2/index_w200/threshold.json, outputs/phase2/threshold_calibration.png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common.io import load_json, save_json  # noqa: E402
from common.paths import DEV_QUESTIONS, OUT_DIR  # noqa: E402
from phase2_rag.eval.gold import load_benchmark  # noqa: E402
from phase2_rag.index import index_dir  # noqa: E402
from phase2_rag.retriever import Retriever  # noqa: E402


def confidences(retriever, questions):
    return np.array([retriever.search(q, k=5)[1]["confidence"] for q in questions])


def best_threshold(pos, neg):
    cands = np.unique(np.concatenate([pos, neg]))
    best, best_acc = 0.6, -1.0
    scores = []
    for t in cands:
        acc = 0.5 * ((pos >= t).mean() + (neg < t).mean())
        scores.append(acc)
        if acc > best_acc + 1e-9:
            best_acc = acc
    good = cands[np.isclose(scores, best_acc)]
    # midpoint between the best cut and the next lower observed confidence -> maximal margin
    lo = cands[cands < good.min()]
    best = float((good.min() + (lo.max() if len(lo) else good.min())) / 2) if len(good) else best
    return best, best_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="w200")
    args = ap.parse_args()
    retriever = Retriever(index_dir(args.index))
    dev = load_json(DEV_QUESTIONS)
    pos, neg = confidences(retriever, dev["answerable"]), confidences(retriever, dev["unanswerable"])
    thr, bacc = best_threshold(pos, neg)

    items = load_benchmark()
    t_pos = confidences(retriever, [i["question"] for i in items if i["answerable"]])
    t_neg = confidences(retriever, [i["question"] for i in items if not i["answerable"]])
    report = {
        "threshold": round(thr, 4), "dev_balanced_accuracy": bacc,
        "dev_answerable_conf": pos.round(3).tolist(), "dev_unanswerable_conf": neg.round(3).tolist(),
        "test_false_fallback_rate": float((t_pos < thr).mean()),
        "test_correct_fallback_rate": float((t_neg < thr).mean()),
        "test_answerable_conf_mean": float(t_pos.mean()), "test_unanswerable_conf_mean": float(t_neg.mean()),
    }
    save_json(index_dir(args.index) / "threshold.json", report)
    save_json(OUT_DIR / "phase2" / "threshold_calibration.json", report)
    print(f"threshold = {thr:.3f} (dev balanced acc {bacc:.2f}); on test: "
          f"{report['test_false_fallback_rate']:.0%} answerable wrongly blocked, "
          f"{report['test_correct_fallback_rate']:.0%} unanswerable correctly blocked by retrieval alone")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.linspace(min(pos.min(), neg.min(), t_pos.min(), t_neg.min()) - 0.02, 1.0, 30)
    ax.hist(t_pos, bins, alpha=0.5, label="test: answerable", color="#4C72B0")
    ax.hist(t_neg, bins, alpha=0.6, label="test: out-of-scope", color="#C44E52")
    ax.scatter(pos, np.full_like(pos, -0.3), marker="|", s=200, color="#4C72B0", label="dev: answerable")
    ax.scatter(neg, np.full_like(neg, -0.3), marker="|", s=200, color="#C44E52", label="dev: out-of-scope")
    ax.axvline(thr, color="black", ls="--", label=f"threshold {thr:.3f}")
    ax.set_xlabel("retrieval confidence = max cosine(query, retrieved chunk)")
    ax.set_ylabel("# questions")
    ax.legend(fontsize=7)
    ax.set_title("Similarity-fallback threshold calibration")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "phase2" / "threshold_calibration.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
