"""Phase 1.1 - Encoder-only (BERT-style) classifier: arXiv abstract -> topic {NLP, CV, ML}.

Run:  python phase1_transformers/train_encoder.py [--epochs 15] [--quick]
Outputs (outputs/phase1/encoder/): loss curve, confusion matrix, metrics.json, samples.md, checkpoint.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common.io import save_json, set_seed  # noqa: E402
from common.paths import OUT_DIR, ensure  # noqa: E402
from phase1_transformers.data import LABELS, ClassificationDataset, load_abstracts, split_rows  # noqa: E402
from phase1_transformers.models import EncoderClassifier  # noqa: E402
from phase1_transformers.tokenizer import WordTokenizer  # noqa: E402
from phase1_transformers.trainer import count_parameters, get_device, train  # noqa: E402

HANDWRITTEN = [
    ("We propose a convolutional backbone with deformable attention that improves object detection and "
     "instance segmentation on COCO while running in real time on images and video.", "CV"),
    ("We fine-tune a large language model on multilingual instruction data and evaluate machine translation, "
     "question answering and summarization across twenty languages, improving BLEU and ROUGE.", "NLP"),
    ("We prove convergence guarantees for stochastic gradient descent with adaptive step sizes on non-convex "
     "objectives and derive generalization bounds for overparameterized neural networks.", "ML"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--d_ff", type=int, default=512)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--vocab_size", type=int, default=12000)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.epochs = 2
    set_seed(args.seed)
    device = get_device()
    out = ensure(OUT_DIR / "phase1" / "encoder")

    rows = load_abstracts()
    train_rows, val_rows, test_rows = split_rows(rows, seed=args.seed)
    print(f"abstracts: train {len(train_rows)}  val {len(val_rows)}  test {len(test_rows)}")
    for lab in LABELS:
        print(f"  {lab}: {sum(r['label'] == lab for r in train_rows)} train examples")

    tok = WordTokenizer.train([r["abstract"] for r in train_rows], vocab_size=args.vocab_size)
    tok.save(out / "tokenizer.json")
    ds = {k: ClassificationDataset(v, tok, args.max_len)
          for k, v in (("train", train_rows), ("val", val_rows), ("test", test_rows))}
    loaders = {k: DataLoader(d, batch_size=args.batch_size, shuffle=(k == "train"), collate_fn=d.collate)
               for k, d in ds.items()}

    model = EncoderClassifier(len(tok), len(LABELS), args.d_model, args.n_heads, args.n_layers, args.d_ff,
                              args.max_len, args.dropout, tok.pad_id).to(device)
    print(f"EncoderClassifier: {count_parameters(model) / 1e6:.2f}M parameters, vocab {len(tok)}")

    def step_fn(m, batch, dev):
        ids, y = (t.to(dev) for t in batch)
        logits = m(ids)                                   # (B, 3)
        return F.cross_entropy(logits, y), y.size(0)

    hist = train(model, loaders["train"], loaders["val"], step_fn, epochs=args.epochs, lr=args.lr,
                 out_dir=out, name="encoder", device=device, patience=5,
                 title="Encoder-only (BERT-style) topic classifier")

    # ------------------------------------------------------------------ test metrics
    model.eval()
    preds, gold = [], []
    with torch.no_grad():
        for ids, y in loaders["test"]:
            preds += model(ids.to(device)).argmax(-1).cpu().tolist()
            gold += y.tolist()
    preds, gold = np.array(preds), np.array(gold)
    acc = float((preds == gold).mean())
    cm = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    for g, p in zip(gold, preds):
        cm[g, p] += 1
    f1s = []
    for c in range(len(LABELS)):
        tp, fp, fn = cm[c, c], cm[:, c].sum() - cm[c, c], cm[c, :].sum() - cm[c, c]
        f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
    majority = float(np.bincount(gold).max() / len(gold))
    metrics = {"test_accuracy": acc, "macro_f1": float(np.mean(f1s)), "per_class_f1": dict(zip(LABELS, map(float, f1s))),
               "majority_baseline": majority, "confusion_matrix": cm.tolist(), "labels": LABELS,
               "best_val_loss": hist["best_val_loss"], "params": count_parameters(model), "config": vars(args)}
    save_json(out / "metrics.json", metrics)
    print(f"TEST accuracy {acc:.3f}  macro-F1 {np.mean(f1s):.3f}  (majority baseline {majority:.3f})")

    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="Blues")
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Test confusion matrix (acc {acc:.2f})")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # --------------------------------------------------------------- sanity checks
    def predict(text):
        ids = torch.tensor([tok.encode(text, add_cls=True, max_len=args.max_len)], device=device)
        with torch.no_grad():
            probs = F.softmax(model(ids), -1)[0].cpu().tolist()
        return LABELS[int(np.argmax(probs))], probs

    lines = ["# Encoder-only classifier - qualitative sanity checks", "",
             f"Test accuracy **{acc:.3f}**, macro-F1 **{np.mean(f1s):.3f}** "
             f"(majority-class baseline {majority:.3f}).", ""]
    examples = [(r["abstract"], r["label"], "held-out test abstract") for r in test_rows[:4]]
    examples += [(t, lab, "hand-written input") for t, lab in HANDWRITTEN]
    for i, (text, lab, kind) in enumerate(examples, 1):
        pred, probs = predict(text)
        prob_str = ", ".join(f"{l}={p:.2f}" for l, p in zip(LABELS, probs))
        mark = "correct" if pred == lab else "WRONG"
        lines += [f"## Example {i} ({kind})", f"> {text[:400]}{'...' if len(text) > 400 else ''}", "",
                  f"- true: **{lab}**  predicted: **{pred}** ({mark})  - probabilities: {prob_str}", ""]
        print(f"[sanity {i}] true={lab} pred={pred} ({prob_str})")
    (out / "samples.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
