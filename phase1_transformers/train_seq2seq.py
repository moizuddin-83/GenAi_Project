"""Phase 1.3 - Encoder-decoder (T5/BART-style) model: abstract -> one-line TL;DR (SciTLDR-A).

Run:  python phase1_transformers/train_seq2seq.py [--epochs 30] [--quick]
Outputs (outputs/phase1/seq2seq/): loss curve, ROUGE-L vs a lead-sentence baseline, samples, checkpoint.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from common.io import save_json, set_seed  # noqa: E402
from common.paths import OUT_DIR, ensure  # noqa: E402
from common.text_metrics import rouge_l_multi  # noqa: E402
from phase1_transformers.data import Seq2SeqDataset, load_tldr_pairs, pad_batch  # noqa: E402
from phase1_transformers.models import Seq2SeqTransformer  # noqa: E402
from phase1_transformers.tokenizer import WordTokenizer  # noqa: E402
from phase1_transformers.trainer import count_parameters, get_device, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--n_layers", type=int, default=3, help="layers in encoder and in decoder")
    ap.add_argument("--d_ff", type=int, default=1024)
    ap.add_argument("--src_max", type=int, default=256)
    ap.add_argument("--tgt_max", type=int, default=48)
    ap.add_argument("--vocab_size", type=int, default=15000)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--label_smoothing", type=float, default=0.0,
                    help="if > 0 the training curve is not directly comparable with the validation curve")
    ap.add_argument("--eval_examples", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.epochs, args.eval_examples = 2, 40
    set_seed(args.seed)
    device = get_device()
    out = ensure(OUT_DIR / "phase1" / "seq2seq")

    pairs, source = load_tldr_pairs()
    print(f"data: {source} - " + ", ".join(f"{k} {len(v)}" for k, v in pairs.items()))
    tok = WordTokenizer.train([p["src"] for p in pairs["train"]] + [r for p in pairs["train"] for r in p["refs"]],
                              vocab_size=args.vocab_size)
    tok.save(out / "tokenizer.json")
    ds = {k: Seq2SeqDataset(pairs[k], tok, args.src_max, args.tgt_max) for k in ("train", "dev")}
    loaders = {k: DataLoader(d, batch_size=args.batch_size, shuffle=(k == "train"), collate_fn=d.collate)
               for k, d in ds.items()}

    model = Seq2SeqTransformer(len(tok), args.d_model, args.n_heads, args.n_layers, args.n_layers, args.d_ff,
                               max(args.src_max, args.tgt_max), args.dropout, tok.pad_id).to(device)
    print(f"Seq2SeqTransformer: {count_parameters(model) / 1e6:.2f}M parameters, vocab {len(tok)}")

    def step_fn(m, batch, dev):
        src, tgt_in, tgt_out = (t.to(dev) for t in batch)
        logits = m(src, tgt_in)                                           # (B, T, V)
        smoothing = args.label_smoothing if m.training else 0.0           # validation = plain CE
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1),
                               ignore_index=tok.pad_id, label_smoothing=smoothing)
        return loss, int((tgt_out != tok.pad_id).sum())

    hist = train(model, loaders["train"], loaders["dev"], step_fn, epochs=args.epochs, lr=args.lr,
                 out_dir=out, name="seq2seq", device=device, patience=5,
                 title="Encoder-decoder (T5/BART-style): abstract -> TL;DR")

    # ------------------------------------------------------- ROUGE-L on the test set
    test = pairs["test"][: args.eval_examples]
    gens = []
    for i in range(0, len(test), 32):
        batch = test[i:i + 32]
        src = pad_batch([tok.encode(p["src"], max_len=args.src_max) for p in batch], tok.pad_id).to(device)
        out_ids = model.greedy_decode(src, tok.bos_id, tok.eos_id, max_len=args.tgt_max)
        for row in out_ids.tolist():
            row = row[: row.index(tok.eos_id)] if tok.eos_id in row else row
            gens.append(tok.decode(row))
    lead = [re.split(r"(?<=[.!?])\s+", p["src"])[0] for p in test]       # extractive baseline: first sentence
    r_model = sum(rouge_l_multi(g, p["refs"]) for g, p in zip(gens, test)) / len(test)
    r_lead = sum(rouge_l_multi(l, p["refs"]) for l, p in zip(lead, test)) / len(test)
    metrics = {"data": source, "test_examples": len(test), "rougeL_model": r_model, "rougeL_lead1_baseline": r_lead,
               "best_val_loss": hist["best_val_loss"], "params": count_parameters(model), "config": vars(args)}
    save_json(out / "metrics.json", metrics)
    print(f"TEST ROUGE-L model {r_model:.3f}  vs lead-1 baseline {r_lead:.3f}")

    lines = ["# Encoder-decoder TL;DR generator - qualitative sanity checks", "",
             f"Data: {source}. Test ROUGE-L **{r_model:.3f}** (first-sentence baseline {r_lead:.3f}).", ""]
    for i, (p, g) in enumerate(zip(test[:5], gens[:5]), 1):
        lines += [f"## Example {i}", f"**Abstract:** {p['src'][:500]}...", "",
                  f"- reference TL;DR: {p['refs'][0]}", f"- generated TL;DR: **{g}**", ""]
        print(f"[sanity {i}]\n   ref: {p['refs'][0]}\n   gen: {g}")
    (out / "samples.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
