"""Phase 1.2 - Decoder-only (GPT-style) causal language model trained on arXiv abstracts.

Run:  python phase1_transformers/train_decoder.py [--epochs 20] [--quick]
Outputs (outputs/phase1/decoder/): loss curve, perplexity, generated samples, checkpoint.
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from common.io import save_json, set_seed  # noqa: E402
from common.paths import OUT_DIR, ensure  # noqa: E402
from phase1_transformers.data import load_tldr_pairs, LMBlockDataset, load_abstracts, split_rows  # noqa: E402
from phase1_transformers.models import DecoderLM  # noqa: E402
from phase1_transformers.tokenizer import WordTokenizer  # noqa: E402
from phase1_transformers.trainer import count_parameters, evaluate, get_device, train  # noqa: E402

PROMPTS = ["in this paper, we propose", "large language models", "we evaluate our method on",
           "convolutional neural networks"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=1024)
    ap.add_argument("--block_size", type=int, default=128, help="max_seq_len / context window")
    ap.add_argument("--vocab_size", type=int, default=12000)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_extra_text", action="store_true",
                    help="do not add SciTLDR-A training abstracts to the LM training text")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.epochs = 2
    set_seed(args.seed)
    device = get_device()
    out = ensure(OUT_DIR / "phase1" / "decoder")

    train_rows, val_rows, test_rows = split_rows(load_abstracts(), seed=args.seed)
    texts = {"train": [r["abstract"] for r in train_rows], "val": [r["abstract"] for r in val_rows],
             "test": [r["abstract"] for r in test_rows]}
    if not args.no_extra_text:  # ~2k extra ML abstracts help a from-scratch LM a lot; eval data unchanged
        pairs, source = load_tldr_pairs()
        if source.startswith("SciTLDR"):
            texts["train"] += [p["src"] for p in pairs["train"]]
    print(f"LM training documents: {len(texts['train'])} (val {len(texts['val'])}, test {len(texts['test'])})")
    tok = WordTokenizer.train(texts["train"], vocab_size=args.vocab_size)
    tok.save(out / "tokenizer.json")
    ds = {k: LMBlockDataset(v, tok, args.block_size) for k, v in texts.items()}
    print({k: f"{len(d)} blocks x {args.block_size} tokens" for k, d in ds.items()})
    loaders = {k: DataLoader(d, batch_size=args.batch_size, shuffle=(k == "train")) for k, d in ds.items()}

    model = DecoderLM(len(tok), args.d_model, args.n_heads, args.n_layers, args.d_ff, args.block_size,
                      args.dropout, tok.pad_id).to(device)
    print(f"DecoderLM: {count_parameters(model) / 1e6:.2f}M parameters, vocab {len(tok)}")

    def step_fn(m, batch, dev):
        x, y = (t.to(dev) for t in batch)                 # (B, T), (B, T) = x shifted left by one
        logits = m(x)                                     # (B, T, V)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        return loss, y.numel()

    hist = train(model, loaders["train"], loaders["val"], step_fn, epochs=args.epochs, lr=args.lr,
                 out_dir=out, name="decoder", device=device, patience=4,
                 title="Decoder-only (GPT-style) causal LM on arXiv abstracts")
    test_loss = evaluate(model, loaders["test"], step_fn, device)
    unigram_ppl = len(tok)  # perplexity of a uniform model, for scale
    metrics = {"val_loss": hist["best_val_loss"], "val_perplexity": math.exp(hist["best_val_loss"]),
               "test_loss": test_loss, "test_perplexity": math.exp(test_loss), "uniform_perplexity": unigram_ppl,
               "params": count_parameters(model), "config": vars(args)}
    save_json(out / "metrics.json", metrics)
    print(f"TEST perplexity {math.exp(test_loss):.1f} (uniform over vocab = {unigram_ppl})")

    # --------------------------------------------------------------- sanity checks
    lines = ["# Decoder-only LM - qualitative sanity checks", "",
             f"Test perplexity **{math.exp(test_loss):.1f}** (a uniform guess over the vocabulary would be {unigram_ppl}).",
             ""]
    torch.manual_seed(0)
    for i, prompt in enumerate(PROMPTS, 1):
        ids = torch.tensor([[tok.bos_id] + tok.encode(prompt)], device=device)
        with torch.no_grad():
            nxt = F.softmax(model(ids)[0, -1], -1)
        top = torch.topk(nxt, 5)
        top_str = ", ".join(f"'{tok.itos[j]}' {p:.2f}" for p, j in zip(top.values.tolist(), top.indices.tolist()))
        greedy = model.generate(ids.clone(), 40, greedy=True, eos_id=tok.eos_id, repetition_penalty=1.3)
        sample = model.generate(ids.clone(), 40, temperature=0.8, top_k=40, eos_id=tok.eos_id)
        g_txt, s_txt = tok.decode(greedy[0].tolist()), tok.decode(sample[0].tolist())
        lines += [f"## Prompt {i}: `{prompt}`", f"- top-5 next tokens: {top_str}",
                  f"- greedy (repetition penalty 1.3): {g_txt}", f"- sampled (T=0.8, top-k=40): {s_txt}", ""]
        print(f"[sanity {i}] {prompt!r}\n   next: {top_str}\n   greedy: {g_txt}\n   sample: {s_txt}")
    (out / "samples.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
