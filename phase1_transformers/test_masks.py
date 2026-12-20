"""Unit tests that prove the masks do what they claim (run: python phase1_transformers/test_masks.py).

1. Causal mask: changing FUTURE tokens must not change the outputs at earlier positions.
2. Padding mask: appending <pad> tokens must not change the encoder's <cls> output.
3. Attention rows are probability distributions and give zero weight to masked keys.
4. Encoder-decoder: source padding and future target tokens are invisible to the decoder.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from phase1_transformers.layers import make_causal_mask, make_padding_mask  # noqa: E402
from phase1_transformers.models import DecoderLM, EncoderClassifier, Seq2SeqTransformer  # noqa: E402

V, PAD = 50, 0
torch.manual_seed(0)


def check(name, cond):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    if not cond:
        raise SystemExit(1)


def test_mask_shapes():
    ids = torch.tensor([[5, 6, 7, PAD, PAD]])
    pm, cm = make_padding_mask(ids, PAD), make_causal_mask(5)
    check("padding mask shape (B,1,1,S) and values", pm.shape == (1, 1, 1, 5) and pm[0, 0, 0].tolist() == [True] * 3 + [False] * 2)
    check("causal mask is lower-triangular", cm.shape == (1, 1, 5, 5) and torch.equal(cm[0, 0], torch.tril(torch.ones(5, 5)).bool()))


def test_causal_decoder():
    m = DecoderLM(V, d_model=32, n_heads=2, n_layers=2, d_ff=64, max_len=16, dropout=0.0).eval()
    x = torch.randint(1, V, (2, 10))
    t = 4
    x2 = x.clone()
    x2[:, t + 1:] = torch.randint(1, V, (2, 10 - t - 1))       # change only the future
    with torch.no_grad():
        a, b = m(x), m(x2)
    check("decoder: positions <= t unaffected by future tokens", torch.allclose(a[:, :t + 1], b[:, :t + 1], atol=1e-5))
    check("decoder: positions > t DO change (sanity)", not torch.allclose(a[:, t + 1:], b[:, t + 1:], atol=1e-5))


def test_padding_encoder():
    m = EncoderClassifier(V, 3, d_model=32, n_heads=2, n_layers=2, d_ff=64, max_len=32, dropout=0.0).eval()
    ids = torch.tensor([[4, 9, 10, 11, 12]])                    # <cls> + 4 tokens
    padded = torch.cat([ids, torch.zeros(1, 6, dtype=torch.long)], dim=1)
    with torch.no_grad():
        check("encoder: logits identical with and without trailing <pad>", torch.allclose(m(ids), m(padded), atol=1e-5))
    attn = m.layers[0].attn
    attn.store_attention = True
    with torch.no_grad():
        m(padded)
    w = attn.last_attention                                      # (1, h, T, T)
    check("attention rows sum to 1", torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol=1e-5))
    check("zero attention weight on <pad> keys", float(w[..., 5:].abs().max()) < 1e-6)


def test_seq2seq_masks():
    m = Seq2SeqTransformer(V, d_model=32, n_heads=2, n_enc_layers=2, n_dec_layers=2, d_ff=64, max_len=32, dropout=0.0).eval()
    src = torch.tensor([[7, 8, 9, 10]])
    src_pad = torch.cat([src, torch.zeros(1, 5, dtype=torch.long)], dim=1)
    tgt = torch.tensor([[2, 11, 12, 13, 14]])
    tgt2 = tgt.clone()
    tgt2[:, 3:] = torch.tensor([[20, 21]])
    with torch.no_grad():
        check("enc-dec: source padding does not change decoder output", torch.allclose(m(src, tgt), m(src_pad, tgt), atol=1e-5))
        a, b = m(src, tgt), m(src, tgt2)
    check("enc-dec: target positions < 3 unaffected by future target tokens", torch.allclose(a[:, :3], b[:, :3], atol=1e-5))


if __name__ == "__main__":
    test_mask_shapes()
    test_causal_decoder()
    test_padding_encoder()
    test_seq2seq_masks()
    print("All mask tests passed.")
