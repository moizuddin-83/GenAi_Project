"""Print every tensor shape through one forward pass of each model (viva preparation).

Run: python phase1_transformers/shape_trace.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

import phase1_transformers.layers as L  # noqa: E402
from phase1_transformers.models import DecoderLM, EncoderClassifier, Seq2SeqTransformer  # noqa: E402

V = 1000
B, T, S = 2, 6, 8


def first_layer_only(model, attr):
    """Trace only the first block to keep the printout short."""
    layers = getattr(model, attr)
    setattr(model, attr, torch.nn.ModuleList([layers[0]]))
    return model


if __name__ == "__main__":
    torch.manual_seed(0)
    L.SHAPE_TRACE = True
    print(f"B={B} batch, T={T} target len, S={S} source len, d_model=128, heads=4 -> d_k=32, V={V}\n")

    print("== Encoder-only classifier (first block) ==")
    enc = first_layer_only(EncoderClassifier(V, 3, d_model=128, n_heads=4, n_layers=2), "layers").eval()
    ids = torch.randint(5, V, (B, S))
    ids[:, 0] = 4          # <cls>
    ids[1, -3:] = 0        # pad the second sequence
    print("  logits:", tuple(enc(ids).shape))

    print("\n== Decoder-only LM (first block) ==")
    dec = first_layer_only(DecoderLM(V, d_model=128, n_heads=4, n_layers=2, max_len=32), "layers").eval()
    print("  logits:", tuple(dec(torch.randint(5, V, (B, T))).shape))

    print("\n== Encoder-decoder (first encoder block + first decoder block) ==")
    s2s = Seq2SeqTransformer(V, d_model=128, n_heads=4, n_enc_layers=1, n_dec_layers=1, max_len=32).eval()
    print("  logits:", tuple(s2s(torch.randint(5, V, (B, S)), torch.randint(5, V, (B, T))).shape))
