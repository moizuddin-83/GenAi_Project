"""Transformer building blocks implemented from scratch in PyTorch.

Only nn.Linear, nn.Embedding, nn.LayerNorm and nn.Dropout are used from torch.nn;
attention, masking, positional encoding and the blocks are written here.
(nn.Transformer / nn.MultiheadAttention are deliberately NOT used.)

References (structure and naming follow these; every line was re-written for this project):
  * Vaswani et al., "Attention Is All You Need", 2017 (arXiv:1706.03762)
  * Rush et al., "The Annotated Transformer", Harvard NLP
  * Karpathy, minGPT (github.com/karpathy/minGPT)

Shape legend used in comments:
  B = batch size, T = target/query length, S = source/key length,
  d = d_model, h = number of heads, d_k = d / h, V = vocabulary size
"""
import math

import torch
import torch.nn as nn

# Set to True (see shape_trace.py) to print tensor shapes inside attention.
SHAPE_TRACE = False


def _trace(msg):
    if SHAPE_TRACE:
        print("    " + msg)


# --------------------------------------------------------------------------- embeddings
class TokenEmbedding(nn.Module):
    """Lookup table ids -> vectors, scaled by sqrt(d) as in the original paper."""

    def __init__(self, vocab_size: int, d_model: int, pad_id: int = 0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        # N(0, 1/d) init: after the sqrt(d) scaling the inputs have unit variance, and the tied
        # output head (logits = h . E) starts with O(1) logits. PyTorch's default N(0, 1) init
        # would give logits of size ~sqrt(d) and an initial loss far above ln(vocab).
        nn.init.normal_(self.emb.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.emb.weight[pad_id].zero_()
        self.scale = math.sqrt(d_model)

    def forward(self, ids):  # (B, T) -> (B, T, d)
        return self.emb(ids) * self.scale


class SinusoidalPositionalEncoding(nn.Module):
    """PE[pos, 2i] = sin(pos / 10000^(2i/d)),  PE[pos, 2i+1] = cos(pos / 10000^(2i/d))."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)          # (max_len, 1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                        * (-math.log(10000.0) / d_model))                     # (d/2,)
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)          # (1, max_len, d)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):  # (B, T, d) -> (B, T, d)
        if x.size(1) > self.pe.size(1):
            raise ValueError(f"sequence length {x.size(1)} exceeds max_len {self.pe.size(1)}")
        return self.dropout(x + self.pe[:, : x.size(1)])


# --------------------------------------------------------------------------------- masks
# Convention: mask value True = "may attend", False = "blocked".
def make_padding_mask(ids, pad_id: int):
    """(B, S) token ids -> (B, 1, 1, S). Blocks attention TO padding keys.
    The two singleton dims broadcast over heads and query positions."""
    return (ids != pad_id)[:, None, None, :]


def make_causal_mask(T: int, device=None):
    """(1, 1, T, T) lower-triangular matrix: query position t may only see keys <= t,
    i.e. no look-ahead into future tokens."""
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))[None, None]


# ------------------------------------------------------------------------------ attention
def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    """softmax(Q K^T / sqrt(d_k)) V

    q: (B, h, T, d_k)   k, v: (B, h, S, d_k)   mask: broadcastable to (B, h, T, S)
    returns output (B, h, T, d_k) and attention weights (B, h, T, S)
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)                         # (B, h, T, S)
    _trace(f"scores = Q @ K^T / sqrt({d_k}) : {tuple(scores.shape)}")
    if mask is not None:
        # Blocked positions get the most negative finite value -> exp(.) == 0 after softmax.
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        _trace(f"mask {tuple(mask.shape)} broadcast onto scores")
    weights = torch.softmax(scores, dim=-1)                                   # rows sum to 1
    if dropout is not None:
        weights = dropout(weights)
    out = weights @ v                                                         # (B, h, T, d_k)
    _trace(f"weights @ V : {tuple(weights.shape)} @ {tuple(v.shape)} -> {tuple(out.shape)}")
    return out, weights


class MultiHeadAttention(nn.Module):
    """Project to h heads, attend in parallel, concatenate, project back."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h, self.d_k = n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.store_attention = False
        self.last_attention = None  # (B, h, T, S) kept for visualisation / tests

    def _split_heads(self, x):  # (B, L, d) -> (B, h, L, d_k)
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.d_k).transpose(1, 2)

    def forward(self, x_q, x_kv, mask=None):
        """x_q: (B, T, d) queries; x_kv: (B, S, d) keys/values.
        Self-attention: x_q is x_kv. Cross-attention: x_kv = encoder output."""
        _trace(f"MHA in: x_q {tuple(x_q.shape)}, x_kv {tuple(x_kv.shape)}, heads={self.h}, d_k={self.d_k}")
        q = self._split_heads(self.w_q(x_q))                                  # (B, h, T, d_k)
        k = self._split_heads(self.w_k(x_kv))                                 # (B, h, S, d_k)
        v = self._split_heads(self.w_v(x_kv))                                 # (B, h, S, d_k)
        _trace(f"Q {tuple(q.shape)}  K {tuple(k.shape)}  V {tuple(v.shape)}")
        out, weights = scaled_dot_product_attention(q, k, v, mask, self.dropout)
        if self.store_attention:
            self.last_attention = weights.detach()
        B, h, T, d_k = out.shape
        out = out.transpose(1, 2).contiguous().view(B, T, h * d_k)            # concat heads
        _trace(f"concat heads -> {tuple(out.shape)} -> W_o")
        return self.w_o(out)                                                  # (B, T, d)


class FeedForward(nn.Module):
    """Position-wise FFN: Linear(d, d_ff) -> GELU -> Dropout -> Linear(d_ff, d)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):  # (B, T, d) -> (B, T, d)
        return self.fc2(self.dropout(self.act(self.fc1(x))))


# --------------------------------------------------------------------------------- blocks
class TransformerBlock(nn.Module):
    """Self-attention + FFN, each wrapped as  x = x + Dropout(Sublayer(LayerNorm(x))).

    Pre-LayerNorm placement (as in GPT-2 / minGPT) trains more stably than the original
    post-LN for small models without careful warm-up.
    The SAME block is used by the encoder (bidirectional padding mask) and by the
    GPT-style decoder (causal + padding mask): only the mask differs.
    """

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        h = self.ln1(x)
        x = x + self.drop(self.attn(h, h, mask))      # residual 1
        x = x + self.drop(self.ffn(self.ln2(x)))      # residual 2
        return x


class CrossAttentionDecoderBlock(nn.Module):
    """Decoder block of the encoder-decoder model:
    masked self-attention -> cross-attention over the encoder memory -> FFN."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln3 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, y, memory, tgt_mask, src_mask):
        """y: (B, T, d) decoder states; memory: (B, S, d) encoder output;
        tgt_mask: (B, 1, T, T) causal & padding; src_mask: (B, 1, 1, S) padding."""
        h = self.ln1(y)
        y = y + self.drop(self.self_attn(h, h, tgt_mask))
        h = self.ln2(y)
        y = y + self.drop(self.cross_attn(h, memory, src_mask))  # queries from decoder, K/V from encoder
        y = y + self.drop(self.ffn(self.ln3(y)))
        return y
