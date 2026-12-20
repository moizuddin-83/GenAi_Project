"""The three Transformer variants, assembled from the blocks in layers.py.

EncoderClassifier   (BERT-style)  : bidirectional encoder + [CLS] pooling + classifier head
DecoderLM           (GPT-style)   : causal decoder + tied LM head, next-token prediction
Seq2SeqTransformer  (T5/BART-style): encoder + decoder with cross-attention
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (CrossAttentionDecoderBlock, SinusoidalPositionalEncoding, TokenEmbedding,
                     TransformerBlock, _trace, make_causal_mask, make_padding_mask)


class EncoderClassifier(nn.Module):
    def __init__(self, vocab_size, n_classes, d_model=128, n_heads=4, n_layers=2, d_ff=512,
                 max_len=256, dropout=0.1, pad_id=0):
        super().__init__()
        self.pad_id = pad_id
        self.embed = TokenEmbedding(vocab_size, d_model, pad_id)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.Tanh(), nn.Dropout(dropout),
                                  nn.Linear(d_model, n_classes))

    def forward(self, ids):
        """ids: (B, T) whose first token is <cls>. Returns logits (B, n_classes)."""
        mask = make_padding_mask(ids, self.pad_id)            # (B, 1, 1, T): no attention to <pad>
        x = self.pos(self.embed(ids))                         # (B, T, d)
        _trace(f"[encoder] embeddings + PE: {tuple(x.shape)}; padding mask {tuple(mask.shape)}")
        for layer in self.layers:
            x = layer(x, mask)
        x = self.norm(x)
        cls_vec = x[:, 0]                                     # (B, d) hidden state of <cls>
        _trace(f"[encoder] <cls> vector {tuple(cls_vec.shape)} -> classifier head")
        return self.head(cls_vec)


class DecoderLM(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_heads=4, n_layers=4, d_ff=1024, max_len=128,
                 dropout=0.1, pad_id=0):
        super().__init__()
        self.pad_id, self.max_len = pad_id, max_len
        self.embed = TokenEmbedding(vocab_size, d_model, pad_id)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.emb.weight          # weight tying (input & output embeddings)

    def forward(self, ids):
        """ids: (B, T) -> logits (B, T, V); position t predicts token t+1."""
        T = ids.size(1)
        mask = make_causal_mask(T, ids.device) & make_padding_mask(ids, self.pad_id)  # (B, 1, T, T)
        x = self.pos(self.embed(ids))
        _trace(f"[decoder] x {tuple(x.shape)}; causal&pad mask {tuple(mask.shape)}")
        for layer in self.layers:
            x = layer(x, mask)
        return self.lm_head(self.norm(x))

    @torch.no_grad()
    def generate(self, ids, max_new_tokens=50, temperature=1.0, top_k=None, greedy=False,
                 eos_id=None, repetition_penalty=1.0):
        """Autoregressive sampling. ids: (1, T) prompt."""
        self.eval()
        for _ in range(max_new_tokens):
            ctx = ids[:, -self.max_len:]                      # crop to the context window
            logits = self(ctx)[:, -1, :]                      # (1, V) distribution for the next token
            if repetition_penalty != 1.0:
                prev = torch.unique(ids)
                logits[:, prev] = torch.where(logits[:, prev] > 0, logits[:, prev] / repetition_penalty,
                                              logits[:, prev] * repetition_penalty)
            logits[:, self.pad_id] = float("-inf")
            if greedy:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    kth = torch.topk(logits, top_k).values[:, -1, None]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            ids = torch.cat([ids, nxt], dim=1)
            if eos_id is not None and nxt.item() == eos_id:
                break
        return ids


class Seq2SeqTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_heads=4, n_enc_layers=3, n_dec_layers=3,
                 d_ff=1024, max_len=256, dropout=0.1, pad_id=0):
        super().__init__()
        self.pad_id = pad_id
        self.embed = TokenEmbedding(vocab_size, d_model, pad_id)   # shared by encoder and decoder
        self.pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.encoder = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_enc_layers)])
        self.enc_norm = nn.LayerNorm(d_model)
        self.decoder = nn.ModuleList([CrossAttentionDecoderBlock(d_model, n_heads, d_ff, dropout)
                                      for _ in range(n_dec_layers)])
        self.dec_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.emb.weight

    def encode(self, src):
        """src: (B, S) -> memory (B, S, d), src_mask (B, 1, 1, S)."""
        src_mask = make_padding_mask(src, self.pad_id)
        x = self.pos(self.embed(src))
        _trace(f"[enc-dec] encoder input {tuple(x.shape)}; src padding mask {tuple(src_mask.shape)}")
        for layer in self.encoder:
            x = layer(x, src_mask)
        return self.enc_norm(x), src_mask

    def decode(self, tgt_in, memory, src_mask):
        """tgt_in: (B, T) = <bos> + target[:-1] (teacher forcing) -> logits (B, T, V)."""
        T = tgt_in.size(1)
        tgt_mask = make_causal_mask(T, tgt_in.device) & make_padding_mask(tgt_in, self.pad_id)  # (B,1,T,T)
        y = self.pos(self.embed(tgt_in))
        _trace(f"[enc-dec] decoder input {tuple(y.shape)}; causal target mask {tuple(tgt_mask.shape)}")
        for layer in self.decoder:
            y = layer(y, memory, tgt_mask, src_mask)
        return self.lm_head(self.dec_norm(y))

    def forward(self, src, tgt_in):
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)

    @torch.no_grad()
    def greedy_decode(self, src, bos_id, eos_id, max_len=40, no_repeat_ngram=3):
        """Greedy decoding for a batch; blocks repeated n-grams (a common trick for small models)."""
        self.eval()
        memory, src_mask = self.encode(src)
        B = src.size(0)
        ys = torch.full((B, 1), bos_id, dtype=torch.long, device=src.device)
        finished = torch.zeros(B, dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            logits = self.decode(ys, memory, src_mask)[:, -1, :]          # (B, V)
            logits[:, self.pad_id] = float("-inf")
            logits[:, bos_id] = float("-inf")
            if no_repeat_ngram and ys.size(1) >= no_repeat_ngram:
                n = no_repeat_ngram
                for b in range(B):
                    seq = ys[b].tolist()
                    prefix = tuple(seq[-(n - 1):])
                    for i in range(len(seq) - n + 1):
                        if tuple(seq[i:i + n - 1]) == prefix:
                            logits[b, seq[i + n - 1]] = float("-inf")
            nxt = logits.argmax(-1)
            nxt = torch.where(finished, torch.full_like(nxt, self.pad_id), nxt)
            ys = torch.cat([ys, nxt[:, None]], dim=1)
            finished |= nxt == eos_id
            if finished.all():
                break
        return ys[:, 1:]
