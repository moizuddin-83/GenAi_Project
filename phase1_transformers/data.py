"""Datasets and batching for the three Phase 1 toy tasks."""
import random

import torch
from torch.utils.data import Dataset

from common.io import read_jsonl
from common.paths import DATA_DIR

LABELS = ["NLP", "CV", "ML"]


# ------------------------------------------------------------------------- raw data
def load_abstracts():
    return read_jsonl(DATA_DIR / "phase1" / "abstracts.jsonl")


def split_rows(rows, seed=0, val_frac=0.1, test_frac=0.1):
    """Deterministic shuffle + split into train / val / test."""
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    n_test, n_val = int(len(rows) * test_frac), int(len(rows) * val_frac)
    return rows[n_test + n_val:], rows[n_test:n_test + n_val], rows[:n_test]


def load_tldr_pairs():
    """SciTLDR-A: returns {"train"|"dev"|"test": [{"src": abstract, "refs": [tldr, ...]}]}.
    Falls back to (abstract -> title) pairs if SciTLDR could not be downloaded."""
    folder = DATA_DIR / "phase1" / "scitldr"
    if all((folder / f"{s}.jsonl").exists() for s in ("train", "dev", "test")):
        out = {}
        for split in ("train", "dev", "test"):
            out[split] = [{"src": " ".join(r["source"]), "refs": [t for t in r["target"] if t.strip()]}
                          for r in read_jsonl(folder / f"{split}.jsonl") if r["target"]]
        return out, "SciTLDR-A (abstract -> TL;DR)"
    rows = load_abstracts()
    train, val, test = split_rows(rows, seed=1)
    conv = lambda rs: [{"src": r["abstract"], "refs": [r["title"]]} for r in rs]  # noqa: E731
    return {"train": conv(train), "dev": conv(val), "test": conv(test)}, "arXiv (abstract -> title) fallback"


# ------------------------------------------------------------------------- batching
def pad_batch(seqs, pad_id):
    """List of id lists -> (B, T_max) LongTensor right-padded with pad_id."""
    T = max(len(s) for s in seqs)
    out = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return out


class ClassificationDataset(Dataset):
    def __init__(self, rows, tok, max_len):
        self.items = [(tok.encode(r["abstract"], add_cls=True, max_len=max_len), LABELS.index(r["label"]))
                      for r in rows]
        self.pad_id = tok.pad_id

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]

    def collate(self, batch):
        ids, labels = zip(*batch)
        return pad_batch(ids, self.pad_id), torch.tensor(labels)


class LMBlockDataset(Dataset):
    """Concatenate documents into one token stream ([bos] doc [eos] [bos] doc [eos] ...)
    and cut it into contiguous blocks of block_size + 1 tokens:
        x = block[:-1], y = block[1:]  (y is x shifted by one = next-token targets)."""

    def __init__(self, texts, tok, block_size):
        stream = []
        for t in texts:
            stream += tok.encode(t, add_bos=True, add_eos=True)
        self.block = block_size
        n_blocks = (len(stream) - 1) // block_size
        self.data = torch.tensor(stream[: n_blocks * block_size + 1], dtype=torch.long)
        self.n_blocks = n_blocks

    def __len__(self):
        return self.n_blocks

    def __getitem__(self, i):
        chunk = self.data[i * self.block: (i + 1) * self.block + 1]
        return chunk[:-1], chunk[1:]


class Seq2SeqDataset(Dataset):
    def __init__(self, pairs, tok, src_max, tgt_max):
        self.items = [(tok.encode(p["src"], max_len=src_max), tok.encode(p["refs"][0], max_len=tgt_max - 1))
                      for p in pairs]
        self.tok = tok

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]

    def collate(self, batch):
        """Teacher forcing: decoder input = <bos> + y, decoder target = y + <eos>."""
        src, tgt = zip(*batch)
        t = self.tok
        tgt_in = [[t.bos_id] + y for y in tgt]
        tgt_out = [y + [t.eos_id] for y in tgt]
        return pad_batch(src, t.pad_id), pad_batch(tgt_in, t.pad_id), pad_batch(tgt_out, t.pad_id)
