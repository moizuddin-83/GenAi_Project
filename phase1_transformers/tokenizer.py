"""Word-level tokenizer implemented from scratch.

* Text is lower-cased and split with a regular expression into words, numbers and
  single punctuation symbols.
* The vocabulary holds the most frequent training tokens (min_freq >= 2); everything
  else maps to <unk>.
* Ids 0-4 are reserved for special tokens:
      0 <pad>  padding (masked out of attention and loss)
      1 <unk>  out-of-vocabulary word
      2 <bos>  beginning of sequence (decoder start token)
      3 <eos>  end of sequence (generation stops here)
      4 <cls>  classification token (its final hidden state feeds the classifier)
"""
import json
import re
from collections import Counter

SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>", "<cls>"]
PAD, UNK, BOS, EOS, CLS = range(len(SPECIALS))
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?|[^\sa-z\d]")


class WordTokenizer:
    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        self.pad_id, self.unk_id, self.bos_id, self.eos_id, self.cls_id = PAD, UNK, BOS, EOS, CLS

    # ------------------------------------------------------------------ training
    @staticmethod
    def tokenize(text: str):
        return TOKEN_RE.findall(text.lower())

    @classmethod
    def train(cls, texts, vocab_size: int = 12000, min_freq: int = 2):
        counts = Counter(tok for t in texts for tok in cls.tokenize(t))
        words = [w for w, c in counts.most_common() if c >= min_freq]
        return cls(SPECIALS + words[: vocab_size - len(SPECIALS)])

    # ---------------------------------------------------------- encode / decode
    def encode(self, text, add_bos=False, add_eos=False, add_cls=False, max_len=None):
        ids = [self.stoi.get(t, self.unk_id) for t in self.tokenize(text)]
        prefix = ([self.cls_id] if add_cls else []) + ([self.bos_id] if add_bos else [])
        suffix = [self.eos_id] if add_eos else []
        if max_len is not None:
            ids = ids[: max(0, max_len - len(prefix) - len(suffix))]
        return prefix + ids + suffix

    def decode(self, ids, skip_special=True):
        toks = [self.itos[i] for i in ids if not (skip_special and i < len(SPECIALS))]
        text = " ".join(toks)
        text = re.sub(r" ([.,;:!?%)\]])", r"\1", text)  # no space before closing punctuation
        text = re.sub(r"([(\[]) ", r"\1", text)
        return text

    def __len__(self):
        return len(self.itos)

    # --------------------------------------------------------------- persistence
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.itos, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))
