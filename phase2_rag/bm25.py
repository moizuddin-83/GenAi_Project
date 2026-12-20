"""Okapi BM25 implemented from scratch (sparse lexical retrieval for the hybrid retriever).

score(q, d) = sum_{t in q} IDF(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
IDF(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
"""
import math
import re
from collections import Counter, defaultdict

import numpy as np

STOPWORDS = set("""a an the of to in on for and or with by from as is are was were be been being that this these
those it its at which who whom whose what when where how why than then into over under such can could may might
will would should do does did not no we our they their there here also more most less very using use used via
between across each both about paper papers authors propose proposed show shows according""".split())
TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


def bm25_tokenize(text: str):
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        toks = [bm25_tokenize(d) for d in docs]
        self.N = len(toks)
        self.doc_len = np.array([len(t) for t in toks], dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if self.N else 0.0
        self.postings = defaultdict(list)           # inverted index: term -> [(doc, tf), ...]
        for i, t in enumerate(toks):
            for term, tf in Counter(t).items():
                self.postings[term].append((i, tf))
        self.idf = {term: math.log(1 + (self.N - len(p) + 0.5) / (len(p) + 0.5))
                    for term, p in self.postings.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.N, dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / max(self.avgdl, 1e-9))
        for term in set(bm25_tokenize(query)):
            if term not in self.postings:
                continue
            idx, tf = zip(*self.postings[term])
            idx, tf = np.array(idx), np.array(tf, dtype=np.float32)
            s[idx] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm[idx])
        return s
