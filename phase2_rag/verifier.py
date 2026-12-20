"""Automated claim-level citation verification (bonus feature).

For every sentence (claim) of an answer:
  support(claim, chunk) = max( cosine(claim, best sentence window of chunk) ,  lexical recall )
  lexical recall        = |content words of claim found in chunk| / |content words of claim|
A claim is SUPPORTED by a citation if support >= threshold AND every number in the claim
also appears in the cited chunk (catches hallucinated figures).

Diagnoses reported per answer
  support_rate      : supported cited claims / all claims             (faithfulness proxy)
  unsupported       : claims whose cited excerpts do not back them
  conflation        : claim not supported by the paper it cites but supported by ANOTHER retrieved
                      paper -> the model attributed a finding to the wrong paper (Track 1 error type)
"""
import re

import numpy as np

from phase2_rag.bm25 import STOPWORDS
from phase2_rag.chunker import split_sentences
from phase2_rag.citations import parse_citations, split_claims, strip_citations

NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?(?:\s?%|x\b|×)?")
WORD = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


def content_words(text):
    return {w for w in WORD.findall(text.lower()) if w not in STOPWORDS and (len(w) > 2 or w.isdigit())}


def numbers(text):
    return {re.sub(r"[\s,]", "", n).rstrip("%x×") for n in NUMBER.findall(text)}


class ClaimVerifier:
    def __init__(self, embedder, sim_threshold=0.80, lex_threshold=0.60):
        self.embedder, self.sim_t, self.lex_t = embedder, sim_threshold, lex_threshold

    def _windows(self, text):
        sents = split_sentences(text)
        return sents + [" ".join(sents[i:i + 2]) for i in range(len(sents) - 1)]  # singles + pairs

    def support(self, claim_vec, claim_text, chunk_text, window_vecs):
        sim = float(np.max(window_vecs @ claim_vec)) if len(window_vecs) else 0.0
        cw = content_words(claim_text)
        lex = len(cw & content_words(chunk_text)) / max(1, len(cw))
        nums_ok = numbers(claim_text) <= numbers(chunk_text)
        score = max(sim, lex)
        ok = (sim >= self.sim_t or lex >= self.lex_t) and nums_ok
        return {"sim": round(sim, 3), "lex": round(lex, 3), "numbers_ok": nums_ok, "score": round(score, 3), "ok": ok}

    def verify(self, answer, contexts):
        claims = split_claims(answer)
        if not claims:
            return {"claims": [], "n_claims": 0, "support_rate": None, "conflation_rate": None}
        texts = [strip_citations(c) for c in claims]
        claim_vecs = self.embedder.encode(texts)
        ctx_windows = [self._windows(c["text"]) for c in contexts]
        flat = [w for ws in ctx_windows for w in ws]
        flat_vecs = self.embedder.encode(flat) if flat else np.zeros((0, claim_vecs.shape[1]), "float32")
        offsets = np.cumsum([0] + [len(ws) for ws in ctx_windows])
        win_vecs = [flat_vecs[offsets[i]:offsets[i + 1]] for i in range(len(contexts))]

        results = []
        for claim, text, vec in zip(claims, texts, claim_vecs):
            cited = set(parse_citations(claim))
            per_ctx = [self.support(vec, text, c["text"], win_vecs[i]) for i, c in enumerate(contexts)]
            cited_idx = [i for i, c in enumerate(contexts) if (c["paper_id"], c["section"]) in cited]
            supported = any(per_ctx[i]["ok"] for i in cited_idx)
            cited_papers = {contexts[i]["paper_id"] for i in cited_idx}
            other = [i for i, c in enumerate(contexts) if per_ctx[i]["ok"] and c["paper_id"] not in cited_papers]
            best = max(range(len(contexts)), key=lambda i: per_ctx[i]["score"]) if contexts else None
            results.append({
                "claim": text,
                "cited": sorted(cited),
                "supported": supported,
                "cited_support": max((per_ctx[i]["score"] for i in cited_idx), default=0.0),
                "conflation": bool(cited_idx) and not supported and bool(other),
                "uncited": not cited,
                "best_context": (contexts[best]["paper_id"], contexts[best]["section"]) if best is not None else None,
            })
        n = len(results)
        return {"claims": results, "n_claims": n,
                "support_rate": sum(r["supported"] for r in results) / n,
                "conflation_rate": sum(r["conflation"] for r in results) / n}
