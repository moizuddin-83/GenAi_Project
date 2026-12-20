"""Section- and paper-aware hybrid retriever.

1. Dense scores  : FAISS inner product between the query and every chunk (cosine similarity).
2. Sparse scores : BM25 over the same chunk text (exact terms, numbers, acronyms).
3. Fusion        : Reciprocal Rank Fusion  RRF(d) = 1/(k + rank_dense(d)) + 1/(k + rank_bm25(d)).
4. Routing (Track 1 constraint "strict section-aware retrieval"):
     - paper routing  : if the query names a corpus paper ("QLoRA", "the RAG paper", an arXiv id)
                        only that paper's chunks are candidates;
     - section intent : "baselines / results" -> Results, "limitations" -> Discussion/Conclusion,
                        "how does ... work" -> Method; matching sections get a score boost.
5. Confidence = highest dense cosine among the returned chunks; the pipeline compares it with
   the calibrated threshold to trigger the "Insufficient evidence" fallback.
"""
import re
import sys
from pathlib import Path

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.io import load_json, read_jsonl  # noqa: E402
from common.paths import CORPUS_LIST  # noqa: E402
from phase2_rag.bm25 import BM25  # noqa: E402
from phase2_rag.chunker import chunk_index_text  # noqa: E402
from phase2_rag.embedder import Embedder  # noqa: E402

# Question cue -> sections that usually hold the answer. Deliberately narrow: generic openings such
# as "how does" or "what is" carry no section signal. Headline numbers also live in the abstract.
SECTION_INTENTS = [
    (r"\bbaselines?\b|outperform|state[- ]of[- ]the[- ]art|accuracy|\bscores?\b|\bresults?\b|benchmark|"
     r"\bf1\b|bleu|rouge|perplexity|how (well|much|many)|speed-?up|faster", ["Results", "Abstract"]),
    (r"limitation|drawback|weakness|shortcoming|\bfail|future work|downside|caveat|\brisks?\b", ["Discussion", "Conclusion"]),
    (r"\bmethod|architecture|algorithm|objective|loss function|mechanism|parameteri[sz]|formulat",
     ["Method", "Abstract"]),
    (r"main contribution|summar|\btl;?dr\b|overview|key idea|in short", ["Abstract", "Introduction", "Conclusion"]),
]
ARXIV_ID = re.compile(r"\b(\d{4}\.\d{4,5})(?:v\d+)?\b")


def ranks_desc(scores):
    """rank[i] = position of item i when sorted by descending score (0 = best)."""
    r = np.empty(len(scores), dtype=np.int64)
    r[np.argsort(-scores, kind="stable")] = np.arange(len(scores))
    return r


class Retriever:
    def __init__(self, index_dir, embedder=None, device=None):
        index_dir = Path(index_dir)
        self.index_dir = index_dir
        self.meta = load_json(index_dir / "meta.json")
        self.chunks = read_jsonl(index_dir / "chunks.jsonl")
        self.index = faiss.read_index(str(index_dir / "index.faiss"))
        self.embedder = embedder or Embedder(self.meta["embedding_model"], device=device)
        self.bm25 = BM25([chunk_index_text(c) for c in self.chunks])
        self.paper_of = np.array([c["paper_id"] for c in self.chunks])
        self.section_of = np.array([c["section"] for c in self.chunks])
        papers = load_json(CORPUS_LIST)["papers"]
        self.short = {p["arxiv_id"]: p["short"] for p in papers}
        # (alias, paper_id) longest first so "Self-RAG" is tested before "RAG"
        aliases = []
        for p in papers:
            for a in set(p["aliases"] + [p["short"]]):
                aliases.append((a, p["arxiv_id"]))
        self.aliases = sorted(aliases, key=lambda x: -len(x[0]))

    # ------------------------------------------------------------------- routing
    def detect_papers(self, query):
        found, taken = [], []
        for pid in ARXIV_ID.findall(query):
            if pid in self.short and pid not in found:
                found.append(pid)
        for alias, pid in self.aliases:
            short_acronym = len(alias) <= 6 and any(ch.isupper() for ch in alias)
            pat = r"(?<![\w-])" + re.escape(alias) + r"(?![\w-])"
            for m in re.finditer(pat, query, flags=0 if short_acronym else re.I):
                if any(s <= m.start() < e for s, e in taken):
                    continue  # inside a longer alias that already matched
                taken.append((m.start(), m.end()))
                if pid not in found:
                    found.append(pid)
        return found

    @staticmethod
    def section_intent(query):
        q = query.lower()
        secs = []
        for pattern, labels in SECTION_INTENTS:
            if re.search(pattern, q):
                secs += [s for s in labels if s not in secs]
        return secs

    # -------------------------------------------------------------------- search
    def dense_scores(self, query):
        q = self.embedder.encode([query], is_query=True)
        D, I = self.index.search(q, self.index.ntotal)
        scores = np.empty(self.index.ntotal, dtype=np.float32)
        scores[I[0]] = D[0]
        return scores

    def search(self, query, k=5, mode="hybrid", route=True, rrf_k=60, section_boost=0.25, per_paper_cap=None):
        """route=True: restrict to papers named in the query (aliases / arXiv ids) and multiply the score of
        chunks in the sections the question asks for by (1 + section_boost). A first version with broad
        intent cues ("how does" -> Method) made routing hurt recall; with the narrow cues above it helps."""
        dense = self.dense_scores(query)
        bm25 = self.bm25.scores(query)
        papers = self.detect_papers(query) if route else []
        sections = self.section_intent(query) if route else []
        cand = np.where(np.isin(self.paper_of, papers))[0] if papers else np.arange(len(self.chunks))

        if mode == "dense":
            score = dense[cand].astype(np.float64)
        elif mode == "bm25":
            score = bm25[cand].astype(np.float64)
        elif mode == "hybrid":
            score = 1.0 / (rrf_k + 1 + ranks_desc(dense[cand])) + 1.0 / (rrf_k + 1 + ranks_desc(bm25[cand]))
        else:
            raise ValueError(mode)
        if sections:
            score = score * np.where(np.isin(self.section_of[cand], sections), 1.0 + section_boost, 1.0)
        order = cand[np.argsort(-score, kind="stable")]
        score_of = dict(zip(cand.tolist(), score.tolist()))

        picked = []
        if len(papers) > 1:  # multi-paper question: round-robin so every named paper is represented
            queues = {p: [i for i in order if self.paper_of[i] == p] for p in papers}
            while len(picked) < k and any(queues.values()):
                for p in papers:
                    if queues[p] and len(picked) < k:
                        picked.append(queues[p].pop(0))
        else:
            counts = {}
            for i in order:
                pid = self.paper_of[i]
                if per_paper_cap and counts.get(pid, 0) >= per_paper_cap:
                    continue
                counts[pid] = counts.get(pid, 0) + 1
                picked.append(i)
                if len(picked) >= k:
                    break

        hits = []
        for r, i in enumerate(picked):
            c = dict(self.chunks[i])
            c.update(rank=r, dense=float(dense[i]), bm25=float(bm25[i]), score=float(score_of[i]))
            hits.append(c)
        confidence = max((h["dense"] for h in hits), default=0.0)
        return hits, {"confidence": confidence, "papers": papers, "sections": sections}
