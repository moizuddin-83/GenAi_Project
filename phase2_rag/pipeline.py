"""ResearchCopilot = retrieval -> similarity guardrail -> grounded generation -> citation checks.

    query
      |  Retriever (hybrid BM25 + dense, paper/section routing)            -> top-k chunks
      |  confidence < threshold ?  -> "Insufficient evidence" (LLM not called)
      |  build_messages() (context-only prompt with [PaperID, Section] headers)
      |  ChatLLM.generate()  (base model, or base + LoRA adapter from Phase 3)
      |  citations.enforce() : drop out-of-context citations / uncited sentences
      |  ClaimVerifier       : claim-level support + cross-paper conflation check
      v
    answer + citations + evidence + diagnostics
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.io import load_json  # noqa: E402
from phase2_rag.citations import analyze, enforce  # noqa: E402
from phase2_rag.prompts import FALLBACK, build_messages, is_refusal  # noqa: E402
from phase2_rag.retriever import Retriever  # noqa: E402
from phase2_rag.verifier import ClaimVerifier  # noqa: E402

DEFAULT_THRESHOLD = 0.60


def load_threshold(index_dir):
    path = Path(index_dir) / "threshold.json"
    return load_json(path)["threshold"] if path.exists() else DEFAULT_THRESHOLD


class ResearchCopilot:
    def __init__(self, index_dir, llm=None, top_k=5, threshold=None, mode="hybrid", route=True, verify=True):
        self.retriever = Retriever(index_dir)
        self.llm = llm
        self.top_k, self.mode, self.route = top_k, mode, route
        self.threshold = load_threshold(index_dir) if threshold is None else threshold
        self.verifier = ClaimVerifier(self.retriever.embedder) if verify else None

    def retrieve(self, query, task="qa", k=None):
        k = k or self.top_k
        if task == "related_work":  # broader, paper-diverse evidence for synthesis
            return self.retriever.search(query, k=max(k, 6), mode=self.mode, route=self.route, per_paper_cap=2)
        return self.retriever.search(query, k=k, mode=self.mode, route=self.route)

    def run(self, queries, task="qa", k=None, max_new_tokens=None):
        """Answer a list of queries (batched generation). Returns one record per query."""
        records, pending = [], []
        for q in queries:
            hits, info = self.retrieve(q, task, k)
            rec = {"query": q, "task": task, "contexts": hits, "confidence": info["confidence"],
                   "routed_papers": info["papers"], "routed_sections": info["sections"],
                   "threshold": self.threshold, "fallback": None, "citations_repaired": False}
            if info["confidence"] < self.threshold:
                rec.update(raw_answer=FALLBACK, answer=FALLBACK, fallback="low_similarity")
            else:
                pending.append(rec)
            records.append(rec)
        if pending:
            if self.llm is None:
                raise RuntimeError("ResearchCopilot needs an llm for generation")
            msgs = [build_messages(r["query"], r["contexts"], task) for r in pending]
            outs = self.llm.generate(msgs, max_new_tokens=max_new_tokens or (350 if task == "related_work" else 200))
            for r, out in zip(pending, outs):
                r["raw_answer"] = out
                r["answer"], reason = enforce(out, r["contexts"])
                r["citations_repaired"] = reason == "repaired"
                r["fallback"] = None if reason == "repaired" else reason
        for r in records:
            r["citation_check"] = analyze(r["raw_answer"], r["contexts"])
            r["refused"] = is_refusal(r["answer"])
            if self.verifier is not None and not is_refusal(r["raw_answer"]):
                r["verification"] = self.verifier.verify(r["raw_answer"], r["contexts"])
        return records

    def ask(self, query, task="qa", k=None):
        return self.run([query], task=task, k=k)[0]


def format_record(rec, show_contexts=True):
    """Human-readable rendering used by the CLI demo and the notebook."""
    lines = [f"Q: {rec['query']}", f"A: {rec['answer']}",
             f"   confidence={rec['confidence']:.3f} (threshold {rec['threshold']:.2f})"
             f"  routed papers={rec['routed_papers']} sections={rec['routed_sections']}"
             + (f"  fallback={rec['fallback']}" if rec.get("fallback") else "")]
    v = rec.get("verification")
    if v and v["n_claims"]:
        lines.append(f"   claim support {v['support_rate']:.0%} of {v['n_claims']} claims; "
                     f"conflations {sum(c['conflation'] for c in v['claims'])}")
    if show_contexts:
        for h in rec["contexts"]:
            lines.append(f"   [{h['paper_id']}, {h['section']}] {h['short']} | {h['section_raw'][:40]} "
                         f"| p.{h['page_start']} | dense={h['dense']:.3f}")
    return "\n".join(lines)
