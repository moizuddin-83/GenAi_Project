"""Benchmark loading + resolution of ground-truth chunk IDs.

Each benchmark item stores chunking-independent evidence: (paper_id, short verbatim phrases).
For a given chunking, the gold chunks are those of that paper containing ALL phrases
(normalised text). This lets us compare different chunk sizes on the same benchmark and
still report "ground-truth chunk IDs" for every configuration.
"""
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.io import load_json  # noqa: E402
from common.paths import BENCHMARK  # noqa: E402


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[^a-z0-9%]+", " ", s)
    return " ".join(s.split())


def load_benchmark(path=BENCHMARK):
    return load_json(path)["items"]


def resolve_gold(items, chunks):
    """Adds gold_chunk_ids, gold_sections ([(paper, section)]), gold_papers and a status per evidence group."""
    by_paper = defaultdict(list)
    for c in chunks:
        by_paper[c["paper_id"]].append((c, norm(c["text"])))
    resolved = []
    for item in items:
        item = dict(item)
        groups = []
        for ev in item.get("evidence", []):
            cands = by_paper.get(ev["paper_id"], [])
            # a chunk is gold if it contains ALL phrases of ANY alternative (the same fact is often
            # stated in the abstract, the introduction and the method section with different words)
            alts = [[norm(p) for p in alt] for alt in ev.get("alternatives", [ev.get("phrases", [])])]
            phrases = alts[0]
            hits = [c for c, t in cands if any(all(p in t for p in alt) for alt in alts)]
            status = "exact"
            if not hits and cands:
                # fuzzy fallback: chunk containing the largest share of the phrase tokens
                toks = [w for p in phrases for w in p.split()]

                def share(t):
                    words = set(t.split())
                    return sum(w in words for w in toks) / max(1, len(toks))
                best = max(cands, key=lambda ct: share(ct[1]))
                if share(best[1]) >= 0.8:
                    hits, status = [best[0]], "fuzzy"
            if not hits:
                status = "unresolved"
            groups.append({"paper_id": ev["paper_id"], "status": status,
                           "chunk_ids": [c["chunk_id"] for c in hits],
                           "sections": sorted({c["section"] for c in hits})})
        item["evidence_groups"] = groups
        item["gold_chunk_ids"] = [cid for g in groups for cid in g["chunk_ids"]]
        item["gold_sections"] = sorted({(g["paper_id"], s) for g in groups for s in g["sections"]})
        item["gold_papers"] = sorted({g["paper_id"] for g in groups})
        resolved.append(item)
    return resolved


def resolution_report(resolved):
    lines, bad = [], 0
    for it in resolved:
        for g in it["evidence_groups"]:
            if g["status"] != "exact":
                bad += g["status"] == "unresolved"
                lines.append(f"  {it['id']}: {g['paper_id']} -> {g['status']} {g['chunk_ids'][:3]}")
    n_groups = sum(len(it["evidence_groups"]) for it in resolved)
    return f"gold resolution: {n_groups - bad}/{n_groups} evidence groups resolved\n" + "\n".join(lines)
