"""Ingestion: PDFs -> cleaned, section-labelled, overlapping chunks (JSONL).

The Abstract chunk comes from the arXiv API metadata (clean text); the PDF's own front
matter (title, authors, abstract) is dropped to avoid duplicates. References and
acknowledgments are not indexed.

Run:  python phase2_rag/ingest.py --chunk_words 200 --overlap 40
Output: $RC_DATA_DIR/processed/chunks_w200.jsonl + outputs/phase2/ingestion_report_w200.md
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.io import md_table, read_jsonl, write_jsonl  # noqa: E402
from common.paths import DATA_DIR, OUT_DIR, ensure  # noqa: E402
from phase2_rag.chunker import chunk_sections  # noqa: E402
from phase2_rag.pdf_parser import NOT_INDEXED, parse_pdf_robust  # noqa: E402


def ingest(chunk_words=200, overlap=40, out_path=None):
    corpus = DATA_DIR / "corpus"
    papers = read_jsonl(corpus / "metadata.jsonl")
    all_chunks, report = [], []
    for p in papers:
        sections, stats = parse_pdf_robust(corpus / "pdfs" / p["pdf"])
        keep = [s for s in sections if s["section"] not in NOT_INDEXED and s["section"] != "Abstract"]
        abstract = {"section": "Abstract", "section_raw": "Abstract", "paragraphs": [(p["abstract"], 1)]}
        chunks = chunk_sections(p, [abstract] + keep, chunk_words=chunk_words, overlap_words=overlap)
        all_chunks += chunks
        per_sec = Counter(c["section"] for c in chunks)
        report.append({"paper": p["arxiv_id"], "short": p["short"], "pages": stats["pages"],
                       "headings": stats["headings"], "mode": stats["mode"], "chunks": len(chunks),
                       "sections": ", ".join(f"{k}:{v}" for k, v in sorted(per_sec.items()))})
        print(f"{p['arxiv_id']:<11} {p['short']:<18} pages={stats['pages']:<3} headings={stats['headings']:<3} "
              f"mode={stats['mode']:<13} chunks={len(chunks):<4} {dict(per_sec)}", flush=True)

    out_path = Path(out_path or ensure(DATA_DIR / "processed") / f"chunks_w{chunk_words}.jsonl")
    write_jsonl(out_path, all_chunks)
    sec_total = Counter(c["section"] for c in all_chunks)
    words = [c["n_words"] for c in all_chunks]
    summary = (f"# Ingestion report (chunk_words={chunk_words}, overlap={overlap})\n\n"
               f"- papers: {len(papers)}\n- chunks: {len(all_chunks)}\n"
               f"- words per chunk: mean {sum(words) / len(words):.0f}, min {min(words)}, max {max(words)}\n"
               f"- chunks per canonical section: {dict(sec_total)}\n\n"
               + md_table(report, ["paper", "short", "pages", "headings", "mode", "chunks", "sections"]))
    rep_path = ensure(OUT_DIR / "phase2") / f"ingestion_report_w{chunk_words}.md"
    rep_path.write_text(summary, encoding="utf-8")
    print(f"\n{len(all_chunks)} chunks -> {out_path}\nreport -> {rep_path}")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk_words", type=int, default=200)
    ap.add_argument("--overlap", type=int, default=40)
    args = ap.parse_args()
    ingest(args.chunk_words, args.overlap)
