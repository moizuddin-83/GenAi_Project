"""Section-aware chunking with sentence boundaries and overlap.

* Chunks never cross a section boundary (so every chunk has exactly one section label).
* Sentences are packed until `chunk_words` is reached; the next chunk starts with the last
  sentences of the previous one totalling >= `overlap_words` (context continuity).
* A tiny trailing chunk is merged into its predecessor.
* Every chunk keeps metadata: paper id, title, section (canonical + raw), page span.
"""
import re

ABBREV_END = re.compile(r"(?:\bet al|\be\.g|\bi\.e|\bcf|\bvs|\bFigs?|\bEqs?|\bSecs?|\bTab|\bApp|\bRef|"
                        r"\bresp|\bapprox|\bNo|\bal)\.$", re.I)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")


def split_sentences(text: str):
    parts = SENT_SPLIT.split(text.strip())
    out = []
    for p in parts:
        if out and ABBREV_END.search(out[-1]):
            out[-1] += " " + p      # "et al. The" should not be split
        else:
            out.append(p)
    return [s.strip() for s in out if s.strip()]


def _sentences_with_pages(paragraphs, max_sentence_words):
    for text, page in paragraphs:
        for s in split_sentences(text):
            words = s.split()
            # flattened tables / equations can create very long "sentences": cut them
            for i in range(0, len(words), max_sentence_words):
                yield " ".join(words[i:i + max_sentence_words]), page


def chunk_sections(paper, sections, chunk_words=200, overlap_words=40, min_words=40):
    """paper: metadata dict; sections: output of pdf_parser (+ the API abstract)."""
    chunks = []
    for sec_idx, sec in enumerate(sections):
        sents = list(_sentences_with_pages(sec["paragraphs"], max_sentence_words=chunk_words))
        cur, cur_words = [], 0
        sec_chunks = []
        for sent, page in sents:
            n = len(sent.split())
            if cur and cur_words + n > chunk_words:
                sec_chunks.append(cur)
                # overlap: carry trailing sentences into the next chunk
                carry, carry_words = [], 0
                for s, p in reversed(cur):
                    if carry_words >= overlap_words:
                        break
                    carry.insert(0, (s, p))
                    carry_words += len(s.split())
                cur, cur_words = (carry, carry_words) if carry_words < chunk_words * 0.6 else ([], 0)
            cur.append((sent, page))
            cur_words += n
        if cur:
            new_words = cur_words
            if sec_chunks:
                prev_text = {s for s, _ in sec_chunks[-1]}
                new_words = sum(len(s.split()) for s, _ in cur if s not in prev_text)
            if sec_chunks and new_words < min_words:
                prev_text = {s for s, _ in sec_chunks[-1]}
                sec_chunks[-1] += [(s, p) for s, p in cur if s not in prev_text]
            elif new_words > 0:
                sec_chunks.append(cur)
        for piece in sec_chunks:
            text = " ".join(s for s, _ in piece)
            pages = [p for _, p in piece]
            chunks.append({
                "chunk_id": f"{paper['arxiv_id']}_c{len(chunks):03d}",
                "paper_id": paper["arxiv_id"],
                "short": paper["short"],
                "title": paper["title"],
                "year": paper["year"],
                "authors": paper["authors"][:3] + (["et al."] if len(paper["authors"]) > 3 else []),
                "section": sec["section"],
                "section_raw": sec["section_raw"],
                "section_index": sec_idx,
                "page_start": min(pages),
                "page_end": max(pages),
                "n_words": len(text.split()),
                "text": text,
            })
    return chunks


def chunk_header(c) -> str:
    """Contextual header prepended to the chunk text for embedding / BM25.
    Gives the retriever the paper name and section even when the chunk text does not."""
    return f"{c['short']}: {c['title']} | {c['section']} - {c['section_raw']}"


def chunk_index_text(c) -> str:
    return f"{chunk_header(c)}\n{c['text']}"
