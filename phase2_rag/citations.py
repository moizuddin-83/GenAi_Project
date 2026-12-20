"""Citation parsing, validation and enforcement for [PaperID, Section] citations."""
import re

from phase2_rag.bm25 import STOPWORDS
from phase2_rag.chunker import split_sentences
from phase2_rag.pdf_parser import CANONICAL
from phase2_rag.prompts import FALLBACK, is_refusal

BRACKET = re.compile(r"\[([^\[\]]{1,300})\]")
ITEM = re.compile(r"^\s*(?:arxiv:)?(\d{4}\.\d{4,5})(?:v\d+)?\s*[,:|]\s*([A-Za-z][A-Za-z .\-]{1,40}?)\s*$", re.I)
CITATION_LIKE = re.compile(r"\d{4}\.\d{4,5}|excerpt|^\s*\d{1,2}\s*$", re.I)  # attempts at citing
SECTION_SYNONYMS = {s.lower(): s for s in CANONICAL}
SECTION_SYNONYMS.update({
    "methods": "Method", "methodology": "Method", "approach": "Method", "model": "Method",
    "experiments": "Results", "experiment": "Results", "evaluation": "Results", "result": "Results",
    "related works": "Related Work", "background": "Related Work", "conclusions": "Conclusion",
    "limitations": "Discussion", "limitation": "Discussion", "intro": "Introduction", "appendices": "Appendix",
})


def normalize_section(s: str) -> str:
    s = s.strip().rstrip(".").lower()
    return SECTION_SYNONYMS.get(s, s.title())


def normalize_placement(text: str) -> str:
    """'claim. [id, Sec] Next' -> 'claim [id, Sec]. Next' so each citation stays with its sentence."""
    return re.sub(r"([.!?])\s*((?:\[[^\[\]]*\d{4}\.\d{4,5}[^\[\]]*\]\s*)+)", lambda m: f" {m.group(2).strip()}{m.group(1)} ",
                  text).strip()


def _items(bracket_body):
    out = []
    for part in bracket_body.split(";"):
        mm = ITEM.match(part)
        if mm:
            out.append((mm.group(1), normalize_section(mm.group(2))))
    return out


def parse_citations(text):
    """All well-formed citations in `text` as (paper_id, Section); accepts "[id, Sec; id2, Sec2]"."""
    return [c for m in BRACKET.finditer(text) for c in _items(m.group(1))]


def strip_citations(text):
    no_cites = BRACKET.sub(lambda m: "" if (_items(m.group(1)) or CITATION_LIKE.search(m.group(1))) else m.group(0),
                           text)
    return re.sub(r"\s+([.,;:])", r"\1", no_cites).strip()


def split_claims(answer):
    return [s for s in split_sentences(normalize_placement(answer)) if len(strip_citations(s).split()) >= 3]


def analyze(answer, contexts):
    """Format / citation statistics for one generated answer (computed on the RAW output)."""
    allowed = {(c["paper_id"], c["section"]) for c in contexts}
    refusal = is_refusal(answer)
    claims = split_claims(answer) if not refusal else []
    per, malformed = [], 0
    for s in claims:
        cites = parse_citations(s)
        malformed += sum(1 for m in BRACKET.finditer(s) if not _items(m.group(1)) and CITATION_LIKE.search(m.group(1)))
        per.append({"sentence": s, "citations": cites, "valid": [c for c in cites if c in allowed]})
    all_cites = [c for p in per for c in p["citations"]]
    return {
        "refusal": refusal,
        "n_sentences": len(per),
        "n_citations": len(all_cites),
        "n_valid_citations": sum(len(p["valid"]) for p in per),
        "n_uncited_sentences": sum(1 for p in per if not p["citations"]),
        "malformed_citations": malformed,
        # format compliance: a refusal, or every sentence carries >= 1 well-formed citation
        "format_ok": refusal or (len(per) > 0 and all(p["citations"] for p in per) and malformed == 0),
        "cited": sorted(set(all_cites)),
        "sentences": per,
    }


_WORD = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


def _content(text):
    return {w for w in _WORD.findall(text.lower()) if w not in STOPWORDS and (len(w) > 2 or w.isdigit())}


def attribute(sentence, contexts, min_recall=0.6, min_words=4):
    """Post-hoc attribution: the retrieved excerpt that lexically supports an uncited sentence best.
    Returns its (paper_id, Section) if at least `min_recall` of the sentence's content words occur
    in that excerpt, else None. Used only to repair the final answer, never for the raw metrics."""
    cw = _content(strip_citations(sentence))
    if len(cw) < min_words:
        return None
    best, best_r = None, 0.0
    for c in contexts:
        r = len(cw & _content(c["text"])) / len(cw)
        if r > best_r:
            best, best_r = (c["paper_id"], c["section"]), r
    return best if best_r >= min_recall else None


def _append_tag(sentence, tag):
    s = sentence.rstrip()
    end = s[-1] if s and s[-1] in ".!?" else "."
    return f"{s.rstrip('.!?').rstrip()} [{tag[0]}, {tag[1]}]{end}"


def enforce(answer, contexts, repair=True):
    """Post-generation guardrail used by the assistant (the raw-output metrics ignore it):
    - citations that point outside the retrieved context are removed,
    - a sentence left without a valid citation gets the excerpt that supports it (repair=True,
      lexical attribution) or is dropped when no excerpt supports it,
    - if nothing verifiable remains, the answer becomes the fallback message.
    Returns (final_answer, reason or None); reason "repaired" marks answers whose citations were added."""
    if is_refusal(answer):
        return FALLBACK, "model_refusal"
    allowed = {(c["paper_id"], c["section"]) for c in contexts}

    def keep_valid(m):
        body = m.group(1)
        if not (_items(body) or CITATION_LIKE.search(body)):
            return m.group(0)                      # not a citation, e.g. "[CLS]"
        good = [f"{pid}, {sec}" for pid, sec in _items(body) if (pid, sec) in allowed]
        return f"[{'; '.join(good)}]" if good else ""

    kept, repaired = [], 0
    for s in split_sentences(normalize_placement(answer)):
        cleaned = re.sub(r"\s+([.,;:])", r"\1", BRACKET.sub(keep_valid, s)).strip()
        if parse_citations(cleaned):
            kept.append(cleaned)
        elif repair and len(strip_citations(cleaned).split()) >= 3:
            tag = attribute(cleaned, contexts)
            if tag:
                kept.append(_append_tag(cleaned, tag))
                repaired += 1
    if not kept:
        return FALLBACK, "no_valid_citations"
    return " ".join(kept), ("repaired" if repaired else None)
