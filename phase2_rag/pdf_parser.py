"""PDF -> clean, section-labelled paragraphs (PyMuPDF).

Pipeline per paper
1. Read every text line with its font name, size and bold flag (page.get_text("dict")).
2. Remove noise: rotated text (the arXiv side stamp), page numbers, running headers/footers
   (lines that repeat on many pages), "(cid:NN)" glyph artefacts, symbol-only table rows.
3. Detect section headings = numbering pattern ("3", "3.2", "A.1", "IV") + bold/larger font,
   or a known unnumbered heading ("Abstract", "References", ...).
4. Map every raw heading to a canonical section label (SectionTracker) so retrieval can be
   section-aware: Abstract / Introduction / Related Work / Method / Results / Discussion /
   Conclusion / Appendix (+ References and Acknowledgments, which are not indexed).
5. Join lines into paragraphs, repairing words hyphenated across line breaks; every
   paragraph keeps the page number it came from.
"""
import re
import unicodedata
from collections import Counter

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24
except ImportError:  # pragma: no cover
    import fitz

CANONICAL = ["Abstract", "Introduction", "Related Work", "Method", "Results", "Discussion",
             "Conclusion", "Appendix", "Body"]
NOT_INDEXED = {"Front", "References", "Acknowledgments"}

NUM_HEADING = re.compile(
    r"^(?P<num>\d{1,2}(?:\.\d{1,2}){0,3}|[A-H](?:\.\d{1,2}){0,3}|[IVX]{1,5})"
    r"(?:\.?\s+|(?<=\d)(?=[A-Z][a-z]))"                    # "3 Method", "3. Method" or glued "3Method"
    r"(?P<title>[A-Z][A-Za-z0-9\-–—:,&/()'’?+. ]{1,90})$")
UNNUM_HEADING = re.compile(
    r"^(abstract|introduction|related work|background|conclusions?|references|bibliography|"
    r"acknowledge?ments?|limitations|discussion|appendix|appendices|broader impacts?|"
    r"ethics statement|ethical considerations|supplementary materials?)\s*:?$", re.I)
BOLD_FONT = re.compile(r"bold|cmbx|black|heavy|semibold|demi|medi|bx\d|-b$|\.b$", re.I)
ARXIV_STAMP = re.compile(r"^arXiv:\d{4}\.\d{4,5}")

SECTION_RULES = [  # order matters: first match wins
    ("References", r"\breferences\b|bibliograph"),
    ("Acknowledgments", r"acknowledg"),
    ("Appendix", r"appendix|appendices|supplementa"),
    ("Abstract", r"^abstract$"),
    ("Introduction", r"introduction|^overview$|^motivation$"),
    ("Related Work", r"related work|prior work|previous work|background|preliminar|literature"),
    ("Discussion", r"limitation|discussion|broader impact|societal|ethic|\brisks?\b|failure mode"),
    ("Conclusion", r"conclu|future work|summary|closing remarks"),
    ("Results", r"experiment|result|evaluat|benchmark|empirical|ablation|analys|comparison|performance|"
                r"\bstud(y|ies)\b|findings|human eval|setup"),
    ("Method", r"method|approach|model|architecture|framework|algorithm|design|formulation|objective|"
               r"training|pre-?training|fine-?tuning|\bour\b|proposed|system|implementation|retriev|"
               r"quantiz|adapt|decod|attention|prompt"),
]


def map_heading(title: str):
    t = title.lower().strip()
    for label, pattern in SECTION_RULES:
        if re.search(pattern, t):
            return label
    return None


def clean_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)               # ligatures (fi, fl) -> plain letters
    s = re.sub(r"\(cid:\d+\)", " ", s)
    s = s.replace("­", "")                          # soft hyphen
    return re.sub(r"[ \t ]+", " ", s).strip()


class SectionTracker:
    """Turns the sequence of raw headings into canonical labels.

    * Subsections ("3.2 ...") inherit the label of their top-level section, except that
      a "Limitations"-type subsection becomes Discussion.
    * An unknown top-level heading inherits by position: between Introduction and the
      experiments it is part of the Method; after Results it stays Results.
    * Everything after the reference list is Appendix (lettered headings "A", "B.1").
    """

    def __init__(self):
        self.label, self.top, self.raw = "Front", "Front", "Front matter"
        self.after_refs = False
        self.roman_style = False

    def update(self, num, title):
        canon = map_heading(title)
        is_roman = bool(num and re.fullmatch(r"[IVX]{1,5}", num))
        self.roman_style |= is_roman
        lettered = bool(num and num[0].isalpha() and not is_roman)
        sub = bool(num and "." in num) or (lettered and self.roman_style and not self.after_refs)
        if canon == "References":
            self.after_refs = True
        if self.after_refs and canon not in ("References", "Acknowledgments"):
            canon = "Appendix"
        elif lettered and not self.roman_style and canon is None:
            canon = "Appendix"
        if sub:
            if self.top in ("Appendix", "References", "Front"):
                canon = self.top if self.top != "Front" else (canon or "Method")
            elif canon != "Discussion":
                canon = self.top
        else:
            if canon is None:
                if self.top in ("Front", "Abstract", "Introduction", "Related Work", "Method"):
                    canon = "Method"
                else:
                    canon = self.top
            self.top = canon
        self.label = canon
        self.raw = f"{num} {title}".strip() if num else title
        return canon


def _line_info(line):
    spans = [s for s in line["spans"] if s["text"].strip()]
    if not spans:
        return None
    parts, prev_x1 = [], None
    for s in line["spans"]:
        t = s["text"]
        # spans separated by a visible gap but no space character (e.g. "3" + "Method")
        if prev_x1 is not None and s["bbox"][0] - prev_x1 > 1.5 and parts \
                and not parts[-1].endswith(" ") and not t.startswith(" "):
            parts.append(" ")
        parts.append(t)
        prev_x1 = s["bbox"][2]
    text = clean_text("".join(parts))
    n_chars = sum(len(s["text"].strip()) for s in spans)
    bold_chars = sum(len(s["text"].strip()) for s in spans
                     if (s["flags"] & 16) or BOLD_FONT.search(s["font"]))
    size = max(s["size"] for s in spans)
    return {"text": text, "bold": bold_chars / max(1, n_chars), "size": size, "bbox": tuple(line["bbox"])}


NUM_ONLY = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3}|[A-H](?:\.\d{1,2}){0,3}|[IVX]{1,5})\.?$")


def _merge_heading_numbers(blocks):
    """PyMuPDF often returns a section number and its title as separate lines, even separate
    blocks ("3" | "Model Architecture"). Glue a bare number to the next line when both sit on
    the same baseline, so "3 Model Architecture" is recognised as a numbered heading."""
    flat = [(bi, info) for bi, block in enumerate(blocks) for info in block]
    merged, i = [], 0
    while i < len(flat):
        bi, info = flat[i]
        if NUM_ONLY.match(info["text"]) and i + 1 < len(flat):
            bj, nxt = flat[i + 1]
            a, b = info["bbox"], nxt["bbox"]
            same_line = abs((a[1] + a[3]) / 2 - (b[1] + b[3]) / 2) < 3.0 and b[0] >= a[2] - 1.0
            if same_line:
                na, nb = len(info["text"]), len(nxt["text"])
                merged.append((bj, {"text": f"{info['text']} {nxt['text']}",
                                    "bold": (info["bold"] * na + nxt["bold"] * nb) / (na + nb),
                                    "size": max(info["size"], nxt["size"]),
                                    "bbox": (a[0], min(a[1], b[1]), b[2], max(a[3], b[3]))}))
                i += 2
                continue
        merged.append((bi, info))
        i += 1
    out = {}
    for bi, info in merged:
        out.setdefault(bi, []).append(info)
    return [out[k] for k in sorted(out)]


def _detect_heading(info, body_size, require_style=True):
    text = info["text"]
    if not text or len(text) > 100 or len(text.split()) > 14:
        return None
    styled = info["bold"] >= 0.6 or info["size"] >= body_size + 0.9
    m = NUM_HEADING.match(text)
    if m and (styled or not require_style):
        title = m.group("title").strip()
        if sum(c.isalpha() for c in title) < 3 or title.endswith((".", ",", ";")):
            return None
        if not require_style and len(title.split()) > 7:
            return None  # without font cues, only accept short heading-like lines
        return m.group("num"), title
    if UNNUM_HEADING.match(text):
        return None, text.rstrip(":").strip().title()
    return None


def parse_pdf(path, require_style=True):
    """Return (sections, stats). sections = [{"section", "section_raw", "paragraphs": [(text, page)]}]."""
    doc = fitz.open(path)
    pages = []
    size_counter = Counter()
    for pno, page in enumerate(doc, start=1):
        blocks = []
        for block in page.get_text("dict")["blocks"]:
            if block.get("type", 0) != 0:
                continue  # image block
            lines = []
            for line in block["lines"]:
                if abs(line.get("dir", (1, 0))[1]) > 0.1:
                    continue  # rotated text, e.g. the arXiv identifier printed in the margin
                info = _line_info(line)
                if info:
                    lines.append(info)
                    size_counter[round(info["size"], 1)] += len(info["text"])
            if lines:
                blocks.append(lines)
        pages.append(_merge_heading_numbers(blocks))
    n_pages = len(pages)
    body_size = size_counter.most_common(1)[0][0] if size_counter else 10.0

    # Running headers / footers: identical (digit-stripped) short lines on many pages.
    line_pages = Counter()
    for blocks in pages:
        seen = {re.sub(r"\d+", "#", l["text"]) for b in blocks for l in b if len(l["text"]) < 120}
        line_pages.update(seen)
    repeated = {t for t, c in line_pages.items() if n_pages >= 4 and c >= max(3, 0.3 * n_pages)}

    tracker = SectionTracker()
    sections = [{"section": "Front", "section_raw": "Front matter", "paragraphs": []}]
    n_headings = 0

    def flush(buf, page):
        text = " ".join(buf).strip()
        if text:
            sections[-1]["paragraphs"].append((text, page))

    for pno, blocks in enumerate(pages, start=1):
        for block in blocks:
            buf = []
            for info in block:
                t = info["text"]
                if (re.sub(r"\d+", "#", t) in repeated or re.fullmatch(r"\d{1,3}", t) or ARXIV_STAMP.match(t)):
                    continue
                head = _detect_heading(info, body_size, require_style)
                if head:
                    flush(buf, pno)
                    buf = []
                    num, title = head
                    label = tracker.update(num, title)
                    sections.append({"section": label, "section_raw": tracker.raw, "paragraphs": []})
                    n_headings += 1
                    continue
                letters = sum(c.isalpha() for c in t)
                if len(t) > 3 and letters / len(t) < 0.25:
                    continue  # symbol / number-only line (table body, equation fragments)
                if buf and buf[-1].endswith("-") and t[:1].islower():
                    buf[-1] = buf[-1][:-1] + t       # re-join "trans-" + "former"
                else:
                    buf.append(t)
            flush(buf, pno)
    doc.close()
    sections = [s for s in sections if s["paragraphs"]]
    words = Counter()
    for s in sections:
        words[s["section"]] += sum(len(p.split()) for p, _ in s["paragraphs"])
    body_words = sum(v for k, v in words.items() if k not in NOT_INDEXED)
    stats = {"pages": n_pages, "headings": n_headings, "body_font_size": body_size,
             "words_per_section": dict(words), "indexed_words": body_words}
    return sections, stats


def parse_pdf_robust(path):
    """Use font-style cues first; if the structure looks broken, retry with text-only rules,
    and as a last resort keep the whole text under the label 'Body'."""
    sections, stats = parse_pdf(path, require_style=True)
    total = sum(stats["words_per_section"].values()) or 1
    if stats["headings"] >= 3 and stats["indexed_words"] / total > 0.4:
        stats["mode"] = "style"
        return sections, stats
    sections2, stats2 = parse_pdf(path, require_style=False)
    total2 = sum(stats2["words_per_section"].values()) or 1
    if stats2["headings"] >= 3 and stats2["indexed_words"] / total2 > 0.4:
        stats2["mode"] = "text-only"
        return sections2, stats2
    for s in sections:
        if s["section"] == "Front":
            s["section"], s["section_raw"] = "Body", "Body text (no headings detected)"
    stats["mode"] = "fallback-body"
    return sections, stats
