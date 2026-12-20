"""Download every dataset the project uses (only the Python standard library is needed).

1. Phase 2/3 corpus: the 40 open-access arXiv papers listed in data/corpus_papers.json
   -> PDFs + metadata (title, authors, year, abstract, categories) + BibTeX.
2. Phase 1 toy data:
   - arXiv abstracts whose *primary* category is cs.CL / cs.CV / cs.LG
     (topic classification NLP/CV/ML, and next-token language modelling)
   - SciTLDR-A (Cachola et al., 2020): abstract -> one-line TL;DR, for the encoder-decoder.

arXiv asks API clients to wait ~3 s between requests, so this script sleeps between calls.

Usage:  python scripts/fetch_data.py [--only corpus|phase1|all] [--quick]
"""
import argparse
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import load_json, write_jsonl  # noqa: E402
from common.paths import CORPUS_LIST, DATA_DIR, ensure  # noqa: E402

API = "https://export.arxiv.org/api/query"
PDF_MIRRORS = ("https://export.arxiv.org/pdf/", "https://arxiv.org/pdf/")
SCITLDR = "https://raw.githubusercontent.com/allenai/scitldr/master/SciTLDR-Data/SciTLDR-A/{split}.jsonl"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
HEADERS = {"User-Agent": "ds462-research-copilot/1.0 (university course project)"}
PHASE1_CATEGORIES = [("cs.CL", "NLP"), ("cs.CV", "CV"), ("cs.LG", "ML")]


def http_get(url: str, retries: int = 4, pause: float = 3.0) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=90) as resp:
                return resp.read()
        except Exception as exc:  # network hiccups / 429 / 503
            wait = pause * (2 ** attempt)
            print(f"   ! {exc} -> retry {attempt + 1}/{retries} in {wait:.0f}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"GET failed after {retries} attempts: {url}")


def parse_entries(xml_bytes: bytes):
    """Parse an arXiv Atom feed into plain dicts."""
    root = ET.fromstring(xml_bytes)
    rows = []
    for e in root.findall(f"{ATOM}entry"):
        title = " ".join((e.findtext(f"{ATOM}title") or "").split())
        id_url = e.findtext(f"{ATOM}id") or ""
        m = re.search(r"abs/([^v]+?)(v\d+)?$", id_url)
        if not m or title.lower() == "error":
            continue
        published = e.findtext(f"{ATOM}published") or "0000"
        prim = e.find(f"{ARXIV}primary_category")
        rows.append({
            "arxiv_id": m.group(1),
            "version": m.group(2) or "",
            "title": title,
            "abstract": " ".join((e.findtext(f"{ATOM}summary") or "").split()),
            "authors": [a.findtext(f"{ATOM}name") for a in e.findall(f"{ATOM}author")],
            "published": published,
            "year": int(published[:4]),
            "primary_category": prim.get("term") if prim is not None else None,
            "categories": [c.get("term") for c in e.findall(f"{ATOM}category")],
        })
    return rows


def to_bibtex(p) -> str:
    last = re.sub(r"[^a-z]", "", (p["authors"][0].split()[-1] if p["authors"] else "anon").lower())
    first_word = re.sub(r"[^a-z]", "", p["title"].split()[0].lower())
    key = f"{last}{p['year']}{first_word}"
    return (
        f"@misc{{{key},\n"
        f"  title = {{{p['title']}}},\n"
        f"  author = {{{' and '.join(p['authors'])}}},\n"
        f"  year = {{{p['year']}}},\n"
        f"  eprint = {{{p['arxiv_id']}}},\n"
        f"  archivePrefix = {{arXiv}},\n"
        f"  primaryClass = {{{p['primary_category']}}},\n"
        f"  url = {{https://arxiv.org/abs/{p['arxiv_id']}}}\n}}\n"
    )


def fetch_corpus(limit=None, sleep=3.5):
    spec = load_json(CORPUS_LIST)["papers"][:limit]
    ids = [p["arxiv_id"] for p in spec]
    print(f"[corpus] fetching metadata for {len(ids)} papers", flush=True)
    feed = http_get(f"{API}?id_list={','.join(ids)}&max_results={len(ids)}")
    entries = {e["arxiv_id"]: e for e in parse_entries(feed)}
    time.sleep(sleep)

    corpus_dir = ensure(DATA_DIR / "corpus")
    pdf_dir = ensure(corpus_dir / "pdfs")
    rows, bib = [], []
    for p in spec:
        e = entries.get(p["arxiv_id"])
        if e is None:
            print(f"   ! {p['arxiv_id']} not returned by the API - skipped")
            continue
        pdf_path = pdf_dir / f"{p['arxiv_id']}.pdf"
        if not pdf_path.exists() or pdf_path.stat().st_size < 20_000:
            for mirror in PDF_MIRRORS:
                try:
                    data = http_get(f"{mirror}{p['arxiv_id']}{e['version']}")
                except RuntimeError:
                    continue
                if data[:4] == b"%PDF":
                    pdf_path.write_bytes(data)
                    break
            time.sleep(sleep)
        if not pdf_path.exists():
            print(f"   ! could not download PDF for {p['arxiv_id']}")
            continue
        row = {**e, "short": p["short"], "aliases": p["aliases"], "pdf": pdf_path.name}
        rows.append(row)
        bib.append(to_bibtex(row))
        print(f"   {p['arxiv_id']:<11} {p['short']:<18} {e['year']}  {pdf_path.stat().st_size / 1e6:5.1f} MB  {e['title'][:60]}",
              flush=True)
    write_jsonl(corpus_dir / "metadata.jsonl", rows)
    (corpus_dir / "references.bib").write_text("\n".join(bib), encoding="utf-8")
    print(f"[corpus] {len(rows)} papers -> {corpus_dir}")


def fetch_abstracts(per_class=700, page=200, sleep=3.5):
    exclude = {p["arxiv_id"] for p in load_json(CORPUS_LIST)["papers"]}
    rows, seen = [], set(exclude)
    for cat, label in PHASE1_CATEGORIES:
        got, start, empty = 0, 0, 0
        while got < per_class and start < 5000:
            url = (f"{API}?search_query=cat:{cat}&sortBy=submittedDate&sortOrder=descending"
                   f"&start={start}&max_results={page}")
            entries = parse_entries(http_get(url))
            time.sleep(sleep)
            if not entries:  # the arXiv API occasionally returns an empty page under load
                empty += 1
                if empty >= 3:
                    break
                time.sleep(10)
                continue
            for e in entries:
                if e["primary_category"] != cat or e["arxiv_id"] in seen or len(e["abstract"]) < 200:
                    continue
                seen.add(e["arxiv_id"])
                rows.append({"arxiv_id": e["arxiv_id"], "title": e["title"], "abstract": e["abstract"],
                             "category": cat, "label": label})
                got += 1
                if got >= per_class:
                    break
            start += page
        print(f"[phase1] {cat} ({label}): {got} abstracts", flush=True)
    write_jsonl(ensure(DATA_DIR / "phase1") / "abstracts.jsonl", rows)


def fetch_scitldr():
    out = ensure(DATA_DIR / "phase1" / "scitldr")
    for split in ("train", "dev", "test"):
        path = out / f"{split}.jsonl"
        if path.exists():
            continue
        try:
            path.write_bytes(http_get(SCITLDR.format(split=split)))
            n = sum(1 for _ in open(path, encoding="utf-8"))
            print(f"[phase1] SciTLDR-A {split}: {n} examples", flush=True)
        except RuntimeError as exc:
            print(f"   ! SciTLDR {split} unavailable ({exc}); train_seq2seq.py falls back to abstract->title")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["corpus", "phase1", "all"], default="all")
    ap.add_argument("--quick", action="store_true", help="smaller Phase 1 download for smoke tests")
    ap.add_argument("--limit", type=int, default=None, help="only the first N corpus papers")
    args = ap.parse_args()
    if args.only in ("corpus", "all"):
        fetch_corpus(limit=args.limit)
    if args.only in ("phase1", "all"):
        fetch_abstracts(per_class=200 if args.quick else 700)
        fetch_scitldr()


if __name__ == "__main__":
    main()
