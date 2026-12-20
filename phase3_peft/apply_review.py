"""Read the group's verdicts from val_review_sheet.xlsx and write the manually verified validation split.

    python phase3_peft/apply_review.py            # after every row of the Review sheet has a verdict

Writes, next to val.jsonl:
  val_verified.jsonl          kept examples (Correct as is, Fix with the corrected answer), each with a "review" field
  val_for_manual_review.csv   the verified column and notes filled in from the sheet
The original val.jsonl is left untouched. To train on the verified split, copy val_verified.jsonl over
val.jsonl (train_qlora.py reads <data>/val.jsonl).
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openpyxl import load_workbook  # noqa: E402

from common.paths import OUT_DIR  # noqa: E402

FALLBACK = "Insufficient evidence: the retrieved papers do not answer this question."  # = phase2_rag.prompts
BRACKET = re.compile(r"\[([^\[\]]+)\]")
ITEM = re.compile(r"^\s*(\d{4}\.\d{4,5})\s*,\s*([A-Za-z][A-Za-z .\-]*?)\s*$")
SENT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
ABBREV = re.compile(r"(?:\bet al|\be\.g|\bi\.e|\bcf|\bvs|\bFigs?|\bEqs?|\bSecs?|\bTab)\.$")


def tags(text):
    """[PaperID, Section] items in text; accepts "[id, Sec; id2, Sec2]"."""
    return [m.groups() for b in BRACKET.findall(text) for part in b.split(";") if (m := ITEM.match(part))]


def sentences(text):
    out = []
    for piece in SENT.split(text.strip()):
        if out and ABBREV.search(out[-1]):
            out[-1] += " " + piece      # "et al. (2022)" is not a sentence break
        else:
            out.append(piece)
    return out


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def format_problems(answer, row):
    """Problems with a corrected answer, in the same terms as the citation guardrail."""
    if row["type"].startswith("refusal"):
        return [] if answer == FALLBACK else ["refusal examples must answer exactly: " + FALLBACK]
    allowed = {t.strip("[]").replace(" ", "") for t in row["context_tags"]}
    probs = []
    for s in sentences(answer):
        found = tags(s)
        if not found:
            probs.append(f"sentence without a [PaperID, Section] tag: {s[:60]!r}")
        for pid, sec in found:
            if f"{pid},{sec}".replace(" ", "") not in allowed:
                probs.append(f"tag [{pid}, {sec}] is not one of the excerpts the model saw")
    return probs


def main():
    ap = argparse.ArgumentParser()
    sft = OUT_DIR / "phase3" / "sft"
    ap.add_argument("--sheet", default=str(sft / "val_review_sheet.xlsx"))
    ap.add_argument("--val", default=str(sft / "val.jsonl"))
    ap.add_argument("--csv", default=str(sft / "val_for_manual_review.csv"))
    ap.add_argument("--out", default=str(sft / "val_verified.jsonl"))
    args = ap.parse_args()

    ws = load_workbook(args.sheet)["Review"]
    head = [c.value for c in ws[1]]
    col = {name: head.index(name) for name in head if name}
    get = lambda r, prefix: next((r[i] for n, i in col.items() if n.startswith(prefix)), None)  # noqa: E731
    reviews = {}
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r[col["ID"]]:
            reviews[r[col["ID"]]] = {"verdict": (get(r, "Verdict") or "").strip(),
                                     "corrected": (get(r, "Corrected answer") or "").strip(),
                                     "reviewer": (get(r, "Reviewer") or "").strip(),
                                     "notes": (get(r, "Notes") or "").strip(),
                                     "assigned_to": (get(r, "Assigned to") or "").strip(),
                                     "ai_suggestion": (get(r, "AI pre-check: suggested") or "").strip()}

    val = read_jsonl(args.val)
    errors = []
    for row in val:
        rv = reviews.get(row["id"])
        if rv is None or rv["verdict"] not in ("Correct", "Fix", "Remove"):
            errors.append(f"{row['id']}: no verdict")
        elif rv["verdict"] == "Fix":
            if not rv["corrected"]:
                errors.append(f"{row['id']}: verdict Fix but no corrected answer")
            errors += [f"{row['id']}: {p}" for p in format_problems(rv["corrected"], row)]
    if errors:
        print(f"Not written - {len(errors)} problem(s) in {args.sheet}:")
        print("\n".join("  " + e for e in errors[:40]))
        sys.exit(1)

    kept = []
    for row in val:
        rv = reviews[row["id"]]
        if rv["verdict"] == "Remove":
            continue
        row = dict(row, review={k: rv[k] for k in ("verdict", "reviewer", "notes", "assigned_to", "ai_suggestion")
                                if rv[k]})
        if rv["verdict"] == "Fix":
            row["review"]["original_answer"] = row["answer"]
            row["answer"] = rv["corrected"]
            row["messages"] = row["messages"][:-1] + [{"role": "assistant", "content": rv["corrected"]}]
        kept.append(row)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(args.csv, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    h = rows[0]
    i_id, i_ver, i_notes = h.index("id"), h.index("verified (y/n)"), h.index("notes")
    for r in rows[1:]:
        rv = reviews[r[i_id]]
        r[i_ver] = {"Correct": "y", "Fix": "y (fixed)", "Remove": "n (removed)"}[rv["verdict"]]
        r[i_notes] = "; ".join(x for x in (rv["reviewer"] and f"reviewer {rv['reviewer']}", rv["notes"],
                                           rv["verdict"] == "Fix" and f"corrected answer: {rv['corrected']}") if x)
    with open(args.csv, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)

    counts = Counter(rv["verdict"] for rv in reviews.values())
    unsigned = [i for i, rv in reviews.items() if not rv["reviewer"]]
    if unsigned:
        print(f"note: {len(unsigned)} rows have no Reviewer name, e.g. {unsigned[:5]}")
    differs = sum(1 for rv in reviews.values() if rv["ai_suggestion"] and rv["ai_suggestion"] != rv["verdict"])
    if any(rv["ai_suggestion"] for rv in reviews.values()):
        print(f"{differs} verdicts differ from the AI pre-check")
    print(f"{len(val)} reviewed: {counts['Correct']} correct, {counts['Fix']} fixed, {counts['Remove']} removed")
    print(f"wrote {args.out} ({len(kept)} examples) and filled {args.csv}")


if __name__ == "__main__":
    main()
