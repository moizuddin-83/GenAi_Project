"""Build the manual-review workbook for the Phase 3 validation split.

The handout allows LLM-drafted instruction data only if a validation split is verified by hand.
This puts every validation example next to the exact passage(s) its target answer must come from,
adds an automatic hint (answer words / numbers that do not occur in the passage), optionally an AI
pre-check (--precheck) and a round-robin assignment of rows to reviewers (--assign), and leaves
Verdict / Corrected answer / Reviewer / Notes columns for the group to fill in.
After the review, `phase3_peft/apply_review.py` writes the verified split back.

    python phase3_peft/make_review_sheet.py --chunks outputs/phase2/index_w200/chunks.jsonl \
        --assign "Moiz,Hassan,Saad" --precheck outputs/phase3/sft/ai_precheck.json
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openpyxl import Workbook  # noqa: E402
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE  # noqa: E402
from openpyxl.comments import Comment  # noqa: E402
from openpyxl.formatting.rule import FormulaRule  # noqa: E402
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402
from openpyxl.worksheet.datavalidation import DataValidation  # noqa: E402

from common.paths import OUT_DIR  # noqa: E402


def read_jsonl(path):  # local copy: common.io needs numpy, this script should run anywhere
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

FONT = "Arial"
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")      # cells the reviewers fill in
HEAD_FILL = PatternFill("solid", fgColor="1F3864")
HINT_FILL = PatternFill("solid", fgColor="F2F2F2")
AI_FILL = PatternFill("solid", fgColor="DDEBF7")         # AI pre-check suggestions
THIN = Side(style="thin", color="BFBFBF")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
TOP = Alignment(wrap_text=True, vertical="top")

CHECKS = {
    "qa": "Every fact and number in the answer is stated in the passage; the tag at the end of each "
          "sentence matches the passage header; the question makes sense on its own.",
    "synthesis": "Each sentence is supported by the passage of the paper it cites (not another one); no "
                 "claim is invented or credited to the wrong paper; reads as a related-work paragraph.",
    "refusal_missing_paper": "The question asks about a paper that is NOT among the excerpts, so refusing "
                             "is right. Check that no excerpt actually answers it.",
    "refusal_off_topic": "The question is outside the corpus, so refusing is right. Check that no excerpt "
                         "answers it.",
}
STOP = set("""a an the and or of to in on for with by from as at is are was were be been being this that these
those it its their they them we our us you your he she his her not no but if then than so such into over under
about after before between through during within without can could may might will would should does do did done
has have had which who whom whose what when where why how also more most other some any each both all only same
very via per using used use based both while however thus therefore e.g i.e et al whereas due respectively
including among upon toward towards across rather because since although though whether either neither
well several various different described compared""".split())
WORD = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
NUM = re.compile(r"\d+(?:[.,]\d+)*")
TAG = re.compile(r"\[[^\[\]]*\d{4}\.\d{4,5}[^\[\]]*\]")


def _stem(w):
    return w[:-1] if len(w) > 4 and w.endswith("s") else w


def key_words(text):
    return {_stem(w) for w in WORD.findall(TAG.sub(" ", text.lower()))
            if w not in STOP and (len(w) > 2 or w.isdigit())}


def missing_words(answer, source):
    """Answer words (as written) whose stem does not occur in the source."""
    have = key_words(source)
    words = dict.fromkeys(w for w in WORD.findall(TAG.sub(" ", answer.lower()))
                          if w not in STOP and (len(w) > 2 or w.isdigit()) and _stem(w) not in have)
    return list(words)


def numbers(text):
    return {n.replace(",", "") for n in NUM.findall(TAG.sub(" ", text))}


def header(c):
    return f"[{c['paper_id']}, {c['section']}]  {c['short']} - {c['section_raw']} (p. {c['page_start']})"


def excerpts_from_prompt(user_msg):
    """(header line, text) for each excerpt block in a rendered prompt."""
    parts = re.split(r"^Excerpt \d+ ", user_msg.split("\n\nQuestion:")[0], flags=re.M)[1:]
    out = []
    for p in parts:
        lines = p.strip().split("\n")
        out.append((f"{lines[0]}  {lines[1].replace('Paper: ', '')}", "\n".join(lines[2:]).strip()))
    return out


def build_row(r, chunks):
    t = r["type"]
    user = next(m["content"] for m in r["messages"] if m["role"] == "user")
    if t in ("qa", "synthesis"):
        ids = r["source_chunk"] if isinstance(r["source_chunk"], list) else [r["source_chunk"]]
        src = [chunks[i] for i in ids]
        passage = "\n\n".join(f"{header(c)}\n{c['text']}" for c in src)
        if t == "qa":
            passage += f"\n\n(The model also saw {len(r['context_tags']) - 1} other retrieved excerpts.)"
        source_text = " ".join(f"{c['title']} {c['short']} {c['text']}" for c in src)
        missing_w = missing_words(r["answer"], source_text + " " + r["query"])
        missing_n = sorted(numbers(r["answer"]) - numbers(source_text))
        hint = []
        if missing_n:
            hint.append("Numbers not in passage: " + ", ".join(missing_n))
        hint.append("Words not in passage: " + ", ".join(missing_w[:15]) if missing_w
                    else "All key words occur in the passage.")
        hint = "\n".join(hint)
    else:
        ex = excerpts_from_prompt(user)
        if not ex:
            passage = "(No excerpts were given to the model for this example.)"
            hint = "No excerpts: refusing is trivially right here. Note it if your group wants to replace " \
                   "such examples."
        else:
            passage = "Excerpts the model saw:\n" + "\n".join(f"- {h}" for h, _ in ex) + "\n\n" + \
                      "\n\n".join(f"{h}\n{txt}" for h, txt in ex)
            q = key_words(r["query"])
            found = sorted(q & key_words(" ".join(h + " " + txt for h, txt in ex)))
            hint = f"{len(found)} of {len(q)} question terms occur in the excerpts" + \
                   (": " + ", ".join(found[:12]) if found else ".")
    # PDF text can hold control characters that .xlsx cannot store
    return [ILLEGAL_CHARACTERS_RE.sub(" ", v) for v in (r["id"], t, r["query"], r["answer"], passage, hint, CHECKS[t])]


def height(texts_widths):
    lines = 1
    for text, width in texts_widths:
        per = max(1, int(width * 1.15))
        n = sum(max(1, math.ceil(len(par) / per)) for par in str(text).split("\n"))
        lines = max(lines, n)
    return min(409, max(45, 12.75 * lines + 6))


def style_cells(ws, cells, **kw):
    for c in cells:
        for k, v in kw.items():
            setattr(c, k, v)


def main():
    ap = argparse.ArgumentParser()
    sft = OUT_DIR / "phase3" / "sft"
    ap.add_argument("--val", default=str(sft / "val.jsonl"))
    ap.add_argument("--chunks", default=str(OUT_DIR / "phase2" / "index_w200" / "chunks.jsonl"),
                    help="chunks.jsonl of the index the dataset was built from")
    ap.add_argument("--assign", default="", help='comma-separated reviewer names, e.g. "Moiz,Hassan,Saad"; '
                                                 "rows are dealt round-robin so everyone gets a similar mix of types")
    ap.add_argument("--precheck", default="", help="JSON of AI suggestions {id: {verdict, reason, corrected}}")
    ap.add_argument("--out", default=str(sft / "val_review_sheet.xlsx"))
    args = ap.parse_args()

    chunks = {c["chunk_id"]: c for c in read_jsonl(args.chunks)}
    order = {"qa": 0, "synthesis": 1, "refusal_missing_paper": 2, "refusal_off_topic": 3}
    val = sorted(read_jsonl(args.val), key=lambda r: (order[r["type"]], r["id"]))
    names = [x.strip() for x in args.assign.split(",") if x.strip()]
    pre = {}
    if args.precheck:
        pre = {k: v for k, v in json.loads(Path(args.precheck).read_text(encoding="utf-8")).items()
               if not k.startswith("_")}
    n, last = len(val), len(val) + 1

    # ------------------------------------------------------------------ columns
    spec = [("id", "ID", 9), ("type", "Type", 13)]
    if names:
        spec.append(("assigned", "Assigned to", 11))
    spec += [("question", "Question / topic", 34), ("answer", "Target answer (what the model is trained to say)", 50),
             ("passage", "Source passage(s)", 100), ("hint", "Automatic hint (not a verdict)", 24),
             ("check", "What to check", 26)]
    if pre:
        spec += [("ai_verdict", "AI pre-check: suggested verdict", 13),
                 ("ai_note", "AI pre-check: reason and suggested fix", 50)]
    spec += [("verdict", "Verdict", 11), ("corrected", "Corrected answer (only if Fix)", 45),
             ("reviewer", "Reviewer", 11), ("notes", "Notes", 30)]
    col = {k: i for i, (k, _, _) in enumerate(spec, 1)}
    L = {k: get_column_letter(i) for k, i in col.items()}
    width = {k: w for k, _, w in spec}

    wb = Workbook()
    g = wb.active
    g.title = "How to review"
    ws = wb.create_sheet("Review")

    # ------------------------------------------------------------------ Review sheet
    for k, name, w in spec:
        c = ws.cell(row=1, column=col[k], value=name)
        c.font = Font(name=FONT, bold=True, color="FFFFFF")
        c.fill, c.alignment, c.border = HEAD_FILL, Alignment(wrap_text=True, vertical="center"), BOX
        ws.column_dimensions[L[k]].width = w
    ws.row_dimensions[1].height = 32
    for i, r in enumerate(val, 2):
        rid, typ, q, ans, passage, hint, check = build_row(r, chunks)
        values = {"id": rid, "type": typ, "question": q, "answer": ans, "passage": passage, "hint": hint, "check": check}
        if names:
            values["assigned"] = names[(i - 2) % len(names)]
        if pre:
            p = pre.get(rid, {})
            values["ai_verdict"] = p.get("verdict")
            note = p.get("reason", "")
            if p.get("verdict") == "Fix" and p.get("corrected"):
                note += "\n\nSuggested fix: " + p["corrected"]
            values["ai_note"] = ILLEGAL_CHARACTERS_RE.sub(" ", note) or None
        for k, j in col.items():
            c = ws.cell(row=i, column=j, value=values.get(k))
            c.font, c.alignment, c.border = Font(name=FONT, size=10), TOP, BOX
            if k == "hint":
                c.fill, c.font = HINT_FILL, Font(name=FONT, size=9, italic=True, color="595959")
            elif k in ("ai_verdict", "ai_note"):
                c.fill = AI_FILL
            elif k in ("verdict", "corrected", "reviewer", "notes"):
                c.fill = INPUT_FILL
        ws.row_dimensions[i].height = height([(values.get(k) or "", width[k])
                                              for k in ("question", "answer", "passage", "ai_note") if k in col])
    ws.freeze_panes = f"{L['answer']}2"
    ws.auto_filter.ref = f"A1:{L['notes']}{last}"

    dv = DataValidation(type="list", formula1='"Correct,Fix,Remove"', allow_blank=True,
                        showErrorMessage=True, errorTitle="Verdict", error="Choose Correct, Fix or Remove.")
    ws.add_data_validation(dv)
    dv.add(f"{L['verdict']}2:{L['verdict']}{last}")
    for key in ("verdict", "ai_verdict"):
        if key in col:
            for word, color in (("Correct", "C6EFCE"), ("Fix", "FFEB9C"), ("Remove", "FFC7CE")):
                ws.conditional_formatting.add(f"{L[key]}2:{L[key]}{last}", FormulaRule(
                    formula=[f'${L[key]}2="{word}"'], fill=PatternFill("solid", fgColor=color)))
    ws.conditional_formatting.add(f"{L['corrected']}2:{L['corrected']}{last}", FormulaRule(
        formula=[f'AND(${L["verdict"]}2="Fix",${L["corrected"]}2="")'], fill=PatternFill("solid", fgColor="FFC7CE")))
    ws[f"{L['verdict']}1"].comment = Comment(
        f"Correct = keep as is. Fix = keep, using the corrected answer in column {L['corrected']}. "
        "Remove = drop the example.", "review sheet")
    if pre:
        ws[f"{L['ai_verdict']}1"].comment = Comment(
            "Written by Claude (an AI assistant) after reading each answer against its passage. A second opinion "
            "only: the Verdict column is filled in by the group member who checked the row.", "review sheet")

    # ------------------------------------------------------------------ How to review sheet
    g.column_dimensions["A"].width = 36
    for c_ in "BCDEF":
        g.column_dimensions[c_].width = 14
    g.column_dimensions["G"].width = 40
    r = 1
    g.cell(row=r, column=1, value="Phase 3 validation split - manual review").font = Font(name=FONT, bold=True, size=14)
    r += 1
    g.cell(row=r, column=1, value=f"{n} validation examples drafted by Qwen2.5-7B-Instruct and filtered automatically. "
           "The handout allows LLM-assisted data only if this split is checked by hand.").font = Font(name=FONT, size=10)
    r += 2
    steps = []
    if names:
        steps.append(f"Each row is assigned to one member (column {L['assigned']}; use the filter arrow to show only "
                     f"yours): {', '.join(names)} get {', '.join(str(sum(1 for i in range(n) if i % len(names) == j)) for j in range(len(names)))} rows.")
    else:
        steps.append("Split the rows between group members.")
    steps.append(f"Read the Question and the Target answer, then the Source passage(s). The grey hint lists answer words "
                 "or numbers that do not occur in the passage; it is a pointer, not a verdict. A very long passage is "
                 "cut off in the row: click the cell and read it in the formula bar, or drag the row taller.")
    if pre:
        steps.append(f"The blue columns ({L['ai_verdict']}-{L['ai_note']}) are an AI pre-check by Claude: a suggested "
                     "verdict, the reason, and a proposed corrected answer for Fix. Treat it as a second opinion: check "
                     "the passage yourself, and disagree where you see it differently.")
    steps += [
        f"Choose your Verdict (column {L['verdict']}): Correct, Fix or Remove. Column {L['check']} says what to check.",
        f"For Fix, write the corrected answer in column {L['corrected']} (you may paste the suggested fix if, after "
        "checking, you agree with it). Keep a [PaperID, Section] tag at the end of every sentence. For refusals the "
        "answer must stay exactly: Insufficient evidence: the retrieved papers do not answer this question.",
        f"Put your name in Reviewer (column {L['reviewer']}) for every row you checked, and use Notes (column "
        f"{L['notes']}) for what was wrong; the notes feed the report's error analysis.",
        "When every row has a verdict, save this file and run:  python phase3_peft/apply_review.py",
    ]
    for num, s in enumerate(steps, 1):
        c = g.cell(row=r, column=1, value=f"{num}. {s}")
        c.font, c.alignment = Font(name=FONT, size=10), Alignment(wrap_text=True, vertical="top")
        g.merge_cells(start_row=r, start_column=1, end_row=r, end_column=7)
        g.row_dimensions[r].height = 28 if len(s) < 260 else 41
        r += 1
    r += 1
    g.cell(row=r, column=1, value="Legend").font = Font(name=FONT, bold=True)
    r += 1
    legend = [(f"Fill these in (columns {L['verdict']}-{L['notes']} on Review)", INPUT_FILL, Font(name=FONT, size=10)),
              ("Automatic hint (read-only)", HINT_FILL, Font(name=FONT, size=9, italic=True, color="595959"))]
    if pre:
        legend.append(("AI pre-check by Claude (suggestion, read-only)", AI_FILL, Font(name=FONT, size=10)))
    for text, fill, font in legend:
        c = g.cell(row=r, column=1, value=text)
        c.fill, c.font, c.border = fill, font, BOX
        r += 1
    r += 1

    g.cell(row=r, column=1, value="Example (illustrative, from the training split; not one of the rows to review)"
           ).font = Font(name=FONT, bold=True)
    r += 1
    example = [
        ("Target answer", "LLaMA argues that larger models do not always lead to better performance and introduces "
                          "the concept of scaling laws [2302.13971, Introduction]."),
        ("Passage says", "\"...the best performances are not achieved by the largest models, but by smaller models "
                         "trained on more data. The objective of the scaling laws from Hoffmann et al. (2022)...\""),
        ("Verdict", "Fix"),
        ("Corrected answer", "LLaMA notes that, for a given compute budget, the best performance comes from smaller "
                             "models trained on more data rather than the largest models [2302.13971, Introduction]."),
        ("Reviewer", "(your name)"),
        ("Notes", "Scaling laws are credited to Hoffmann et al. (2022) in the passage, not introduced by LLaMA."),
    ]
    for k, v in example:
        g.cell(row=r, column=1, value=k).font = Font(name=FONT, size=10, bold=True)
        c = g.cell(row=r, column=2, value=v)
        c.font, c.alignment = Font(name=FONT, size=10), Alignment(wrap_text=True, vertical="top")
        if k in ("Verdict", "Corrected answer", "Reviewer", "Notes"):
            c.fill = INPUT_FILL
        g.merge_cells(start_row=r, start_column=2, end_row=r, end_column=7)
        g.row_dimensions[r].height = 30 if len(v) > 90 else 16
        r += 1
    r += 1

    def rng(key):
        return f"Review!${L[key]}$2:${L[key]}${last}"

    def label_value(label, formula, fmt="0"):
        nonlocal r
        g.cell(row=r, column=1, value=label).font = Font(name=FONT, size=10)
        c = g.cell(row=r, column=2, value=formula)
        c.font, c.number_format, c.border = Font(name=FONT, size=10), fmt, BOX
        r += 1

    g.cell(row=r, column=1, value="Progress").font = Font(name=FONT, bold=True)
    r += 1
    total_row = r
    label_value("Examples to review", f"=COUNTA(Review!$A$2:$A${last})")
    label_value("Reviewed (verdict given)", f"=COUNTA({rng('verdict')})")
    label_value("Still to review", f"=B{total_row}-B{total_row + 1}")
    label_value("Share reviewed", f"=IF(B{total_row}=0,0,B{total_row + 1}/B{total_row})", "0%")
    label_value("Fix rows without a corrected answer", f'=COUNTIFS({rng("verdict")},"Fix",{rng("corrected")},"")')
    if pre:
        label_value("Verdicts that differ from the AI suggestion",
                    f'=SUMPRODUCT(({rng("verdict")}<>"")*({rng("verdict")}<>{rng("ai_verdict")}))')
    r += 1

    def table(heads, keys, cells):
        """Header row, one row per key with formulas from cells(row, key), then a Total row."""
        nonlocal r
        for j, h in enumerate(heads, 1):
            c = g.cell(row=r, column=j, value=h)
            c.font, c.fill, c.border = Font(name=FONT, bold=True, color="FFFFFF"), HEAD_FILL, BOX
        r += 1
        first = r
        for key in keys:
            g.cell(row=r, column=1, value=key)
            for j, f in enumerate(cells(r), 2):
                g.cell(row=r, column=j, value=f)
            r += 1
        g.cell(row=r, column=1, value="Total")
        for j in range(2, len(heads) + 1):
            cl = get_column_letter(j)
            g.cell(row=r, column=j, value=f"=SUM({cl}{first}:{cl}{r - 1})")
        for row_cells in g.iter_rows(min_row=first, max_row=r, max_col=len(heads)):
            for c in row_cells:
                c.border = BOX
                c.font = Font(name=FONT, size=10, bold=(c.row == r))
                if c.column > 1:
                    c.number_format = "0"
        r += 2

    if names:
        table(["Member", "Rows assigned", "Verdict given", "Signed (Reviewer)"], names, lambda rr: [
            f"=COUNTIF({rng('assigned')},A{rr})",
            f'=COUNTIFS({rng("assigned")},A{rr},{rng("verdict")},"<>")',
            f'=COUNTIFS({rng("assigned")},A{rr},{rng("reviewer")},"<>")'])
    heads = ["Type", "Rows", "Reviewed", "Correct", "Fix", "Remove"] + (["AI: Fix", "AI: Remove"] if pre else [])
    table(heads, list(order), lambda rr: [
        f"=COUNTIF({rng('type')},A{rr})",
        f'=COUNTIFS({rng("type")},A{rr},{rng("verdict")},"<>")'] +
        [f'=COUNTIFS({rng("type")},A{rr},{rng("verdict")},"{w}")' for w in ("Correct", "Fix", "Remove")] +
        ([f'=COUNTIFS({rng("type")},A{rr},{rng("ai_verdict")},"{w}")' for w in ("Fix", "Remove")] if pre else []))

    wb.calculation.fullCalcOnLoad = True
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    wb.save(args.out)
    mix = ", ".join(f"{t}: {sum(x['type'] == t for x in val)}" for t in order)
    print(f"wrote {args.out}: {n} rows ({mix})" + (f"; assigned to {', '.join(names)}" if names else "") +
          (f"; AI pre-check for {sum(1 for x in val if x['id'] in pre)} rows" if pre else ""))


if __name__ == "__main__":
    main()
