"""Turn a finished run's outputs/ folder into LaTeX tables + figures for ieee_report.tex.

Usage: python report/make_tables.py path/to/outputs
Writes report/tables/*.tex and copies the plots to report/figures/.
"""
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGURES = {  # source (relative to outputs/) -> name used in ieee_report.tex
    "phase1/encoder/encoder_loss.png": "encoder_loss.png",
    "phase1/encoder/confusion_matrix.png": "confusion_matrix.png",
    "phase1/decoder/decoder_loss.png": "decoder_loss.png",
    "phase1/seq2seq/seq2seq_loss.png": "seq2seq_loss.png",
    "phase2/recall_at_k.png": "recall_at_k.png",
    "phase2/threshold_calibration.png": "threshold_calibration.png",
    "phase3/training_loss.png": "qlora_loss.png",
    "phase3/comparison.png": "comparison.png",
}


def load(out, rel):
    p = out / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def esc(s):
    return str(s).replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_") \
        .replace("#", "\\#")


def f3(v):
    return "--" if v is None or v != v else f"{v:.3f}"


def table(caption, label, header, rows, align):
    lines = ["\\begin{table}[t]", "\\centering", "\\footnotesize", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def phase1(out):
    enc, dec, s2s = (load(out, f"phase1/{m}/metrics.json") for m in ("encoder", "decoder", "seq2seq"))
    rows = []
    if enc:
        rows.append(["Encoder (topic cls.)", f"{enc['params'] / 1e6:.2f}M",
                     f"acc {enc['test_accuracy']:.3f} / macro-F1 {enc['macro_f1']:.3f}", f"majority {enc['majority_baseline']:.3f}"])
    if dec:
        rows.append(["Decoder (next token)", f"{dec['params'] / 1e6:.2f}M",
                     f"perplexity {dec['test_perplexity']:.1f}", f"uniform {dec['uniform_perplexity']}"])
    if s2s:
        rows.append(["Enc-dec (TL;DR)", f"{s2s['params'] / 1e6:.2f}M",
                     f"ROUGE-L {s2s['rougeL_model']:.3f}", f"lead-1 {s2s['rougeL_lead1_baseline']:.3f}"])
    return table("Phase 1 models trained from scratch (test split).", "tab:phase1",
                 ["Model", "Params", "Test metric", "Baseline"], rows, "llll")


def retrieval(out):
    rows_in = load(out, "phase2/retrieval_eval.json") or []
    rows = [[esc(r["config"].split(" | ", 1)[-1]), esc(r["index"]), f3(r["section@1"]), f3(r["section@5"]),
             f3(r["chunk@5"]), f3(r["chunk@10"]), f3(r["mrr"])] for r in rows_in]
    return table("Retrieval ablation on the 40 answerable benchmark questions (Recall@k, MRR@10).", "tab:retrieval",
                 ["Retriever", "Index", "Sec@1", "Sec@5", "Chunk@5", "Chunk@10", "MRR"], rows, "llrrrrr")


def sft(out):
    s = load(out, "phase3/sft/stats.json")
    c = load(out, "phase3/adapter/training_config.json")
    rows = []
    if s:
        rows += [["Examples (train / val)", f"{s['total']} ({s['train']} / {s['val']})"],
                 ["Types", esc(", ".join(f"{k}: {v}" for k, v in s["per_type"].items()))],
                 ["Teacher (drafting)", esc(s["teacher"])],
                 ["Rejected drafts", esc(", ".join(f"{k}: {v}" for k, v in s["rejections"].items()))]]
    if c:
        rows += [[f"Used for training ($\\le${c['max_len']} tokens)", f"{c['train_examples']} / {c['val_examples']}"],
                 ["Base model", esc(c["base_model"])],
                 ["Quantisation", "4-bit NF4, double quantisation, fp16 compute"],
                 ["LoRA r / alpha / dropout", f"{c['lora_r']} / {c['lora_alpha']} / {c.get('lora_dropout', '--')}"],
                 ["Target modules", esc(", ".join(c["target_modules"]))],
                 ["Trainable parameters", f"{c['trainable_params']:,} ({c['trainable_percent']:.2f}\\%)"],
                 ["Steps / runtime", f"{c['global_steps']} / {c['runtime_seconds'] / 60:.1f} min on {esc(c['gpu'])}"]]
    return table("Phase 3 instruction data and QLoRA configuration.", "tab:qlora", ["Item", "Value"], rows, "lp{5.2cm}")


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "outputs"
    tdir, fdir = HERE / "tables", HERE / "figures"
    tdir.mkdir(exist_ok=True)
    fdir.mkdir(exist_ok=True)
    (tdir / "phase1.tex").write_text(phase1(out), encoding="utf-8")
    (tdir / "retrieval.tex").write_text(retrieval(out), encoding="utf-8")
    (tdir / "qlora.tex").write_text(sft(out), encoding="utf-8")
    comp = out / "phase3" / "comparison.tex"
    if comp.exists():
        shutil.copy(comp, tdir / "comparison.tex")
    for src, dst in FIGURES.items():
        if (out / src).exists():
            shutil.copy(out / src, fdir / dst)
    if (out / "references.bib").exists():  # BibTeX of the 40 corpus papers (written by fetch_data.py)
        shutil.copy(out / "references.bib", HERE / "refs.bib")
    print("tables:", sorted(p.name for p in tdir.iterdir()), "| figures:", sorted(p.name for p in fdir.iterdir()))


if __name__ == "__main__":
    main()
