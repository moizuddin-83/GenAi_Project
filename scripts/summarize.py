"""Collect the headline numbers of all phases into outputs/SUMMARY.md."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.io import load_json  # noqa: E402
from common.paths import OUT_DIR  # noqa: E402


def get(path, default=None):
    p = OUT_DIR / path
    return load_json(p) if p.exists() else default


def main():
    L = ["# Results summary", ""]
    enc, dec, s2s = get("phase1/encoder/metrics.json"), get("phase1/decoder/metrics.json"), get("phase1/seq2seq/metrics.json")
    L += ["## Phase 1 - Transformers from scratch", "",
          "| Model | Params | Task metric |", "|---|---|---|"]
    if enc:
        L.append(f"| Encoder-only (BERT-style) | {enc['params'] / 1e6:.2f}M | test accuracy {enc['test_accuracy']:.3f}, "
                 f"macro-F1 {enc['macro_f1']:.3f} (majority {enc['majority_baseline']:.3f}) |")
    if dec:
        L.append(f"| Decoder-only (GPT-style) | {dec['params'] / 1e6:.2f}M | test perplexity {dec['test_perplexity']:.1f} "
                 f"(uniform {dec['uniform_perplexity']}) |")
    if s2s:
        L.append(f"| Encoder-decoder (T5-style) | {s2s['params'] / 1e6:.2f}M | ROUGE-L {s2s['rougeL_model']:.3f} "
                 f"(lead-1 baseline {s2s['rougeL_lead1_baseline']:.3f}) |")
    thr = get("phase2/threshold_calibration.json")
    L += ["", "## Phase 2 - Retrieval", ""]
    p = OUT_DIR / "phase2" / "retrieval_ablation.md"
    if p.exists():
        L.append(p.read_text(encoding="utf-8").split("\n", 2)[-1])
    if thr:
        L += ["", f"Fallback threshold {thr['threshold']:.3f} (calibrated on the dev set); on the test benchmark the "
                  f"retrieval guardrail alone blocks {thr['test_correct_fallback_rate']:.0%} of out-of-scope questions and "
                  f"{thr['test_false_fallback_rate']:.0%} of answerable ones."]
    cfg = get("phase3/adapter/training_config.json")
    sft = get("phase3/sft/stats.json")
    L += ["", "## Phase 3 - QLoRA", ""]
    if sft:
        L.append(f"- instruction data: {sft['total']} examples ({sft['train']} train / {sft['val']} val), "
                 f"types {sft['per_type']}, teacher {sft['teacher']}")
    if cfg:
        L.append(f"- {cfg['method']} on {cfg['base_model']}: r={cfg['lora_r']}, alpha={cfg['lora_alpha']}, "
                 f"targets {', '.join(cfg['target_modules'])}; trainable {cfg['trainable_params']:,} "
                 f"({cfg['trainable_percent']:.2f}%); {cfg['global_steps']} steps in {cfg['runtime_seconds'] / 60:.1f} min "
                 f"on {cfg['gpu']}; final train loss {cfg['final_train_loss']}, val loss {cfg['final_eval_loss']}")
    p = OUT_DIR / "phase3" / "comparison.md"
    if p.exists():
        L += ["", p.read_text(encoding="utf-8")]
    (OUT_DIR / "SUMMARY.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
