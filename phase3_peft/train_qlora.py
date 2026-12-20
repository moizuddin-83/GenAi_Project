"""Phase 3.2 - QLoRA fine-tuning of the Phase 2 generator (Qwen2.5-1.5B-Instruct) with PEFT.

QLoRA = frozen base model quantised to 4-bit NF4 (bitsandbytes, double quantisation)
        + trainable LoRA matrices (fp32) on every attention and MLP projection.
For a frozen weight W (d x k) LoRA learns  W' = W + (alpha / r) * B A,  B: d x r, A: r x k, r << min(d, k);
B starts at zero so training starts exactly from the base model.

Loss is computed ONLY on the assistant answer: prompt tokens (system + excerpts + question)
get label -100, so the model learns to answer/cite, not to reproduce the context.

We use the plain Hugging Face Trainer (PEFT + bitsandbytes) with explicit label masking
instead of TRL's SFTTrainer: it is the same recipe, but every step is visible and it is
stable across library versions.

Run: python phase3_peft/train_qlora.py --epochs 2
Outputs: outputs/phase3/adapter/ (adapter weights + training_config.json), training_loss.png
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # single GPU: 4-bit models + DataParallel do not mix

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import Dataset  # noqa: E402
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,  # noqa: E402
                          TrainingArguments)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # noqa: E402

from common.io import read_jsonl, save_json, set_seed  # noqa: E402
from common.paths import OUT_DIR, ensure  # noqa: E402
from phase2_rag.llm import dtype_kwargs  # noqa: E402

TARGETS = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"


class SFTDataset(Dataset):
    """Tokenises chat examples and masks every prompt token with -100."""

    def __init__(self, rows, tok, max_len):
        self.items, self.dropped, self.mismatch = [], 0, 0
        for r in rows:
            msgs = r["messages"]
            prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
            full = tok.apply_chat_template(msgs, tokenize=False)
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            f_ids = tok(full, add_special_tokens=False)["input_ids"]
            if f_ids[: len(p_ids)] != p_ids:       # tokenisation boundary check
                self.mismatch += 1
            if len(f_ids) > max_len:
                self.dropped += 1
                continue
            labels = [-100] * len(p_ids) + f_ids[len(p_ids):]   # learn only the answer (+ <|im_end|>)
            self.items.append({"input_ids": f_ids, "labels": labels})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collator(pad_id):
    def collate(batch):
        T = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), T), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), T), -100, dtype=torch.long)
        attn = torch.zeros((len(batch), T), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            labels[i, :n] = torch.tensor(b["labels"])
            attn[i, :n] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": attn}
    return collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", default=str(OUT_DIR / "phase3" / "sft"))
    ap.add_argument("--out", default=str(OUT_DIR / "phase3" / "adapter"))
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--targets", default=TARGETS)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--no_4bit", action="store_true", help="16-bit LoRA instead of QLoRA")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    set_seed(args.seed)
    out = ensure(Path(args.out))
    use_4bit = torch.cuda.is_available() and not args.no_4bit
    bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    compute_dtype = torch.bfloat16 if bf16 else torch.float16

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    train_ds = SFTDataset(read_jsonl(Path(args.data) / "train.jsonl"), tok, args.max_len)
    val_ds = SFTDataset(read_jsonl(Path(args.data) / "val.jsonl"), tok, args.max_len)
    lens = sorted(len(x["input_ids"]) for x in train_ds.items)
    print(f"train {len(train_ds)} / val {len(val_ds)} examples; dropped (> {args.max_len} tokens): "
          f"{train_ds.dropped}+{val_ds.dropped}; boundary mismatches {train_ds.mismatch}; "
          f"median length {lens[len(lens) // 2]} tokens")

    kw = dict(dtype_kwargs(compute_dtype if torch.cuda.is_available() else torch.float32))
    if use_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype)
        kw["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(args.model, **kw)
    model.config.use_cache = False
    if use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora_cfg = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none",
                          target_modules=args.targets.split(","), task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.3f}%)  "
          f"[r={args.r}, alpha={args.alpha}, targets={args.targets}]")

    steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(steps_per_epoch * args.epochs)
    targs = TrainingArguments(
        output_dir=str(out / "_trainer"), per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size, gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.lr,
        lr_scheduler_type="cosine", warmup_steps=max(1, int(0.05 * total_steps)), weight_decay=0.0,
        max_grad_norm=0.3,
        logging_steps=2, eval_strategy="steps", eval_steps=max(2, steps_per_epoch // 3), save_strategy="no",
        fp16=torch.cuda.is_available() and not bf16, bf16=bf16,
        optim="paged_adamw_8bit" if use_4bit else "adamw_torch",
        gradient_checkpointing=use_4bit, gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none", remove_unused_columns=False, seed=args.seed, dataloader_num_workers=0,
        label_names=["labels"])  # PeftModel hides the forward signature; without this eval loss is skipped
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=make_collator(tok.pad_token_id))
    t0 = time.time()
    result = trainer.train()
    runtime = time.time() - t0
    final_eval = trainer.evaluate()

    model.save_pretrained(str(out))
    tok.save_pretrained(str(out))
    log = trainer.state.log_history
    train_pts = [(e["step"], e["loss"]) for e in log if "loss" in e and "eval_loss" not in e]
    eval_pts = [(e["step"], e["eval_loss"]) for e in log if "eval_loss" in e]
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    cfg = {"base_model": args.model, "method": "QLoRA (4-bit NF4 + double quant)" if use_4bit else "LoRA (16/32-bit)",
           "lora_r": args.r, "lora_alpha": args.alpha, "scaling_alpha_over_r": args.alpha / args.r,
           "lora_dropout": args.dropout, "target_modules": args.targets.split(","),
           "trainable_params": trainable, "total_params": total, "trainable_percent": 100 * trainable / total,
           "epochs": args.epochs, "learning_rate": args.lr, "batch_size": args.batch_size,
           "grad_accum": args.grad_accum, "effective_batch": args.batch_size * args.grad_accum,
           "max_len": args.max_len, "train_examples": len(train_ds), "val_examples": len(val_ds),
           "optimizer": targs.optim, "precision": "bf16" if bf16 else "fp16", "gpu": gpu,
           "runtime_seconds": runtime, "global_steps": result.global_step,
           "final_train_loss": train_pts[-1][1] if train_pts else None, "final_eval_loss": final_eval.get("eval_loss"),
           "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None}
    save_json(out / "training_config.json", cfg)
    with open(out / "log_history.json", "w") as f:
        json.dump(log, f, indent=1)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    if train_pts:
        ax.plot(*zip(*train_pts), label="train loss", color="#4C72B0", lw=1.2)
    if eval_pts:
        ax.plot(*zip(*eval_pts), "s-", label="validation loss", color="#DD8452")
    ax.set_xlabel("optimisation step")
    ax.set_ylabel("cross-entropy (answer tokens only)")
    ax.set_title(f"QLoRA on {args.model.split('/')[-1]}: r={args.r}, alpha={args.alpha}, "
                 f"{100 * trainable / total:.2f}% trainable")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "phase3" / "training_loss.png", dpi=150)
    plt.close(fig)
    print(json.dumps(cfg, indent=1))


if __name__ == "__main__":
    main()
