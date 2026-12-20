"""Generic training loop + loss-curve plotting shared by the three Phase 1 models."""
import json
import math
import time
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def warmup_cosine(step, warmup, total):
    """Linear warm-up for `warmup` steps, then cosine decay to 0."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def evaluate(model, loader, step_fn, device):
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        loss, k = step_fn(model, batch, device)
        total += loss.item() * k
        n += k
    return total / max(1, n)


def train(model, train_loader, val_loader, step_fn, *, epochs, lr, out_dir, name, device,
          weight_decay=0.01, warmup_frac=0.05, grad_clip=1.0, patience=None, log_every=10, title=None):
    """step_fn(model, batch, device) -> (mean loss tensor, number of items it averages over).
    Keeps the checkpoint with the lowest validation loss."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"{name}.pt"
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    total_steps = epochs * len(train_loader)
    warmup = max(1, int(warmup_frac * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_cosine(s, warmup, total_steps))

    hist = {"step": [], "step_loss": [], "epoch": [], "train_loss": [], "val_loss": [], "lr": []}
    best, bad, step, t0 = float("inf"), 0, 0, time.time()
    for ep in range(1, epochs + 1):
        model.train()
        run, n = 0.0, 0
        for batch in train_loader:
            loss, k = step_fn(model, batch, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            sched.step()
            step += 1
            run += loss.item() * k
            n += k
            if step % log_every == 0:
                hist["step"].append(step)
                hist["step_loss"].append(loss.item())
        train_loss = run / max(1, n)
        val_loss = evaluate(model, val_loader, step_fn, device)
        hist["epoch"].append(ep)
        hist["train_loss"].append(train_loss)
        hist["val_loss"].append(val_loss)
        hist["lr"].append(sched.get_last_lr()[0])
        flag = ""
        if val_loss < best:
            best, bad, flag = val_loss, 0, "  *best*"
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
        print(f"[{name}] epoch {ep:3d}/{epochs}  train {train_loss:.4f}  val {val_loss:.4f}  "
              f"({time.time() - t0:.0f}s){flag}", flush=True)
        if patience and bad >= patience:
            print(f"[{name}] early stopping: no val improvement for {patience} epochs")
            break

    model.load_state_dict(torch.load(ckpt, map_location=device))
    hist["best_val_loss"] = best
    hist["best_epoch"] = hist["epoch"][hist["val_loss"].index(best)]
    hist["train_seconds"] = time.time() - t0
    with open(out_dir / f"{name}_history.json", "w") as f:
        json.dump(hist, f, indent=1)
    plot_history(hist, out_dir / f"{name}_loss.png", title or name)
    return hist


def plot_history(hist, path, title):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(hist["step"], hist["step_loss"], lw=1, color="#4C72B0")
    axes[0].set_xlabel("optimisation step")
    axes[0].set_ylabel("training loss (per batch)")
    axes[0].set_title("Training loss per step")
    axes[1].plot(hist["epoch"], hist["train_loss"], "o-", label="train", color="#4C72B0")
    axes[1].plot(hist["epoch"], hist["val_loss"], "s-", label="validation", color="#DD8452")
    axes[1].axvline(hist["best_epoch"], ls="--", color="grey", lw=1, label=f"best epoch ({hist['best_epoch']})")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("cross-entropy loss")
    axes[1].set_title("Train vs validation loss")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
