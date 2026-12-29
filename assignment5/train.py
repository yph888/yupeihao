#!/usr/bin/env python3
"""Train one MLP / CNN / ViT checkpoint with the Assignment 5 protocol.

Usage:
    python train.py --model cnn --seed 0 --out-dir runs/cnn_s0
    python train.py --model vit --seed 0 --out-dir runs/ablation/vit_poszero_s0 \
                    --zero-pos-embed
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from data import (
    CLASSES,
    MEAN,
    NUM_WORKERS,
    STD,
    find_data_path,
    load_arrays,
    make_loaders,
    nested_subset,
)
from models import build_model, count_parameters
from metrics import metrics_from_probs


def set_seed(seed: int) -> None:
    """Fix Python, NumPy and PyTorch RNGs, as required by handout §4.1."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def predict_probs(model: nn.Module, loader, device: torch.device):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        probs.append(F.softmax(model(x.to(device)).float(), 1).cpu())
        ys.append(y)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def _state_to_cpu(model: nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def train_experiment(arrays: dict, model_name: str, seed: int, run_dir: str | os.PathLike,
                     device: Optional[torch.device] = None, epochs: int = 40,
                     lr: float = 1e-3, weight_decay: float = 0.05,
                     label_smoothing: float = 0.1, batch_size: int = 128,
                     num_workers: int = NUM_WORKERS, model_kwargs: Optional[dict] = None,
                     train_mask: Optional[str] = None, eval_mask: Optional[str] = None,
                     dataset_tag: str = "full", data_path: Optional[str] = None,
                     verbose: bool = True, emulated_workers: bool = True) -> dict:
    """Train, select on validation macro-F1, save best.pt/log.csv/metrics.json."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    loaders = make_loaders(
        arrays, batch_size=batch_size, num_workers=num_workers,
        train_mask=train_mask, eval_mask=eval_mask,
        emulated_workers=emulated_workers,
    )
    model = build_model(model_name, model_kwargs, num_classes=len(CLASSES)).to(device)
    n_param = count_parameters(model)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    if verbose:
        print(f"model={model_name} params={n_param/1e6:.3f}M device={device} seed={seed} "
              f"tag={dataset_tag}", flush=True)

    tr, va, te = loaders
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total, warm = len(tr) * epochs, len(tr) * 3

    def lr_at(s: int) -> float:
        if s < warm:
            return (s + 1) / max(warm, 1)
        p = (s - warm) / max(total - warm, 1)
        return 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    crit = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best_f1, best_state, best_epoch, best_val_acc = -1.0, None, 0, 0.0
    t0 = time.perf_counter()
    log_rows = []

    for ep in range(epochs):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ep_t0 = time.perf_counter()
        model.train()
        run_loss, n_seen = 0.0, 0
        for x, y in tr:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += float(loss.item()) * y.size(0)
            n_seen += y.size(0)

        vp, vy = predict_probs(model, va, device)
        val_f1 = float(f1_score(vy, vp.argmax(1), average="macro", labels=list(range(7)),
                                zero_division=0))
        val_acc = float((vy == vp.argmax(1)).mean())
        if val_f1 > best_f1:
            best_f1, best_epoch, best_val_acc = val_f1, ep + 1, val_acc
            best_state = _state_to_cpu(model)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        log_rows.append({
            "epoch": ep + 1,
            "train_loss": run_loss / max(n_seen, 1),
            "val_acc": val_acc,
            "val_macro_f1": val_f1,
            "lr": float(sched.get_last_lr()[0]),
            "seconds": float(time.perf_counter() - t0),
        })
        if verbose:
            print(f"  epoch {ep+1:02d} loss {run_loss/max(n_seen,1):.4f} "
                  f"val_acc {val_acc:.4f} val_f1 {val_f1:.4f} "
                  f"({log_rows[-1]['seconds']:.0f}s)", flush=True)

    assert best_state is not None
    model.load_state_dict(best_state)
    tp, ty = predict_probs(model, te, device)
    test_metrics = metrics_from_probs(tp, ty)
    total_seconds = float(time.perf_counter() - t0)
    per_epoch = [row["seconds"] - (log_rows[i - 1]["seconds"] if i else 0.0)
                 for i, row in enumerate(log_rows)]
    peak_gpu_mb = (torch.cuda.max_memory_allocated(device) / 1024 ** 2
                   if device.type == "cuda" else None)

    with open(run_dir / "log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_acc",
                                           "val_macro_f1", "lr", "seconds"])
        w.writeheader()
        for row in log_rows:
            w.writerow(row)

    config = {
        "model_name": model_name,
        "model_kwargs": copy.deepcopy(model_kwargs or {}),
        "num_classes": len(CLASSES),
        "class_names": list(CLASSES),
        "mean": list(MEAN),
        "std": list(STD),
        "seed": seed,
        "epochs": epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "label_smoothing": label_smoothing,
        "num_workers": num_workers,
        "loader_implementation": "emulated_reference_stream" if emulated_workers else "torch_DataLoader",
        "train_mask": train_mask,
        "eval_mask": eval_mask,
        "img_size": 28,
        "dataset_tag": dataset_tag,
    }
    checkpoint = {
        "state_dict": best_state,
        "model_name": model_name,
        "model_kwargs": dict(model_kwargs or {}),
        "num_classes": len(CLASSES),
        "class_names": list(CLASSES),
        "norm": {"mean": list(MEAN), "std": list(STD)},
        "mean": list(MEAN),
        "std": list(STD),
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "best_val_acc": best_val_acc,
        "params": n_param,
        "config": config,
        "epochs": epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "label_smoothing": label_smoothing,
        "img_size": 28,
        "train_mask": train_mask,
        "eval_mask": eval_mask,
        "dataset_tag": dataset_tag,
    }
    torch.save(checkpoint, run_dir / "best.pt")

    result = {
        **test_metrics,
        "model": model_name,
        "seed": seed,
        "params": n_param,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "best_val_acc": best_val_acc,
        "seconds": total_seconds,
        "mean_epoch_seconds": float(np.mean(per_epoch)),
        "peak_gpu_mb": None if peak_gpu_mb is None else float(peak_gpu_mb),
        "device": str(device),
        "config": config,
        "run_dir": str(run_dir),
    }
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    if verbose:
        print(f"best_epoch={best_epoch} test macro_f1={test_metrics['macro_f1']:.4f} "
              f"acc={test_metrics['acc']:.4f} seconds={total_seconds:.1f}", flush=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["mlp", "cnn", "vit"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--data", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mask", choices=["border", "center"], default=None)
    ap.add_argument("--subset-fraction", type=float, default=1.0)
    ap.add_argument("--zero-pos-embed", action="store_true")
    ap.add_argument("--hidden", type=int, default=None,
                    help="MLP width (256 standard, 512 widened control)")
    ap.add_argument("--no-workers", action="store_true",
                    help="debug only; breaks reference comparability")
    ap.add_argument("--standard-loader", action="store_true",
                    help="use literal torch DataLoader num_workers=4 (slow on Windows startup)")
    a = ap.parse_args()

    data_path = find_data_path(a.data)
    arrays = load_arrays(data_path)
    if a.subset_fraction < 1.0:
        arrays = nested_subset(arrays, a.subset_fraction, seed=a.seed)
    kwargs: dict = {}
    if a.zero_pos_embed:
        kwargs["zero_pos_embed"] = True
    if a.hidden is not None:
        kwargs["hidden"] = a.hidden
    train_experiment(
        arrays, a.model, a.seed, a.out_dir, epochs=a.epochs, lr=a.lr,
        num_workers=0 if a.no_workers else NUM_WORKERS,
        model_kwargs=kwargs, train_mask=a.mask, eval_mask=a.mask,
        dataset_tag=(f"subset{a.subset_fraction}" if a.subset_fraction < 1.0 else
                     ("masked" if a.mask else ("poszero" if a.zero_pos_embed else
                                              ("wide" if a.hidden == 512 else "full")))),
        data_path=str(data_path), emulated_workers=not a.standard_loader,
    )


if __name__ == "__main__":
    main()
