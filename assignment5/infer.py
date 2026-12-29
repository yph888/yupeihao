#!/usr/bin/env python3
"""Stand-alone inference from a best.pt checkpoint (handout §4.6).

The model is reconstructed from checkpoint metadata only.  This file never
imports train.py and never assumes the training split or normalization values.

Example:
    python infer.py --ckpt runs/cnn_s0/best.pt --split test \
                    --out preds/cnn_s0.csv --fit-temperature
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from data import CLASSES, NUM_WORKERS, apply_mask_single, find_data_path
from metrics import ece, metrics_from_probs
from models import build_model

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
FORWARD_MICRO_BATCH = 64


def load_checkpoint(path: str | Path, device: torch.device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["model_name"], ckpt.get("model_kwargs"), ckpt["num_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return ckpt, model


class EvalDerma(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, mean, std,
                 mask: Optional[str] = None):
        self.images, self.labels, self.mask = images, labels, mask
        self.tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(tuple(mean), tuple(std)),
        ])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        im = self.images[i]
        if self.mask:
            im = apply_mask_single(im, self.mask)
        return self.tf(Image.fromarray(im)), int(self.labels[i])


def make_eval_loader(data_path, split: str, ckpt: dict, batch_size: int = 256,
                     num_workers: int = 0) -> DataLoader:
    d = np.load(data_path)
    images = d[f"{split}_images"].astype(np.uint8)
    labels = d[f"{split}_labels"].ravel().astype(np.int64)
    mean = ckpt.get("norm", {}).get("mean", ckpt["mean"])
    std = ckpt.get("norm", {}).get("std", ckpt["std"])
    return DataLoader(
        EvalDerma(images, labels, mean, std, mask=ckpt.get("eval_mask")),
        batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=False,
    )


@torch.no_grad()
def predict_logits(model, loader, device: torch.device,
                   micro_batch: int = FORWARD_MICRO_BATCH):
    """Evaluate in fixed micro-batches, independently of the loader batch size.

    GPU GEMM kernels can change accumulation order when the batch dimension
    changes.  The handout requires batch-size invariance to <1e-6, so samples
    are buffered and forwarded in fixed 64-image blocks.  ``--batch-size``
    still controls I/O batching; it cannot alter the numerical result.
    """
    model.eval()
    xs, ys = [], []
    for x, y in loader:
        xs.append(x)
        ys.append(y)
    x_all, y_all = torch.cat(xs), torch.cat(ys)
    logits = []
    for i in range(0, len(x_all), micro_batch):
        logits.append(model(x_all[i:i + micro_batch].to(device)).float().cpu())
    return torch.cat(logits).numpy().astype(np.float64), y_all.numpy()


@torch.no_grad()
def predict_probs(model, loader, device: torch.device,
                  micro_batch: int = FORWARD_MICRO_BATCH):
    logits, ys = predict_logits(model, loader, device, micro_batch)
    return softmax_np(logits), ys


def temperature_nll(logits: np.ndarray, y: np.ndarray, temperature: float) -> float:
    z = torch.as_tensor(logits, dtype=torch.float64) / float(temperature)
    yy = torch.as_tensor(y, dtype=torch.long)
    return float(F.cross_entropy(z, yy, reduction="mean").item())


def fit_temperature(logits: np.ndarray, y: np.ndarray,
                    low: float = 0.05, high: float = 20.0) -> float:
    """Fit scalar T by minimising validation NLL (golden-section search).

    No gradient is needed and no scipy dependency is introduced.  The
    validation split is supplied by the caller; the test split is never used
    to choose T.
    """
    a, b = np.log(low), np.log(high)
    invphi = (np.sqrt(5.0) - 1.0) / 2.0
    c, d = b - invphi * (b - a), a + invphi * (b - a)
    fc, fd = temperature_nll(logits, y, np.exp(c)), temperature_nll(logits, y, np.exp(d))
    for _ in range(90):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - invphi * (b - a)
            fc = temperature_nll(logits, y, np.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + invphi * (b - a)
            fd = temperature_nll(logits, y, np.exp(d))
    return float(np.exp((a + b) / 2.0))


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = torch.as_tensor(logits, dtype=torch.float64) / float(temperature)
    return F.softmax(z, 1).numpy()


def write_predictions_csv(path: str | Path, probs: np.ndarray, class_names: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pred = probs.argmax(1)
    header = ["index"] + [f"prob_{name}" for name in class_names] + ["pred", "confidence"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i in range(len(probs)):
            w.writerow([i] + [f"{float(v):.10f}" for v in probs[i]]
                       + [int(pred[i]), f"{float(probs[i, pred[i]]):.10f}"])


def risk_coverage_curve(probs: np.ndarray, y: np.ndarray):
    conf, pred = probs.max(1), probs.argmax(1)
    order = np.argsort(-conf, kind="stable")
    correct = (pred[order] == y[order]).astype(np.float64)
    n = len(y)
    risk = 1.0 - np.cumsum(correct) / np.arange(1, n + 1)
    coverage = np.arange(1, n + 1) / n
    return coverage, risk


def max_coverage_below_error(probs: np.ndarray, y: np.ndarray,
                             target: float = 0.10) -> float:
    coverage, risk = risk_coverage_curve(probs, y)
    ok = np.flatnonzero(risk <= target)
    return float(coverage[ok[-1]]) if len(ok) else 0.0


def reliability_table(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> dict:
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        rows.append({
            "bin": i + 1, "lower": float(edges[i]), "upper": float(edges[i + 1]),
            "count": int(m.sum()),
            "confidence": float(conf[m].mean()) if m.any() else None,
            "accuracy": float(correct[m].mean()) if m.any() else None,
        })
    return {"bins": rows, "ece": ece(probs, y, bins=bins)}


def plot_reliability(probs_before: np.ndarray, probs_after: np.ndarray, y: np.ndarray,
                     out_path: str | Path, title: str, bins: int = 15) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 5.8), constrained_layout=True)
    ax.plot([0, 1], [0, 1], "--", color="0.55", lw=1.2, label="perfect calibration")
    for probs, label, marker, color in [
        (probs_before, f"before (ECE={ece(probs_before, y, bins):.3f})", "o", "#1f77b4"),
        (probs_after, f"temperature-scaled (ECE={ece(probs_after, y, bins):.3f})", "s", "#d62728"),
    ]:
        tab = reliability_table(probs, y, bins)["bins"]
        xs = [r["confidence"] for r in tab if r["confidence"] is not None]
        ys = [r["accuracy"] for r in tab if r["accuracy"] is not None]
        ax.plot(xs, ys, marker=marker, ms=5, lw=1.7, label=label, color=color)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_inference(ckpt_path: str | Path, split: str, out_csv: str | Path,
                  data_path: Optional[str | Path] = None, batch_size: int = 256,
                  metrics_out: Optional[str | Path] = None, device: Optional[str] = None,
                  fit_temp: bool = False, num_workers: int = 0) -> dict:
    ckpt_path = Path(ckpt_path)
    out_csv = Path(out_csv)
    data_path = Path(data_path) if data_path else find_data_path()
    device_obj = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt, model = load_checkpoint(ckpt_path, device_obj)

    loader = make_eval_loader(data_path, split, ckpt, batch_size, num_workers)
    t0 = time.perf_counter()
    logits, y = predict_logits(model, loader, device_obj)
    if device_obj.type == "cuda":
        torch.cuda.synchronize(device_obj)
    elapsed = time.perf_counter() - t0
    probs = softmax_np(logits)
    write_predictions_csv(out_csv, probs, ckpt["class_names"])
    row_sums = probs.sum(1)
    result = {
        **metrics_from_probs(probs, y),
        "split": split,
        "n": int(len(y)),
        "class_names": list(ckpt["class_names"]),
        "checkpoint": str(ckpt_path),
        "device": str(device_obj),
        "batch_size": int(batch_size),
        "throughput_ips": float(len(y) / max(elapsed, 1e-9)),
        "inference_seconds": float(elapsed),
        "probability_sum_max_error": float(np.max(np.abs(row_sums - 1.0))),
    }
    if fit_temp:
        val_loader = make_eval_loader(
            data_path, "val", ckpt, batch_size=max(batch_size, 256), num_workers=num_workers
        )
        val_logits, val_y = predict_logits(model, val_loader, device_obj)
        T = fit_temperature(val_logits, val_y)
        probs_t = softmax_np(logits, T)
        mt = metrics_from_probs(probs_t, y)
        result.update({
            "temperature": T,
            "val_nll_at_temperature": temperature_nll(val_logits, val_y, T),
            "metrics_temp": mt,
            "ece_temp": mt["ece"],
            "acc_temp": mt["acc"],
            "brier_temp": mt["brier"],
            "mean_confidence_temp": mt["mean_confidence"],
            "risk_coverage_80_error": float(
                risk_coverage_curve(probs, y)[1][int(round(0.8 * len(y))) - 1]
            ),
            "max_coverage_error_le_10pct": max_coverage_below_error(probs, y, 0.10),
        })
    if metrics_out is None:
        metrics_out = out_csv.with_name(out_csv.stem + "_metrics.json")
    metrics_out = Path(metrics_out)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--metrics-out", default=None)
    ap.add_argument("--data", default=None)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", choices=["cpu", "cuda"], default=None)
    ap.add_argument("--fit-temperature", action="store_true")
    a = ap.parse_args()
    res = run_inference(
        a.ckpt, a.split, a.out, a.data, a.batch_size, a.metrics_out, a.device,
        a.fit_temperature, a.workers,
    )
    print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v)
                      for k, v in res.items()
                      if k not in ("confusion", "per_class_recall", "per_class_f1",
                                   "metrics_temp")}, indent=2))


if __name__ == "__main__":
    main()
