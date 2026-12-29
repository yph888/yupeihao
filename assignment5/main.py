#!/usr/bin/env python3
"""End-to-end reproduction entry point for Assignment 5.

    python main.py --stage all     # train 3x3, ablations, inference, attribution, tables/figures
    python main.py --stage infer   # only rebuild checkpoints -> predictions/metrics/analysis assets

The dataset is expected at ``assignment5-data/dermamnist_28.npz`` relative to
the repository root (or beside this folder).  It is never modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import torch

import ablations
import analysis
import explain
import infer
from data import CLASSES, MEAN, NUM_WORKERS, STD, find_data_path, load_arrays
from train import train_experiment

MODELS = ["mlp", "cnn", "vit"]
SEEDS = [0, 1, 2]


def make_reference_copy(data_path: Path) -> None:
    src = data_path.parent / "baseline_scores.json"
    dst = Path("results/reference_scores.json")
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)


def train_full(arrays: dict, data_path: Path, device) -> None:
    for model in MODELS:
        for seed in SEEDS:
            train_experiment(
                arrays, model, seed, Path("runs") / f"{model}_s{seed}", device=device,
                num_workers=NUM_WORKERS, dataset_tag="full", data_path=str(data_path),
            )


def infer_full(data_path: Path, device_name: str | None = None) -> None:
    for model in MODELS:
        for seed in SEEDS:
            infer.run_inference(
                Path("runs") / f"{model}_s{seed}" / "best.pt", "test",
                Path("preds") / f"{model}_s{seed}.csv", data_path,
                batch_size=256, metrics_out=Path("preds") / f"{model}_s{seed}_metrics.json",
                device=device_name, fit_temp=True,
            )


def _read_probs(path: Path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append([float(r[f"prob_{c}"]) for c in CLASSES])
    import numpy as np
    return np.asarray(rows)


def check_inference(data_path: Path, device_name: str | None = None) -> dict:
    """Check CSV determinism, batch-size invariance and probability row sums."""
    import numpy as np
    out = {"device": device_name or ("cuda" if torch.cuda.is_available() else "cpu"),
           "checks": []}
    with tempfile.TemporaryDirectory(prefix="a5_infer_") as td:
        td = Path(td)
        for model in MODELS:
            ckpt = Path("runs") / f"{model}_s0" / "best.pt"
            p64a, p64b, p256 = td / f"{model}_64a.csv", td / f"{model}_64b.csv", td / f"{model}_256.csv"
            r256 = infer.run_inference(ckpt, "test", p256, data_path, batch_size=256,
                                       metrics_out=td / f"{model}_256.json",
                                       device=device_name, fit_temp=False)
            infer.run_inference(ckpt, "test", p64a, data_path, batch_size=64,
                                metrics_out=td / f"{model}_64a.json",
                                device=device_name, fit_temp=False)
            infer.run_inference(ckpt, "test", p64b, data_path, batch_size=64,
                                metrics_out=td / f"{model}_64b.json",
                                device=device_name, fit_temp=False)
            md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
            a, b, c = _read_probs(p64a), _read_probs(p64b), _read_probs(p256)
            diff = float(np.max(np.abs(a - c)))
            out["checks"].append({
                "model": model, "seed": 0, "batch_size_a": 64, "batch_size_b": 256,
                "max_abs_probability_difference": diff,
                "same_size_md5_identical": md5(p64a) == md5(p64b),
                "md5_batch64": md5(p64a), "md5_batch256": md5(p256),
                "probability_sum_max_error": r256["probability_sum_max_error"],
                "batch_invariance_lt_1e-6": bool(diff < 1e-6),
                "row_sum_error_lt_1e-5": bool(r256["probability_sum_max_error"] < 1e-5),
            })
    Path("results").mkdir(exist_ok=True)
    with open("results/inference_checks.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    if not all(c["same_size_md5_identical"] and c["batch_invariance_lt_1e-6"]
               and c["row_sum_error_lt_1e-5"] for c in out["checks"]):
        raise RuntimeError("inference contract check failed; see results/inference_checks.json")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["all", "infer", "train", "ablations", "explain", "report"],
                    default="all")
    ap.add_argument("--data", default=None)
    ap.add_argument("--device", choices=["cpu", "cuda"], default=None)
    a = ap.parse_args()
    data_path = find_data_path(a.data)
    arrays = load_arrays(data_path)
    device = torch.device(a.device) if a.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    make_reference_copy(data_path)

    if a.stage in ("all", "train"):
        train_full(arrays, data_path, device)
    if a.stage in ("all", "ablations"):
        ablations.run_all_ablations(arrays, data_path=str(data_path), device=device)
    if a.stage in ("all", "infer"):
        infer_full(data_path, a.device)
    if a.stage == "infer":
        check_inference(data_path, a.device)
    if a.stage in ("all", "explain"):
        explain.run_explanations(
            "runs/cnn_s0/best.pt", "runs/vit_s0/best.pt", "preds",
            "figures/attribution", data_path, a.device,
        )
        pz = Path("runs/ablation/vit_poszero_s0/best.pt")
        if pz.exists():
            stats = json.load(open("figures/attribution/attribution_stats.json", encoding="utf-8"))
            explain.run_poszero_rollout(
                "runs/vit_s0/best.pt", pz, "figures/ablation", data_path, a.device,
                indices=[e["index"] for e in stats["examples"]],
            )
    if a.stage in ("all", "infer", "report", "explain", "ablations", "train"):
        results = analysis.load_full_results("runs")
        analysis.generate_report_assets(arrays, results)
        print("tables and figures regenerated", flush=True)
    if a.stage == "all":
        check_inference(data_path, a.device)
        results = analysis.load_full_results("runs")
        analysis.generate_report_assets(arrays, results)


if __name__ == "__main__":
    main()
