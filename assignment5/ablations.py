#!/usr/bin/env python3
"""Required ablations and controls (handout §4.8).

All ablations use seed 0 only, as requested.  Data-size subsets are nested
training-only subsamples; validation and test splits are never changed.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
from pathlib import Path

import torch

from data import apply_mask, find_data_path, load_arrays, nested_subset
from train import train_experiment


def _write(results_dir: Path, name: str, payload) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / name, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_widened_mlp(arrays, runs_dir="runs", results_dir="results", device=None,
                    data_path=None, reuse_existing: bool = False) -> dict:
    run_dir = Path(runs_dir) / "mlp_wide_s0"
    mp = run_dir / "metrics.json"
    if reuse_existing and mp.exists():
        res = json.load(open(mp, encoding="utf-8"))
    else:
        res = train_experiment(
            arrays, "mlp", 0, run_dir, device=device,
            model_kwargs={"hidden": 512}, dataset_tag="wide",
            data_path=data_path,
        )
    _write(Path(results_dir), "widened_mlp.json", res)
    _cleanup()
    return res


def run_data_amount(arrays, runs_dir="runs", results_dir="results", device=None,
                    data_path=None, seed: int = 0,
                    fractions=(0.10, 0.25, 0.50, 1.00),
                    reuse_existing: bool = False) -> list[dict]:
    """Nested subsets.  100% entries reuse the identical seed-0 full run."""
    out = []
    n_total = len(arrays["train_y"])
    for fraction in fractions:
        size = int(n_total * fraction)
        if fraction >= 1.0:
            for model in ("mlp", "cnn", "vit"):
                mp = Path(runs_dir) / f"{model}_s{seed}" / "metrics.json"
                with open(mp, encoding="utf-8") as f:
                    m = json.load(f)
                out.append({
                    "fraction": 1.0, "subset_size": n_total, "model": model,
                    "macro_f1": m["macro_f1"], "acc": m["acc"], "bacc": m["bacc"],
                    "source": "full seed-0 run (reuse)",
                })
            continue
        arrays_sub = nested_subset(arrays, fraction, seed=seed)
        for model in ("mlp", "cnn", "vit"):
            run_dir = (Path(runs_dir) / "ablation" / "data" /
                       f"{model}_frac{int(round(fraction*100))}_s{seed}")
            mp = run_dir / "metrics.json"
            if reuse_existing and mp.exists():
                res = json.load(open(mp, encoding="utf-8"))
            else:
                res = train_experiment(
                    arrays_sub, model, seed, run_dir,
                    device=device, dataset_tag=f"subset{fraction}",
                    data_path=data_path,
                )
            out.append({
                "fraction": float(fraction), "subset_size": int(len(arrays_sub["train_y"])),
                "model": model, "macro_f1": res["macro_f1"], "acc": res["acc"],
                "bacc": res["bacc"], "source": "trained",
            })
            _cleanup()
    out.sort(key=lambda r: (r["fraction"], ("mlp", "cnn", "vit").index(r["model"])))
    _write(Path(results_dir), "data_amount.json", out)
    return out


def run_poszero_vit(arrays, runs_dir="runs", results_dir="results", device=None,
                    data_path=None, reuse_existing: bool = False) -> dict:
    run_dir = Path(runs_dir) / "ablation" / "vit_poszero_s0"
    mp = run_dir / "metrics.json"
    if reuse_existing and mp.exists():
        res = json.load(open(mp, encoding="utf-8"))
    else:
        res = train_experiment(
            arrays, "vit", 0, run_dir,
            device=device, model_kwargs={"zero_pos_embed": True},
            dataset_tag="poszero", data_path=data_path,
        )
    _write(Path(results_dir), "poszero_vit.json", res)
    _cleanup()
    return res


def run_mask_probes(arrays, runs_dir="runs", results_dir="results", device=None,
                    data_path=None, reuse_existing: bool = False) -> list[dict]:
    out = []
    for mode in ("border", "center"):
        masked = {
            "train_x": apply_mask(arrays["train_x"], mode),
            "train_y": arrays["train_y"],
            "val_x": apply_mask(arrays["val_x"], mode),
            "val_y": arrays["val_y"],
            "test_x": apply_mask(arrays["test_x"], mode),
            "test_y": arrays["test_y"],
        }
        run_dir = Path(runs_dir) / "ablation" / f"cnn_mask_{mode}_s0"
        mp = run_dir / "metrics.json"
        if reuse_existing and mp.exists():
            res = json.load(open(mp, encoding="utf-8"))
        else:
            res = train_experiment(
                masked, "cnn", 0, run_dir,
                device=device, eval_mask=mode, dataset_tag=f"mask_{mode}",
                data_path=data_path,
            )
        out.append({"mask": mode, **{k: res[k] for k in (
            "acc", "bacc", "macro_f1", "auc_ovr", "auc_mel", "ece",
            "per_class_recall", "confusion", "params", "seed",
        )}, "best_epoch": res["best_epoch"]})
        _cleanup()
    _write(Path(results_dir), "mask_probes.json", out)
    return out


def run_all_ablations(arrays, runs_dir="runs", results_dir="results", device=None,
                      data_path=None, reuse_existing: bool = False) -> dict:
    out = {}
    out["widened_mlp"] = run_widened_mlp(arrays, runs_dir, results_dir, device, data_path,
                                          reuse_existing)
    out["poszero_vit"] = run_poszero_vit(arrays, runs_dir, results_dir, device, data_path,
                                          reuse_existing)
    out["mask_probes"] = run_mask_probes(arrays, runs_dir, results_dir, device, data_path,
                                          reuse_existing)
    out["data_amount"] = run_data_amount(arrays, runs_dir, results_dir, device, data_path,
                                          reuse_existing=reuse_existing)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["wide", "data", "poszero", "mask", "all"],
                    default="all")
    ap.add_argument("--data", default=None)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--device", choices=["cpu", "cuda"], default=None)
    ap.add_argument("--reuse-existing", action="store_true",
                    help="collect already-trained runs instead of retraining")
    a = ap.parse_args()
    arrays = load_arrays(find_data_path(a.data))
    device = torch.device(a.device) if a.device else None
    kwargs = dict(runs_dir=a.runs_dir, results_dir=a.results_dir, device=device,
                  data_path=a.data)
    if a.stage in ("wide", "all"):
        run_widened_mlp(arrays, **kwargs, reuse_existing=a.reuse_existing); print("widened MLP done", flush=True)
    if a.stage in ("poszero", "all"):
        run_poszero_vit(arrays, **kwargs, reuse_existing=a.reuse_existing); print("zero-position ViT done", flush=True)
    if a.stage in ("mask", "all"):
        run_mask_probes(arrays, **kwargs, reuse_existing=a.reuse_existing); print("mask probes done", flush=True)
    if a.stage in ("data", "all"):
        run_data_amount(arrays, **kwargs, reuse_existing=a.reuse_existing); print("data-size curve done", flush=True)


if __name__ == "__main__":
    main()
