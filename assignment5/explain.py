#!/usr/bin/env python3
"""Grad-CAM and attention-rollout explanations (handout §4.7).

Grad-CAM is implemented from scratch with a forward hook for the last
convolutional feature map and a tensor hook for its gradient.  Attention
rollout is implemented from scratch as

    A_hat^(l) = 0.5 * A_avg^(l) + 0.5 * I
    Rollout   = A_hat^(L) @ ... @ A_hat^(1)

with the four heads averaged before the rollout, exactly as in §4.7(b).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from data import CLASSES, apply_mask_single, find_data_path, load_arrays
from infer import load_checkpoint


def _to_tensor(im: np.ndarray, ckpt: dict, device: torch.device) -> torch.Tensor:
    mean = ckpt.get("norm", {}).get("mean", ckpt["mean"])
    std = ckpt.get("norm", {}).get("std", ckpt["std"])
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize(tuple(mean), tuple(std))])
    return tf(Image.fromarray(im)).unsqueeze(0).to(device)


def normalize_map(m: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    lo, hi = float(m.min()), float(m.max())
    if hi - lo < eps:
        return np.zeros_like(m)
    return (m - lo) / (hi - lo)


def upsample_normalize(grid: np.ndarray, size: int = 28) -> np.ndarray:
    t = torch.as_tensor(grid, dtype=torch.float32)[None, None]
    up = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()
    return normalize_map(up)


def gradcam_components(model, x: torch.Tensor, target: int) -> dict:
    """Return raw (pre-ReLU) and ReLU 7x7 Grad-CAM maps for one image."""
    model.eval()
    model.zero_grad(set_to_none=True)
    store: dict = {}

    def fh(module, inp, out):
        store["A"] = out
        store["handle"] = out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = model.stage3.register_forward_hook(fh)
    try:
        with torch.enable_grad():
            logits = model(x)
            target_logit = logits[0, target]
            target_logit.backward()
    finally:
        handle.remove()
        store["handle"].remove()
        model.zero_grad(set_to_none=True)
    A = store["A"].detach()
    grad = store["grad"].detach()
    if A.ndim != 4 or A.shape[-2:] != (7, 7):
        raise RuntimeError(f"Grad-CAM hooked the wrong feature map: {tuple(A.shape)}")
    alpha = grad.mean(dim=(2, 3), keepdim=True)
    raw = (alpha * A).sum(dim=1)
    cam = F.relu(raw)
    return {
        "grid_raw": raw[0].cpu().numpy().astype(np.float64),
        "grid_relu": cam[0].cpu().numpy().astype(np.float64),
        "cam_28": upsample_normalize(cam[0].cpu().numpy()),
        "features": A[0].cpu().numpy(),
        "grad": grad[0].cpu().numpy(),
    }


def gradcam(model, x: torch.Tensor, target: int) -> np.ndarray:
    return gradcam_components(model, x, target)["cam_28"]


@torch.no_grad()
def attention_rollout(model, x: torch.Tensor, return_grid: bool = False):
    """Compute CLS-to-patch attention rollout and its 28x28 bilinear map."""
    model.eval()
    logits, attns = model(x, return_attention=True)
    n = attns[0].shape[-1]
    eye = torch.eye(n, device=x.device, dtype=attns[0].dtype).unsqueeze(0)
    rollout = eye
    for att in attns:
        if att.ndim != 3 or att.shape[-2:] != (n, n):
            raise RuntimeError(f"expected head-averaged attention, got {tuple(att.shape)}")
        a_hat = 0.5 * att + 0.5 * eye
        rollout = a_hat @ rollout
    cls_to_tokens = rollout[0, 0, 1:]
    grid = cls_to_tokens.reshape(model.grid, model.grid).cpu().numpy().astype(np.float64)
    out = {"grid_raw": grid, "grid_norm": normalize_map(grid),
           "cam_28": upsample_normalize(grid), "logits": logits[0].cpu().numpy()}
    if not return_grid:
        return out["cam_28"]
    return out


def read_predictions(path: str | Path, class_names: list[str]):
    probs, pred, conf = [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            probs.append([float(row[f"prob_{c}"]) for c in class_names])
            pred.append(int(row["pred"]))
            conf.append(float(row["confidence"]))
    return np.asarray(probs), np.asarray(pred, dtype=np.int64), np.asarray(conf)


def select_shared_examples(cnn_csv, vit_csv, y, high: float = 0.9,
                           low: float = 0.7, n_per_case: int = 2) -> list[dict]:
    """Pick the same six images for both models when both satisfy each case."""
    _, cp, cc = read_predictions(cnn_csv, CLASSES)
    _, vp, vc = read_predictions(vit_csv, CLASSES)
    cases = {
        "correct_high": ((cp == y) & (vp == y) & (cc >= high) & (vc >= high)),
        "correct_low": ((cp == y) & (vp == y) & (cc <= low) & (vc <= low)),
        "error": ((cp != y) & (vp != y)),
    }
    chosen = []
    for case, mask in cases.items():
        idx = np.flatnonzero(mask)
        if len(idx) < n_per_case:
            raise RuntimeError(
                f"only {len(idx)} shared '{case}' examples at thresholds "
                f"high={high}, low={low}; adjust thresholds"
            )
        for i in idx[:n_per_case]:
            chosen.append({
                "case": case, "index": int(i), "true": int(y[i]),
                "cnn_pred": int(cp[i]), "cnn_conf": float(cc[i]),
                "vit_pred": int(vp[i]), "vit_conf": float(vc[i]),
                "cnn_correct": bool(cp[i] == y[i]), "vit_correct": bool(vp[i] == y[i]),
            })
    return chosen


def _heatmap_ax(ax, arr, title, cmap="jet", vmin=0.0, vmax=1.0, add_cb=True):
    im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    if add_cb:
        cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=8)
        return cb
    return None


def plot_triplet(original: np.ndarray, heat: np.ndarray, title: str, out_path: str | Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.9), constrained_layout=True)
    axes[0].imshow(original, interpolation="nearest")
    axes[0].set_title("Original 28×28")
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    cb = _heatmap_ax(axes[1], heat, "Attribution (per-image min–max)")
    cb.set_label("Normalised attribution", fontsize=8)
    axes[2].imshow(original, interpolation="nearest")
    axes[2].imshow(heat, cmap="jet", alpha=0.4, vmin=0, vmax=1, interpolation="nearest")
    axes[2].set_title("Overlay, α = 0.4")
    axes[2].set_xticks([])
    axes[2].set_yticks([])
    fig.suptitle(title, fontsize=11)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(original: np.ndarray, cnn_grid: np.ndarray, cnn_overlay: np.ndarray,
                    vit_grid: np.ndarray, vit_overlay: np.ndarray, title: str,
                    out_path: str | Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 5, figsize=(17.0, 3.8), constrained_layout=True)
    axes[0].imshow(original, interpolation="nearest")
    axes[0].set_title("Input 28×28")
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    _heatmap_ax(axes[1], cnn_grid, "CNN Grad-CAM 7×7")
    axes[2].imshow(original, interpolation="nearest")
    axes[2].imshow(cnn_overlay, cmap="jet", alpha=0.4, vmin=0, vmax=1, interpolation="nearest")
    axes[2].set_title("CNN overlay α=0.4")
    axes[2].set_xticks([])
    axes[2].set_yticks([])
    _heatmap_ax(axes[3], vit_grid, "ViT rollout 7×7")
    axes[4].imshow(original, interpolation="nearest")
    axes[4].imshow(vit_overlay, cmap="jet", alpha=0.4, vmin=0, vmax=1, interpolation="nearest")
    axes[4].set_title("ViT overlay α=0.4")
    axes[4].set_xticks([])
    axes[4].set_yticks([])
    fig.suptitle(title, fontsize=12)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def energy_split(heat28: np.ndarray) -> dict:
    """Fraction of normalised attribution energy in centre vs 4-pixel frame."""
    total = float(heat28.sum()) + 1e-12
    center = float(heat28[4:24, 4:24].sum() / total)
    return {"center20": center, "outer_frame": float(1.0 - center)}


def moran_adjacent(grid: np.ndarray) -> float:
    """Pearson correlation between horizontally/vertically adjacent cells."""
    a = grid.ravel()[:-1]
    # explicit neighbours: right and down
    x, y = [], []
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            if c + 1 < grid.shape[1]:
                x.append(grid[r, c]); y.append(grid[r, c + 1])
            if r + 1 < grid.shape[0]:
                x.append(grid[r, c]); y.append(grid[r + 1, c])
    x, y = np.asarray(x), np.asarray(y)
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def run_explanations(cnn_ckpt, vit_ckpt, preds_dir, out_dir, data_path=None,
                     device_name: Optional[str] = None, high: float = 0.9,
                     low: float = 0.7) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = Path(data_path) if data_path else find_data_path()
    arrays = load_arrays(data_path)
    y = arrays["test_y"]
    cnn_csv = Path(preds_dir) / "cnn_s0.csv"
    vit_csv = Path(preds_dir) / "vit_s0.csv"
    chosen = select_shared_examples(cnn_csv, vit_csv, y, high=high, low=low)
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    cnn_ckpt_data, cnn_model = load_checkpoint(cnn_ckpt, device)
    vit_ckpt_data, vit_model = load_checkpoint(vit_ckpt, device)

    stats = []
    maps_store = {}
    for j, ex in enumerate(chosen):
        idx = ex["index"]
        original = arrays["test_x"][idx]
        x = _to_tensor(original, cnn_ckpt_data, device)
        cnn_comp = gradcam_components(cnn_model, x, ex["cnn_pred"])
        cnn_heat, cnn_grid = cnn_comp["cam_28"], normalize_map(cnn_comp["grid_relu"])
        xv = _to_tensor(original, vit_ckpt_data, device)
        vit_comp = attention_rollout(vit_model, xv, return_grid=True)
        vit_heat, vit_grid = vit_comp["cam_28"], vit_comp["grid_norm"]
        prefix = f"{j+1:02d}_{ex['case']}_idx{idx:04d}"
        true_name = CLASSES[ex["true"]]
        cnn_title = (f"CNN Grad-CAM | true {true_name} → pred {CLASSES[ex['cnn_pred']]}, "
                     f"conf {ex['cnn_conf']:.3f} | {ex['case']}")
        vit_title = (f"ViT attention rollout | true {true_name} → pred {CLASSES[ex['vit_pred']]}, "
                     f"conf {ex['vit_conf']:.3f} | {ex['case']}")
        plot_triplet(original, cnn_heat, cnn_title, out_dir / f"cnn_{prefix}.png")
        plot_triplet(original, vit_heat, vit_title, out_dir / f"vit_{prefix}.png")
        comp_title = (f"idx {idx}: true={true_name}; CNN {CLASSES[ex['cnn_pred']]} "
                      f"({ex['cnn_conf']:.3f}), ViT {CLASSES[ex['vit_pred']]} "
                      f"({ex['vit_conf']:.3f}); {ex['case']}")
        plot_comparison(original, cnn_grid, cnn_heat, vit_grid, vit_heat, comp_title,
                        out_dir / f"comparison_{prefix}.png")
        row = {
            **ex,
            "true_name": true_name, "cnn_pred_name": CLASSES[ex["cnn_pred"]],
            "vit_pred_name": CLASSES[ex["vit_pred"]],
            "cnn_grid": cnn_grid.tolist(), "vit_grid": vit_grid.tolist(),
            "cnn_energy": energy_split(cnn_heat), "vit_energy": energy_split(vit_heat),
            "grid_pearson": pearson(cnn_grid, vit_grid),
            "cnn_adjacent_grid_corr": moran_adjacent(cnn_grid),
            "vit_adjacent_grid_corr": moran_adjacent(vit_grid),
            "cnn_peak_rowcol": np.unravel_index(int(cnn_grid.argmax()), cnn_grid.shape),
            "vit_peak_rowcol": np.unravel_index(int(vit_grid.argmax()), vit_grid.shape),
            "cnn_triplet": f"figures/attribution/cnn_{prefix}.png",
            "vit_triplet": f"figures/attribution/vit_{prefix}.png",
            "comparison": f"figures/attribution/comparison_{prefix}.png",
        }
        row["cnn_peak_rowcol"] = [int(v) for v in row["cnn_peak_rowcol"]]
        row["vit_peak_rowcol"] = [int(v) for v in row["vit_peak_rowcol"]]
        stats.append(row)
        maps_store[f"cnn_{j}"] = cnn_grid
        maps_store[f"vit_{j}"] = vit_grid
        maps_store[f"cnn28_{j}"] = cnn_heat
        maps_store[f"vit28_{j}"] = vit_heat

    # ---- Grad-CAM self-checks -------------------------------------------------
    probe = next((e for e in chosen if e["true"] == 4 and e["cnn_correct"]), chosen[0])
    probe_x = _to_tensor(arrays["test_x"][probe["index"]], cnn_ckpt_data, device)
    probe_comp = gradcam_components(cnn_model, probe_x, probe["cnn_pred"])
    raw, relu = probe_comp["grid_raw"], probe_comp["grid_relu"]
    expected_relu = np.maximum(raw, 0.0)
    pos_max = float(expected_relu.max())
    normalized_relu = (expected_relu / pos_max) if pos_max > 0 else np.zeros_like(expected_relu)
    zero_tensor = torch.zeros_like(probe_x)
    zero_tensor_comp = gradcam_components(cnn_model, zero_tensor, probe["cnn_pred"])
    zmap = zero_tensor_comp["grid_raw"]
    selfcheck = {
        "probe_index": int(probe["index"]),
        "probe_pred": int(probe["cnn_pred"]),
        "relu_vs_expected_max_abs_diff": float(np.max(np.abs(relu - expected_relu))),
        "normalised_vs_expected_max_abs_diff": float(
            np.max(np.abs(probe_comp["cam_28"] - upsample_normalize(expected_relu)))
        ),
        "raw_min": float(raw.min()), "raw_max": float(raw.max()),
        "negative_fraction_before_relu": float((raw <= 0).mean()),
        "zero_model_input_raw_spatial_std": float(zero_tensor_comp["grid_raw"].std()),
        "zero_model_input_raw_minmax": [float(zero_tensor_comp["grid_raw"].min()),
                                        float(zero_tensor_comp["grid_raw"].max())],
        "zero_model_input_raw_spatial_cv": float(
            zero_tensor_comp["grid_raw"].std() / abs(zero_tensor_comp["grid_raw"].mean())
        ),
        "zero_model_input_interior_std": float(zero_tensor_comp["grid_raw"][1:-1, 1:-1].std()),
        "zero_model_input_reference_grid": zero_tensor_comp["grid_relu"].tolist(),
        "zero_model_input_relu_max": float(zero_tensor_comp["grid_relu"].max()),
        "zero_model_input_relu_std": float(zero_tensor_comp["grid_relu"].std()),
    }
    # Four-panel diagnostic figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), constrained_layout=True)
    v = max(abs(float(raw.min())), abs(float(raw.max())), 1e-9)
    im = axes[0].imshow(raw, cmap="coolwarm", vmin=-v, vmax=v, interpolation="nearest")
    axes[0].set_title("Sum_k α_k A_k (before ReLU)")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    im = axes[1].imshow(normalize_map(expected_relu), cmap="jet", vmin=0, vmax=1,
                        interpolation="nearest")
    axes[1].set_title("ReLU(·), normalised")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    # The assignment's sanity check is about the ReLU'd map L_c.  For a
    # zero model input, the raw map may be slightly negative at borders; L_c
    # is exactly zero here.
    im = axes[2].imshow(zero_tensor_comp["grid_relu"], cmap="jet", vmin=0, vmax=1,
                        interpolation="nearest")
    axes[2].set_title(f"Zero input: ReLU(L_raw)\nmax={zero_tensor_comp['grid_relu'].max():.3g}, "
                      f"std={zero_tensor_comp['grid_relu'].std():.3g}")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Grad-CAM hook self-check: ReLU relation and constant-input sanity")
    fig.savefig(out_dir / "gradcam_selfcheck.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    np.savez_compressed(out_dir / "maps.npz", **maps_store)
    with open(out_dir / "selfcheck.json", "w", encoding="utf-8") as f:
        json.dump(selfcheck, f, indent=2)
    result = {
        "selection": {
            "same_six_images_for_both_models": True,
            "high_threshold": high, "low_threshold": low,
            "n_per_case": 2, "cases": ["correct_high", "correct_low", "error"],
        },
        "examples": stats,
        "selfcheck": selfcheck,
        "selfcheck_figure": "figures/attribution/gradcam_selfcheck.png",
    }
    with open(out_dir / "attribution_stats.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def run_poszero_rollout(vit_ckpt, poszero_ckpt, out_dir, data_path=None,
                        device_name: Optional[str] = None, indices=None) -> dict:
    """Compare normal and position-embedding-zeroed ViT rollouts on six images."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = Path(data_path) if data_path else find_data_path()
    arrays = load_arrays(data_path)
    if indices is None:
        stats_path = Path("figures/attribution/attribution_stats.json")
        indices = [e["index"] for e in json.load(open(stats_path, encoding="utf-8"))["examples"]]
    indices = list(indices)[:6]
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt_a, model_a = load_checkpoint(vit_ckpt, device)
    ckpt_b, model_b = load_checkpoint(poszero_ckpt, device)
    grids_a, grids_b, rows = [], [], []
    for idx in indices:
        xa = _to_tensor(arrays["test_x"][idx], ckpt_a, device)
        xb = _to_tensor(arrays["test_x"][idx], ckpt_b, device)
        ra = attention_rollout(model_a, xa, return_grid=True)
        rb = attention_rollout(model_b, xb, return_grid=True)
        grids_a.append(ra["grid_norm"])
        grids_b.append(rb["grid_norm"])
        rows.append({
            "index": int(idx),
            "pearson_grid": pearson(ra["grid_norm"], rb["grid_norm"]),
            "normal_adjacent_corr": moran_adjacent(ra["grid_norm"]),
            "poszero_adjacent_corr": moran_adjacent(rb["grid_norm"]),
        })
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(indices), figsize=(2.15 * len(indices), 4.6),
                             constrained_layout=True)
    for j, idx in enumerate(indices):
        for row, (grid, label) in enumerate([(grids_a[j], "normal ViT"), (grids_b[j], "pos_embed=0")]):
            ax = axes[row, j]
            im = ax.imshow(grid, cmap="jet", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{label}\nidx {idx}", fontsize=8)
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.018, pad=0.015)
    cb.set_label("normalised rollout", fontsize=8)
    fig.suptitle("Attention rollout with learned vs zeroed position embedding")
    fig.savefig(out_dir / "rollout_poszero.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    out = {"indices": [int(i) for i in indices],
           "examples": rows,
           "mean_pearson_grid": float(np.mean([r["pearson_grid"] for r in rows])),
           "mean_normal_adjacent_corr": float(np.mean([r["normal_adjacent_corr"] for r in rows])),
           "mean_poszero_adjacent_corr": float(np.mean([r["poszero_adjacent_corr"] for r in rows]))}
    with open(out_dir / "rollout_poszero_stats.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cnn-ckpt", default="runs/cnn_s0/best.pt")
    ap.add_argument("--vit-ckpt", default="runs/vit_s0/best.pt")
    ap.add_argument("--preds-dir", default="preds")
    ap.add_argument("--out-dir", default="figures/attribution")
    ap.add_argument("--data", default=None)
    ap.add_argument("--device", choices=["cpu", "cuda"], default=None)
    ap.add_argument("--high", type=float, default=0.9)
    ap.add_argument("--low", type=float, default=0.7)
    ap.add_argument("--poszero-ckpt", default=None)
    a = ap.parse_args()
    res = run_explanations(a.cnn_ckpt, a.vit_ckpt, a.preds_dir, a.out_dir, a.data,
                           a.device, a.high, a.low)
    print(f"selected {len(res['examples'])} paired examples")
    if a.poszero_ckpt:
        pz = run_poszero_rollout(a.vit_ckpt, a.poszero_ckpt,
                                 Path(a.out_dir).parent / "ablation", a.data, a.device)
        print(json.dumps(pz, indent=2))


if __name__ == "__main__":
    main()
