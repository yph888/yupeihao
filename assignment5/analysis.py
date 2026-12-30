#!/usr/bin/env python3
"""Regenerate tables and summary figures from measured artifacts.

Reproduction verdicts follow the 2026-12-27 errata:
``|delta macro-F1| <= 0.03`` and ``|delta accuracy| <= 0.015``.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import CLASSES, CLASS_NAMES_ZH, apply_mask_single, class_counts, load_arrays
from infer import fit_temperature, plot_reliability, risk_coverage_curve, softmax_np
from metrics import metrics_from_probs

MODELS = ["mlp", "cnn", "vit"]
SEEDS = [0, 1, 2]
METRICS = ["acc", "bacc", "macro_f1", "auc_ovr", "auc_mel", "ece"]
MODEL_LABEL = {"mlp": "MLP", "cnn": "CNN", "vit": "ViT"}
MACRO_F1_TOL = 0.03
ACC_TOL = 0.015
LEGACY_MACRO_F1_TOL = 0.015


def mean_std(values: Iterable[float], digits: int = 3) -> str:
    a = np.asarray(list(values), dtype=float)
    return f"{a.mean():.{digits}f} ± {a.std():.{digits}f}"


def mdrow(cells) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def mdtable(headers, rows) -> str:
    return "\n".join([mdrow(headers), mdrow(["---"] * len(headers))] +
                     [mdrow(r) for r in rows])


def load_full_results(runs_dir: str | Path = "runs") -> dict:
    out = {}
    for model in MODELS:
        out[model] = {}
        for seed in SEEDS:
            with open(Path(runs_dir) / f"{model}_s{seed}" / "metrics.json", encoding="utf-8") as f:
                out[model][seed] = json.load(f)
    return out


def load_pred_csv(path: str | Path, class_names=CLASSES):
    probs, y, pred, conf = [], [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            probs.append([float(row[f"prob_{c}"]) for c in class_names])
            pred.append(int(row["pred"]))
            conf.append(float(row["confidence"]))
    return np.asarray(probs), np.asarray(pred, dtype=int), np.asarray(conf, dtype=float)


def generate_tables(arrays: dict, results: dict, runs_dir="runs", preds_dir="preds",
                    results_dir="results", reference_path="results/reference_scores.json",
                    ablation_dir="results", attribution_stats_path="figures/attribution/attribution_stats.json"):
    tables_dir = Path(results_dir) / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    ref_path = Path(reference_path)
    ref = json.load(open(ref_path, encoding="utf-8")) if ref_path.exists() else {}

    # dataset summary
    tr, va, te = (class_counts(arrays[f"{s}_y"]) for s in ("train", "val", "test"))
    rows = []
    for i, name in enumerate(CLASSES):
        rows.append([i, f"`{name}`", CLASS_NAMES_ZH[i], tr[i], va[i], te[i],
                     f"{100 * tr[i] / sum(tr):.1f}%"])
    rows.append(["", "**total**", "", f"**{sum(tr)}**", f"**{sum(va)}**", f"**{sum(te)}**", "100%"])
    (tables_dir / "dataset.md").write_text(mdtable(
        ["索引", "缩写", "类别", "训练", "验证", "测试", "训练占比"], rows
    ), encoding="utf-8")

    # main metrics
    rows = []
    for model in MODELS:
        r = results[model]
        params = r[0]["params"]
        rows.append([MODEL_LABEL[model], f"{params/1e6:.3f}M"] +
                    [mean_std([r[s][k] for s in SEEDS], 3) for k in METRICS])
    rows.append(["Majority (`nv`)", "—", "0.669", "0.143", "0.115", "0.500", "0.500", "—"])
    (tables_dir / "main_metrics.md").write_text(mdtable(
        ["模型", "参数", "accuracy", "balanced acc", "macro-F1", "AUC (OvR)", "AUC (mel)", "ECE"], rows
    ), encoding="utf-8")

    # per-seed main values
    rows = []
    for model in MODELS:
        for s in SEEDS:
            r = results[model][s]
            rows.append([MODEL_LABEL[model], s] + [f"{r[k]:.4f}" for k in METRICS] +
                        [r["best_epoch"], f"{r['seconds']:.1f}"])
    (tables_dir / "per_seed_metrics.md").write_text(mdtable(
        ["模型", "seed", "acc", "bacc", "macro-F1", "AUC OvR", "AUC mel", "ECE",
         "best epoch", "seconds"], rows
    ), encoding="utf-8")

    # reproduction checks
    if ref:
        checks = []
        legacy_checks = []
        check_rows = []
        for model in MODELS:
            rows = []
            for s in SEEDS:
                ours = results[model][s]
                rr = ref[model]["seeds"][str(s)]
                d_f1 = ours["macro_f1"] - rr["macro_f1"]
                d_acc = ours["acc"] - rr["acc"]
                ok = abs(d_f1) <= MACRO_F1_TOL and abs(d_acc) <= ACC_TOL
                legacy_ok = abs(d_f1) <= LEGACY_MACRO_F1_TOL and abs(d_acc) <= ACC_TOL
                checks.append(ok)
                legacy_checks.append(legacy_ok)
                check_rows.append({
                    "model": model,
                    "seed": s,
                    "macro_f1_ours": ours["macro_f1"],
                    "macro_f1_reference": rr["macro_f1"],
                    "delta_macro_f1": d_f1,
                    "accuracy_ours": ours["acc"],
                    "accuracy_reference": rr["acc"],
                    "delta_accuracy": d_acc,
                    "passes_corrected_tolerance": bool(ok),
                    "passes_legacy_tolerance": bool(legacy_ok),
                })
                rows.append([s, f"{ours['macro_f1']:.4f}", f"{rr['macro_f1']:.4f}",
                             f"{d_f1:+.4f}", f"{ours['acc']:.4f}", f"{rr['acc']:.4f}",
                             f"{d_acc:+.4f}", "PASS" if ok else "FAIL"])
            (tables_dir / f"reproduction_{model}.md").write_text(mdtable(
                ["seed", "macro-F1 本文", "参考", "差值", "accuracy 本文", "参考", "差值", "判定"],
                rows
            ), encoding="utf-8")
        max_abs_f1 = max(abs(row["delta_macro_f1"]) for row in check_rows)
        max_abs_acc = max(abs(row["delta_accuracy"]) for row in check_rows)
        (tables_dir / "reproduction_summary.md").write_text(
            f"{sum(checks)}/{len(checks)} 项（模型×种子）同时满足 "
            "`|Δmacro-F1| ≤ 0.03` 与 `|Δaccuracy| ≤ 0.015`（2026-12-27 勘误口径）；"
            f"最大绝对差分别为 {max_abs_f1:.4f} 与 {max_abs_acc:.4f}。"
            f"按旧容差 0.015/0.015 为 {sum(legacy_checks)}/{len(legacy_checks)}；"
            "本次仅按新口径改判，未重训或改动模型输出。\n", encoding="utf-8")
        repro = {
            "source": "Assignment 5 勘误与复现说明（2026-12-27）",
            "criteria": {
                "abs_delta_macro_f1_max": MACRO_F1_TOL,
                "abs_delta_accuracy_max": ACC_TOL,
            },
            "passed": int(sum(checks)),
            "total": len(checks),
            "max_abs_delta_macro_f1": max_abs_f1,
            "max_abs_delta_accuracy": max_abs_acc,
            "legacy_criteria": {
                "abs_delta_macro_f1_max": LEGACY_MACRO_F1_TOL,
                "abs_delta_accuracy_max": ACC_TOL,
            },
            "legacy_passed": int(sum(legacy_checks)),
            "note": "按勘误仅改判，未重训或改动模型输出。",
            "rows": check_rows,
        }
        with open(Path(results_dir) / "reproduction_check.json", "w", encoding="utf-8") as f:
            json.dump(repro, f, indent=2, ensure_ascii=False)
    else:
        (tables_dir / "reproduction_summary.md").write_text(
            "未找到参考分数文件，无法生成核对表。\n", encoding="utf-8")

    # resources / throughput
    rows = []
    for model in MODELS:
        r = results[model]
        tps = []
        for s in SEEDS:
            mp = Path(preds_dir) / f"{model}_s{s}_metrics.json"
            if mp.exists():
                tps.append(json.load(open(mp, encoding="utf-8"))["throughput_ips"])
        rows.append([
            MODEL_LABEL[model], r[0]["params"],
            mean_std([x["mean_epoch_seconds"] for x in r.values()], 2),
            mean_std([x["seconds"] for x in r.values()], 1),
            f"{max(x['peak_gpu_mb'] for x in r.values()):.0f}" if r[0]["peak_gpu_mb"] else "—",
            mean_std(tps, 1) if tps else "—",
        ])
    (tables_dir / "resources.md").write_text(mdtable(
        ["模型", "参数量", "单 epoch (s)", "总训练时间 (s)", "峰值 GPU (MB)", "推理吞吐 (img/s)"],
        rows
    ), encoding="utf-8")

    # per-class recall
    rows = []
    for model in MODELS:
        rows.append([MODEL_LABEL[model]] +
                    [mean_std([results[model][s]["per_class_recall"][i] for s in SEEDS], 3)
                     for i in range(7)])
    (tables_dir / "per_class_recall.md").write_text(mdtable(
        ["模型"] + CLASSES, rows
    ), encoding="utf-8")
    rows = []
    for model in MODELS:
        rows.append([MODEL_LABEL[model]] +
                    [mean_std([results[model][s]["per_class_f1"][i] for s in SEEDS], 3)
                     for i in range(7)])
    (tables_dir / "per_class_f1.md").write_text(mdtable(
        ["模型"] + CLASSES, rows
    ), encoding="utf-8")

    # Average melanoma row of each model's confusion matrix (counts, 3 seeds).
    rows = []
    for model in MODELS:
        cm = np.mean([np.asarray(results[model][s]["confusion"], dtype=float)
                      for s in SEEDS], axis=0)
        mel = cm[4]
        rows.append([MODEL_LABEL[model], f"{mel[4]:.1f}", f"{mel[5]:.1f}",
                     f"{mel[2]:.1f}", f"{mel[1]:.1f}",
                     f"{mel[0] + mel[3] + mel[6]:.1f}"])
    (tables_dir / "mel_confusion.md").write_text(mdtable(
        ["模型", "判对 mel", "误判为 nv", "误判为 bkl", "误判为 bcc", "误判为其他三类"],
        rows
    ), encoding="utf-8")

    # calibration
    cal_rows, sel_rows = [], []
    for model in MODELS:
        for s in SEEDS:
            mp = Path(preds_dir) / f"{model}_s{s}_metrics.json"
            if not mp.exists():
                continue
            m = json.load(open(mp, encoding="utf-8"))
            mt = m.get("metrics_temp", {})
            cal_rows.append([
                MODEL_LABEL[model], s, f"{m.get('temperature', float('nan')):.3f}",
                f"{m['ece']:.4f}", f"{mt.get('ece', float('nan')):.4f}",
                f"{m['brier']:.4f}", f"{mt.get('brier', float('nan')):.4f}",
                f"{m['mean_confidence'] - m['acc']:+.4f}",
            ])
            sel_rows.append([
                MODEL_LABEL[model], s,
                f"{m.get('max_coverage_error_le_10pct', float('nan')):.3f}",
                f"{m.get('risk_coverage_80_error', float('nan')):.3f}",
            ])
    if cal_rows:
        (tables_dir / "calibration.md").write_text(mdtable(
            ["模型", "seed", "T", "ECE 前", "ECE 后", "Brier 前", "Brier 后", "平均置信度−准确率"],
            cal_rows
        ), encoding="utf-8")
        # aggregate selective prediction
        agg = []
        for model in MODELS:
            cov = [float(r[2]) for r in sel_rows if r[0] == MODEL_LABEL[model]]
            err80 = [float(r[3]) for r in sel_rows if r[0] == MODEL_LABEL[model]]
            agg.append([MODEL_LABEL[model], mean_std(cov, 3), mean_std(err80, 3)])
        (tables_dir / "selective.md").write_text(mdtable(
            ["模型", "错误率≤10% 的最大覆盖率", "覆盖率 80% 时错误率"], agg
        ), encoding="utf-8")

    # Binary melanoma detection using a fixed probability threshold of 0.5.
    mel_rows, mel_json = [], []
    y_test = arrays["test_y"]
    for model in MODELS:
        sens_all, spec_all = [], []
        for s in SEEDS:
            csvp = Path(preds_dir) / f"{model}_s{s}.csv"
            if not csvp.exists():
                continue
            probs, _, _ = load_pred_csv(csvp)
            hit = probs[:, 4] >= 0.5
            sens = float((hit & (y_test == 4)).sum() / (y_test == 4).sum())
            spec = float(((~hit) & (y_test != 4)).sum() / (y_test != 4).sum())
            sens_all.append(sens); spec_all.append(spec)
            mel_json.append({"model": model, "seed": s, "threshold": 0.5,
                             "sensitivity": sens, "specificity": spec})
        if sens_all:
            mel_rows.append([MODEL_LABEL[model], mean_std(sens_all, 3), mean_std(spec_all, 3),
                             mean_std([results[model][s]["auc_mel"] for s in SEEDS], 3)])
    if mel_rows:
        (tables_dir / "melanoma_binary.md").write_text(mdtable(
            ["模型", "敏感度 @0.5", "特异度 @0.5", "AUC (mel)"], mel_rows
        ), encoding="utf-8")
        with open(Path(results_dir) / "melanoma_binary.json", "w", encoding="utf-8") as f:
            json.dump(mel_json, f, indent=2)

        # Triage view at 80% coverage: accepted melanoma false negatives vs
        # melanomas sent to referral.  This is a derived clinical-cost example.
        triage_rows = []
        for model in MODELS:
            fn_acc, mel_ref, overall_err = [], [], []
            for s in SEEDS:
                csvp = Path(preds_dir) / f"{model}_s{s}.csv"
                if not csvp.exists():
                    continue
                probs, pred, conf = load_pred_csv(csvp)
                order = np.argsort(-conf, kind="stable")
                k = int(round(0.8 * len(y_test)))
                accept, refer = order[:k], order[k:]
                mel = y_test == 4
                fn_acc.append(float(((pred[accept] != 4) & mel[accept]).sum() / mel.sum()))
                mel_ref.append(float(mel[refer].sum() / mel.sum()))
                overall_err.append(float((pred[accept] != y_test[accept]).mean()))
            triage_rows.append([MODEL_LABEL[model], f"{100 * np.mean(overall_err):.1f}%",
                                f"{100 * np.mean(fn_acc):.1f}%", f"{100 * np.mean(mel_ref):.1f}%"])
        (tables_dir / "triage_80pct.md").write_text(mdtable(
            ["模型", "接受部分总错误率", "仍被接受且未判为 mel 的 mel 比例",
             "被转诊的 mel 比例"], triage_rows
        ), encoding="utf-8")

    # ablations
    poszero = Path(ablation_dir) / "poszero_vit.json"
    wide = Path(ablation_dir) / "widened_mlp.json"
    masks = Path(ablation_dir) / "mask_probes.json"
    data_amt = Path(ablation_dir) / "data_amount.json"
    if poszero.exists() and wide.exists() and masks.exists():
        pz = json.load(open(poszero, encoding="utf-8"))
        wd = json.load(open(wide, encoding="utf-8"))
        mk = json.load(open(masks, encoding="utf-8"))
        rows = [
            ["MLP-256 (baseline)", f"{results['mlp'][0]['params']/1e6:.3f}M",
             f"{results['mlp'][0]['macro_f1']:.4f}", f"{results['mlp'][0]['acc']:.4f}"],
            ["MLP-512 (widened)", f"{wd['params']/1e6:.3f}M", f"{wd['macro_f1']:.4f}", f"{wd['acc']:.4f}"],
            ["CNN (baseline)", f"{results['cnn'][0]['params']/1e6:.3f}M",
             f"{results['cnn'][0]['macro_f1']:.4f}", f"{results['cnn'][0]['acc']:.4f}"],
            ["CNN border-only", f"{results['cnn'][0]['params']/1e6:.3f}M",
             f"{mk[0]['macro_f1']:.4f}", f"{mk[0]['acc']:.4f}"],
            ["CNN centre-only", f"{results['cnn'][0]['params']/1e6:.3f}M",
             f"{mk[1]['macro_f1']:.4f}", f"{mk[1]['acc']:.4f}"],
            ["ViT (baseline)", f"{results['vit'][0]['params']/1e6:.3f}M",
             f"{results['vit'][0]['macro_f1']:.4f}", f"{results['vit'][0]['acc']:.4f}"],
            ["ViT pos_embed=0", f"{pz['params']/1e6:.3f}M",
             f"{pz['macro_f1']:.4f}", f"{pz['acc']:.4f}"],
        ]
        (tables_dir / "ablation_summary.md").write_text(mdtable(
            ["设置（seed 0）", "参数量", "macro-F1", "accuracy"], rows
        ), encoding="utf-8")
        (tables_dir / "position_embedding.md").write_text(mdtable(
            ["设置", "参数", "macro-F1", "accuracy"],
            [["ViT baseline", results["vit"][0]["params"],
              f"{results['vit'][0]['macro_f1']:.4f}", f"{results['vit'][0]['acc']:.4f}"],
             ["ViT pos_embed=0（冻结）", pz["params"],
              f"{pz['macro_f1']:.4f}", f"{pz['acc']:.4f}"]]
        ), encoding="utf-8")
        (tables_dir / "mask_probes.md").write_text(mdtable(
            ["输入", "accuracy", "balanced acc", "macro-F1", "AUC (OvR)"],
            [["完整图（CNN seed 0）", f"{results['cnn'][0]['acc']:.4f}",
              f"{results['cnn'][0]['bacc']:.4f}", f"{results['cnn'][0]['macro_f1']:.4f}",
              f"{results['cnn'][0]['auc_ovr']:.4f}"]] +
            [[f"仅{'边框' if x['mask'] == 'border' else '中心'}",
              f"{x['acc']:.4f}", f"{x['bacc']:.4f}", f"{x['macro_f1']:.4f}",
              f"{x['auc_ovr']:.4f}"] for x in mk]
        ), encoding="utf-8")
        if data_amt.exists():
            da = json.load(open(data_amt, encoding="utf-8"))
            rows = []
            for frac in (0.10, 0.25, 0.50, 1.00):
                r = [x for x in da if abs(x["fraction"] - frac) < 1e-9]
                rmap = {x["model"]: x for x in r}
                size = r[0]["subset_size"] if r else 0
                rows.append([f"{int(round(frac*100))}%", size] +
                            [f"{rmap[m]['macro_f1']:.4f}" if m in rmap else "—"
                             for m in MODELS])
            (tables_dir / "data_amount.md").write_text(mdtable(
                ["训练数据比例", "样本数", "MLP", "CNN", "ViT"], rows
            ), encoding="utf-8")

    # attribution summary
    if Path(attribution_stats_path).exists():
        st = json.load(open(attribution_stats_path, encoding="utf-8"))
        rows = []
        for e in st["examples"]:
            rows.append([
                e["case"], e["index"], f"{e['true_name']}→{e['cnn_pred_name']}/{e['vit_pred_name']}",
                f"{e['cnn_conf']:.3f}/{e['vit_conf']:.3f}", f"{e['grid_pearson']:+.2f}",
                f"{e['cnn_energy']['center20']:.2f}/{e['vit_energy']['center20']:.2f}",
                f"{e['cnn_adjacent_grid_corr']:+.2f}/{e['vit_adjacent_grid_corr']:+.2f}",
            ])
        (tables_dir / "attribution.md").write_text(mdtable(
            ["情形", "idx", "真值→CNN/ViT", "置信度 CNN/ViT", "7×7 相关", "中心能量 CNN/ViT",
             "邻格自相关 CNN/ViT"], rows
        ), encoding="utf-8")
        agg = {
            "mean_grid_pearson": float(np.mean([e["grid_pearson"] for e in st["examples"]])),
            "mean_cnn_center_energy": float(np.mean([e["cnn_energy"]["center20"] for e in st["examples"]])),
            "mean_vit_center_energy": float(np.mean([e["vit_energy"]["center20"] for e in st["examples"]])),
            "mean_cnn_adjacent": float(np.mean([e["cnn_adjacent_grid_corr"] for e in st["examples"]])),
            "mean_vit_adjacent": float(np.mean([e["vit_adjacent_grid_corr"] for e in st["examples"]])),
            "selfcheck": st["selfcheck"],
        }
        with open(Path(results_dir) / "attribution_summary.json", "w", encoding="utf-8") as f:
            json.dump(agg, f, indent=2)


def generate_figures(arrays: dict, results: dict, figures_dir="figures", runs_dir="runs",
                     preds_dir="preds", results_dir="results"):
    fdir = Path(figures_dir)
    fdir.mkdir(parents=True, exist_ok=True)
    # ---- data samples
    fig, axes = plt.subplots(7, 3, figsize=(5.2, 13.0), constrained_layout=True)
    for c in range(7):
        idx = np.flatnonzero(arrays["train_y"] == c)[:3]
        for j, i in enumerate(idx):
            ax = axes[c, j]
            ax.imshow(arrays["train_x"][i], interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(f"{c} {CLASSES[c]}\nn={len(np.flatnonzero(arrays['train_y']==c))}",
                              fontsize=8)
    fig.suptitle("Three deterministic training examples per class (official split)", fontsize=11)
    fig.savefig(fdir / "data_samples.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- class distribution
    tr, va, te = (np.bincount(arrays[f"{s}_y"], minlength=7) for s in ("train", "val", "test"))
    x = np.arange(7)
    fig, ax = plt.subplots(figsize=(8.4, 4.2), constrained_layout=True)
    for off, vals, label, color in [(-0.25, tr, "train", "#1f77b4"),
                                    (0.0, va, "val", "#ff7f0e"), (0.25, te, "test", "#2ca02c")]:
        bars = ax.bar(x + off, vals, width=0.25, label=label, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 25, str(int(v)), ha="center",
                    va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(CLASSES)
    ax.set_yscale("log")
    ax.set_ylabel("Number of images (log scale)")
    ax.set_title("Official DermaMNIST split: severe class imbalance")
    ax.legend(); ax.grid(axis="y", alpha=0.25)
    fig.savefig(fdir / "class_distribution.png", dpi=190, bbox_inches="tight")
    plt.close(fig)

    # ---- training curves
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2), constrained_layout=True)
    colors = {"mlp": "#1f77b4", "cnn": "#2ca02c", "vit": "#d62728"}
    for model in MODELS:
        vals, losses = [], []
        for s in SEEDS:
            with open(Path(runs_dir) / f"{model}_s{s}" / "log.csv", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            vals.append([float(r["val_macro_f1"]) for r in rows])
            losses.append([float(r["train_loss"]) for r in rows])
        vals, losses = np.asarray(vals), np.asarray(losses)
        ep = np.arange(1, vals.shape[1] + 1)
        for ax, data, ylabel, title in [
            (axes[0], vals, "Validation macro-F1", "Validation macro-F1 (mean ± SD, 3 seeds)"),
            (axes[1], losses, "Training loss", "Training loss (mean ± SD, 3 seeds)"),
        ]:
            ax.plot(ep, data.mean(0), color=colors[model], lw=1.8, label=MODEL_LABEL[model])
            ax.fill_between(ep, data.mean(0) - data.std(0), data.mean(0) + data.std(0),
                            color=colors[model], alpha=0.16)
            ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel); ax.set_title(title)
            ax.grid(alpha=0.25)
    axes[0].legend()
    fig.savefig(fdir / "training_curves.png", dpi=190, bbox_inches="tight")
    plt.close(fig)

    # ---- confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3), constrained_layout=True)
    for ax, model in zip(axes, MODELS):
        cm = np.mean([np.asarray(results[model][s]["confusion"], dtype=float)
                      for s in SEEDS], axis=0)
        cmn = cm / cm.sum(1, keepdims=True)
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(7):
            for j in range(7):
                ax.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.58 else "black")
        ax.set_xticks(range(7)); ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(7)); ax.set_yticklabels(CLASSES, fontsize=8)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"{MODEL_LABEL[model]} (3-seed mean counts, row-normalised)")
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02, label="Recall")
    fig.savefig(fdir / "confusion_matrices.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ---- per-class recall
    fig, ax = plt.subplots(figsize=(9.2, 4.3), constrained_layout=True)
    x = np.arange(7); w = 0.25
    for j, model in enumerate(MODELS):
        vals = np.asarray([[results[model][s]["per_class_recall"][i] for i in range(7)]
                           for s in SEEDS])
        ax.bar(x + (j - 1) * w, vals.mean(0), width=w, yerr=vals.std(0), capsize=3,
               label=MODEL_LABEL[model], color=colors[model], alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(CLASSES)
    ax.set_ylim(0, 1); ax.set_ylabel("Recall (mean ± SD)")
    ax.set_title("Per-class recall on the test split (3 seeds)")
    ax.legend(); ax.grid(axis="y", alpha=0.25)
    fig.savefig(fdir / "per_class_recall.png", dpi=190, bbox_inches="tight")
    plt.close(fig)

    # ---- reliability and risk-coverage from saved CSV predictions
    y_test = arrays["test_y"]
    risk_curves = {}
    for model in MODELS:
        curves = []
        for s in SEEDS:
            csvp = Path(preds_dir) / f"{model}_s{s}.csv"
            mp = Path(preds_dir) / f"{model}_s{s}_metrics.json"
            if not (csvp.exists() and mp.exists()):
                continue
            probs, _, _ = load_pred_csv(csvp)
            m = json.load(open(mp, encoding="utf-8"))
            T = m.get("temperature")
            if s == 0 and T is not None:
                after = softmax_np(np.log(np.clip(probs, 1e-30, 1.0)), T)
                plot_reliability(probs, after, y_test,
                                 fdir / f"reliability_{model}.png",
                                 f"{MODEL_LABEL[model]} seed 0 reliability (15 bins)")
            if T is not None:
                cov, risk = risk_coverage_curve(softmax_np(np.log(np.clip(probs, 1e-30, 1.0)), T), y_test)
            else:
                cov, risk = risk_coverage_curve(probs, y_test)
            curves.append(risk)
        if curves:
            risk_curves[model] = (np.mean(curves, axis=0), np.std(curves, axis=0))
    if risk_curves:
        fig, ax = plt.subplots(figsize=(7.2, 5.0), constrained_layout=True)
        cov = np.arange(1, len(next(iter(risk_curves.values()))[0]) + 1) / len(y_test)
        for model in MODELS:
            if model not in risk_curves:
                continue
            mean, std = risk_curves[model]
            ax.plot(cov, mean, lw=1.8, color=colors[model], label=MODEL_LABEL[model])
            ax.fill_between(cov, mean - std, mean + std, color=colors[model], alpha=0.15)
        ax.axhline(0.10, ls="--", color="0.35", lw=1.2, label="10% error target")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Coverage (fraction accepted, highest confidence first)")
        ax.set_ylabel("Error rate among accepted predictions")
        ax.set_title("Risk–coverage curves on the test split (mean ± SD, 3 seeds)")
        ax.grid(alpha=0.25); ax.legend()
        fig.savefig(fdir / "risk_coverage.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # ---- data-size ablation
    da_path = Path(results_dir) / "data_amount.json"
    if da_path.exists():
        da = json.load(open(da_path, encoding="utf-8"))
        fig, ax = plt.subplots(figsize=(7.2, 4.5), constrained_layout=True)
        xs = [0.10, 0.25, 0.50, 1.00]
        for model in MODELS:
            ys, labels = [], []
            for frac in xs:
                rec = next((r for r in da if r["model"] == model and abs(r["fraction"] - frac) < 1e-9), None)
                ys.append(rec["macro_f1"] if rec else np.nan)
                if rec and model == "mlp":
                    labels.append(str(rec["subset_size"]))
            ax.plot([x * 100 for x in xs], ys, marker="o", lw=1.8, color=colors[model],
                    label=MODEL_LABEL[model])
            if model == "mlp":
                ax.set_xticks([x * 100 for x in xs])
                ax.set_xticklabels([f"{int(x*100)}%\n(n={l})" for x, l in zip(xs, labels)])
        ax.set_xlabel("Training-set fraction (nested subset)")
        ax.set_ylabel("Test macro-F1")
        ax.set_title("Data-size curve (seed 0; full run reused at 100%)")
        ax.grid(alpha=0.25); ax.legend()
        fig.savefig(fdir / "data_amount_curve.png", dpi=190, bbox_inches="tight")
        plt.close(fig)

    # ---- mask probe illustration
    im = arrays["test_x"][0]
    fig, axes = plt.subplots(1, 3, figsize=(7.8, 3.1), constrained_layout=True)
    for ax, arr, title in zip(axes, [im, apply_mask_single(im, "border"),
                                     apply_mask_single(im, "center")],
                              ["Original 28×28", "Border-only (outer 4 px)", "Centre-only (20×20)"]):
        ax.imshow(arr, interpolation="nearest"); ax.set_title(title, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Input-mask probe construction (test sample 0)", fontsize=11)
    fig.savefig(fdir / "mask_probes.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_report_assets(arrays: dict, results: dict, runs_dir="runs", preds_dir="preds",
                           results_dir="results", figures_dir="figures"):
    generate_tables(arrays, results, runs_dir, preds_dir, results_dir)
    generate_figures(arrays, results, figures_dir, runs_dir, preds_dir, results_dir)
    # Save the aggregate as machine-readable provenance.
    summary = {}
    for model in MODELS:
        summary[model] = {
            "params": results[model][0]["params"],
            **{k: {"mean": float(np.mean([results[model][s][k] for s in SEEDS])),
                   "std": float(np.std([results[model][s][k] for s in SEEDS]))}
               for k in METRICS},
            "per_class_recall_mean": [float(np.mean([results[model][s]["per_class_recall"][i]
                                                     for s in SEEDS])) for i in range(7)],
            "per_class_f1_mean": [float(np.mean([results[model][s]["per_class_f1"][i]
                                                for s in SEEDS])) for i in range(7)],
        }
    with open(Path(results_dir) / "main_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    from data import find_data_path
    arr = load_arrays(find_data_path())
    res = load_full_results()
    generate_report_assets(arr, res)
    print("tables and figures regenerated")
