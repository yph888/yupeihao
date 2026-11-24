"""一键复现 Assignment 4 报告中的全部表格与图。

用法：
    python main.py                            # 全流程（分类 + 回归 + 消融）
    python main.py --data-dir ../assignment4-data
    python main.py --quick                    # 只跑分类与回归两条主线

产物：
    figures/            报告引用的全部图
    results/            各类机读结果（JSON）与 Markdown 表格
    results/all_tables.md  报告中的全部表格汇总

环境：Python 3.10+，numpy / scipy / pandas / scikit-learn / matplotlib
      （版本见 requirements.txt），全部实验在普通个人计算机上十余秒完成。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import common as C

# 课程基线脚本里的固定超参设置（复现核对用；与 baselines.py 完全一致）
CLASSIFIERS_BASELINE = [
    ("KNN (k=5)", lambda: KNeighborsClassifier(5), True),
    ("Naive Bayes", lambda: GaussianNB(), False),
    ("Logistic Regression", lambda: LogisticRegression(max_iter=3000), True),
    ("SVM (linear)", lambda: SVC(kernel="linear"), True),
    ("SVM (RBF)", lambda: SVC(), True),
    ("Decision Tree (d=3)", lambda: DecisionTreeClassifier(max_depth=3, random_state=C.SEED), False),
]

REGRESSORS_BASELINE = [
    ("Linear Regression", lambda: LinearRegression(), False),
    ("Ridge (alpha=1)", lambda: Ridge(alpha=1.0), True),
    ("Lasso (alpha=0.01)", lambda: Lasso(alpha=0.01), True),
    ("SVR (RBF, C=1)", lambda: SVR(C=1.0), True),
    ("Regression Tree (d=3)", lambda: DecisionTreeRegressor(max_depth=3, random_state=C.SEED), False),
]


# ---------------------------------------------------------------- 数据探索
def explore_data(df, X, num, fig_dir, res_dir) -> dict:
    """标签分布、特征量纲、缺失情况——报告第 2 节的数据来源。"""
    plt = C.setup_matplotlib()
    y_cls = (num > 0).astype(int)
    counts = {int(k): int(v) for k, v in zip(*np.unique(num, return_counts=True))}
    missing = {f: int(np.isnan(X[:, i]).sum()) for i, f in enumerate(C.FEATURES)
               if np.isnan(X[:, i]).any()}

    stats = []
    for i, f in enumerate(C.FEATURES):
        col = X[:, i]
        stats.append({"feature": f, "min": float(np.nanmin(col)), "max": float(np.nanmax(col)),
                      "mean": float(np.nanmean(col)), "std": float(np.nanstd(col)),
                      "median": float(np.nanmedian(col)),
                      "missing": int(np.isnan(col).sum())})

    # ---- 图 D1：标签分布
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    ax = axes[0]
    ks = sorted(counts)
    bars = ax.bar([str(k) for k in ks], [counts[k] for k in ks],
                  color=["#8FA8C8", "#C44E52", "#C44E52", "#C44E52", "#C44E52"])
    for b, k in zip(bars, ks):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, str(counts[k]),
                ha="center", fontsize=8.5)
    ax.set_xlabel("num（0 = 无显著狭窄，1–4 = 狭窄程度递增）")
    ax.set_ylabel("样本数")
    ax.set_title("图 D1a  标签分布：0 级占多数、1–4 级递减", fontsize=9.5)
    ax = axes[1]
    ax.bar(["num = 0\n(负例)", "num > 0\n(正例)"], [counts.get(0, 0), int(y_cls.sum())],
           color=["#8FA8C8", "#C44E52"])
    for i, v in enumerate([counts.get(0, 0), int(y_cls.sum())]):
        ax.text(i, v + 2, f"{v}（{v / len(num) * 100:.1f}%）", ha="center", fontsize=9)
    ax.set_ylabel("样本数")
    ax.set_ylim(0, max(counts.get(0, 0), int(y_cls.sum())) * 1.18)
    ax.set_title(f"图 D1b  二分类标签：正例比例 {y_cls.mean():.3f}", fontsize=9.5)
    fig.suptitle("图 D1  标签分布（n=303，Cleveland 子集）", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_data_label_dist.png")
    plt.close(fig)

    # ---- 图 D2：两个特征与标签的关系
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.5))
    ax = axes[0]
    data = [X[num == k, C.FEATURES.index("oldpeak")] for k in ks]
    bp = ax.boxplot([d[~np.isnan(d)] for d in data], tick_labels=[str(k) for k in ks],
                    patch_artist=True, widths=0.6)
    for patch, k in zip(bp["boxes"], ks):
        patch.set_facecolor("#C44E52" if k > 0 else "#8FA8C8")
        patch.set_alpha(0.75)
    ax.set_xlabel("num")
    ax.set_ylabel("oldpeak（运动诱发 ST 段压低）")
    ax.set_title("图 D2a  oldpeak 随 num 单调上升", fontsize=9.5)
    ax = axes[1]
    data = [X[num == k, C.FEATURES.index("thalach")] for k in ks]
    bp = ax.boxplot([d[~np.isnan(d)] for d in data], tick_labels=[str(k) for k in ks],
                    patch_artist=True, widths=0.6)
    for patch, k in zip(bp["boxes"], ks):
        patch.set_facecolor("#C44E52" if k > 0 else "#8FA8C8")
        patch.set_alpha(0.75)
    ax.set_xlabel("num")
    ax.set_ylabel("thalach（达到的最大心率）")
    ax.set_title("图 D2b  thalach 随 num 大体单调下降", fontsize=9.5)
    fig.suptitle("图 D2  两个连续特征与标签的关系：都不是“阶跃”，而是单调趋势", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_data_feature_vs_label.png")
    plt.close(fig)

    # 每个 num 档位下的旧指标均值（报告正文引用）
    means = {}
    for f in ["oldpeak", "thalach", "age", "chol", "trestbps"]:
        col = X[:, C.FEATURES.index(f)]
        means[f] = {int(k): float(np.nanmean(col[num == k])) for k in ks}

    out = {"counts": counts, "positive_rate": float(y_cls.mean()), "missing": missing,
           "stats": stats, "means_by_num": means,
           "n": int(len(num)), "n_missing_cells": int(np.isnan(X).sum())}
    C.save_json(res_dir / "explore.json", out)

    # ---- 表 D1：特征一览（量纲与取值范围的核对，报告第 2 节）
    discrete = {"sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"}
    rows = []
    for s in stats:
        kind = "离散（编码）" if s["feature"] in discrete else "连续"
        rng = f"{s['min']:.0f}–{s['max']:.0f}" if s["feature"] in discrete else \
            f"{s['min']:.1f}–{s['max']:.1f}"
        rows.append([s["feature"], kind, rng, f"{s['mean']:.2f}", f"{s['median']:.1f}",
                     s["missing"] if s["missing"] else "—"])
    rows.append(["num（标签）", "有序离散", f"{num.min():.0f}–{num.max():.0f}",
                 f"{num.mean():.2f}", f"{np.median(num):.1f}", "—"])
    tab = C.md_table(["特征", "类型", "取值范围", "均值", "中位数", "缺失"], rows,
                     align="llrrrr")
    md = ["### 表 D1  13 个特征与标签的量纲核对（n=303）\n", tab, ""]
    chol_s = stats[4]
    old_s = stats[9]
    md.append(C.interpret_line(
        f"连续特征的量纲相差近两个数量级：chol 取 {chol_s['min']:.0f}–{chol_s['max']:.0f}，"
        f"而 oldpeak 只在 {old_s['min']:.1f}–{old_s['max']:.1f} 之间，"
        f"这决定了 SVM / 岭回归必须标准化，否则惩罚项与核宽度都会被 chol 主导；"
        f"8 个离散特征以整数编码、且 cp/thal 的编码并不等距（thal 取 3/6/7），"
        f"线性模型会把它们当作有序数值使用，这是本报告所有线性模型共同的结构性假设。"))
    C.save_text(res_dir / "explore_table.md", "\n".join(md))
    return out


# ---------------------------------------------------------------- 复现核对
def reproduction_check(data_dir: Path, X, num, res_dir, n_folds: int = 5) -> dict:
    """按课程基线脚本的固定超参重跑一遍，逐项与基线数字比对（容差 0.01）。

    基线数字优先调用课程脚本 baselines.py --json 现场生成（保证同源）；
    若数据目录中没有该脚本，则退回到 results/course_baseline.json 中缓存的副本。
    """
    baseline = None
    script = data_dir / "baselines.py"
    if script.exists():
        try:
            proc = subprocess.run([sys.executable, str(script), "--json"],
                                  cwd=str(data_dir), capture_output=True, text=True,
                                  encoding="utf-8", timeout=300)
            # 输出前面是给人看的表格（其中也含有花括号，例如标签分布字典），
            # 因此从最后一行独立的 "{" 开始解析才是 JSON 部分。
            lines = proc.stdout.splitlines()
            start = max(i for i, ln in enumerate(lines) if ln.strip() == "{")
            baseline = json.loads("\n".join(lines[start:]))
            (res_dir / "course_baseline.json").write_text(
                json.dumps(baseline, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:  # 现场生成失败则回退
            print(f"  [warn] 调用 baselines.py 失败（{exc}），改用缓存副本")
    cache = res_dir / "course_baseline.json"
    if baseline is None and cache.exists():
        baseline = json.loads(cache.read_text(encoding="utf-8"))
    if baseline is None:
        print("  [warn] 缺少基线数字，跳过复现核对")
        return {}

    cv = C.load_splits(data_dir)
    y_cls = (num > 0).astype(int)
    y_reg = num.astype(float)
    mine = {}
    for name, factory, scale in CLASSIFIERS_BASELINE:
        m = C.run_classifier_cv(factory(), X, y_cls, cv, scale=scale)
        mine[f"cleveland/cls/{name}"] = {k: m[k] for k in C.CLS_METRICS}
    for name, factory, scale in REGRESSORS_BASELINE:
        m = C.run_regressor_cv(factory(), X, y_reg, cv, scale=scale)
        mine[f"cleveland/reg/{name}"] = {k: m[k] for k in ("r2", "mae", "rmse")}

    rows, max_abs = [], 0.0
    for key, ref in baseline.items():
        got = mine.get(key)
        if got is None:
            continue
        for metric, ref_v in ref.items():
            my_v = got.get(metric)
            if my_v is None:
                continue
            d = float(my_v) - float(ref_v)
            max_abs = max(max_abs, abs(d))
            rows.append({"key": key, "metric": metric, "baseline": float(ref_v),
                         "mine": float(my_v), "diff": d})
    out = {"rows": rows, "max_abs_diff": max_abs, "tol": 0.01,
           "n_items": len(rows), "passed": max_abs <= 0.01}
    C.save_json(res_dir / "reproduction.json", out)

    md = ["### 表 0  复现核对表（课程基线 vs 我的管线，固定超参、固定 5 折）\n"]
    display = []
    for r in rows:
        display.append([r["key"].replace("cleveland/", "").replace("cls/", "分类·")
                        .replace("reg/", "回归·"), r["metric"], r["baseline"], r["mine"],
                        r["diff"]])
    md.append(C.md_table(["方法", "指标", "基线", "我的", "差值"], display,
                         align="llrrr"))
    md.append("")
    md.append(C.interpret_line(
        f"{len(rows)} 项指标的最大绝对差值 {max_abs:.4f}，"
        f"{'全部落在 0.01 容差内' if max_abs <= 0.01 else '存在超出 0.01 的项'}；"
        f"说明我的预处理链（中位数填补→标准化→模型，全部包在 Pipeline 内）、"
        f"折划分与指标口径与课程基线一致，后续调参结果可以与基线直接对照。"))
    C.save_text(res_dir / "reproduction_table.md", "\n".join(md))

    print(f"  复现核对：{len(rows)} 项，最大差值 {max_abs:.4f}"
          f"（容差 0.01，{'通过' if max_abs <= 0.01 else '未通过'}）")
    return out


# ---------------------------------------------------------------- 主流程
def main(data_dir: str | None = None, quick: bool = False) -> dict:
    t0 = time.time()
    root = Path(__file__).resolve().parent
    fig_dir, res_dir = C.output_dirs(root)
    ddir = C.find_data_dir(data_dir)
    df, X, num = C.load_dataset(ddir)
    y_cls = (num > 0).astype(int)

    print("=" * 78)
    print("Assignment 4 · 医学数据的分类与回归（UCI Cleveland Heart Disease）")
    print(f"数据目录：{ddir}")
    print(f"样本 {len(num)} × 特征 {X.shape[1]}；正例比例 {y_cls.mean():.3f}；"
          f"缺失单元格 {int(np.isnan(X).sum())}")
    print("=" * 78)

    summary = {"data_dir": str(ddir)}
    print("\n[1/5] 数据探索 ...")
    summary["explore"] = explore_data(df, X, num, fig_dir, res_dir)

    print("\n[2/5] 复现核对（2.4 第一步）...")
    summary["reproduction"] = reproduction_check(ddir, X, num, res_dir)

    print("\n[3/5] Task A 分类 ...")
    import classify
    summary["classify"] = classify.main(str(ddir), verbose=False)
    print(f"  最优线性核 C={summary['classify']['final']['linear_best']['C']:g} "
          f"AUC={summary['classify']['final']['linear_best']['auc']:.3f}；"
          f"最优 RBF 核 C={summary['classify']['final']['rbf_best']['C']:g} "
          f"γ={summary['classify']['final']['rbf_best']['gamma']} "
          f"AUC={summary['classify']['final']['rbf_best']['auc']:.3f}")

    print("\n[4/5] Task B 回归 ...")
    import regress
    summary["regress"] = regress.main(str(ddir), verbose=False)
    print(f"  岭回归最优 α={summary['regress']['ridge_best']['alpha']:g} "
          f"R²={summary['regress']['ridge_best']['r2']:.3f}；"
          f"回归树最优深度={max(summary['regress']['depth_scan'], key=lambda r: r['r2'])['depth']} "
          f"R²={max(summary['regress']['depth_scan'], key=lambda r: r['r2'])['r2']:.3f}")

    if not quick:
        print("\n[5/5] 4.5 消融与对照实验 ...")
        import ablations
        summary["ablations"] = ablations.main(str(ddir), verbose=False)
        print("  四项消融 + 回归当分类器 + 特征重要性一致性 已完成")
    else:
        print("\n[5/5] 跳过消融（--quick）")

    # ---- 汇总全部表格
    parts = []
    for name, title in [("reproduction_table.md", "复现核对"),
                        ("classify_tables.md", "Task A 分类"),
                        ("regress_tables.md", "Task B 回归"),
                        ("ablations_tables.md", "消融与对照实验")]:
        p = res_dir / name
        if p.exists():
            parts.append(f"\n<!-- ==================== {title} ==================== -->\n")
            parts.append(p.read_text(encoding="utf-8"))
    if parts:
        C.save_text(res_dir / "all_tables.md", "\n".join(parts))
    C.save_json(res_dir / "summary.json", {
        "n": int(len(num)), "positive_rate": float(y_cls.mean()),
        "classify_final": {
            "linear": {k: summary["classify"]["final"]["linear_best"][k]
                       for k in ("C", "accuracy", "precision", "recall", "f1", "auc")},
            "rbf": {**{k: summary["classify"]["final"]["rbf_best"][k]
                       for k in ("C", "gamma", "accuracy", "precision", "recall", "f1", "auc")}},
            "naive": summary["classify"]["naive"],
        },
        "regress_final": {
            "ridge_best": {k: summary["regress"]["ridge_best"][k]
                           for k in ("alpha", "r2", "mae", "rmse")},
            "tree_baseline": {k: summary["regress"]["baseline"]["tree_d3"][k]
                              for k in ("r2", "mae", "rmse")},
            "tree_best": max(summary["regress"]["depth_scan"], key=lambda r: r["r2"]),
            "ccp_best": summary["regress"]["ccp"]["best"],
            "naive": summary["regress"]["naive"],
        },
        "reproduction_max_abs_diff": summary["reproduction"].get("max_abs_diff"),
        "elapsed_sec": None,
    })

    dt = time.time() - t0
    print("\n" + "=" * 78)
    print(f"全部完成，用时 {dt:.1f} 秒。")
    print(f"图：{fig_dir}")
    print(f"表与机读结果：{res_dir}（all_tables.md 为报告表格汇总）")
    print("=" * 78)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="一键复现 Assignment 4 的全部表格与图")
    ap.add_argument("--data-dir", default=None, help="assignment4-data 目录")
    ap.add_argument("--quick", action="store_true", help="只跑分类与回归两条主线")
    args = ap.parse_args()
    main(args.data_dir, args.quick)
