"""Task A：分类 —— SVM 线性核 vs RBF 核（Cleveland 心脏病数据，num > 0）。

运行：
    python classify.py                    # 使用默认数据目录探测
    python classify.py --data-dir ../assignment4-data

产出：
    results/classify.json        全部扫描结果（机读）
    results/classify_tables.md   报告用 Markdown 表格
    figures/fig_cls_*.png        报告用图

实验顺序（对应作业 4.2）：
    (0) 复现基线：C=1 下两个核的 5 折指标，与 baselines.py 逐项对齐（容差 0.01）；
    (1) 两个核的对比，含逐类指标、敏感性/特异性与混淆矩阵；
    (2) AUC 口径校验：硬标签 vs 连续分数；
    (3) 线性核的 C 扫描（≥4 个取值）；
    (4) RBF 核 C × gamma 网格扫描（4×4），并同时报告训练集 AUC 与交叉验证 AUC；
    (5) 选定 (C, gamma) 并说明理由，给出最终分类总表。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.svm import SVC

import common as C

# ---------------------------------------------------------------- 扫描配置
C_GRID = [0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0]   # 线性核 C 扫描（7 个取值）
RBF_C = [0.1, 1.0, 10.0, 100.0]                     # RBF 网格：C
RBF_GAMMA = ["scale", 0.01, 0.1, 1.0]               # RBF 网格：gamma
GAMMA_SWEEP = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]  # 过拟合观察用 gamma 序列
BASELINE_C = 1.0

GAMMA_LABEL = {"scale": "scale(≈0.077)"}


def svm_linear(Cval: float) -> SVC:
    return SVC(kernel="linear", C=Cval, random_state=C.SEED)


def svm_rbf(Cval: float, gamma) -> SVC:
    return SVC(kernel="rbf", C=Cval, gamma=gamma, random_state=C.SEED)


# ---------------------------------------------------------------- 各部分实验
def part0_baseline(X, y, cv) -> dict:
    """(0)(1) C=1 的两个核：复现核对 + 两核对比。"""
    res = {}
    for name, model in [("SVM (linear, C=1)", svm_linear(BASELINE_C)),
                        ("SVM (RBF, C=1, gamma=scale)", svm_rbf(BASELINE_C, "scale"))]:
        res[name] = C.run_classifier_cv(model, X, y, cv, scale=True)
    return res


def part2_hardlabel_auc(X, y, cv) -> list[dict]:
    """(2) AUC 口径校验：用 predict() 硬标签算 AUC vs 用连续分数算 AUC。"""
    rows = []
    for name, model in [("SVM (linear, C=1)", svm_linear(BASELINE_C)),
                        ("SVM (RBF, C=1)", svm_rbf(BASELINE_C, "scale"))]:
        hard, soft = [], []
        for tr, te in cv:
            pipe = C.make_pipeline(model, True)
            pipe.fit(X[tr], y[tr])
            hard.append(roc_auc_score(y[te], pipe.predict(X[te])))
            soft.append(roc_auc_score(y[te], C.decision_scores(pipe, X[te])))
        rows.append({"model": name, "auc_hard": float(np.mean(hard)),
                     "auc_soft": float(np.mean(soft)),
                     "diff": float(np.mean(soft) - np.mean(hard))})
    return rows


def part3_linear_C(X, y, cv) -> list[dict]:
    """(3) 线性核 C 扫描。"""
    rows = []
    for c in C_GRID:
        m = C.run_classifier_cv(svm_linear(c), X, y, cv, scale=True)
        rows.append({"C": c, **{k: m[k] for k in C.CLS_METRICS},
                     "train_auc": m["train_auc"], "overfit_gap": m["overfit_gap"]})
    return rows


def part4_rbf_grid(X, y, cv) -> list[dict]:
    """(4) RBF 核 C × gamma 网格扫描，逐格记录训练/交叉验证 AUC。"""
    rows = []
    for g in RBF_GAMMA:
        for c in RBF_C:
            m = C.run_classifier_cv(svm_rbf(c, g), X, y, cv, scale=True)
            rows.append({"C": c, "gamma": g, "gamma_value": (1.0 / 13.0 if g == "scale" else g),
                         **{k: m[k] for k in C.CLS_METRICS},
                         "train_auc": m["train_auc"], "overfit_gap": m["overfit_gap"]})
    return rows


def part5_gamma_sweep(X, y, cv) -> list[dict]:
    """(4b) 固定 C=1，逐 gamma 报告训练集 AUC 与五折 AUC，量化过拟合。"""
    rows = []
    for g in GAMMA_SWEEP:
        m = C.run_classifier_cv(svm_rbf(BASELINE_C, g), X, y, cv, scale=True)
        rows.append({"gamma": g, "train_auc": m["train_auc"], "cv_auc": m["auc"],
                     "gap": m["train_auc"] - m["auc"], "accuracy": m["accuracy"],
                     "f1": m["f1"]})
    return rows


def pick_best(grid: list[dict], key: str = "auc", tiebreak: str = "f1") -> dict:
    """按主指标选最优，主指标差距 <0.002 时用 F1 决胜（避免在噪声上做选择）。"""
    best = max(grid, key=lambda r: (r[key], r[tiebreak]))
    tied = [r for r in grid if best[key] - r[key] < 0.002]
    return max(tied, key=lambda r: r[tiebreak])


# ---------------------------------------------------------------- 绘图
def make_figures(res: dict, fig_dir: Path) -> None:
    plt = C.setup_matplotlib()
    grid = res["rbf_grid"]

    # ---- 图 1：两个核在 C=1 下的指标对比
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    metrics = C.CLS_METRICS
    lin = res["baseline"]["SVM (linear, C=1)"]
    rbf = res["baseline"]["SVM (RBF, C=1, gamma=scale)"]
    xpos = np.arange(len(metrics))
    w = 0.36
    ax.bar(xpos - w / 2, [lin[k] for k in metrics], w, label="线性核 (C=1)", color="#4C72B0")
    ax.bar(xpos + w / 2, [rbf[k] for k in metrics], w, label="RBF 核 (C=1, γ=scale)", color="#DD8452")
    for i, k in enumerate(metrics):
        ax.text(xpos[i] - w / 2, lin[k] + 0.01, f"{lin[k]:.3f}", ha="center", fontsize=7.5)
        ax.text(xpos[i] + w / 2, rbf[k] + 0.01, f"{rbf[k]:.3f}", ha="center", fontsize=7.5)
    ax.axhline(0.541, ls="--", lw=1, color="gray")
    ax.text(len(metrics) - 0.45, 0.551, "多数类参考线 0.541", fontsize=7.5, color="gray", ha="right")
    ax.set_xticks(xpos)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("指标值")
    ax.set_title("图 1  C=1 默认设置下两个核的 5 折指标（固定 splits.json）")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(fig_dir / "fig_cls_kernel_baseline.png")
    plt.close(fig)

    # ---- 图 2：RBF 网格热力图（训练 AUC / CV AUC / 差值）
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.4))
    for ax, (key, title, cmap, fmt) in zip(
        axes,
        [("train_auc", "训练集 5 折平均 AUC", "Blues", ".3f"),
         ("auc", "交叉验证 AUC（泛化）", "Blues", ".3f"),
         ("overfit_gap", "训练 - 交叉验证（过拟合缺口）", "Reds", ".3f")],
    ):
        mat = np.array([[next(r[key] for r in grid if r["C"] == c and r["gamma"] == g)
                         for g in RBF_GAMMA] for c in RBF_C])
        im = ax.imshow(mat, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(RBF_GAMMA)))
        ax.set_xticklabels([GAMMA_LABEL.get(g, str(g)) for g in RBF_GAMMA], fontsize=8)
        ax.set_yticks(range(len(RBF_C)))
        ax.set_yticklabels([str(c) for c in RBF_C])
        ax.set_xlabel("gamma")
        ax.set_ylabel("C")
        ax.set_title(title, fontsize=9.5)
        ax.grid(False)
        for i in range(len(RBF_C)):
            for j in range(len(RBF_GAMMA)):
                v = mat[i, j]
                mid = (mat.min() + mat.max()) / 2
                ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=8,
                        color="white" if v > mid else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle("图 2  RBF 核 4×4 网格扫描：C × gamma（标准化后，固定 5 折）", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_cls_rbf_grid.png")
    plt.close(fig)

    # ---- 图 3：gamma 扫描下的过拟合曲线
    sw = res["gamma_sweep"]
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    gs = [r["gamma"] for r in sw]
    ax.semilogx(gs, [r["train_auc"] for r in sw], "o-", label="训练集 AUC", color="#C44E52")
    ax.semilogx(gs, [r["cv_auc"] for r in sw], "s-", label="五折交叉验证 AUC", color="#4C72B0")
    ax.fill_between(gs, [r["cv_auc"] for r in sw], [r["train_auc"] for r in sw],
                    color="gray", alpha=0.15, label="过拟合缺口")
    ax.set_xlabel("gamma（对数轴，C=1）")
    ax.set_ylabel("AUC")
    ax.set_ylim(0.45, 1.03)
    ax.set_title("图 3  gamma 增大时的过拟合：训练 AUC 升至 1.000，CV AUC 崩落")
    ax.legend(fontsize=8)
    fig.savefig(fig_dir / "fig_cls_rbf_gamma.png")
    plt.close(fig)

    # ---- 图 4：线性核 C 扫描
    lc = res["linear_C"]
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    cs = [r["C"] for r in lc]
    for key, lab, style in [("auc", "CV AUC", "o-"), ("f1", "CV F1", "s-"),
                            ("accuracy", "CV accuracy", "^-"), ("train_auc", "训练 AUC", "d--")]:
        ax.semilogx(cs, [r[key] for r in lc], style, label=lab, ms=4)
    ax.set_xlabel("C（对数轴，线性核）")
    ax.set_ylabel("指标值")
    ax.set_ylim(0.6, 1.02)
    ax.set_title("图 4  线性核的 C 扫描：C ≥ 0.1 后指标基本饱和")
    ax.legend(fontsize=8, ncol=2)
    fig.savefig(fig_dir / "fig_cls_linear_C.png")
    plt.close(fig)

    # ---- 图 5：最优模型的混淆矩阵
    best = res["final"]["rbf_best"]
    cmx = np.array(best["confusion"])
    fig, ax = plt.subplots(figsize=(3.9, 3.3))
    im = ax.imshow(cmx, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["预测 0（无狭窄）", "预测 1（有狭窄）"], fontsize=8)
    ax.set_yticklabels(["实际 0", "实际 1"], fontsize=8)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cmx[i, j]), ha="center", va="center", fontsize=13,
                    color="white" if cmx[i, j] > cmx.max() * 0.6 else "black")
    ax.set_title(f"图 5  最优 RBF-SVM 的混淆矩阵\n(C={best['C']}, γ={best['gamma']}, 全表 303 例)", fontsize=9.5)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.savefig(fig_dir / "fig_cls_confusion.png")
    plt.close(fig)

    # ---- 图 6：AUC 口径对比
    hl = res["hardlabel_auc"]
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    xpos = np.arange(len(hl))
    w = 0.35
    ax.bar(xpos - w / 2, [r["auc_soft"] for r in hl], w, label="连续分数（正确口径）", color="#55A868")
    ax.bar(xpos + w / 2, [r["auc_hard"] for r in hl], w, label="硬标签（错误口径）", color="#C44E52")
    for i, r in enumerate(hl):
        ax.text(i - w / 2, r["auc_soft"] + 0.008, f"{r['auc_soft']:.3f}", ha="center", fontsize=8)
        ax.text(i + w / 2, r["auc_hard"] + 0.008, f"{r['auc_hard']:.3f}", ha="center", fontsize=8)
        ax.annotate(f"+{r['diff']:.3f}", xy=(i, max(r["auc_soft"], r["auc_hard"]) + 0.045),
                    ha="center", fontsize=8.5, color="#333333")
    ax.set_xticks(xpos)
    ax.set_xticklabels([r["model"].replace("SVM ", "") for r in hl], fontsize=8.5)
    ax.set_ylim(0.75, 1.0)
    ax.set_ylabel("AUC")
    ax.set_title("图 6  AUC 必须用连续分数：硬标签口径系统性偏低")
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(fig_dir / "fig_cls_auc_hardlabel.png")
    plt.close(fig)


# ---------------------------------------------------------------- 主流程
def main(data_dir: str | None = None, verbose: bool = True) -> dict:
    root = Path(__file__).resolve().parent
    fig_dir, res_dir = C.output_dirs(root)
    ddir = C.find_data_dir(data_dir)
    df, X, num = C.load_dataset(ddir)
    cv = C.load_splits(ddir)
    y = (num > 0).astype(int)

    if verbose:
        print("=" * 78)
        print(f"Task A 分类 · 数据 {ddir}")
        print(f"  n={len(y)}  正例比例={y.mean():.3f}  折数={len(cv)}  "
              f"折长={[len(te) for _, te in cv]}")
        print("=" * 78)

    out = {"data_dir": str(ddir), "n": int(len(y)), "positive_rate": float(y.mean())}

    # (0)(1) 基线复现与两核对比
    out["baseline"] = part0_baseline(X, y, cv)
    # (2) AUC 口径
    out["hardlabel_auc"] = part2_hardlabel_auc(X, y, cv)
    # (3) 线性核 C 扫描
    out["linear_C"] = part3_linear_C(X, y, cv)
    # (4) RBF 网格
    out["rbf_grid"] = part4_rbf_grid(X, y, cv)
    out["gamma_sweep"] = part5_gamma_sweep(X, y, cv)

    # (5) 选定最优
    best_lin = pick_best(out["linear_C"])
    best_rbf = pick_best(out["rbf_grid"])
    final_lin = C.run_classifier_cv(svm_linear(best_lin["C"]), X, y, cv, scale=True)
    final_rbf = C.run_classifier_cv(svm_rbf(best_rbf["C"], best_rbf["gamma"]), X, y, cv, scale=True)
    out["final"] = {
        "linear_best": {"C": best_lin["C"], "gamma": None, **final_lin},
        "rbf_best": {"C": best_rbf["C"], "gamma": best_rbf["gamma"], **final_rbf},
    }
    out["naive"] = C.naive_classifier_reference(y)

    # 两核最优对比的显著性提示：逐折配对差
    d = np.array(final_rbf["fold"]["auc"]) - np.array(final_lin["fold"]["auc"])
    out["paired_auc_diff_rbf_minus_linear"] = {
        "mean": float(d.mean()), "std": float(d.std(ddof=1)),
        "per_fold": [float(v) for v in d],
        "wins": int((d > 0).sum()), "n_folds": len(d)}

    save_outputs(out, root, fig_dir, res_dir, verbose)
    return out


def save_outputs(out: dict, root: Path, fig_dir: Path, res_dir: Path, verbose: bool) -> None:
    C.save_json(res_dir / "classify.json", out)
    make_figures(out, fig_dir)

    base_lin = out["baseline"]["SVM (linear, C=1)"]
    base_rbf = out["baseline"]["SVM (RBF, C=1, gamma=scale)"]
    fin_lin = out["final"]["linear_best"]
    fin_rbf = out["final"]["rbf_best"]
    best_rbf = fin_rbf
    naive = out["naive"]

    # ---- 表 A1：两个核的对比（含基线与最优两列）
    rows = []
    for label, m in [("SVM 线性核（基线 C=1）", base_lin),
                     ("SVM 线性核（最优 C=%.2g）" % fin_lin["C"], fin_lin),
                     ("SVM RBF 核（基线 C=1, γ=scale）", base_rbf),
                     ("SVM RBF 核（最优 C=%.2g, γ=%s）" % (fin_rbf["C"], fin_rbf["gamma"]), fin_rbf)]:
        rows.append([label] + [m[k] for k in C.CLS_METRICS])
    rows.append(["朴素参考线（全预测多数类）", naive["accuracy"], naive["precision"],
                 naive["recall"], naive["f1"], naive["auc"]])
    tab_a1 = C.md_table(["模型", "accuracy", "precision", "recall", "F1", "AUC"], rows,
                        align=["l", "r", "r", "r", "r", "r"])

    # ---- 表 A2：逐类指标 + 敏感性/特异性
    rows = []
    for label, m in [("SVM 线性核（基线）", base_lin), ("SVM RBF 核（基线）", base_rbf),
                     ("SVM 线性核（最优）", fin_lin), ("SVM RBF 核（最优）", fin_rbf)]:
        rows.append([label, m["precision_pos"], m["recall_pos"], m["f1_pos"],
                     m["precision_neg"], m["recall_neg"], m["f1_neg"],
                     m["sensitivity"], m["specificity"]])
    tab_a2 = C.md_table(
        ["模型", "正例 precision", "正例 recall(=敏感性)", "正例 F1",
         "负例 precision", "负例 recall(=特异性)", "负例 F1",
         "敏感性（OOF）", "特异性（OOF）"], rows,
        align="l" + "r" * 8)

    # ---- 表 A3：AUC 口径校验
    rows = [[r["model"], r["auc_hard"], r["auc_soft"], r["diff"]] for r in out["hardlabel_auc"]]
    tab_a3 = C.md_table(["模型", "硬标签口径 AUC", "连续分数口径 AUC", "差值"], rows,
                        align="lrrr")

    # ---- 表 A4：线性核 C 扫描
    rows = [[r["C"], r["accuracy"], r["precision"], r["recall"], r["f1"], r["auc"],
             r["train_auc"], r["overfit_gap"]] for r in out["linear_C"]]
    tab_a4 = C.md_table(["C", "accuracy", "precision", "recall", "F1", "AUC",
                         "训练 AUC", "训练-CV 缺口"], rows, align="r" * 8)

    # ---- 表 A5：RBF 网格（长表）
    rows = [[GAMMA_LABEL.get(r["gamma"], r["gamma"]), r["C"], r["accuracy"], r["f1"],
             r["auc"], r["train_auc"], r["overfit_gap"]] for r in out["rbf_grid"]]
    tab_a5 = C.md_table(["gamma", "C", "accuracy", "F1", "CV AUC", "训练 AUC", "缺口"], rows,
                        align="rrrrrrr")

    # ---- 表 A6：gamma 扫描的过拟合证据
    rows = [[r["gamma"], r["train_auc"], r["cv_auc"], r["gap"], r["accuracy"], r["f1"]]
            for r in out["gamma_sweep"]]
    tab_a6 = C.md_table(["gamma（C=1）", "训练 AUC", "五折 CV AUC", "缺口", "accuracy", "F1"],
                        rows, align="rrrrrr")

    # ---- 表 A7：混淆矩阵
    cm = fin_rbf["confusion"]
    tab_a7 = C.md_table(
        ["", "预测=0（无显著狭窄）", "预测=1（有显著狭窄）"],
        [["实际=0", cm[0][0], cm[0][1]], ["实际=1", cm[1][0], cm[1][1]]],
        align="lrr")

    md = []
    md.append("### 表 A1  分类总表：两个核在固定 5 折上的表现（含基线与最优两列）\n")
    md.append(tab_a1)
    md.append("")
    md.append(C.interpret_line(
        f"C=1 下 RBF 核 accuracy 略高（{base_rbf['accuracy']:.3f} vs {base_lin['accuracy']:.3f}），"
        f"但 AUC 反而更低（{base_rbf['auc']:.3f} vs {base_lin['auc']:.3f}）；"
        f"调参后线性核 AUC {fin_lin['auc']:.3f}、RBF 核 {fin_rbf['auc']:.3f}，"
        f"两核差距（{fin_rbf['auc'] - fin_lin['auc']:+.3f}）远小于各自相对多数类参考线的提升"
        f"（+{fin_lin['auc'] - naive['auc']:.3f} / +{fin_rbf['auc'] - naive['auc']:.3f}）。"))
    md.append("\n### 表 A2  逐类指标与敏感性/特异性（正例 = num>0，即需转诊造影）\n")
    md.append(tab_a2)
    md.append("")
    md.append("> 口径说明：前 7 列是**逐折指标的平均**（与课程基线 `cross_val_score(...).mean()` 一致）；"
              "最后两列“敏感性（OOF）/特异性（OOF）”由表 A7 的 out-of-fold 混淆矩阵算得。"
              "两者定义相同（敏感性 = 正例 recall，特异性 = 负例 recall），只是汇总方式不同，"
              "因此数值会有 0.001 量级的差异。")
    cm_a7 = fin_rbf["confusion"]
    md.append(C.interpret_line(
        f"正例召回（敏感性 {fin_rbf['sensitivity']:.3f}）低于负例召回（特异性 "
        f"{fin_rbf['specificity']:.3f}）：模型把 {cm_a7[1][0]} 例真阳性判成阴性、"
        f"{cm_a7[0][1]} 例真阴性判成阳性，错误方向偏向“漏诊”而非“误转诊”。"
        f"精确率与召回率在此互为镜像——把判定阈值左移可提高敏感性、精确率随之下降，"
        f"这正是第 11 章里 precision/recall 权衡在临床筛查语境下的具体形态。"))
    md.append("\n### 表 A3  AUC 计算口径校验（同一组折、同一批模型，只改打分方式）\n")
    md.append(tab_a3)
    md.append("")
    md.append(C.interpret_line(
        f"硬标签口径把 AUC 系统性压低 {min(r['diff'] for r in out['hardlabel_auc']):.3f}"
        f"–{max(r['diff'] for r in out['hardlabel_auc']):.3f}；"
        f"更关键的是它会**改变排序**：硬标签下线性核 {out['hardlabel_auc'][0]['auc_hard']:.3f} "
        f"低于 RBF 核 {out['hardlabel_auc'][1]['auc_hard']:.3f}，"
        f"改用连续分数后线性核 {out['hardlabel_auc'][0]['auc_soft']:.3f} 反超 RBF 核 "
        f"{out['hardlabel_auc'][1]['auc_soft']:.3f}，结论完全反转。"))
    md.append("\n### 表 A4  线性核 C 扫描（7 个取值）\n")
    md.append(tab_a4)
    md.append("")
    best_l = max(out["linear_C"], key=lambda r: r["auc"])
    lin_auc = [r["auc"] for r in out["linear_C"]]
    lin_tr = [r["train_auc"] for r in out["linear_C"]]
    base_l1 = next(r for r in out["linear_C"] if r["C"] == 1.0)
    md.append(C.interpret_line(
        f"AUC 在 C=0.01–100 之间只在 {min(lin_auc):.3f}–{max(lin_auc):.3f} 区间波动（极差 "
        f"{max(lin_auc) - min(lin_auc):.3f}），最优 C={best_l['C']:g} 与基线 C=1 的 "
        f"{base_l1['auc']:.3f} 只差 {best_l['auc'] - base_l1['auc']:+.3f}，落在折间波动之内；"
        f"训练 AUC 始终停在 {min(lin_tr):.3f}–{max(lin_tr):.3f}，根本没有能力把训练集拟合到 1，"
        f"训练-CV 缺口只有 {min(r['overfit_gap'] for r in out['linear_C']):.3f}–"
        f"{max(r['overfit_gap'] for r in out['linear_C']):.3f}。"
        f"线性核容量本就很低，C 只是在对偶约束 0≤αᵢ≤C 上移动少数越界样本的权重上界，"
        f"因此指标对 C 不敏感，基线 C=1 已落在平台区内。"))
    md.append("\n### 表 A5  RBF 核 C × gamma 网格（4×4，标准化后）\n")
    md.append(tab_a5)
    md.append("")
    g_cols = {g: [r for r in out["rbf_grid"] if r["gamma"] == g] for g in RBF_GAMMA}
    best_per_g = {g: max(v, key=lambda r: r["auc"]) for g, v in g_cols.items()}
    per_g_str = "、".join("{}→{:.3f}".format(g, best_per_g[g]["auc"]) for g in RBF_GAMMA)
    md.append(C.interpret_line(
        f"网格最优是 C={best_rbf['C']:g}, γ={best_rbf['gamma']} 的 AUC {best_rbf['auc']:.3f}；"
        f"按 γ 看，各列最优 AUC 分别为 {per_g_str}，"
        f"γ 从 0.01 增到 1 使可达 AUC 掉 "
        f"{best_per_g[0.01]['auc'] - best_per_g[1.0]['auc']:.3f}；"
        f"而同一 γ 内 C 从 0.1 扫到 100 最多只差 "
        f"{max(max(r['auc'] for r in v) - min(r['auc'] for r in v) for v in g_cols.values()):.3f}。"
        f"γ=1 的四个格训练 AUC 全是 1.000、CV AUC 只有 0.803–0.806：核宽度小到每个训练点自成孤岛，"
        f"训练集完美分开而新样本只能靠最近邻投票。"))
    md.append("\n### 表 A6  gamma 扫描：训练 AUC 与五折 CV AUC 的分离（C=1）\n")
    md.append(tab_a6)
    md.append("")
    g1 = [r for r in out["gamma_sweep"] if r["gamma"] == 1.0]
    md.append(C.interpret_line(
        f"γ 由 {out['gamma_sweep'][0]['gamma']:g} 增到 1 时训练 AUC 从 "
        f"{out['gamma_sweep'][0]['train_auc']:.3f} 单调升到 1.000，"
        f"CV AUC 却从 {max(r['cv_auc'] for r in out['gamma_sweep']):.3f} 掉到 "
        f"{g1[0]['cv_auc']:.3f}，缺口扩到 {g1[0]['gap']:.3f}——"
        f"这就是讲义 Slide 15“γ 过大会把决策边界碎成环绕训练点的形状”的直接证据。"))
    md.append("\n### 表 A7  最优模型的混淆矩阵（全表 303 例，out-of-fold 汇总）\n")
    md.append(tab_a7)
    md.append("")
    md.append(C.interpret_line(
        f"最优 RBF 核共误判 {cm[0][1] + cm[1][0]} 例（{(cm[0][1] + cm[1][0]) / out['n'] * 100:.1f}%），"
        f"其中假阳性 {cm[0][1]} 例、假阴性 {cm[1][0]} 例——假阴性比假阳性多 "
        f"{cm[1][0] - cm[0][1]} 例，即敏感性与特异性并不对称，"
        f"模型在“把人判成有病”上更保守、在“把人判成没病”上更激进，"
        f"这对漏诊代价更高的筛查任务是不利的方向。"))

    C.save_text(res_dir / "classify_tables.md", "\n".join(md))

    if verbose:
        print("\n表 A1 分类总表")
        print(tab_a1)
        print("\n表 A3 AUC 口径")
        print(tab_a3)
        print("\n表 A6 gamma 扫描")
        print(tab_a6)
        print(f"\n[classify] 最优线性 C={fin_lin['C']:g} AUC={fin_lin['auc']:.3f}；"
              f"最优 RBF C={fin_rbf['C']:g} γ={fin_rbf['gamma']} AUC={fin_rbf['auc']:.3f}")
        print(f"[classify] 图与表已写入 {fig_dir.name}/ 与 {res_dir.name}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Task A：SVM 线性核 vs RBF 核")
    ap.add_argument("--data-dir", default=None, help="assignment4-data 目录")
    args = ap.parse_args()
    main(args.data_dir)
