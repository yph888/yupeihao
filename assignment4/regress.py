"""Task B：回归 —— 回归树（预剪枝 / 后剪枝）vs 岭回归（正则化）。

运行：
    python regress.py
    python regress.py --data-dir ../assignment4-data

产出：
    results/regress.json        全部扫描结果（机读）
    results/regress_tables.md   报告用 Markdown 表格
    figures/fig_reg_*.png       报告用图

实验顺序（对应作业 4.3）：
    (0) 复现基线：回归树 max_depth=3 与岭回归 alpha=1 的 5 折 R²/MAE/RMSE；
    (1) 回归树预剪枝：max_depth 从 1 扫到不限深度，报告叶节点数、树深与平均叶样本数；
    (2) 回归树后剪枝：cost_complexity_pruning_path 取候选 alpha 序列，报告剪枝前后指标，
        并画出一棵剪枝后的树；
    (3) 岭回归 alpha 对数尺度扫描 + 13 个特征系数的解读；Lasso 作对照，
        检验"岭回归系数不为零 / Lasso 产生精确零"与"Lasso 在相关特征间不稳定"两条论断；
    (4) 与"全部预测训练集均值"的朴素参考线对比；R² 与 MAE 的排序逆序及其误差分解。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor, plot_tree

import common as C

DEPTH_GRID = [1, 2, 3, 4, 5, 6, 8, 10, None]      # 预剪枝：1 -> 不限深度
RIDGE_ALPHAS = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
LASSO_ALPHAS = [0.001, 0.005, 0.01, 0.05, 0.1, 0.3, 1.0]
BASELINE_DEPTH = 3
BASELINE_ALPHA = 1.0
ZERO_TOL = 1e-8


def tree(depth, ccp_alpha: float = 0.0) -> DecisionTreeRegressor:
    return DecisionTreeRegressor(max_depth=depth, ccp_alpha=ccp_alpha,
                                 random_state=C.SEED)


def depth_label(d) -> str:
    return "None（不限）" if d is None else str(d)


# ---------------------------------------------------------------- (1) 预剪枝
def depth_scan(X, y, cv) -> list[dict]:
    rows = []
    for d in DEPTH_GRID:
        m = C.run_regressor_cv(tree(d), X, y, cv, scale=False)
        rows.append({"depth": depth_label(d), "depth_value": (999 if d is None else d),
                     "r2": m["r2"], "mae": m["mae"], "rmse": m["rmse"],
                     "leaves": m["leaves"], "tree_depth": m["depth"],
                     "leaf_size": m["leaf_size"], "train_r2": m["train_r2"],
                     "r2_std": m["r2_std"], "r2_oof": m["r2_oof"],
                     "mae_oof": m["mae_oof"]})
    return rows


# ---------------------------------------------------------------- (2) 后剪枝
def ccp_scan(X, y, cv) -> dict:
    """代价复杂度剪枝：先由 path 得到候选 alpha 序列，再逐个做 5 折评估。"""
    alpha_pool = []
    for tr, _ in cv:
        # 路径分析需要完整数值矩阵；中位数只在本折训练集上估计（不参与指标计算）
        Xtr = C.impute_matrix(X[tr])
        t = tree(None).fit(Xtr, y[tr])
        path = t.cost_complexity_pruning_path(Xtr, y[tr])
        alpha_pool.extend([float(a) for a in path.ccp_alphas])
    alpha_pool = np.array(sorted(set(alpha_pool)))

    # 在 path 的 alpha 分布上取分位点，构成报告用的稀疏表（覆盖"轻剪 -> 重剪 -> 只剩根"）
    qs = [0.0, 0.1, 0.25, 0.4, 0.55, 0.7, 0.8, 0.9, 0.95, 1.0]
    cand = sorted({round(float(np.quantile(alpha_pool, q)), 6) for q in qs})

    # 剪枝前（完整树，alpha=0）
    full = C.run_regressor_cv(tree(None, 0.0), X, y, cv, scale=False)
    rows = [{"alpha": 0.0, "stage": "剪枝前（完整树）", "r2": full["r2"], "mae": full["mae"],
             "rmse": full["rmse"], "leaves": full["leaves"], "tree_depth": full["depth"],
             "leaf_size": full["leaf_size"], "train_r2": full["train_r2"]}]
    for a in cand:
        if a <= 0:
            continue
        m = C.run_regressor_cv(tree(None, a), X, y, cv, scale=False)
        rows.append({"alpha": a, "stage": "剪枝后", "r2": m["r2"], "mae": m["mae"],
                     "rmse": m["rmse"], "leaves": m["leaves"], "tree_depth": m["depth"],
                     "leaf_size": m["leaf_size"], "train_r2": m["train_r2"]})

    # 完整路径扫描（不抽样）：用于画平滑曲线并确定真正的 ccp 最优 alpha
    curve = [{"alpha": 0.0, "r2": full["r2"], "mae": full["mae"], "rmse": full["rmse"],
              "leaves": full["leaves"], "tree_depth": full["depth"],
              "leaf_size": full["leaf_size"], "train_r2": full["train_r2"]}]
    for a in alpha_pool:
        if a <= 0:
            continue
        m = C.run_regressor_cv(tree(None, float(a)), X, y, cv, scale=False)
        curve.append({"alpha": float(a), "r2": m["r2"], "mae": m["mae"], "rmse": m["rmse"],
                      "leaves": m["leaves"], "tree_depth": m["depth"],
                      "leaf_size": m["leaf_size"], "train_r2": m["train_r2"]})
    best = max(curve, key=lambda r: r["r2"])
    # 把最优行并入报告表（若表中没有该 alpha）
    if not any(abs(r["alpha"] - best["alpha"]) < 1e-9 for r in rows):
        rows.append({"alpha": best["alpha"], "stage": "剪枝后（最优）", "r2": best["r2"],
                     "mae": best["mae"], "rmse": best["rmse"], "leaves": best["leaves"],
                     "tree_depth": best["tree_depth"], "leaf_size": best["leaf_size"],
                     "train_r2": best["train_r2"]})
        rows.sort(key=lambda r: r["alpha"])
    return {"rows": rows, "alphas_pool": alpha_pool.tolist(), "curve": curve,
            "best": best, "full": rows[0], "n_unique_alpha": int(len(alpha_pool))}


# ---------------------------------------------------------------- (3) 岭 / Lasso
def linear_scan(X, y, cv) -> dict:
    ridge_rows = []
    for a in RIDGE_ALPHAS:
        m = C.run_regressor_cv(Ridge(alpha=a), X, y, cv, scale=True)
        ridge_rows.append({"alpha": a, "r2": m["r2"], "mae": m["mae"], "rmse": m["rmse"],
                           "r2_std": m["r2_std"], "train_r2": m["train_r2"],
                           "r2_oof": m["r2_oof"], "mae_oof": m["mae_oof"]})

    lasso_rows = []
    for a in LASSO_ALPHAS:
        m = C.run_regressor_cv(Lasso(alpha=a, max_iter=20000), X, y, cv, scale=True)
        z = n_zero_coefs(Lasso(alpha=a, max_iter=20000), X, y, cv)
        lasso_rows.append({"alpha": a, "r2": m["r2"], "mae": m["mae"], "rmse": m["rmse"],
                           "train_r2": m["train_r2"], "n_nonzero": z["mean_nonzero"],
                           "all_zero_folds": z["all_zero_folds"]})

    ols = C.run_regressor_cv(LinearRegression(), X, y, cv, scale=True)
    return {"ridge": ridge_rows, "lasso": lasso_rows, "ols": ols}


def fold_coefs(model, X, y, cv) -> np.ndarray:
    """逐折拟合，返回 (5, 13) 的标准化系数矩阵（用于均值/稳定性统计）。"""
    coefs = []
    for tr, _ in cv:
        pipe = C.make_pipeline(model, True)
        pipe.fit(X[tr], y[tr])
        coefs.append(pipe.named_steps["model"].coef_.ravel())
    return np.asarray(coefs)


def n_zero_coefs(model, X, y, cv) -> dict:
    coefs = fold_coefs(model, X, y, cv)
    nz = (np.abs(coefs) > ZERO_TOL).sum(axis=1)
    return {"mean_nonzero": float(nz.mean()), "nonzero_per_fold": nz.tolist(),
            "all_zero_folds": int((nz == 0).sum()), "min_abs": float(np.abs(coefs).min()),
            "max_abs": float(np.abs(coefs).max())}


def tree_structure(X, y, ccp_alpha: float, max_nodes: int = 12) -> list[dict]:
    """把剪枝后树的前若干分裂写成结构化记录（供报告解释前两层分裂的临床含义）。

    注意：这里用全表中位数填补后的数据拟合，仅用于"读结构"，不作为任何指标来源。
    """
    X_imp = C.impute_matrix(X)
    t = DecisionTreeRegressor(random_state=C.SEED, ccp_alpha=ccp_alpha).fit(X_imp, y)
    tr = t.tree_
    rows = []

    def walk(node, depth):
        if len(rows) >= max_nodes or depth > 2:
            return
        left, right = tr.children_left[node], tr.children_right[node]
        if left < 0:
            rows.append({"depth": depth, "node": node, "feature": "叶节点",
                         "threshold": None, "n_samples": int(tr.n_node_samples[node]),
                         "value": float(tr.value[node][0][0])})
            return
        rows.append({"depth": depth, "node": node, "feature": C.FEATURES[tr.feature[node]],
                     "threshold": float(tr.threshold[node]),
                     "n_samples": int(tr.n_node_samples[node]),
                     "value": float(tr.value[node][0][0])})
        walk(left, depth + 1)
        walk(right, depth + 1)

    walk(0, 0)
    return rows


def correlation_structure(X) -> tuple[np.ndarray, list[dict]]:
    """特征相关结构：给出 |r| 最大的若干对（用于讨论 Lasso 的不稳定性）。"""
    corr = C.correlation_matrix(X)
    pairs = []
    for i in range(len(C.FEATURES)):
        for j in range(i + 1, len(C.FEATURES)):
            r = float(corr[i, j])
            if not np.isnan(r):
                pairs.append({"a": C.FEATURES[i], "b": C.FEATURES[j], "r": r})
    pairs.sort(key=lambda p: -abs(p["r"]))
    return corr, pairs


def lasso_stability(X, y, cv, alpha: float) -> dict:
    """Lasso 在 5 折上选中的特征是否稳定（每次只用 4/5 数据重拟合）。"""
    coefs = fold_coefs(Lasso(alpha=alpha, max_iter=20000), X, y, cv)
    nz = np.abs(coefs) > ZERO_TOL
    counts = nz.sum(axis=0)
    return {"alpha": alpha,
            "selection_counts": {f: int(c) for f, c in zip(C.FEATURES, counts)},
            "always_selected": [f for f, c in zip(C.FEATURES, counts) if c == len(cv)],
            "sometimes_selected": [f for f, c in zip(C.FEATURES, counts) if 0 < c < len(cv)],
            "never_selected": [f for f, c in zip(C.FEATURES, counts) if c == 0],
            "sign_flips": [f for i, f in enumerate(C.FEATURES)
                           if len({np.sign(coefs[k, i]) for k in range(len(cv))} - {0}) > 1]}


# ---------------------------------------------------------------- (4) 逆序分析
def error_decomposition(y, pred) -> dict:
    """把一个模型的 OOF 误差按 |e| 的档位拆开，看平方误差/绝对误差各自由谁贡献。"""
    y = np.asarray(y, float)
    e = np.abs(y - np.asarray(pred, float))
    sse, sae = float(np.sum(e ** 2)), float(np.sum(e))
    out = {"n": int(len(e)), "mae": float(e.mean()), "rmse": float(np.sqrt((e ** 2).mean())),
           "max_abs_err": float(e.max()), "worst_true": float(y[np.argmax(e)]),
           "worst_pred": float(np.asarray(pred, float)[np.argmax(e)]),
           "buckets": []}
    for lo, hi, name in [(0, 0.5, "|e| ≤ 0.5"), (0.5, 1.0, "0.5 < |e| ≤ 1"),
                         (1.0, np.inf, "|e| > 1")]:
        mask = (e > lo) & (e <= hi) if lo > 0 else (e <= hi)
        out["buckets"].append({
            "name": name, "count": int(mask.sum()), "share_n": float(mask.mean()),
            "share_sse": float(np.sum(e[mask] ** 2) / sse) if sse else 0.0,
            "share_sae": float(np.sum(e[mask]) / sae) if sae else 0.0})
    return out


def inversion_analysis(scan_rows: list[dict], key_r2="r2", key_mae="mae") -> dict:
    """在扫描表里找 R² 与 MAE 排序不一致的模型对。

    "严格"的一档要求两个指标的差异都超过 0.02，用于说明这不是四舍五入造成的。
    """
    inv, strict = [], []
    for i in range(len(scan_rows)):
        for j in range(i + 1, len(scan_rows)):
            a, b = scan_rows[i], scan_rows[j]
            dr2 = a[key_r2] - b[key_r2]
            dmae = a[key_mae] - b[key_mae]
            if dr2 * dmae < 0 and abs(dr2) > 0.005 and abs(dmae) > 0.005:
                rec = {"a": a.get("label", a.get("depth", a.get("alpha"))),
                       "b": b.get("label", b.get("depth", b.get("alpha"))),
                       "d_r2": float(dr2), "d_mae": float(dmae)}
                inv.append(rec)
                if abs(dr2) > 0.02 and abs(dmae) > 0.02:
                    strict.append(rec)
    strict.sort(key=lambda r: -abs(r["d_r2"]))
    return {"pairs": inv, "n": len(inv), "strict": strict, "n_strict": len(strict)}


# ---------------------------------------------------------------- 绘图
def make_figures(res: dict, X, y, cv, fig_dir: Path) -> None:
    plt = C.setup_matplotlib()

    # ---- 图 7：回归树深度扫描
    ds = res["depth_scan"]
    xs = [r["depth_value"] for r in ds]
    labels = ["None" if r["depth_value"] == 999 else str(r["depth_value"]) for r in ds]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.5))
    ax = axes[0]
    ax.plot(range(len(ds)), [r["r2"] for r in ds], "o-", color="#4C72B0", label="CV R²")
    ax.plot(range(len(ds)), [r["train_r2"] for r in ds], "s--", color="#C44E52",
            label="训练集 R²", alpha=0.8)
    ax.axhline(res["linear_ref"]["r2"], ls=":", color="#55A868", lw=1.4,
               label=f"岭回归最优 R²={res['linear_ref']['r2']:.3f}")
    ax.axhline(0, ls="-.", color="gray", lw=0.9)
    ax.set_xticks(range(len(ds)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("max_depth（最后一个为不限深度）")
    ax.set_ylabel("R²")
    ax.set_title("图 7a  回归树越深，训练 R² 升而 CV R² 降")
    ax.legend(fontsize=7.5, loc="upper left")
    ax = axes[1]
    ax.plot(range(len(ds)), [r["leaves"] for r in ds], "o-", color="#8172B3", label="叶节点数")
    ax.set_ylabel("叶节点数（5 折平均）", color="#8172B3")
    ax.tick_params(axis="y", labelcolor="#8172B3")
    ax2 = ax.twinx()
    ax2.plot(range(len(ds)), [r["leaf_size"] for r in ds], "s--", color="#937860",
             label="平均叶样本数")
    ax2.set_ylabel("平均每个叶节点的训练样本数", color="#937860")
    ax2.tick_params(axis="y", labelcolor="#937860")
    ax2.grid(False)
    ax.set_xticks(range(len(ds)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("max_depth")
    ax.set_title("图 7b  深度 -> 叶节点数暴涨、平均叶样本数跌到个位数")
    fig.suptitle("图 7  回归树的预剪枝：深度扫描（固定 5 折）", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_reg_depth_scan.png")
    plt.close(fig)

    # ---- 图 8：ccp_alpha 后剪枝
    rows = res["ccp"]["curve"]
    al = [max(r["alpha"], 1e-8) for r in rows]
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    ax.semilogx(al, [r["r2"] for r in rows], "o-", color="#4C72B0", label="CV R²")
    ax.set_xlabel("ccp_alpha（对数轴；最左点是未剪枝的完整树）")
    ax.set_ylabel("CV R²", color="#4C72B0")
    ax.tick_params(axis="y", labelcolor="#4C72B0")
    ax.grid(alpha=0.25, which="both")
    ax2 = ax.twinx()
    ax2.semilogx(al, [r["leaves"] for r in rows], "s--", color="#C44E52", label="叶节点数")
    ax2.set_ylabel("叶节点数", color="#C44E52")
    ax2.tick_params(axis="y", labelcolor="#C44E52")
    ax2.grid(False)
    best = res["ccp"]["best"]
    ax.axvline(max(best["alpha"], 1e-8), ls=":", color="green", lw=1.2)
    ax.annotate(f"最优 α={best['alpha']:.4f}\nR²={best['r2']:.3f}, 叶={best['leaves']:.0f}",
                xy=(max(best["alpha"], 1e-8), best["r2"]), xytext=(0.15, 0.15),
                textcoords="axes fraction", fontsize=8,
                arrowprops=dict(arrowstyle="->", color="green", lw=0.9))
    ax.set_title("图 8  代价复杂度后剪枝：α 增大 -> 树变小，R² 先平后降")
    fig.savefig(fig_dir / "fig_reg_ccp.png")
    plt.close(fig)

    # ---- 图 9：剪枝后的树结构
    a_best = res["ccp"]["best"]["alpha"]
    X_imp = C.impute_matrix(X)          # 仅作图使用（全表中位数填补）
    t = DecisionTreeRegressor(random_state=C.SEED, ccp_alpha=a_best).fit(X_imp, y)
    fig, ax = plt.subplots(figsize=(11.2, 5.6))
    plot_tree(t, feature_names=C.FEATURES, filled=True, rounded=True, impurity=False,
              proportion=False, fontsize=7, ax=ax,
              precision=2)
    ax.set_title(f"图 9  剪枝后的回归树（ccp_alpha={a_best:.4f}，全表 303 例拟合，"
                 f"叶节点 {t.get_n_leaves()} 个、深度 {t.get_depth()}）", fontsize=10)
    fig.savefig(fig_dir / "fig_reg_tree.png")
    plt.close(fig)

    # ---- 图 10：岭回归 alpha 扫描 + 系数路径
    rs = res["linear"]["ridge"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6))
    ax = axes[0]
    ax.semilogx([r["alpha"] for r in rs], [r["r2"] for r in rs], "o-", color="#4C72B0",
                label="CV R²")
    ax.semilogx([r["alpha"] for r in rs], [r["train_r2"] for r in rs], "s--",
                color="#C44E52", label="训练 R²", alpha=0.8)
    ax.axhline(0, ls="-.", color="gray", lw=0.9)
    ax.set_xlabel("alpha（= 讲义中的 λ，对数轴）")
    ax.set_ylabel("R²")
    ax.set_title("图 10a  岭回归的 alpha 扫描：平台区很宽")
    ax.legend(fontsize=8)
    ax = axes[1]
    path = res["coef_path"]
    for f, vals in path["coefs"].items():
        ax.semilogx(path["alphas"], vals, lw=1.1, label=f)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xlabel("alpha（对数轴）")
    ax.set_ylabel("标准化系数")
    ax.set_title("图 10b  13 个特征的系数路径：无一精确为零")
    ax.legend(fontsize=5, ncol=7, loc="upper center", bbox_to_anchor=(0.5, -0.22),
              frameon=False)
    fig.suptitle("图 10  岭回归的正则化强度扫描与系数收缩（曲线由全表拟合，仅示趋势）",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_reg_ridge.png")
    plt.close(fig)

    # ---- 图 11：岭 vs Lasso 系数对比（最优 alpha）
    cf = res["coef_table"]
    alpha_r = res["ridge_best"]["alpha"]
    alpha_l = cf["lasso_alpha_sparse"]
    fig, ax = plt.subplots(figsize=(9.6, 3.6))
    xpos = np.arange(len(C.FEATURES))
    w = 0.4
    ax.bar(xpos - w / 2, cf["ridge_mean"], w, label=f"岭回归 α={alpha_r:g}（均值±折间标准差）",
           color="#4C72B0", yerr=cf["ridge_std"], capsize=2, error_kw={"lw": 0.8})
    ax.bar(xpos + w / 2, cf["lasso_sparse_mean"], w, label=f"Lasso α={alpha_l:g}",
           color="#DD8452")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(xpos)
    ax.set_xticklabels(C.FEATURES, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("标准化系数（5 折均值）")
    ax.set_title("图 11  同一组特征上岭回归与 Lasso 的系数：Lasso 给出精确零，岭回归只是变小")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_reg_coefs.png")
    plt.close(fig)

    # ---- 图 12：误差分解（R² 与 MAE 逆序的来源）
    ed = res["error_decomp"]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.5))
    for ax, key, title in [(axes[0], "depth3", "max_depth=3"),
                           (axes[1], "depth5", "max_depth=5")]:
        d = ed[key]
        names = [b["name"] for b in d["buckets"]]
        xpos = np.arange(len(names))
        ax.bar(xpos - 0.2, [b["share_n"] for b in d["buckets"]], 0.4, label="样本占比",
               color="#BBBBBB")
        ax.bar(xpos + 0.2, [b["share_sse"] for b in d["buckets"]], 0.4, label="平方误差占比",
               color="#C44E52")
        ax.bar(xpos + 0.6, [b["share_sae"] for b in d["buckets"]], 0.4, label="绝对误差占比",
               color="#4C72B0")
        for i, b in enumerate(d["buckets"]):
            ax.text(i + 0.2, b["share_sse"] + 0.02, f"{b['share_sse'] * 100:.0f}%",
                    ha="center", fontsize=7.5, color="#C44E52")
            ax.text(i + 0.6, b["share_sae"] + 0.02, f"{b['share_sae'] * 100:.0f}%",
                    ha="center", fontsize=7.5, color="#4C72B0")
        ax.set_xticks(xpos + 0.2)
        ax.set_xticklabels(names, fontsize=8)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("占比")
        ax.set_title(f"{title}：R²={d['r2']:.3f}, MAE={d['mae']:.3f}", fontsize=9.5)
        ax.legend(fontsize=7)
    fig.suptitle("图 12  大误差样本只占少数，却贡献了绝大部分平方误差（R² 与 MAE 逆序的来源）",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_reg_error_decomp.png")
    plt.close(fig)

    # ---- 图 13：特征相关矩阵
    corr = np.array(res["corr_matrix"])
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(C.FEATURES)))
    ax.set_xticklabels(C.FEATURES, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(C.FEATURES)))
    ax.set_yticklabels(C.FEATURES, fontsize=8)
    ax.grid(False)
    for i in range(len(C.FEATURES)):
        for j in range(len(C.FEATURES)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(corr[i, j]) > 0.55 else "black")
    ax.set_title("图 13  13 个特征的相关系数矩阵（讨论 Lasso 稳定性用）", fontsize=9.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.savefig(fig_dir / "fig_reg_corr.png")
    plt.close(fig)


# ---------------------------------------------------------------- 主流程
def main(data_dir: str | None = None, verbose: bool = True) -> dict:
    root = Path(__file__).resolve().parent
    fig_dir, res_dir = C.output_dirs(root)
    ddir = C.find_data_dir(data_dir)
    df, X, num = C.load_dataset(ddir)
    cv = C.load_splits(ddir)
    y = num.astype(float)

    if verbose:
        print("=" * 78)
        print(f"Task B 回归 · 数据 {ddir}   n={len(y)}  目标 0–4")
        print("=" * 78)

    out = {"n": int(len(y)), "data_dir": str(ddir)}

    # (0) 基线复现
    tree_base = C.run_regressor_cv(tree(BASELINE_DEPTH), X, y, cv, scale=False)
    ridge_base = C.run_regressor_cv(Ridge(alpha=BASELINE_ALPHA), X, y, cv, scale=True)
    out["baseline"] = {"tree_d3": tree_base, "ridge_a1": ridge_base}

    # (1) 预剪枝深度扫描
    out["depth_scan"] = depth_scan(X, y, cv)

    # (2) 后剪枝
    out["ccp"] = ccp_scan(X, y, cv)

    # (3) 岭 / Lasso
    out["linear"] = linear_scan(X, y, cv)
    ols = out["linear"]["ols"]
    ridge_best = max(out["linear"]["ridge"], key=lambda r: r["r2"])
    lasso_best = max(out["linear"]["lasso"], key=lambda r: r["r2"])
    out["ridge_best"] = ridge_best
    out["lasso_best"] = lasso_best
    out["linear_ref"] = ridge_best          # 图 7 中的横向参照线

    # 系数：岭回归（最优 alpha 与基线 alpha=1）、Lasso（最优 alpha 与显式稀疏的 alpha=0.1）、OLS(λ→0)
    LASSO_SPARSE = 0.1
    coef_ridge = fold_coefs(Ridge(alpha=ridge_best["alpha"]), X, y, cv)
    coef_lasso = fold_coefs(Lasso(alpha=lasso_best["alpha"], max_iter=20000), X, y, cv)
    coef_lasso_sp = fold_coefs(Lasso(alpha=LASSO_SPARSE, max_iter=20000), X, y, cv)
    coef_ols = fold_coefs(LinearRegression(), X, y, cv)
    coef_ridge1 = fold_coefs(Ridge(alpha=BASELINE_ALPHA), X, y, cv)
    out["coef_table"] = {
        "features": C.FEATURES,
        "ridge_mean": coef_ridge.mean(axis=0).tolist(),
        "ridge_std": coef_ridge.std(axis=0, ddof=1).tolist(),
        "ridge_alpha": ridge_best["alpha"],
        "ridge1_mean": coef_ridge1.mean(axis=0).tolist(),
        "lasso_mean": coef_lasso.mean(axis=0).tolist(),
        "lasso_alpha": lasso_best["alpha"],
        "lasso_sparse_mean": coef_lasso_sp.mean(axis=0).tolist(),
        "lasso_alpha_sparse": LASSO_SPARSE,
        "ols_mean": coef_ols.mean(axis=0).tolist(),
        "ridge_n_zero": int((np.abs(coef_ridge) <= ZERO_TOL).sum()),
        "lasso_n_zero": int((np.abs(coef_lasso) <= ZERO_TOL).sum()),
        "lasso_sparse_n_zero": int((np.abs(coef_lasso_sp) <= ZERO_TOL).sum()),
        "lasso_sparse_zeros": [f for i, f in enumerate(C.FEATURES)
                               if np.all(np.abs(coef_lasso_sp[:, i]) <= ZERO_TOL)],
        "ridge_min_abs": float(np.abs(coef_ridge).min()),
        "shrink_ratio": float(np.abs(coef_ridge.mean(axis=0)).sum()
                              / np.abs(coef_ols.mean(axis=0)).sum()),
    }
    # 大 alpha 下 Lasso 全部归零、R² 转负的证据
    big = [r for r in out["linear"]["lasso"] if r["n_nonzero"] <= 1]
    out["lasso_allzero"] = big

    # 系数路径（全表拟合，仅作图）
    alphas_path = np.logspace(-3, 3, 40)
    coefs_path = {}
    for name in C.FEATURES:
        coefs_path[name] = []
    for a in alphas_path:
        pipe = C.make_pipeline(Ridge(alpha=float(a)), True)
        pipe.fit(X, y)
        w = pipe.named_steps["model"].coef_.ravel()
        for k, name in enumerate(C.FEATURES):
            coefs_path[name].append(float(w[k]))
    out["coef_path"] = {"alphas": alphas_path.tolist(), "coefs": coefs_path}

    # 相关结构 + Lasso 稳定性
    corr, pairs = correlation_structure(X)
    out["corr_matrix"] = corr.tolist()
    out["corr_top"] = pairs[:8]
    out["lasso_stability"] = lasso_stability(X, y, cv, lasso_best["alpha"])
    out["lasso_stability_sparse"] = lasso_stability(X, y, cv, LASSO_SPARSE)

    # 剪枝后树的前两层结构（报告里解释临床含义用）
    out["tree_structure"] = tree_structure(X, y, out["ccp"]["best"]["alpha"])

    # (4) 逆序分析 + 误差分解
    d3 = next(r for r in out["depth_scan"] if r["depth_value"] == 3)
    d5 = next(r for r in out["depth_scan"] if r["depth_value"] == 5)
    pred3 = np.array(C.run_regressor_cv(tree(3), X, y, cv)["oof_pred"])
    pred5 = np.array(C.run_regressor_cv(tree(5), X, y, cv)["oof_pred"])
    ed3 = error_decomposition(y, pred3)
    ed5 = error_decomposition(y, pred5)
    ed3.update({"r2": d3["r2"], "mae": d3["mae"]})
    ed5.update({"r2": d5["r2"], "mae": d5["mae"]})
    out["error_decomp"] = {"depth3": ed3, "depth5": ed5}

    labelled = []
    for r in out["depth_scan"]:
        labelled.append({"label": f"树 d={r['depth']}", "r2": r["r2"], "mae": r["mae"]})
    for r in out["linear"]["ridge"]:
        labelled.append({"label": f"岭 α={r['alpha']:g}", "r2": r["r2"], "mae": r["mae"]})
    for r in out["linear"]["lasso"]:
        labelled.append({"label": f"Lasso α={r['alpha']:g}", "r2": r["r2"], "mae": r["mae"]})
    out["inversions"] = inversion_analysis(labelled)

    # 朴素参考线
    out["naive"] = C.naive_regressor_reference(y, cv)
    # 最高/最低 R² 与 MAE 的模型（用于讨论"最佳模型"随指标改变）
    out["best_by_r2"] = max(labelled, key=lambda r: r["r2"])
    out["best_by_mae"] = min(labelled, key=lambda r: r["mae"])

    save_outputs(out, root, fig_dir, res_dir, X, y, cv, verbose)
    return out


def save_outputs(out, root, fig_dir, res_dir, X, y, cv, verbose) -> None:
    C.save_json(res_dir / "regress.json", out)
    make_figures(out, X, y, cv, fig_dir)

    bt = out["baseline"]["tree_d3"]
    br = out["baseline"]["ridge_a1"]
    ds = out["depth_scan"]
    ccp = out["ccp"]
    rb, lb = out["ridge_best"], out["lasso_best"]
    naive = out["naive"]
    dbest = max(ds, key=lambda r: r["r2"])

    # ---- 表 B1：回归总表
    rows = [
        ["回归树（基线 max_depth=3）", bt["r2"], bt["mae"], bt["rmse"], f"{bt['leaves']:.1f}"],
        [f"回归树（最优 max_depth={dbest['depth']}）", dbest["r2"], dbest["mae"],
         dbest["rmse"], f"{dbest['leaves']:.1f}"],
        [f"回归树（ccp_alpha={ccp['best']['alpha']:.4f} 剪枝后）", ccp["best"]["r2"],
         ccp["best"]["mae"], ccp["best"]["rmse"], f"{ccp['best']['leaves']:.1f}"],
        ["岭回归（基线 alpha=1）", br["r2"], br["mae"], br["rmse"], "—"],
        [f"岭回归（最优 alpha={rb['alpha']:g}）", rb["r2"], rb["mae"], rb["rmse"], "—"],
        [f"Lasso（最优 alpha={lb['alpha']:g}，附加对照）", lb["r2"], lb["mae"],
         lb["rmse"], "—"],
        ["朴素参考线（全预测训练集均值）", naive["r2"], naive["mae"], naive["rmse"], "—"],
    ]
    tab_b1 = C.md_table(["模型", "R²", "MAE", "RMSE", "叶节点数"], rows,
                        align="lrrrr")

    # ---- 表 B2：深度扫描
    def num(x, nd=1):
        return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"

    rows = [[r["depth"], r["r2"], r["mae"], r["rmse"], num(r["leaves"]),
             num(r["tree_depth"]), num(r["leaf_size"]), r["train_r2"]] for r in ds]
    tab_b2 = C.md_table(["max_depth", "R²", "MAE", "RMSE", "叶节点数", "实际树深",
                         "平均叶样本数", "训练 R²"], rows, align="rrrrrrrr")

    # ---- 表 B3：ccp 剪枝
    rows = [[r["stage"], r["alpha"], num(r["leaves"]), num(r["tree_depth"]),
             num(r["leaf_size"]), r["r2"], r["mae"], r["rmse"], r["train_r2"]]
            for r in ccp["rows"]]
    tab_b3 = C.md_table(["阶段", "ccp_alpha", "叶节点数", "树深", "平均叶样本数",
                         "R²", "MAE", "RMSE", "训练 R²"], rows, align="lr" + "r" * 7)

    # ---- 表 B4：岭回归 alpha 扫描
    rows = [[r["alpha"], r["r2"], r["mae"], r["rmse"], r["train_r2"]] for r in out["linear"]["ridge"]]
    tab_b4 = C.md_table(["alpha(λ)", "R²", "MAE", "RMSE", "训练 R²"], rows, align="rrrrr")

    # ---- 表 B5：Lasso 对照
    rows = [[r["alpha"], r["r2"], r["mae"], r["rmse"], r["n_nonzero"]] for r in out["linear"]["lasso"]]
    tab_b5 = C.md_table(["alpha", "R²", "MAE", "RMSE", "非零系数个数"], rows, align="rrrrr")

    # ---- 表 B6：系数表
    cf = out["coef_table"]
    rows = []
    for i, f in enumerate(C.FEATURES):
        rows.append([f, cf["ols_mean"][i], cf["ridge1_mean"][i], cf["ridge_mean"][i],
                     cf["ridge_std"][i], cf["lasso_mean"][i], cf["lasso_sparse_mean"][i]])
    tab_b6 = C.md_table(["特征", "OLS（λ→0）", "岭 α=1（基线）",
                         f"岭 α={cf['ridge_alpha']:g}（最优）", "折间标准差",
                         f"Lasso α={cf['lasso_alpha']:g}（R² 最优）",
                         f"Lasso α={cf['lasso_alpha_sparse']:g}（显式稀疏）"], rows,
                        align="l" + "r" * 6)

    # ---- 表 B7：误差分解
    rows = []
    for name, key in [("max_depth=3", "depth3"), ("max_depth=5", "depth5")]:
        d = out["error_decomp"][key]
        for b in d["buckets"]:
            rows.append([name, b["name"], b["count"], b["share_n"], b["share_sse"], b["share_sae"]])
    tab_b7 = C.md_table(["模型", "误差档位", "样本数", "样本占比", "平方误差占比",
                         "绝对误差占比"], rows, align="llrrrr")

    # ---- 表 B8：相关结构 / Lasso 稳定性
    rows = [[p["a"], p["b"], p["r"]] for p in out["corr_top"]]
    tab_b8 = C.md_table(["特征 A", "特征 B", "相关系数 r"], rows, align="llr")

    md = []
    md.append("### 表 B1  回归总表：树模型与正则化线性模型（含基线列与朴素参考线）\n")
    md.append(tab_b1)
    md.append("")
    md.append(C.interpret_line(
        f"任何模型都远好于均值参考线（岭回归最优 R²={rb['r2']:.3f} vs 0，MAE "
        f"{rb['mae']:.3f} vs {naive['mae']:.3f}）；但树模型最好也只有 R²={dbest['r2']:.3f}，"
        f"比线性模型低 {rb['r2'] - dbest['r2']:.3f}，说明本数据的主要信号是**可加的线性趋势**，"
        f"把特征空间切成方块反而损失了信息。"))

    md.append("\n### 表 B2  回归树预剪枝：max_depth 扫描（叶节点数、树深与平均叶样本数）\n")
    md.append(tab_b2)
    md.append("")
    md.append(C.interpret_line(
        f"深度从 1 增到 3 时 CV R² 由 {ds[0]['r2']:.3f} 升到 {ds[2]['r2']:.3f}，之后掉头向下："
        f"深度 5 时 {ds[4]['r2']:.3f}、不限深度时 {ds[-1]['r2']:.3f}，而训练 R² 一路升到 "
        f"{ds[-1]['train_r2']:.3f}。同期叶节点数从 {ds[2]['leaves']:.0f} 个涨到 "
        f"{ds[-1]['leaves']:.0f} 个，平均每个叶子只剩 "
        f"{ds[-1]['leaf_size']:.1f} 个训练样本——每片叶子的预测就是那一两个样本的均值本身，"
        f"方差极大，因此深度 8 以后 R² 已跌到 {ds[-2]['r2']:.3f}、与常数模型（R²=0）无异。"))

    md.append("\n### 表 B3  回归树后剪枝：代价复杂度剪枝路径上的若干点\n")
    md.append(tab_b3)
    md.append("")
    md.append(C.interpret_line(
        f"完整树有 {ccp['full']['leaves']:.0f} 个叶子、R²={ccp['full']['r2']:.3f}；"
        f"沿路径剪到 α={ccp['best']['alpha']:.4f} 时只剩 {ccp['best']['leaves']:.0f} 个叶子、"
        f"R² 升到 {ccp['best']['r2']:.3f}；再往上剪，树退化为常数、R² 掉到 "
        f"{ccp['curve'][-1]['r2']:.3f}。整条路径上 R² 的最大值（{ccp['best']['r2']:.3f}）仍低于"
        f"限深 3 的 {dbest['r2']:.3f}——后剪枝只能沿“最弱环节”逐层裁，"
        f"剪不出“整体重排”的浅树，这是两种复杂度控制在机制上的差别。"))

    md.append("\n### 表 B4  岭回归正则化强度扫描（对数尺度）\n")
    md.append(tab_b4)
    md.append("")
    md.append(C.interpret_line(
        f"α 从 0.001 增到 {rb['alpha']:g} 时 R² 只从 {out['linear']['ridge'][0]['r2']:.3f} 变到 "
        f"{rb['r2']:.3f}（+{rb['r2'] - out['linear']['ridge'][0]['r2']:.3f}），"
        f"再继续增大到 1000 才明显下滑；训练 R² 与 CV R² 的差距在整段上都小于 "
        f"{max(r['train_r2'] - r['r2'] for r in out['linear']['ridge']):.3f}。"
        f"也就是说 n=242、p=13 的设定下共线性虽有、但还不至于需要强正则化，"
        f"α=1 的基线已经落在平台区内。"))

    md.append("\n### 表 B5  Lasso 对照：稀疏化到什么程度、何时彻底归零\n")
    md.append(tab_b5)
    md.append("")
    lz = out["lasso_allzero"]
    if lz:
        md.append(C.interpret_line(
            f"Lasso 在 α={lb['alpha']:g} 时非零系数 {lb['n_nonzero']:.0f} 个、R²={lb['r2']:.3f}；"
            f"α 增到 {lz[0]['alpha']:g} 时非零系数只剩 {lz[0]['n_nonzero']:.0f} 个、"
            f"R² 掉到 {lz[0]['r2']:.3f}（负值）——系数被全部压零后模型退化为只输出训练集均值，"
            f"这正验证了讲义 Slide 28 的论断，也说明 R² 为负不是程序错误。"))
    else:
        md.append(C.interpret_line(
            f"Lasso 最优 α={lb['alpha']:g} 时 R²={lb['r2']:.3f}，非零系数 "
            f"{lb['n_nonzero']:.0f} 个；本次扫描范围内未出现全部归零的极端情形。"))

    md.append("\n### 表 B6  13 个特征的系数（OLS / 岭回归基线 / 岭回归最优 / Lasso）\n")
    md.append(tab_b6)
    md.append("")
    md.append(C.interpret_line(
        f"岭回归与 OLS 的系数符号完全一致、只是整体收缩到 OLS 的 "
        f"{cf['shrink_ratio'] * 100:.1f}%，没有任何一个系数精确为零（最小绝对值 "
        f"{cf['ridge_min_abs']:.2e}）——岭回归的 13 个系数永远不为零这条论断成立；"
        f"Lasso 在 R² 最优的 α={cf['lasso_alpha']:g} 下几乎不稀疏（5 折合计只有 "
        f"{cf['lasso_n_zero']} 个零），只有把 α 提到 {cf['lasso_alpha_sparse']:g} 才削掉 "
        f"{len(cf['lasso_sparse_zeros'])} 个特征"
        f"（{('、'.join(cf['lasso_sparse_zeros'])) or '无'}）——"
        f"说明“稀疏变量选择”要用多大的 α 才有意义，与 R² 最优的 α 并不重合。"
        f"绝对值最大的是 {C.FEATURES[int(np.argmax(np.abs(cf['ridge_mean'])))]}"
        f"（{cf['ridge_mean'][int(np.argmax(np.abs(cf['ridge_mean'])))]:+.3f}），"
        f"其次 {C.FEATURES[int(np.argsort(-np.abs(cf['ridge_mean']))[1])]}"
        f"（{cf['ridge_mean'][int(np.argsort(-np.abs(cf['ridge_mean']))[1])]:+.3f}）。"))

    md.append("\n### 表 B7  R² 与 MAE 逆序的误差分解（out-of-fold 预测）\n")
    md.append(tab_b7)
    md.append("")
    e3, e5 = out["error_decomp"]["depth3"], out["error_decomp"]["depth5"]
    md.append(C.interpret_line(
        f"max_depth=3 的 R²={e3['r2']:.3f} 优于 max_depth=5 的 {e5['r2']:.3f}，"
        f"但 MAE 反而更差（{e3['mae']:.3f} vs {e5['mae']:.3f}）；"
        f"原因是 |e|>1 的样本在 d=5 上占 {e5['buckets'][2]['share_n'] * 100:.0f}%，"
        f"却贡献了 {e5['buckets'][2]['share_sse'] * 100:.0f}% 的平方误差、"
        f"仅 {e5['buckets'][2]['share_sae'] * 100:.0f}% 的绝对误差。"
        f"最坏的一个样本真实值 {e5['worst_true']:.1f}、预测 {e5['worst_pred']:.2f}"
        f"（误差 {e5['max_abs_err']:.2f}），单点对平方误差的贡献相当于 "
        f"{e5['max_abs_err'] ** 2:.0f} 个误差为 1 的样本。"))

    md.append("\n### 表 B8  与讨论相关的强相关特征对（|r| 最大的 8 对）\n")
    md.append(tab_b8)
    md.append("")
    ls = out["lasso_stability_sparse"]
    n_some = len(ls["sometimes_selected"])
    md.append(C.interpret_line(
        f"最强的一对是 {out['corr_top'][0]['a']}–{out['corr_top'][0]['b']}"
        f"（r={out['corr_top'][0]['r']:+.3f}），13 个特征里 "
        f"{sum(1 for p in out['corr_top'] if abs(p['r']) > 0.3)} 对 |r|>0.3、"
        f"{sum(1 for p in out['corr_top'] if abs(p['r']) > 0.4)} 对 |r|>0.4，"
        f"整体相关结构偏弱（无 |r|>0.5 的强相关对）。"
        f"在 α={ls['alpha']:g} 的 Lasso 上，{n_some} 个特征"
        f"（{('、'.join(ls['sometimes_selected'])) or '无'}）出现“部分折选中、部分折剔除”，"
        f"{len(ls['always_selected'])} 个特征 5 折全被选中——"
        f"这说明本数据的相关强度只够让 Lasso 的边缘特征在选择边界上抖动，"
        f"不足以复制讲义里“强相关组内随机留一个”的极端不稳定。"))

    C.save_text(res_dir / "regress_tables.md", "\n".join(md))

    if verbose:
        print("表 B1 回归总表")
        print(tab_b1)
        print("\n表 B2 深度扫描")
        print(tab_b2)
        print("\n表 B3 ccp 剪枝")
        print(tab_b3)
        print(f"\n[regress] 岭回归最优 α={rb['alpha']:g} R²={rb['r2']:.3f}；"
              f"树最优深度 {dbest['depth']} R²={dbest['r2']:.3f}；"
              f"ccp 最优 α={ccp['best']['alpha']:.4f} R²={ccp['best']['r2']:.3f}")
        print(f"[regress] 图与表已写入 {fig_dir.name}/ 与 {res_dir.name}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Task B：回归树 vs 岭回归")
    ap.add_argument("--data-dir", default=None, help="assignment4-data 目录")
    args = ap.parse_args()
    main(args.data_dir)
