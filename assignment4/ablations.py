"""4.5 必做的四项消融 / 对照实验，外加 4.6 讨论题 3 需要的"回归模型当分类器"改造。

运行：
    python ablations.py
    python ablations.py --data-dir ../assignment4-data

产出：
    results/ablations.json
    results/ablations_tables.md
    figures/fig_abl_*.png

四项消融：
    1. 特征消融：去掉 ca 与 thal 后重跑分类与回归（这两列来自造影/灌注检查）
    2. 预处理对照：标准化 vs 不标准化，SVM 上的差异与最优 C 的漂移
    3. 单次划分 vs 五折：回归树，10 个随机种子各做一次 80/20 划分
    4. 模型容量对照：岭回归 + 二次多项式特征 + 较强正则化
附加：
    5. 回归模型改造成分类器（讨论题 3）：分数法 vs 阈值法，多阈值
    6. 分类线与回归线的重要特征是否重合（3.1 的一致性自检）
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

import common as C

KEEP_ALL = list(range(len(C.FEATURES)))


def idx_without_post_diag() -> list[int]:
    return [i for i, f in enumerate(C.FEATURES) if f not in C.POST_DIAGNOSTIC]


def svm_linear(Cval=1.0):
    return SVC(kernel="linear", C=Cval, random_state=C.SEED)


def svm_rbf(Cval=1.0, gamma="scale"):
    return SVC(kernel="rbf", C=Cval, gamma=gamma, random_state=C.SEED)


# ---------------------------------------------------------------- 1. 特征消融
def ablation_features(X, y_cls, y_reg, cv) -> dict:
    keep = idx_without_post_diag()
    res = {"dropped": C.POST_DIAGNOSTIC, "n_features_after": len(keep), "cls": [], "reg": []}

    cls_models = [
        ("SVM 线性核 C=1", svm_linear(1.0)),
        ("SVM 线性核 C=0.01", svm_linear(0.01)),
        ("SVM RBF 核 C=1, γ=scale", svm_rbf(1.0, "scale")),
        ("SVM RBF 核 C=1, γ=0.01", svm_rbf(1.0, 0.01)),
    ]
    for name, model in cls_models:
        full = C.run_classifier_cv(model, X, y_cls, cv, scale=True)
        drop = C.run_classifier_cv(model, X[:, keep], y_cls, cv, scale=True)
        res["cls"].append({
            "model": name,
            "full": {k: full[k] for k in C.CLS_METRICS},
            "drop": {k: drop[k] for k in C.CLS_METRICS},
            "delta": {k: drop[k] - full[k] for k in C.CLS_METRICS},
            "full_auc_oof": full["auc_oof"], "drop_auc_oof": drop["auc_oof"],
        })

    reg_models = [
        ("回归树 max_depth=3", DecisionTreeRegressor(max_depth=3, random_state=C.SEED), False),
        ("回归树 max_depth=4", DecisionTreeRegressor(max_depth=4, random_state=C.SEED), False),
        ("回归树 ccp_alpha=0.0595", DecisionTreeRegressor(ccp_alpha=0.0595, random_state=C.SEED), False),
        ("岭回归 alpha=1", Ridge(alpha=1.0), True),
        ("岭回归 alpha=10", Ridge(alpha=10.0), True),
    ]
    for name, model, scale in reg_models:
        full = C.run_regressor_cv(model, X, y_reg, cv, scale=scale)
        drop = C.run_regressor_cv(model, X[:, keep], y_reg, cv, scale=scale)
        res["reg"].append({
            "model": name,
            "full": {k: full[k] for k in ("r2", "mae", "rmse")},
            "drop": {k: drop[k] for k in ("r2", "mae", "rmse")},
            "delta": {k: drop[k] - full[k] for k in ("r2", "mae", "rmse")},
        })
    return res


# ---------------------------------------------------------------- 2. 预处理对照
def ablation_scaling(X, y_cls, cv) -> dict:
    c_grid = [0.01, 0.1, 1.0, 10.0, 100.0]
    res = {"C_grid": c_grid, "linear": [], "rbf": []}
    for c in c_grid:
        row = {"C": c}
        for tag, scale in [("scaled", True), ("raw", False)]:
            m = C.run_classifier_cv(svm_linear(c), X, y_cls, cv, scale=scale)
            row[tag] = {"auc": m["auc"], "accuracy": m["accuracy"], "f1": m["f1"],
                        "train_auc": m["train_auc"], "overfit_gap": m["overfit_gap"]}
        res["linear"].append(row)
    for c in c_grid:
        row = {"C": c}
        for tag, scale in [("scaled", True), ("raw", False)]:
            m = C.run_classifier_cv(svm_rbf(c, "scale"), X, y_cls, cv, scale=scale)
            row[tag] = {"auc": m["auc"], "accuracy": m["accuracy"], "f1": m["f1"],
                        "train_auc": m["train_auc"], "overfit_gap": m["overfit_gap"]}
        res["rbf"].append(row)

    # 不标准化时 RBF 的 gamma 尺度完全不同，另做一次显式 gamma 网格
    res["rbf_raw_gamma_grid"] = []
    for g in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1]:
        m = C.run_classifier_cv(svm_rbf(1.0, g), X, y_cls, cv, scale=False)
        res["rbf_raw_gamma_grid"].append({"gamma": g, "auc": m["auc"], "f1": m["f1"],
                                          "accuracy": m["accuracy"]})

    res["best_C_linear"] = {
        "scaled": max(res["linear"], key=lambda r: r["scaled"]["auc"])["C"],
        "raw": max(res["linear"], key=lambda r: r["raw"]["auc"])["C"],
    }
    res["best_C_rbf"] = {
        "scaled": max(res["rbf"], key=lambda r: r["scaled"]["auc"])["C"],
        "raw": max(res["rbf"], key=lambda r: r["raw"]["auc"])["C"],
    }
    # gamma='scale' 实际取到的数值：1 / (n_features * X.var())，标准化前后差几个数量级
    n_feat = X.shape[1]
    X_imp = C.impute_matrix(X)
    X_std = (X_imp - X_imp.mean(axis=0)) / X_imp.std(axis=0)   # 与 StandardScaler 等价
    res["gamma_scale_effective"] = {
        "raw": float(1.0 / (n_feat * np.nanvar(X))),
        "scaled": float(1.0 / (n_feat * np.var(X_std))),
        "raw_pooled_var": float(np.nanvar(X)),
    }
    return res


# ---------------------------------------------------------------- 3. 单次划分
def ablation_single_split(X, y_cls, y_reg, cv, n_seeds: int = 10) -> dict:
    depths = [3, 4, 5]
    out = {"seeds": [], "by_depth": {}}
    for d in depths:
        r2s, maes = [], []
        for s in range(n_seeds):
            seed = C.SEED + s
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
            for tr, te in sss.split(X, y_cls):
                pipe = C.make_pipeline(DecisionTreeRegressor(max_depth=d, random_state=C.SEED),
                                       scale=False)
                pipe.fit(X[tr], y_reg[tr])
                pred = pipe.predict(X[te])
                from sklearn.metrics import mean_absolute_error, r2_score
                r2s.append(float(r2_score(y_reg[te], pred)))
                maes.append(float(mean_absolute_error(y_reg[te], pred)))
            if d == 3:
                out["seeds"].append({"seed": seed, "r2": r2s[-1], "mae": maes[-1]})
        cv_full = C.run_regressor_cv(
            DecisionTreeRegressor(max_depth=d, random_state=C.SEED), X, y_reg, cv, scale=False)
        out["by_depth"][str(d)] = {
            "r2_list": r2s, "mae_list": maes,
            "r2_min": float(np.min(r2s)), "r2_max": float(np.max(r2s)),
            "r2_mean": float(np.mean(r2s)), "r2_std": float(np.std(r2s, ddof=1)),
            "mae_mean": float(np.mean(maes)),
            "mae_min": float(np.min(maes)), "mae_max": float(np.max(maes)),
            "cv5_r2": cv_full["r2"], "cv5_mae": cv_full["mae"],
            "cv5_r2_fold_std": cv_full["r2_std"],
            "n_below_cv5": int(sum(r < cv_full["r2"] for r in r2s)),
            "spread": float(np.max(r2s) - np.min(r2s)),
        }
    return out


# ---------------------------------------------------------------- 4. 模型容量
def ablation_capacity(X, y_reg, cv) -> dict:
    alphas = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
    rows = []
    for a in alphas:
        pipe = Pipeline([
            ("impute", __import__("sklearn.impute", fromlist=["SimpleImputer"]).SimpleImputer(
                strategy="median")),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=a)),
        ])
        m = C.run_regressor_cv(pipe, X, y_reg, cv, scale=False)
        rows.append({"alpha": a, "r2": m["r2"], "mae": m["mae"], "rmse": m["rmse"],
                     "train_r2": m["train_r2"], "overfit_gap": m["overfit_gap"],
                     "n_features": int(pipe.named_steps["poly"].fit(
                         C.impute_matrix(X)).n_output_features_)})
    lin = C.run_regressor_cv(Ridge(alpha=10.0), X, y_reg, cv, scale=True)
    lasso = C.run_regressor_cv(Lasso(alpha=0.01, max_iter=20000), X, y_reg, cv, scale=True)
    return {"poly": rows, "linear_ridge": {k: lin[k] for k in ("r2", "mae", "rmse")},
            "linear_lasso": {k: lasso[k] for k in ("r2", "mae", "rmse")},
            "best": max(rows, key=lambda r: r["r2"])}


# ---------------------------------------------------------------- 5. 回归当分类器
def regression_as_classifier(X, y_cls, y_reg, cv) -> dict:
    """讨论题 3：把回归模型的连续输出直接当分数、或按阈值二值化后当分类器。"""
    out = {"scores": {}, "thresholds": [], "classifiers": {}}

    reg_models = [
        ("回归树 max_depth=3", DecisionTreeRegressor(max_depth=3, random_state=C.SEED), False),
        ("岭回归 alpha=10", Ridge(alpha=10.0), True),
    ]
    for name, model, scale in reg_models:
        m = C.run_regressor_cv(model, X, y_reg, cv, scale=scale)
        pred = np.asarray(m["oof_pred"], dtype=float)
        out["scores"][name] = {
            "auc_from_regression_score": float(roc_auc_score(y_cls, pred)),
            "pred": pred.tolist(),
            "pred_range": [float(pred.min()), float(pred.max())],
        }
        for t in [0.3, 0.5, 0.7, 1.0]:
            cls = (pred > t).astype(int)
            out["thresholds"].append({
                "model": name, "threshold": t,
                "accuracy": float(accuracy_score(y_cls, cls)),
                "precision": float(precision_score(y_cls, cls, zero_division=0)),
                "recall": float(recall_score(y_cls, cls, zero_division=0)),
                "f1": float(f1_score(y_cls, cls, zero_division=0)),
                "n_positive": int(cls.sum())})

    for name, model in [("SVM 线性核 C=0.01", svm_linear(0.01)),
                        ("SVM RBF 核 C=1, γ=0.01", svm_rbf(1.0, 0.01))]:
        m = C.run_classifier_cv(model, X, y_cls, cv, scale=True)
        out["classifiers"][name] = {k: m[k] for k in C.CLS_METRICS}
    return out


# ---------------------------------------------------------------- 6. 特征重要性一致性
def importance_agreement(X, y_cls, y_reg, cv) -> dict:
    """分类线（线性核 SVM 系数）与回归线（岭回归系数）的重要特征是否重合。"""

    def mean_coefs(model, y, scale=True):
        rows = []
        for tr, _ in cv:
            pipe = C.make_pipeline(model, scale)
            pipe.fit(X[tr], y[tr])
            est = pipe.named_steps["model"]
            w = est.coef_.ravel() if est.coef_.ndim > 1 else est.coef_
            rows.append(np.asarray(w, dtype=float))
        return np.mean(rows, axis=0)

    cls_w = mean_coefs(svm_linear(1.0), y_cls)
    reg_w = mean_coefs(Ridge(alpha=10.0), y_reg)
    order_c = list(np.argsort(-np.abs(cls_w)))
    order_r = list(np.argsort(-np.abs(reg_w)))
    from scipy.stats import spearmanr
    rho = float(spearmanr(np.abs(cls_w), np.abs(reg_w)).correlation)
    top5_c = [C.FEATURES[i] for i in order_c[:5]]
    top5_r = [C.FEATURES[i] for i in order_r[:5]]
    return {
        "cls_coef": cls_w.tolist(), "reg_coef": reg_w.tolist(),
        "cls_order": [C.FEATURES[i] for i in order_c],
        "reg_order": [C.FEATURES[i] for i in order_r],
        "top5_cls": top5_c, "top5_reg": top5_r,
        "overlap_top5": len(set(top5_c) & set(top5_r)),
        "spearman_abs": rho,
        "sign_disagreement": [C.FEATURES[i] for i in range(len(C.FEATURES))
                              if np.sign(cls_w[i]) != np.sign(reg_w[i])],
    }


# ---------------------------------------------------------------- 绘图
def make_figures(res, fig_dir, X, y_cls, y_reg, cv) -> None:
    plt = C.setup_matplotlib()

    # ---- 图 14：特征消融
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.6))
    ax = axes[0]
    names = [r["model"].replace("SVM ", "") for r in res["features"]["cls"]]
    xpos = np.arange(len(names))
    w = 0.36
    ax.bar(xpos - w / 2, [r["full"]["auc"] for r in res["features"]["cls"]], w,
           label="全部 13 特征", color="#4C72B0")
    ax.bar(xpos + w / 2, [r["drop"]["auc"] for r in res["features"]["cls"]], w,
           label="去掉 ca、thal（11 特征）", color="#DD8452")
    for i, r in enumerate(res["features"]["cls"]):
        ax.text(i - w / 2, r["full"]["auc"] + 0.01, f"{r['full']['auc']:.3f}",
                ha="center", fontsize=7)
        ax.text(i + w / 2, r["drop"]["auc"] + 0.01, f"{r['drop']['auc']:.3f}",
                ha="center", fontsize=7.5)
    ax.set_xticks(xpos)
    ax.set_xticklabels(names, rotation=18, ha="right", fontsize=7.5)
    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel("AUC")
    ax.set_title("图 14a  分类：去掉 ca/thal 后 AUC 一律下降")
    ax.legend(fontsize=7.5)

    ax = axes[1]
    names = [r["model"].replace("回归树 ", "树 ").replace("岭回归 ", "岭 ") for r in res["features"]["reg"]]
    xpos = np.arange(len(names))
    ax.bar(xpos - w / 2, [r["full"]["r2"] for r in res["features"]["reg"]], w,
           label="全部 13 特征", color="#55A868")
    ax.bar(xpos + w / 2, [r["drop"]["r2"] for r in res["features"]["reg"]], w,
           label="去掉 ca、thal（11 特征）", color="#C44E52")
    for i, r in enumerate(res["features"]["reg"]):
        ax.text(i - w / 2, r["full"]["r2"] + 0.008, f"{r['full']['r2']:.3f}",
                ha="center", fontsize=7.5)
        ax.text(i + w / 2, r["drop"]["r2"] + 0.008, f"{r['drop']['r2']:.3f}",
                ha="center", fontsize=7.5)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xticks(xpos)
    ax.set_xticklabels(names, rotation=18, ha="right", fontsize=7.5)
    ax.set_ylabel("R²")
    ax.set_title("图 14b  回归：岭回归大幅下降，回归树随深度方向不一")
    ax.legend(fontsize=7.5)
    fig.suptitle("图 14  特征消融（固定 5 折）：同一组特征在不同模型上的作用方向并不一致",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_abl_features.png")
    plt.close(fig)

    # ---- 图 15：标准化对照
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.5))
    for ax, key, title in [(axes[0], "linear", "线性核"), (axes[1], "rbf", "RBF 核（γ=scale）")]:
        rows = res["scaling"][key]
        cs = [r["C"] for r in rows]
        ax.semilogx(cs, [r["scaled"]["auc"] for r in rows], "o-", label="标准化后")
        ax.semilogx(cs, [r["raw"]["auc"] for r in rows], "s--", label="不标准化")
        ax.set_xlabel("C（对数轴）")
        ax.set_ylabel("五折 CV AUC")
        ax.set_ylim(0.45, 1.0)
        ax.set_title(f"图 15{'a' if key == 'linear' else 'b'}  {title}：标准化前后的 C 曲线", fontsize=9.5)
        ax.legend(fontsize=8)
    fig.suptitle("图 15  预处理对照：不标准化时 SVM 的最优 C 发生漂移、整体水平也下降", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_abl_scaling.png")
    plt.close(fig)

    # ---- 图 16：单次划分 vs 五折
    ss = res["single_split"]["by_depth"]["3"]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ax.plot(range(1, len(ss["r2_list"]) + 1), ss["r2_list"], "o-", color="#4C72B0",
            label="80/20 单次划分 R²（10 个种子）")
    ax.axhline(ss["cv5_r2"], ls="--", color="#C44E52",
               label=f"固定五折 R²={ss['cv5_r2']:.3f}")
    ax.fill_between([0.5, 10.5], ss["r2_min"], ss["r2_max"], color="gray", alpha=0.12)
    ax.set_xlim(0.5, 10.5)
    ax.set_xlabel("随机种子序号（种子 = 42 + i）")
    ax.set_ylabel("R²（max_depth=3 回归树）")
    ax.set_title("图 16  一次划分的 R² 可以偏离五折结果 "
                 f"{ss['spread']:.3f}（区间 {ss['r2_min']:.3f}–{ss['r2_max']:.3f}）")
    ax.legend(fontsize=8)
    fig.savefig(fig_dir / "fig_abl_single_split.png")
    plt.close(fig)

    # ---- 图 17：模型容量（多项式 + 强正则）
    rows = res["capacity"]["poly"]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.semilogx([r["alpha"] for r in rows], [r["r2"] for r in rows], "o-",
                label="二次多项式特征 + 岭回归")
    ax.axhline(res["capacity"]["linear_ridge"]["r2"], ls="--", color="#C44E52",
               label=f"线性岭回归 R²={res['capacity']['linear_ridge']['r2']:.3f}")
    ax.axhline(0, color="gray", lw=0.8, ls="-.")
    ax.set_xlabel("alpha（对数轴）")
    ax.set_ylabel("五折 CV R²")
    ax.set_title("图 17  增加模型容量（104 个二次项）并未带来提升")
    ax.legend(fontsize=8)
    fig.savefig(fig_dir / "fig_abl_capacity.png")
    plt.close(fig)

    # ---- 图 18：回归当分类器的阈值曲线
    thr = res["reg_as_cls"]["thresholds"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.4))
    for ax, metric, title in [(axes[0], "accuracy", "accuracy"), (axes[1], "f1", "F1")]:
        for name, color in [("回归树 max_depth=3", "#4C72B0"), ("岭回归 alpha=10", "#DD8452")]:
            rows2 = [r for r in thr if r["model"] == name]
            ax.plot([r["threshold"] for r in rows2], [r[metric] for r in rows2], "o-",
                    label=name, color=color)
        svm_best = max(res["reg_as_cls"]["classifiers"].items(), key=lambda kv: kv[1]["auc"])
        ax.axhline(svm_best[1][metric], ls="--", color="green", lw=1.2,
                   label=f"{svm_best[0]} 的 {metric}={svm_best[1][metric]:.3f}")
        ax.set_xlabel("把回归预测值二值化的阈值")
        ax.set_ylabel(metric)
        ax.set_ylim(0.4, 1.0)
        ax.set_title(f"图 18{'a' if metric == 'accuracy' else 'b'}  {title} 随阈值变化", fontsize=9.5)
        ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("图 18  回归模型当分类器：阈值选择直接决定它与 SVM 的高低", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_abl_reg_as_cls.png")
    plt.close(fig)

    # ---- 图 19：分类线 vs 回归线的特征重要性
    imp = res["importance"]
    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    xpos = np.arange(len(C.FEATURES))
    w = 0.4
    cs = np.array(imp["cls_coef"]) / np.abs(imp["cls_coef"]).max()
    rs = np.array(imp["reg_coef"]) / np.abs(imp["reg_coef"]).max()
    ax.bar(xpos - w / 2, cs, w, label="分类线：线性 SVM 系数（归一化）", color="#4C72B0")
    ax.bar(xpos + w / 2, rs, w, label="回归线：岭回归系数（归一化）", color="#DD8452")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(xpos)
    ax.set_xticklabels(C.FEATURES, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("归一化系数")
    ax.set_title(f"图 19  两条任务线的重要特征高度重合（|系数| 的 Spearman ρ={imp['spearman_abs']:.2f}，"
                 f"前 5 名重合 {imp['overlap_top5']}/5）", fontsize=9.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_abl_importance.png")
    plt.close(fig)


# ---------------------------------------------------------------- 主流程
def main(data_dir: str | None = None, verbose: bool = True) -> dict:
    root = Path(__file__).resolve().parent
    fig_dir, res_dir = C.output_dirs(root)
    ddir = C.find_data_dir(data_dir)
    df, X, num = C.load_dataset(ddir)
    cv = C.load_splits(ddir)
    y_cls = (num > 0).astype(int)
    y_reg = num.astype(float)

    if verbose:
        print("=" * 78)
        print(f"4.5 消融与对照实验 · 数据 {ddir}   n={len(num)}")
        print("=" * 78)

    out = {"n": int(len(num))}

    out["features"] = ablation_features(X, y_cls, y_reg, cv)
    out["scaling"] = ablation_scaling(X, y_cls, cv)
    out["single_split"] = ablation_single_split(X, y_cls, y_reg, cv)
    out["capacity"] = ablation_capacity(X, y_reg, cv)
    out["reg_as_cls"] = regression_as_classifier(X, y_cls, y_reg, cv)
    out["importance"] = importance_agreement(X, y_cls, y_reg, cv)

    save_outputs(out, fig_dir, res_dir, X, y_cls, y_reg, cv, verbose)
    return out


def save_outputs(out, fig_dir, res_dir, X, y_cls, y_reg, cv, verbose) -> None:
    C.save_json(res_dir / "ablations.json", out)
    make_figures(out, fig_dir, X, y_cls, y_reg, cv)

    # ---- 表 C1：特征消融（分类）
    rows = []
    for r in out["features"]["cls"]:
        rows.append([r["model"], r["full"]["auc"], r["drop"]["auc"], r["delta"]["auc"],
                     r["full"]["f1"], r["drop"]["f1"], r["delta"]["f1"]])
    tab_c1 = C.md_table(["分类模型", "全特征 AUC", "去 ca/thal AUC", "ΔAUC",
                         "全特征 F1", "去 ca/thal F1", "ΔF1"], rows, align="l" + "r" * 6)

    # ---- 表 C2：特征消融（回归）
    rows = []
    for r in out["features"]["reg"]:
        rows.append([r["model"], r["full"]["r2"], r["drop"]["r2"], r["delta"]["r2"],
                     r["full"]["mae"], r["drop"]["mae"], r["delta"]["mae"]])
    tab_c2 = C.md_table(["回归模型", "全特征 R²", "去 ca/thal R²", "ΔR²",
                         "全特征 MAE", "去 ca/thal MAE", "ΔMAE"], rows, align="l" + "r" * 6)

    # ---- 表 C3：标准化对照（线性核）
    rows = []
    for r in out["scaling"]["linear"]:
        rows.append([r["C"], r["scaled"]["auc"], r["raw"]["auc"],
                     r["scaled"]["f1"], r["raw"]["f1"],
                     r["scaled"]["overfit_gap"], r["raw"]["overfit_gap"]])
    tab_c3 = C.md_table(["C", "AUC（标准化）", "AUC（不标准化）", "F1（标准化）",
                         "F1（不标准化）", "训练-CV 缺口（标准化）", "训练-CV 缺口（不标准化）"],
                        rows, align="r" * 7)

    # ---- 表 C4：标准化对照（RBF 核）
    rows = []
    for r in out["scaling"]["rbf"]:
        rows.append([r["C"], r["scaled"]["auc"], r["raw"]["auc"],
                     r["scaled"]["f1"], r["raw"]["f1"]])
    tab_c4 = C.md_table(["C", "AUC（标准化）", "AUC（不标准化）", "F1（标准化）", "F1（不标准化）"],
                        rows, align="r" * 5)

    # ---- 表 C5：单次划分
    rows = []
    for d, s in out["single_split"]["by_depth"].items():
        rows.append([f"max_depth={d}", s["cv5_r2"], s["r2_mean"], s["r2_min"], s["r2_max"],
                     s["r2_std"], s["spread"], f"{s['n_below_cv5']}/10"])
    tab_c5 = C.md_table(["模型", "固定五折 R²", "10 次单划分均值", "最小值", "最大值",
                         "标准差", "极差", "低于五折的次数"], rows, align="l" + "r" * 7)

    # ---- 表 C6：模型容量
    rows = [[r["alpha"], r["n_features"], r["r2"], r["mae"], r["rmse"], r["train_r2"],
             r["overfit_gap"]] for r in out["capacity"]["poly"]]
    tab_c6 = C.md_table(["alpha", "特征数", "R²", "MAE", "RMSE", "训练 R²", "训练-CV 缺口"],
                        rows, align="rrrrrrr")

    # ---- 表 C7：回归当分类器（分数法）
    rows = []
    for name, s in out["reg_as_cls"]["scores"].items():
        rows.append([name, s["auc_from_regression_score"], s["pred_range"][0],
                     s["pred_range"][1]])
    for name, m in out["reg_as_cls"]["classifiers"].items():
        rows.append([name, m["auc"], "—", "—"])
    tab_c7 = C.md_table(["模型", "AUC", "预测最小值", "预测最大值"], rows, align="lrrr")

    # ---- 表 C8：回归当分类器（阈值法）
    rows = [[r["model"], r["threshold"], r["accuracy"], r["precision"], r["recall"],
             r["f1"], r["n_positive"]] for r in out["reg_as_cls"]["thresholds"]]
    for name, m in out["reg_as_cls"]["classifiers"].items():
        rows.append([name + "（默认 0 阈值）", "—", m["accuracy"], m["precision"],
                     m["recall"], m["f1"], "—"])
    tab_c8 = C.md_table(["模型", "阈值", "accuracy", "precision", "recall", "F1",
                         "预测为正例数"], rows, align="lr" + "r" * 5)

    # ---- 表 C9：两条任务线的重要特征
    imp = out["importance"]
    rows = [[f, imp["cls_coef"][i], imp["reg_coef"][i],
             imp["cls_order"].index(f) + 1, imp["reg_order"].index(f) + 1]
            for i, f in enumerate(C.FEATURES)]
    rows.sort(key=lambda r: r[3])
    tab_c9 = C.md_table(["特征", "线性 SVM 系数（分类）", "岭回归系数（回归）",
                         "分类排名", "回归排名"], rows, align="lrrrr")

    fc = out["features"]["cls"]
    fr = out["features"]["reg"]
    md = []
    md.append("### 表 C1  特征消融 · 分类（去掉 ca 与 thal）\n")
    md.append(tab_c1)
    md.append("")
    md.append(C.interpret_line(
        f"去掉两列后 4 个 SVM 配置的 AUC 全部下降（"
        f"{fc[0]['delta']['auc']:+.3f}、{fc[1]['delta']['auc']:+.3f}、"
        f"{fc[2]['delta']['auc']:+.3f}、{fc[3]['delta']['auc']:+.3f}），"
        f"方向完全一致：这两列携带的是与标签直接同源的信息（ca 来自造影本身），"
        f"去掉后模型只能靠负荷试验与常规指标，AUC 回落到 "
        f"{fc[0]['drop']['auc']:.3f}–{max(r['drop']['auc'] for r in fc):.3f}。"))

    md.append("\n### 表 C2  特征消融 · 回归（去掉 ca 与 thal）\n")
    md.append(tab_c2)
    md.append("")
    md.append(C.interpret_line(
        f"回归线的方向并不一致：岭回归 R² 下降 {abs(fr[3]['delta']['r2']):.3f}"
        f"（{fr[3]['full']['r2']:.3f}→{fr[3]['drop']['r2']:.3f}），"
        f"但回归树在不同深度上方向相反——深度 3 时 R² 上升 "
        f"{fr[0]['delta']['r2']:+.3f}（{fr[0]['full']['r2']:.3f}→{fr[0]['drop']['r2']:.3f}），"
        f"深度 4 时又下降 {fr[1]['delta']['r2']:+.3f}；ccp 剪枝后的树同样上升 "
        f"{fr[2]['delta']['r2']:+.3f}。原因是离散的 ca/thal 让树在根节点附近就能切出"
        f"纯度较高的大块，一旦拿掉，同样深度的树被迫在连续特征上多切几刀，"
        f"浅树因此意外受益、稍深的树则因切分更碎而受损——"
        f"这与 README 中“回归树去掉 ca/thal 反而变好”的现象一致，"
        f"也说明“去掉某特征的影响”必须按模型分别报告，不能只报一个数。"))

    md.append("\n### 表 C3  预处理对照 · 线性核（标准化 vs 不标准化）\n")
    md.append(tab_c3)
    md.append("")
    md.append(C.interpret_line(
        f"不标准化时线性核的 C 曲线整体下移，且劣化集中在小 C 端：C=0.01 时 AUC 从 "
        f"{out['scaling']['linear'][0]['scaled']['auc']:.3f} 掉到 "
        f"{out['scaling']['linear'][0]['raw']['auc']:.3f}、F1 从 "
        f"{out['scaling']['linear'][0]['scaled']['f1']:.3f} 掉到 "
        f"{out['scaling']['linear'][0]['raw']['f1']:.3f}；C≥0.1 后两条曲线几乎重合"
        f"（差值 ≤{max(abs(r['scaled']['auc'] - r['raw']['auc']) for r in out['scaling']['linear'][1:]):.3f}）。"
        f"因此“最优 C”确实发生了漂移：标准化下由 C=0.01 取胜，不标准化下要退到 C="
        f"{out['scaling']['best_C_linear']['raw']:g} 才最好——"
        f"因为强正则时惩罚项被 chol（~10²）这类大尺度特征吃满，"
        f"小尺度特征（oldpeak ~10⁰）需要更大的 C 才能获得同等权重。"))

    md.append("\n### 表 C4  预处理对照 · RBF 核（标准化 vs 不标准化）\n")
    md.append(tab_c4)
    md.append("")
    raw_g = out["scaling"]["rbf_raw_gamma_grid"]
    ge = out["scaling"]["gamma_scale_effective"]
    best_raw_g = max(raw_g, key=lambda r: r["auc"])
    md.append(C.interpret_line(
        f"RBF 核对预处理的敏感度远大于线性核：不标准化时 γ=scale 实际只取到 {ge['raw']:.2e}"
        f"（标准化后是 {ge['scaled']:.3f}），因为整块矩阵的方差被 chol 这类大方差特征主导"
        f"（原始合并方差 {ge['raw_pooled_var']:.0f}，标准化后为 1，相差约四个数量级）。"
        f"于是最优 C 从 {out['scaling']['best_C_rbf']['scaled']:g} 漂移到 "
        f"{out['scaling']['best_C_rbf']['raw']:g}，最高 AUC 只有 "
        f"{max(r['raw']['auc'] for r in out['scaling']['rbf']):.3f}，"
        f"而标准化下能到 {max(r['scaled']['auc'] for r in out['scaling']['rbf']):.3f}。"
        f"另行显式扫 γ（固定 C=1）也印证这一点：γ={best_raw_g['gamma']:g} 时最好"
        f"（AUC {best_raw_g['auc']:.3f}），γ 增大到 0.1 就退化成全判负（F1 "
        f"{raw_g[-1]['f1']:.3f}）——核宽度必须与特征量纲一起解释，"
        f"脱离预处理谈“最优 C”没有意义。"))

    md.append("\n### 表 C5  单次 80/20 划分 vs 固定五折（回归树）\n")
    md.append(tab_c5)
    md.append("")
    s3 = out["single_split"]["by_depth"]["3"]
    md.append(C.interpret_line(
        f"max_depth=3 的 10 次单划分 R² 在 {s3['r2_min']:.3f}–{s3['r2_max']:.3f} 之间摆动，"
        f"极差 {s3['spread']:.3f}、标准差 {s3['r2_std']:.3f}，而固定五折给出 "
        f"{s3['cv5_r2']:.3f}（折间标准差 {s3['cv5_r2_fold_std']:.3f}）；"
        f"10 次里有 {s3['n_below_cv5']} 次低于五折结果。"
        f"仅凭一次划分就下结论，偏差可达 ±{s3['spread'] / 2:.3f}，"
        f"足以把“这个模型比那个好”的结论颠倒过来。"))

    md.append("\n### 表 C6  模型容量对照：岭回归 + 二次多项式特征\n")
    md.append(tab_c6)
    md.append("")
    cap = out["capacity"]
    md.append(C.interpret_line(
        f"把 13 个特征扩成 {cap['poly'][0]['n_features']} 个二次项后，即使把 α 加到 "
        f"{cap['best']['alpha']:g}，最好的 R² 也只有 {cap['best']['r2']:.3f}，"
        f"低于线性岭回归的 {cap['linear_ridge']['r2']:.3f}；"
        f"α=0.1 时训练 R²={cap['poly'][0]['train_r2']:.3f} 而 CV R²={cap['poly'][0]['r2']:.3f}，"
        f"缺口 {cap['poly'][0]['overfit_gap']:.3f}——容量增加带来的是方差而非偏差的改善。"))

    md.append("\n### 表 C7  回归模型当分类器（方式 a：直接把预测值当分数算 AUC）\n")
    md.append(tab_c7)
    md.append("")
    rs = out["reg_as_cls"]
    md.append(C.interpret_line(
        f"从未见过类别标签的两个回归模型，其连续预测值的 AUC 分别为 "
        f"{rs['scores']['回归树 max_depth=3']['auc_from_regression_score']:.3f}（回归树）与 "
        f"{rs['scores']['岭回归 alpha=10']['auc_from_regression_score']:.3f}（岭回归），"
        f"后者已经接近最好的 SVM 分类器"
        f"（{max(m['auc'] for m in rs['classifiers'].values()):.3f}）——"
        f"因为 num 的数值大小本身就带着“是否 >0”的排序信息。"))

    md.append("\n### 表 C8  回归模型当分类器（方式 b：按阈值二值化）\n")
    md.append(tab_c8)
    md.append("")
    best_acc = max(rs["thresholds"], key=lambda r: r["accuracy"])
    svm_best = max(rs["classifiers"].items(), key=lambda kv: kv[1]["f1"])
    low = [r for r in rs["thresholds"] if r["threshold"] == 0.3]
    ridge_t1 = next(r for r in rs["thresholds"]
                    if r["model"].startswith("岭回归") and r["threshold"] == 1.0)
    tree_t05 = next(r for r in rs["thresholds"]
                    if r["model"].startswith("回归树") and r["threshold"] == 0.5)
    tree_t1 = next(r for r in rs["thresholds"]
                   if r["model"].startswith("回归树") and r["threshold"] == 1.0)
    md.append(C.interpret_line(
        f"阈值决定结论：阈值 0.3 时两个回归模型都明显不如 SVM"
        f"（accuracy {low[0]['accuracy']:.3f} / {low[1]['accuracy']:.3f} vs "
        f"{svm_best[1]['accuracy']:.3f}），因为大量 num=0 的样本被推过阈值；"
        f"阈值提到 1.0 时岭回归反而反超——accuracy {ridge_t1['accuracy']:.3f}、"
        f"F1 {ridge_t1['f1']:.3f}，均高于最佳 SVM 的 {svm_best[1]['accuracy']:.3f} / "
        f"{svm_best[1]['f1']:.3f}；回归树则在阈值 0.5 最好（F1 {tree_t05['f1']:.3f}），"
        f"到 1.0 掉到 {tree_t1['f1']:.3f}。"
        f"所以“回归模型不如分类器”只对某些阈值成立，换个阈值就会反超；"
        f"而阈值本身应当由临床代价（漏诊 vs 误转诊）决定，不能事后挑一个让数字好看的。"))

    md.append("\n### 表 C9  分类线与回归线的重要特征是否重合（3.1 的一致性自检）\n")
    md.append(tab_c9)
    md.append("")
    md.append(C.interpret_line(
        f"两条线的 |系数| 排序 Spearman ρ={imp['spearman_abs']:.3f}，前 5 名重合 "
        f"{imp['overlap_top5']}/5（分类：{'、'.join(imp['top5_cls'])}；"
        f"回归：{'、'.join(imp['top5_reg'])}），符号不一致的特征有 "
        f"{len(imp['sign_disagreement'])} 个"
        f"（{('、'.join(imp['sign_disagreement'])) or '无'}）。"
        f"两条任务线指向同一批重要特征，说明两个模型的实现都没有明显错位。"))

    C.save_text(res_dir / "ablations_tables.md", "\n".join(md))

    if verbose:
        print("表 C1 特征消融（分类）")
        print(tab_c1)
        print("\n表 C2 特征消融（回归）")
        print(tab_c2)
        print("\n表 C5 单次划分")
        print(tab_c5)
        print("\n表 C8 回归当分类器（阈值法）")
        print(tab_c8)
        print(f"[ablations] 表与图已写入 {res_dir.name}/ 与 {fig_dir.name}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="4.5 消融与对照实验")
    ap.add_argument("--data-dir", default=None, help="assignment4-data 目录")
    args = ap.parse_args()
    main(args.data_dir)
