"""Assignment 4 公共工具模块。

本模块集中实现三条任务线（分类、回归、消融实验）共用的部分：
    * 数据读取与固定 5 折划分的载入（严格使用课程提供的 splits.json）；
    * 统一的预处理链（中位数填补 -> 标准化（可选）-> 模型），全部包在 Pipeline 内，
      保证预处理只在本折训练集上拟合；
    * 交叉验证评估：逐折计算指标（与参考基线 baselines.py 的口径完全一致），
      同时保留 out-of-fold 预测，用于混淆矩阵、逐类指标与误差分析；
    * 报告表格与图片的统一格式。

设计原则：任何在报告中出现的数字都必须能由本模块的同一个函数重新算出，
因此所有脚本都只调用这里的 `run_classifier_cv` / `run_regressor_cv`。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------- 全局常量
SEED = 42                      # 所有随机性的唯一来源
N_FOLDS = 5

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]
# 来自造影 / 核素灌注检查的"确诊之后"特征，用于 4.5 消融 1
POST_DIAGNOSTIC = ["ca", "thal"]

CLS_METRICS = ["accuracy", "precision", "recall", "f1", "auc"]


# ---------------------------------------------------------------- 路径处理
def find_data_dir(explicit: str | None = None) -> Path:
    """定位 assignment4-data 目录（含 heart_cleveland.csv 与 splits.json）。

    课程要求数据目录不随代码提交，因此这里按若干候选位置探测；
    也可用命令行参数 --data-dir 显式指定。
    """
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if (p / "heart_cleveland.csv").exists():
            return p
        raise FileNotFoundError(f"--data-dir 下找不到 heart_cleveland.csv: {p}")

    here = Path(__file__).resolve().parent
    candidates = [
        here / "assignment4-data",
        here.parent / "assignment4-data",
        here.parent / "assignment4-data" / "assignment4-data",
        here / "data",
        Path.cwd() / "assignment4-data",
        Path.cwd() / "assignment4-data" / "assignment4-data",
    ]
    for c in candidates:
        if (c / "heart_cleveland.csv").exists() and (c / "splits.json").exists():
            return c.resolve()
    raise FileNotFoundError(
        "找不到 assignment4-data 目录（需要 heart_cleveland.csv 与 splits.json）。\n"
        "请把课程提供的数据目录放在项目同级位置，或显式传入 --data-dir。"
    )


def output_dirs(root: Path | None = None) -> tuple[Path, Path]:
    """返回 (figures 目录, results 目录)，不存在则创建。"""
    root = Path(root) if root else Path(__file__).resolve().parent
    fig = root / "figures"
    res = root / "results"
    fig.mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)
    return fig, res


# ---------------------------------------------------------------- 数据读取
def load_dataset(data_dir: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """读取 CSV，返回 (df, X, num)。

    说明：
      * CSV 中空的 `ca`（4 个）与 `thal`（2 个）被 pandas 读成 NaN，交由 Pipeline
        内的 SimpleImputer(strategy="median") 处理——即缺失填补只在本折训练集上
        估计中位数，绝不使用测试折或全表统计量；
      * `num` 是标签，0-4 级狭窄严重程度；`num > 0` 即"存在显著狭窄"。
    """
    df = pd.read_csv(data_dir / "heart_cleveland.csv")
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"CSV 缺少特征列: {missing}")
    X = df[FEATURES].to_numpy(dtype=float)   # 空单元格 -> NaN
    num = df["num"].to_numpy(dtype=float)    # 回归标签
    return df, X, num


def load_splits(data_dir: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    """读取课程固定的 5 折划分，返回 [(train_idx, test_idx), ...]。

    与 baselines.py 中的 load_splits 完全等价：测试折取自 splits.json，
    训练折为其余全部样本。作业明确要求不得自行重新划分。
    """
    with open(data_dir / "splits.json", encoding="utf-8") as f:
        folds = json.load(f)["cleveland"]["folds"]
    n = sum(len(f) for f in folds)
    all_idx = np.arange(n)
    cv = [(np.setdiff1d(all_idx, np.asarray(te)), np.asarray(te)) for te in folds]
    # 一致性自检：测试折互不重叠且覆盖全表
    covered = np.concatenate([te for _, te in cv])
    assert len(covered) == n and len(np.unique(covered)) == n, "splits.json 划分异常"
    return cv


# ---------------------------------------------------------------- 预处理链
def make_pipeline(model, scale: bool, impute: bool = True) -> Pipeline:
    """统一预处理链：中位数填补 -> 标准化（可选） -> 模型。

    树模型不做标准化（划分只依赖特征值的大小顺序，单调变换不改变分裂点），
    SVM / 岭回归 / Lasso 必须标准化（否则惩罚项与核的尺度会被量纲主导）。
    """
    steps = []
    if impute:
        steps.append(("impute", SimpleImputer(strategy="median")))
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def impute_matrix(X: np.ndarray, fit_on: np.ndarray | None = None) -> np.ndarray:
    """把中位数填补单独抽出来，供"非评估性"的结构分析使用。

    仅用于 cost_complexity_pruning_path、plot_tree 这类需要一份完整数值矩阵的场合；
    **所有指标一律走 Pipeline**，绝不用本函数先填补再评估（那会造成折外信息泄漏）。
    fit_on 给出时只用它估计中位数（例如只在本折训练集上估）。
    """
    imp = SimpleImputer(strategy="median")
    if fit_on is None:
        return imp.fit_transform(X)
    imp.fit(fit_on)
    return imp.transform(X)


# ---------------------------------------------------------------- 打分函数
def decision_scores(pipe: Pipeline, X: np.ndarray) -> np.ndarray:
    """取模型的连续分数（AUC 必须用连续分数，不能用 predict 的硬标签）。

    * SVC 默认 probability=False，用 decision_function（到超平面的有符号距离）；
    * 其余模型若只有 predict_proba，取正类概率。
    两种情况都随分数增大而更倾向正类，AUC 口径一致。
    """
    if hasattr(pipe, "decision_function"):
        s = pipe.decision_function(X)
        return np.asarray(s, dtype=float).ravel()
    proba = pipe.predict_proba(X)
    return np.asarray(proba[:, 1], dtype=float)


def _tree_stats(pipe: Pipeline) -> tuple[float, float, float]:
    """从 Pipeline 中取出树模型的 (叶节点数, 树深, 平均叶样本数)。非树模型返回 (nan, nan, nan)。"""
    model = pipe.named_steps["model"]
    if not hasattr(model, "get_n_leaves"):
        return float("nan"), float("nan"), float("nan")
    n_leaves = model.get_n_leaves()
    depth = model.get_depth()
    n_train = int(model.tree_.n_node_samples[0])
    return float(n_leaves), float(depth), n_train / max(n_leaves, 1)


# ---------------------------------------------------------------- 分类评估
def run_classifier_cv(model, X, y, cv, scale: bool = True,
                      return_model: bool = False) -> dict:
    """在固定 5 折上评估分类器。

    指标分两层：
      1) 逐折指标 -> 取折均值（与 baselines.py 的 cross_val_score 口径一致，
         便于"复现核对"逐项对齐；折标准差一并保留，用于判断波动幅度）；
      2) out-of-fold 预测 -> 汇总的混淆矩阵、逐类精确率/召回率、合并 AUC。

    返回值中同时含有逐折列表，便于画学习曲线或做配对比较。
    """
    y = np.asarray(y).astype(int)
    n = len(y)
    oof_score = np.full(n, np.nan)
    oof_pred = np.zeros(n, dtype=int)

    keys = ["accuracy", "precision", "recall", "f1", "auc",
            "precision_pos", "recall_pos", "f1_pos", "precision_neg", "recall_neg", "f1_neg"]
    per_fold = {k: [] for k in keys}
    per_fold["train_auc"] = []

    for tr, te in cv:
        pipe = make_pipeline(model, scale)
        pipe.fit(X[tr], y[tr])
        pred = pipe.predict(X[te])
        score = decision_scores(pipe, X[te])
        ytr, yte = y[tr], y[te]

        oof_pred[te] = pred
        oof_score[te] = score

        per_fold["accuracy"].append(accuracy_score(yte, pred))
        per_fold["precision"].append(precision_score(yte, pred, pos_label=1, zero_division=0))
        per_fold["recall"].append(recall_score(yte, pred, pos_label=1, zero_division=0))
        per_fold["f1"].append(f1_score(yte, pred, pos_label=1, zero_division=0))
        per_fold["auc"].append(roc_auc_score(yte, score))
        # 逐类（正例 = num>0 即 1；负例 = 0）
        per_fold["precision_pos"].append(precision_score(yte, pred, pos_label=1, zero_division=0))
        per_fold["recall_pos"].append(recall_score(yte, pred, pos_label=1, zero_division=0))
        per_fold["f1_pos"].append(f1_score(yte, pred, pos_label=1, zero_division=0))
        per_fold["precision_neg"].append(precision_score(yte, pred, pos_label=0, zero_division=0))
        per_fold["recall_neg"].append(recall_score(yte, pred, pos_label=0, zero_division=0))
        per_fold["f1_neg"].append(f1_score(yte, pred, pos_label=0, zero_division=0))
        # 训练集上的 AUC —— 用于量化过拟合程度（4.2(2) 的 gamma 讨论）
        tr_score = decision_scores(pipe, X[tr])
        per_fold["train_auc"].append(roc_auc_score(ytr, tr_score))

    out = {k: float(np.mean(v)) for k, v in per_fold.items()}
    out.update({f"{k}_std": float(np.std(v)) for k, v in per_fold.items()})
    out["fold"] = {k: [float(x) for x in v] for k, v in per_fold.items()}

    # 合并（out-of-fold）口径
    cm = confusion_matrix(y, oof_pred, labels=[0, 1])
    out["confusion"] = cm.astype(int).tolist()
    tn, fp, fn, tp = cm.ravel()
    out["accuracy_oof"] = float(accuracy_score(y, oof_pred))
    out["precision_oof"] = float(precision_score(y, oof_pred, pos_label=1, zero_division=0))
    out["recall_oof"] = float(recall_score(y, oof_pred, pos_label=1, zero_division=0))
    out["f1_oof"] = float(f1_score(y, oof_pred, pos_label=1, zero_division=0))
    out["auc_oof"] = float(roc_auc_score(y, oof_score))
    out["sensitivity"] = float(tp / (tp + fn)) if (tp + fn) else float("nan")
    out["specificity"] = float(tn / (tn + fp)) if (tn + fp) else float("nan")
    out["sensitivity_fold"] = out["recall"]          # 正类召回 = 敏感性
    out["specificity_fold"] = out["recall_neg"]      # 负类召回 = 特异性
    # 过拟合缺口：训练集 AUC 与交叉验证 AUC 之差
    out["overfit_gap"] = out["train_auc"] - out["auc"]
    out["oof_score"] = oof_score.tolist()
    out["oof_pred"] = oof_pred.tolist()
    out["n"] = int(n)
    if return_model:
        pipe = make_pipeline(model, scale)
        pipe.fit(X, y)
        out["_model"] = pipe
    return out


# ---------------------------------------------------------------- 回归评估
def run_regressor_cv(model, X, y, cv, scale: bool = False,
                     return_model: bool = False) -> dict:
    """在固定 5 折上评估回归器，返回 R² / MAE / RMSE（逐折均值与合并两种口径）。

    额外记录树模型的叶节点数、树深与平均叶样本数（4.3(1) 机制解释所需），
    以及训练集 R²（用于说明"越深越差"来自泛化而非拟合能力）。
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    oof = np.full(n, np.nan)
    per_fold = {"r2": [], "mae": [], "rmse": [], "leaves": [], "depth": [],
                "leaf_size": [], "train_r2": []}

    for tr, te in cv:
        pipe = make_pipeline(model, scale)
        pipe.fit(X[tr], y[tr])
        pred = pipe.predict(X[te])
        oof[te] = pred
        per_fold["r2"].append(r2_score(y[te], pred))
        per_fold["mae"].append(mean_absolute_error(y[te], pred))
        per_fold["rmse"].append(float(np.sqrt(mean_squared_error(y[te], pred))))
        leaves, depth, leaf_size = _tree_stats(pipe)
        per_fold["leaves"].append(leaves)
        per_fold["depth"].append(depth)
        per_fold["leaf_size"].append(leaf_size)
        per_fold["train_r2"].append(r2_score(y[tr], pipe.predict(X[tr])))

    out = {}
    for k, v in per_fold.items():
        arr = np.asarray(v, dtype=float)
        # 非树模型的 leaves/depth/leaf_size 全为 NaN，此时保持 NaN 而不是报警告
        out[k] = float("nan") if arr.size == 0 or np.all(np.isnan(arr)) else float(np.nanmean(arr))
        out[f"{k}_std"] = (float("nan") if arr.size == 0 or np.all(np.isnan(arr))
                           else float(np.nanstd(arr)))
    # RMSE 采用与课程基线相同的口径：先对逐折 MSE 求平均，再开方
    # （而不是对逐折 RMSE 求平均——两者只差 Jensen 不等式的量，但会让复现核对对不上）
    out["rmse"] = float(np.sqrt(np.mean(np.square(per_fold["rmse"]))))
    out["fold"] = {k: [float(x) for x in v] for k, v in per_fold.items()}

    out["r2_oof"] = float(r2_score(y, oof))
    out["mae_oof"] = float(mean_absolute_error(y, oof))
    out["rmse_oof"] = float(np.sqrt(mean_squared_error(y, oof)))
    out["overfit_gap"] = out["train_r2"] - out["r2"]
    out["oof_pred"] = oof.tolist()
    out["n"] = int(n)
    if return_model:
        pipe = make_pipeline(model, scale)
        pipe.fit(X, y)
        out["_model"] = pipe
    return out


def correlation_matrix(X: np.ndarray) -> np.ndarray:
    """特征相关系数矩阵。

    必须用 pandas 的逐对完整观测（pairwise complete）：`ca` 与 `thal` 各有缺失，
    np.corrcoef 遇到 NaN 会把整行整列变成 NaN，从而系统性高估"特征几乎不相关"。
    """
    return pd.DataFrame(X, columns=FEATURES).corr().to_numpy()


def naive_classifier_reference(y) -> dict:
    """分类朴素参考线：全部预测为多数类。"""
    y = np.asarray(y).astype(int)
    p = float(y.mean())
    majority = 1 if p >= 0.5 else 0
    acc = max(p, 1 - p)
    return {"accuracy": acc, "precision": p if majority == 1 else 0.0,
            "recall": 1.0 if majority == 1 else 0.0,
            "f1": (2 * p / (1 + p)) if majority == 1 else 0.0,
            "auc": 0.5, "positive_rate": p, "majority": majority}


def naive_regressor_reference(y, cv) -> dict:
    """回归朴素参考线：全部预测为训练集均值（等价于 R²=0 的常数模型）。"""
    y = np.asarray(y, dtype=float)
    r2s, maes, rmses = [], [], []
    for tr, te in cv:
        m = float(np.mean(y[tr]))
        pred = np.full(len(te), m)
        r2s.append(r2_score(y[te], pred))
        maes.append(mean_absolute_error(y[te], pred))
        rmses.append(float(np.sqrt(mean_squared_error(y[te], pred))))
    return {"r2": float(np.mean(r2s)), "mae": float(np.mean(maes)),
            "rmse": float(np.mean(rmses)),
            "mae_global": float(np.abs(y - y.mean()).mean()),
            "std_global": float(y.std(ddof=0))}


# ---------------------------------------------------------------- 输出格式
def md_table(headers: list[str], rows: list[list], align: str | None = None) -> str:
    """生成 GitHub 风格 Markdown 表格。数值统一保留 3 位小数（字符串原样保留）。

    单元格内的 `|` 会被转义为 `\\|`，否则形如 `|e| > 1` 的文本会把表格撑坏。
    """
    def fmt(v):
        if isinstance(v, float):
            return "—" if np.isnan(v) else f"{v:.3f}"
        return str(v).replace("|", "\\|")

    head = "| " + " | ".join(headers) + " |"
    if isinstance(align, str):
        align = list(align)
    if align and len(align) < len(headers):
        align = list(align) + ["r"] * (len(headers) - len(align))
    sep_cells = []
    for i, h in enumerate(headers):
        if align and align[i] == "l":
            sep_cells.append(":---")
        elif align and align[i] == "r":
            sep_cells.append("---:")
        else:
            sep_cells.append("---")
    sep = "| " + " | ".join(sep_cells) + " |"
    body = ["| " + " | ".join(fmt(c) for c in r) + " |" for r in rows]
    return "\n".join([head, sep] + body)


def save_json(path: Path, obj) -> None:
    """保存 JSON（剔除下划线开头的私有键与 numpy 类型）。"""
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if not str(k).startswith("_")}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return o

    path.write_text(json.dumps(clean(obj), indent=2, ensure_ascii=False), encoding="utf-8")


def save_text(path: Path, text: str) -> None:
    path.write_text(text + "\n", encoding="utf-8")


def setup_matplotlib():
    """统一绘图风格（中文标签使用微软雅黑，缺失时回落到其他 CJK 字体）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "Noto Sans SC", "Source Han Sans CN"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 130
    plt.rcParams["savefig.dpi"] = 130
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["font.size"] = 9.5
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25
    plt.rcParams["axes.axisbelow"] = True
    return plt


def interpret_line(text: str) -> str:
    """报告中每张表下方必须有一句"我从这张表里读出了什么"。"""
    return f"**我从这张表里读出了什么：** {text}"
