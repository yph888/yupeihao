# Assignment 4 · 医学数据的分类与回归

UCI Heart Disease（Cleveland，303 例 × 13 特征）上的两条任务线：
**分类**（`num > 0`，是否需转诊造影）与 **回归**（`num` 0–4，狭窄严重程度）。

## 快速开始

```bash
pip install -r requirements.txt

# 数据目录默认自动探测 ../assignment4-data（或 ../assignment4-data/assignment4-data）
python main.py

# 也可显式指定
python main.py --data-dir /path/to/assignment4-data

# 只跑分类与回归两条主线（跳过消融）
python main.py --quick
```

全部实验约 140 秒完成。产物：

* `figures/`：报告引用的 21 张图；
* `results/`：各类 JSON（机读）与 Markdown 表格，`all_tables.md` 为全部表格汇总；
* `report.md`：实验报告；`analysis.md`：4.6 三道讨论题的完整回答。

数据文件（`heart_cleveland.csv`、`splits.json`、`baselines.py`）由课程提供，不随代码提交。

## 文件说明

| 文件 | 内容 |
|---|---|
| `common.py` | 数据读取、固定 5 折载入、Pipeline、交叉验证评估、表格与绘图工具（报告数字的唯一来源） |
| `classify.py` | Task A：两核对比、线性核 C 扫描、RBF 核 C×γ 网格、AUC 口径校验、混淆矩阵 |
| `regress.py` | Task B：max_depth 扫描、`ccp_alpha` 后剪枝与树结构图、岭/Lasso 的 α 扫描与系数解读、R²/MAE 逆序分析 |
| `ablations.py` | 4.5 四项消融、讨论题 3 的"回归当分类器"、两条任务线的特征重要性一致性 |
| `main.py` | 一键复现：数据探索 → 复现核对 → 三个任务脚本 → 汇总全部表格 |
| `analysis.md` | 4.6 讨论题（三题，各 5–8 句） |
| `report.md` | 实验报告 |

## 可复现性

* 随机种子固定为 `42`（`common.SEED`），所有实验确定、可重复；
* 指标一律由 `common.run_classifier_cv` / `run_regressor_cv` 产生，预处理（中位数填补 →
  标准化 → 模型）全部包在 `Pipeline` 内、只在折内拟合；
* AUC 一律用连续分数（`decision_function`）计算；
* 同一输入连续运行两次，输出逐位一致。
