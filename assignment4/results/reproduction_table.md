### 表 0  复现核对表（课程基线 vs 我的管线，固定超参、固定 5 折）

| 方法 | 指标 | 基线 | 我的 | 差值 |
| :--- | :--- | ---: | ---: | ---: |
| 分类·KNN (k=5) | accuracy | 0.822 | 0.822 | 0.000 |
| 分类·KNN (k=5) | precision | 0.825 | 0.825 | 0.000 |
| 分类·KNN (k=5) | recall | 0.777 | 0.777 | -0.000 |
| 分类·KNN (k=5) | f1 | 0.800 | 0.800 | -0.000 |
| 分类·KNN (k=5) | auc | 0.882 | 0.882 | 0.000 |
| 分类·Naive Bayes | accuracy | 0.855 | 0.855 | -0.000 |
| 分类·Naive Bayes | precision | 0.863 | 0.863 | -0.000 |
| 分类·Naive Bayes | recall | 0.820 | 0.820 | -0.000 |
| 分类·Naive Bayes | f1 | 0.838 | 0.838 | 0.000 |
| 分类·Naive Bayes | auc | 0.902 | 0.902 | -0.000 |
| 分类·Logistic Regression | accuracy | 0.832 | 0.832 | -0.000 |
| 分类·Logistic Regression | precision | 0.830 | 0.830 | -0.000 |
| 分类·Logistic Regression | recall | 0.798 | 0.798 | -0.000 |
| 分类·Logistic Regression | f1 | 0.813 | 0.813 | -0.000 |
| 分类·Logistic Regression | auc | 0.912 | 0.912 | -0.000 |
| 分类·SVM (linear) | accuracy | 0.835 | 0.835 | 0.000 |
| 分类·SVM (linear) | precision | 0.837 | 0.837 | 0.000 |
| 分类·SVM (linear) | recall | 0.798 | 0.798 | -0.000 |
| 分类·SVM (linear) | f1 | 0.815 | 0.815 | 0.000 |
| 分类·SVM (linear) | auc | 0.910 | 0.910 | 0.000 |
| 分类·SVM (RBF) | accuracy | 0.838 | 0.838 | 0.000 |
| 分类·SVM (RBF) | precision | 0.853 | 0.853 | 0.000 |
| 分类·SVM (RBF) | recall | 0.784 | 0.784 | 0.000 |
| 分类·SVM (RBF) | f1 | 0.815 | 0.815 | 0.000 |
| 分类·SVM (RBF) | auc | 0.898 | 0.898 | -0.000 |
| 分类·Decision Tree (d=3) | accuracy | 0.779 | 0.779 | -0.000 |
| 分类·Decision Tree (d=3) | precision | 0.766 | 0.766 | 0.000 |
| 分类·Decision Tree (d=3) | recall | 0.747 | 0.747 | -0.000 |
| 分类·Decision Tree (d=3) | f1 | 0.755 | 0.755 | 0.000 |
| 分类·Decision Tree (d=3) | auc | 0.809 | 0.809 | 0.000 |
| 回归·Linear Regression | r2 | 0.523 | 0.523 | 0.000 |
| 回归·Linear Regression | mae | 0.635 | 0.635 | 0.000 |
| 回归·Linear Regression | rmse | 0.842 | 0.842 | -0.000 |
| 回归·Ridge (alpha=1) | r2 | 0.523 | 0.523 | -0.000 |
| 回归·Ridge (alpha=1) | mae | 0.635 | 0.635 | 0.000 |
| 回归·Ridge (alpha=1) | rmse | 0.842 | 0.842 | 0.000 |
| 回归·Lasso (alpha=0.01) | r2 | 0.525 | 0.525 | 0.000 |
| 回归·Lasso (alpha=0.01) | mae | 0.633 | 0.633 | -0.000 |
| 回归·Lasso (alpha=0.01) | rmse | 0.840 | 0.840 | 0.000 |
| 回归·SVR (RBF, C=1) | r2 | 0.431 | 0.431 | 0.000 |
| 回归·SVR (RBF, C=1) | mae | 0.660 | 0.660 | -0.000 |
| 回归·SVR (RBF, C=1) | rmse | 0.913 | 0.913 | 0.000 |
| 回归·Regression Tree (d=3) | r2 | 0.292 | 0.292 | -0.000 |
| 回归·Regression Tree (d=3) | mae | 0.712 | 0.712 | -0.000 |
| 回归·Regression Tree (d=3) | rmse | 1.014 | 1.014 | 0.000 |

**我从这张表里读出了什么：** 45 项指标的最大绝对差值 0.0000，全部落在 0.01 容差内；说明我的预处理链（中位数填补→标准化→模型，全部包在 Pipeline 内）、折划分与指标口径与课程基线一致，后续调参结果可以与基线直接对照。
