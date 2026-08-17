# 模型训练与评估报告

## 实验设计

- 数据：CDC BRFSS 2015 Diabetes Health Indicators
- 任务：预测 `Diabetes_binary`（0 = 无糖尿病；1 = 糖尿病前期或糖尿病）
- 数据划分：80% 训练集 / 20% 测试集
- 划分方式：按目标变量分层，`random_state=42`
- 交叉验证：仅在训练集内进行 5-fold StratifiedKFold，`shuffle=True`，`random_state=42`
- 类别不平衡：Logistic Regression 使用 `class_weight='balanced'`；Random Forest 使用 `class_weight='balanced_subsample'`
- 测试集：只用于最终一次评估，未参与模型选择或交叉验证

## 指标定义

- FPR = FP / (FP + TN)，表示非风险样本被误判为风险样本的比例
- Recall = TP / (TP + FN)，表示风险样本被识别出来的比例
- Specificity = TN / (TN + FP) = 1 - FPR
- ROC-AUC：模型区分正负样本的排序能力
- PR-AUC：类别不平衡场景下 Precision-Recall 曲线下面积

## 交叉验证结果（训练集内部）

| 模型 | 指标 | CV mean | CV std | Train mean | Train-CV gap |
|---|---|---:|---:|---:|---:|
| Logistic Regression | accuracy | 0.7319 | 0.0020 | 0.7321 | 0.0003 |
| Logistic Regression | precision | 0.3118 | 0.0016 | 0.3121 | 0.0003 |
| Logistic Regression | recall | 0.7656 | 0.0021 | 0.7662 | 0.0005 |
| Logistic Regression | f1 | 0.4431 | 0.0015 | 0.4435 | 0.0004 |
| Logistic Regression | roc_auc | 0.8233 | 0.0016 | 0.8235 | 0.0002 |
| Logistic Regression | pr_auc | 0.4060 | 0.0046 | 0.4060 | -0.0000 |
| Logistic Regression | fpr | 0.2736 | 0.0026 | 0.2734 | -0.0002 |
| Logistic Regression | specificity | 0.7264 | 0.0026 | 0.7266 | 0.0002 |
| Random Forest | accuracy | 0.8081 | 0.0014 | 0.8833 | 0.0752 |
| Random Forest | precision | 0.3747 | 0.0033 | 0.5507 | 0.1760 |
| Random Forest | recall | 0.5636 | 0.0068 | 0.8831 | 0.3195 |
| Random Forest | f1 | 0.4501 | 0.0041 | 0.6784 | 0.2282 |
| Random Forest | roc_auc | 0.8172 | 0.0024 | 0.9507 | 0.1335 |
| Random Forest | pr_auc | 0.4047 | 0.0049 | 0.7694 | 0.3647 |
| Random Forest | fpr | 0.1523 | 0.0016 | 0.1166 | -0.0356 |
| Random Forest | specificity | 0.8477 | 0.0016 | 0.8834 | 0.0356 |

其中 `Train-CV gap` 用于粗略观察过拟合：差距越大，说明模型在训练折上的表现相对验证折更好。

## 测试集最终结果

| 模型 | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Specificity | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7315 | 0.3107 | 0.7611 | 0.4413 | 0.8196 | 0.3926 | 0.2733 | 0.7267 | 31734 | 11933 | 1689 | 5380 |
| Random Forest | 0.8010 | 0.3647 | 0.5776 | 0.4471 | 0.8144 | 0.3971 | 0.1628 | 0.8372 | 36556 | 7111 | 2986 | 4083 |

## 结果解释

- `Recall` 较高意味着漏掉风险阳性样本（FN）较少，适合早期筛查场景；但通常会伴随更多 FP。
- `FPR` 较低意味着对非风险样本的误报较少。最终模型选择应根据漏诊和误诊的相对代价决定，而不是只看 Accuracy。
- 如果 Random Forest 的训练指标明显高于 CV/test 指标，说明仍有过拟合迹象；可以进一步调小 `max_depth`、增大 `min_samples_leaf` 或进行参数搜索。
- Logistic Regression 的系数和 Random Forest 的 feature importance 仅是模型解释，不代表医学因果关系。

## 输出文件

- `cross_validation_summary.csv`：两种模型各项 5 折 CV 均值、标准差和训练-CV 差距
- `test_set_metrics.csv`：最终测试集指标和混淆矩阵四个计数
- `logistic_regression_coefficients.csv`：标准化后的 Logistic Regression 系数
- `random_forest_feature_importance.csv`：Random Forest 特征重要性
- `models/*.joblib`：拟合后的模型 Pipeline
