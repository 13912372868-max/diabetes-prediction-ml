# 探索性数据分析（EDA）报告

数据文件：`data/diabetes_binary_health_indicators_BRFSS2015.csv`

> 本报告为描述性分析。数据来自横断面问卷，结果用于发现关联和建模线索，不代表因果关系，也不能替代临床诊断。

## 1. 分析范围

- 样本量：253,680；特征数：21
- `Diabetes_binary=1` 比例：13.93%（糖尿病前期或糖尿病）
- 完全重复行：24,206（9.54%）；由于没有受访者 ID，本报告没有自动删除重复行
- 主要关注特征：`HighBP`、`HighChol`、`BMI`；同时考察年龄、总体健康状况和生活方式变量

## 2. 目标变量分布

![Target distribution](figures/target_distribution.png)

目标变量明显不平衡：无糖尿病样本约 86.07%，风险阳性样本约 13.93%。后续建模应采用分层拆分，并重点关注 Recall、FPR、PR-AUC，而不是只看 Accuracy。

## 3. 核心二元特征与目标变量的分组比较

下表比较每个二元特征取值为 1 和 0 时的风险阳性比例。`rate_difference_pp` 是百分点差值；`odds_ratio` 仅用于描述关联强度。

| 特征 | 特征=1 风险阳性率 | 特征=0 风险阳性率 | 差值（百分点） | Odds Ratio |
|---|---:|---:|---:|---:|
| `HeartDiseaseorAttack` | 32.97% | 11.95% | +21.02 | 3.62 |
| `DiffWalk` | 30.75% | 10.53% | +20.21 | 3.77 |
| `Stroke` | 31.75% | 13.18% | +18.57 | 3.07 |
| `HighBP` | 24.45% | 6.04% | +18.41 | 5.04 |
| `HighChol` | 22.01% | 7.98% | +14.03 | 3.25 |
| `CholCheck` | 14.37% | 2.54% | +11.83 | 6.42 |
| `PhysActivity` | 11.61% | 21.14% | -9.53 | 0.49 |
| `HvyAlcoholConsump` | 5.84% | 14.42% | -8.58 | 0.37 |
| `Veggies` | 12.99% | 18.00% | -5.01 | 0.68 |
| `Smoker` | 16.29% | 12.06% | +4.24 | 1.42 |
| `NoDocbcCost` | 17.52% | 13.60% | +3.92 | 1.35 |
| `Fruits` | 12.86% | 15.79% | -2.93 | 0.79 |
| `AnyHealthcare` | 14.06% | 11.45% | +2.61 | 1.26 |
| `Sex` | 15.16% | 12.97% | +2.19 | 1.20 |

![Binary feature prevalence](figures/binary_feature_positive_rate.png)

最值得在后续模型和可解释性分析中关注的二元变量（按风险阳性率差值排序）包括：

- `HeartDiseaseorAttack`=1 时，风险阳性率比 =0 时更高 21.02 个百分点（OR=3.62）。
- `DiffWalk`=1 时，风险阳性率比 =0 时更高 20.21 个百分点（OR=3.77）。
- `Stroke`=1 时，风险阳性率比 =0 时更高 18.57 个百分点（OR=3.07）。
- `HighBP`=1 时，风险阳性率比 =0 时更高 18.41 个百分点（OR=5.04）。
- `HighChol`=1 时，风险阳性率比 =0 时更高 14.03 个百分点（OR=3.25）。
- `CholCheck`=1 时，风险阳性率比 =0 时更高 11.83 个百分点（OR=6.42）。
- `PhysActivity`=1 时，风险阳性率比 =0 时更低 9.53 个百分点（OR=0.49）。
- `HvyAlcoholConsump`=1 时，风险阳性率比 =0 时更低 8.58 个百分点（OR=0.37）。

注意：`CholCheck` 更像医疗服务使用情况的代理变量，不能直接解释为胆固醇检查会增加糖尿病风险；`HvyAlcoholConsump` 的负相关也不能解释为饮酒具有保护作用。

这些是未调整的组间关联，不能解释为某个因素导致了糖尿病。

## 4. BMI 分析

风险阴性组 BMI 均值为 27.81，中位数为 27.00；风险阳性组 BMI 均值为 31.94，中位数为 31.00。

![Diabetes rate by BMI group](figures/target_rate_by_bmi.png)

BMI 分组用于可视化，不应替代模型中的连续 BMI。极端 BMI 值应先做敏感性分析，再决定是否进行截尾或变换。

## 5. 年龄与总体健康状况

![Diabetes rate by age group](figures/target_rate_by_age.png)

![Diabetes rate by general health](figures/target_rate_by_genhlth.png)

如果风险阳性率随着年龄组或自评健康状况等级上升，说明它们是重要的分层变量；但 `Age` 和 `GenHlth` 是有序编码，后续应避免无说明地把它们当成等距连续变量。

## 6. 其他健康状况变量

风险阴性组平均心理健康不佳天数为 2.98，风险阳性组为 4.46；风险阴性组平均身体健康不佳天数为 3.64，风险阳性组为 7.95。

这些差异是描述性结果，可能受到年龄、既往疾病和总体健康状况等混杂因素影响。

## 7. 相关性概览

![Correlation heatmap](figures/correlation_heatmap.png)

本图使用 Pandas `DataFrame.corr()` 的默认方法 Pearson correlation。对于二元变量与二元目标，它等价于点二列相关；对于 BMI 等数值变量，它衡量线性关联；对于 Age 和 GenHlth 等有序编码变量，结果只能作为描述性参考。相关系数仅用于筛查变量与目标之间的线性关联，不等于因果关系。最终特征重要性应结合 Logistic Regression 系数、Permutation Importance 或 SHAP 解释。

## 8. EDA 阶段结论与下一步

1. 数据无缺失值，可以直接进入特征预处理和建模。
2. 类别不平衡明显，模型评估需重点关注 Recall、FPR 和 PR-AUC。
3. `HighBP`、`HighChol`、`BMI`、年龄和总体健康状况是优先分析的变量。
4. 重复行不应在没有受访者 ID 的情况下直接删除。
5. EDA 发现只能作为建模线索，不能写成医学因果结论。
6. 下一步可以进行分层 train/test split、Pipeline 预处理、Logistic Regression 基线和 Random Forest 建模。

## 9. 输出文件

- `binary_feature_target_rates.csv`：二元变量分组风险率、差值和 OR
- `bmi_target_rates.csv`：BMI 分组风险率
- `age_target_rates.csv`：年龄组风险率
- `genhlth_target_rates.csv`：总体健康状况分组风险率
- `feature_target_correlations.csv`：特征与目标的相关性排序
- `figures/`：EDA 图表 PNG 文件
