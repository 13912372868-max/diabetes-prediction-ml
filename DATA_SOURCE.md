# CDC Diabetes Health Indicators 数据说明

## 推荐数据集

本项目使用 **CDC BRFSS 2015 Diabetes Health Indicators** 清洗版数据。

- 原始调查：CDC Behavioral Risk Factor Surveillance System（BRFSS）2015
- 公开镜像：Kaggle / UCI Machine Learning Repository
- 本地文件：`data/diabetes_binary_health_indicators_BRFSS2015.csv`
- 规模：253,680 条记录，22 列
- 缺失值：当前 CSV 中没有缺失值；仍应在建模前执行检查
- 当前文件 SHA-256：`19F367E3E3350768F0C144C5D73EE5B355F67A57EAAA86CA7BD8AEC594D8B1D0`

## 目标变量

`Diabetes_binary`

- `0`：没有糖尿病（No diabetes）
- `1`：糖尿病前期或糖尿病（Prediabetes or diabetes）

因此，本项目更准确的表述是：**预测糖尿病/糖尿病前期风险**，而不是仅预测已经确诊的糖尿病。该标签适合早期筛查场景。

如果研究问题必须限定为“确诊糖尿病 vs 无糖尿病”，应改用 CDC 原始变量 `DIABETE3` 重新构造标签：保留“被医生告知患有糖尿病”和“没有糖尿病”，并单独处理妊娠糖尿病、糖尿病前期及拒答/不知道等回答。

## 关键特征

| 本地字段 | 含义 | 编码 |
|---|---|---|
| `HighBP` | 是否被告知患有高血压 | 0 = 否，1 = 是 |
| `HighChol` | 是否被告知胆固醇偏高 | 0 = 否，1 = 是 |
| `BMI` | 身体质量指数 | 整数，kg/m² |
| `CholCheck` | 过去 5 年是否检查过胆固醇 | 0 = 否，1 = 是 |
| `Smoker` | 一生是否至少吸过 100 支香烟 | 0 = 否，1 = 是 |
| `PhysActivity` | 过去 30 天是否有非工作体育活动 | 0 = 否，1 = 是 |
| `GenHlth` | 总体健康状况 | 1 = 优，5 = 差 |
| `Age` | 年龄组 | 1–13，有序编码 |
| `Sex` | 性别 | 0/1 |
| `Education` | 教育程度 | 有序编码 |
| `Income` | 收入等级 | 有序编码 |

数据文件还包括 `Stroke`、`HeartDiseaseorAttack`、`Fruits`、`Veggies`、`HvyAlcoholConsump`、`AnyHealthcare`、`NoDocbcCost`、`MentHlth`、`PhysHlth` 和 `DiffWalk` 等变量。

## 来源与引用

1. CDC 官方 2015 BRFSS 数据与文档：<https://www.cdc.gov/brfss/annual_data/annual_2015.html>
2. CDC 2015 变量布局：<https://www.cdc.gov/brfss/annual_data/2015/llcp_varlayout_15_onecolumn.html>
3. UCI 数据集页面（Dataset ID 891）：<https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators>
4. Kaggle 清洗版数据页：<https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset>

论文或项目报告中建议写明：数据源是 **CDC BRFSS 2015**，通过 Kaggle/UCI 获取清洗后的公开版本；Kaggle/UCI 是分发渠道，不是原始调查机构。
