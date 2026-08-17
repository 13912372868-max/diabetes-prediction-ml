# CDC BRFSS 2015 Diabetes Health Indicators 数据字典

数据文件：`data/diabetes_binary_health_indicators_BRFSS2015.csv`  
记录单位：一名 BRFSS 受访者  
目标任务：使用健康状况、生活方式和人口统计特征预测糖尿病/糖尿病前期风险。

> CSV 中所有字段被读入为 `float64`，但除 `BMI` 外大多是二元或有序离散变量。建模前建议按下表转换为整数或分类变量。

| 字段 | 角色 | 建议类型 | 取值范围/编码 | 含义 |
|---|---|---|---|---|
| `Diabetes_binary` | 目标变量 | binary/category | 0 = 无糖尿病；1 = 糖尿病前期或糖尿病 | 预测标签；1 是风险阳性，不等于仅确诊糖尿病 |
| `HighBP` | 核心特征 | binary/category | 0 = 否；1 = 是 | 是否曾被医生、护士或其他医疗人员告知患有高血压 |
| `HighChol` | 核心特征 | binary/category | 0 = 否；1 = 是 | 是否曾被医疗人员告知胆固醇偏高 |
| `CholCheck` | 特征 | binary/category | 0 = 过去 5 年未检查；1 = 检查过 | 过去 5 年是否做过胆固醇检查 |
| `BMI` | 核心特征 | integer/numeric | 12–98 | 身体质量指数，kg/m² |
| `Smoker` | 特征 | binary/category | 0 = 否；1 = 是 | 一生是否至少吸过 100 支香烟 |
| `Stroke` | 特征 | binary/category | 0 = 否；1 = 是 | 是否曾被告知患过中风 |
| `HeartDiseaseorAttack` | 特征 | binary/category | 0 = 否；1 = 是 | 是否有冠心病或心肌梗死史 |
| `PhysActivity` | 特征 | binary/category | 0 = 否；1 = 是 | 过去 30 天是否有非工作体育活动 |
| `Fruits` | 特征 | binary/category | 0 = 否；1 = 是 | 是否每天至少吃一次水果 |
| `Veggies` | 特征 | binary/category | 0 = 否；1 = 是 | 是否每天至少吃一次蔬菜 |
| `HvyAlcoholConsump` | 特征 | binary/category | 0 = 否；1 = 是 | 是否属于重度饮酒者（男性每周 ≥14 杯，女性每周 ≥7 杯） |
| `AnyHealthcare` | 特征 | binary/category | 0 = 否；1 = 是 | 是否有任何医疗保险或医疗保障 |
| `NoDocbcCost` | 特征 | binary/category | 0 = 否；1 = 是 | 过去 12 个月是否因费用原因无法看医生 |
| `GenHlth` | 特征 | ordinal | 1 = 优，2 = 很好，3 = 好，4 = 一般，5 = 差 | 受访者自评总体健康状况 |
| `MentHlth` | 特征 | integer/count | 0–30 | 过去 30 天心理健康不佳的天数 |
| `PhysHlth` | 特征 | integer/count | 0–30 | 过去 30 天身体健康不佳的天数 |
| `DiffWalk` | 特征 | binary/category | 0 = 否；1 = 是 | 是否有严重走路或爬楼梯困难 |
| `Sex` | 特征 | binary/category | 0 = 女性；1 = 男性 | 受访者性别 |
| `Age` | 特征 | ordinal | 1 = 18–24，…，13 = 80 岁及以上 | 年龄组，不是精确年龄 |
| `Education` | 特征 | ordinal | 1 = 未上学/幼儿园，…，6 = 大学四年及以上 | 最高教育程度 |
| `Income` | 特征 | ordinal | 1 = 年收入低于 10,000 美元，…，8 = 75,000 美元及以上 | 家庭年收入等级 |

## 建模字段划分

```python
target = "Diabetes_binary"
X = df.drop(columns=[target])
y = df[target].astype("int8")
```

推荐在 EDA 中优先分析：`HighBP`、`HighChol`、`BMI`、`Age`、`GenHlth`。模型可使用全部 21 个特征，但应将 `Age`、`Education` 和 `Income` 作为有序类别解释，而不是连续测量值。

## 数据来源说明

- 原始变量定义：CDC BRFSS 2015 Codebook
- 清洗版字段说明：UCI Dataset 891 / Kaggle Diabetes Health Indicators
- CDC 代码本：<https://www.cdc.gov/brfss/annual_data/2015/pdf/codebook15_llcp.pdf>
- UCI 页面：<https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators>

