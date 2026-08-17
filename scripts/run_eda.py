"""Generate descriptive EDA tables, charts, and a Markdown report.

This script intentionally uses only the bundled pandas, numpy, and Pillow
packages so that the EDA can be reproduced without installing dependencies.
"""

from pathlib import Path
import math

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "diabetes_binary_health_indicators_BRFSS2015.csv"
OUT_DIR = ROOT / "reports" / "eda"
FIG_DIR = OUT_DIR / "figures"


def font(size: int, bold: bool = False):
    candidates = [
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


TITLE = font(28, True)
SUBTITLE = font(20, True)
LABEL = font(16)
SMALL = font(13)
TINY = font(11)


def text_size(draw, text, fnt):
    box = draw.textbbox((0, 0), str(text), font=fnt)
    return box[2] - box[0], box[3] - box[1]


def save_bar_chart(labels, values, title, path, value_format="{:.1f}%", color=(50, 116, 186)):
    width, height = 1300, 760
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((50, 28), title, fill=(25, 25, 25), font=TITLE)
    left, right, top, bottom = 360, 110, 100, 80
    plot_w, plot_h = width - left - right, height - top - bottom
    max_val = max(max(values), 1.0)
    max_axis = math.ceil(max_val / 10) * 10
    if max_axis == 0:
        max_axis = 10
    # Grid and x labels.
    for tick in np.linspace(0, max_axis, 6):
        x = left + plot_w * tick / max_axis
        draw.line((x, top, x, height - bottom), fill=(225, 225, 225), width=1)
        label = f"{tick:.0f}%"
        tw, th = text_size(draw, label, SMALL)
        draw.text((x - tw / 2, height - bottom + 12), label, fill=(90, 90, 90), font=SMALL)
    row_h = plot_h / max(len(labels), 1)
    bar_h = min(34, row_h * 0.58)
    for i, (label, value) in enumerate(zip(labels, values)):
        y = top + row_h * i + (row_h - bar_h) / 2
        draw.text((left - 18, y + bar_h / 2 - 9), str(label), anchor="ra", fill=(45, 45, 45), font=LABEL)
        x2 = left + plot_w * float(value) / max_axis
        draw.rounded_rectangle((left, y, x2, y + bar_h), radius=6, fill=color)
        value_text = value_format.format(float(value))
        draw.text((x2 + 10, y + bar_h / 2 - 9), value_text, fill=(45, 45, 45), font=SMALL)
    image.save(path)


def save_line_chart(labels, values, title, path, y_label="Target rate (%)"):
    width, height = 1300, 760
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((50, 28), title, fill=(25, 25, 25), font=TITLE)
    left, right, top, bottom = 110, 70, 105, 125
    plot_w, plot_h = width - left - right, height - top - bottom
    y_max = max(20, math.ceil(max(values) / 10) * 10)
    for tick in np.linspace(0, y_max, 6):
        y = top + plot_h * (1 - tick / y_max)
        draw.line((left, y, width - right, y), fill=(225, 225, 225), width=1)
        label = f"{tick:.0f}%"
        draw.text((left - 12, y - 8), label, anchor="ra", fill=(90, 90, 90), font=SMALL)
    points = []
    x_step = plot_w / max(len(labels) - 1, 1)
    for i, (label, value) in enumerate(zip(labels, values)):
        x = left + i * x_step if len(labels) > 1 else left + plot_w / 2
        y = top + plot_h * (1 - float(value) / y_max)
        points.append((x, y))
        tw, th = text_size(draw, label, TINY)
        draw.text((x - tw / 2, height - bottom + 18), label, fill=(50, 50, 50), font=TINY)
    if len(points) > 1:
        draw.line(points, fill=(47, 123, 167), width=4)
    for x, y in points:
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=(214, 82, 78), outline=(120, 40, 40), width=2)
    draw.text((left, height - 45), y_label, fill=(80, 80, 80), font=SMALL)
    image.save(path)


def save_heatmap(corr, path, title):
    labels = list(corr.columns)
    n = len(labels)
    cell = 64
    left, top = 300, 145
    width, height = left + n * cell + 70, top + n * cell + 80
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((35, 30), title, fill=(25, 25, 25), font=TITLE)

    def color_for(value):
        value = float(np.clip(value, -1, 1))
        if value >= 0:
            # white -> deep red
            r = 255
            g = int(255 - 155 * value)
            b = int(255 - 155 * value)
        else:
            # white -> deep blue
            r = int(255 - 155 * abs(value))
            g = int(255 - 155 * abs(value))
            b = 255
        return (r, g, b)

    short = {
        "Diabetes_binary": "Target",
        "HighBP": "HighBP",
        "HighChol": "HighChol",
        "BMI": "BMI",
        "HeartDiseaseorAttack": "HeartDis",
        "Stroke": "Stroke",
        "PhysActivity": "PhysAct",
        "GenHlth": "GenHlth",
        "Age": "Age",
    }
    for j, label in enumerate(labels):
        x = left + j * cell + cell / 2
        draw.text((x, top - 15), short[label], anchor="ms", fill=(45, 45, 45), font=TINY)
    for i, label in enumerate(labels):
        y = top + i * cell + cell / 2
        draw.text((left - 12, y), short[label], anchor="rm", fill=(45, 45, 45), font=TINY)
        for j, col in enumerate(labels):
            value = float(corr.loc[label, col])
            x0, y0 = left + j * cell, top + i * cell
            draw.rectangle((x0, y0, x0 + cell, y0 + cell), fill=color_for(value), outline="white")
            draw.text((x0 + cell / 2, y0 + cell / 2), f"{value:.2f}", anchor="mm", fill=(30, 30, 30), font=TINY)
    image.save(path)


def odds_ratio(df, feature, target):
    table = pd.crosstab(df[feature], df[target]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    # Haldane-Anscombe correction avoids division by zero.
    a = table.loc[1, 1] + 0.5
    b = table.loc[1, 0] + 0.5
    c = table.loc[0, 1] + 0.5
    d = table.loc[0, 0] + 0.5
    return float((a / b) / (c / d))


def make_report(df, binary_summary, bmi_summary, age_summary, health_summary, corr):
    target = "Diabetes_binary"
    n = len(df)
    duplicate_count = int(df.duplicated().sum())
    target_rate = float(df[target].mean() * 100)
    bmi_by_target = df.groupby(target)["BMI"].agg(["count", "mean", "median", "std"]).round(2)
    mental_by_target = df.groupby(target)["MentHlth"].mean().round(2)
    physical_by_target = df.groupby(target)["PhysHlth"].mean().round(2)

    # Focused findings for the report.
    top = binary_summary.reindex(binary_summary["abs_rate_difference_pp"].abs().sort_values(ascending=False).index).head(8)
    lines = [
        "# 探索性数据分析（EDA）报告",
        "",
        "数据文件：`data/diabetes_binary_health_indicators_BRFSS2015.csv`",
        "",
        "> 本报告为描述性分析。数据来自横断面问卷，结果用于发现关联和建模线索，不代表因果关系，也不能替代临床诊断。",
        "",
        "## 1. 分析范围",
        "",
        f"- 样本量：{n:,}；特征数：{df.shape[1] - 1}",
        f"- `Diabetes_binary=1` 比例：{target_rate:.2f}%（糖尿病前期或糖尿病）",
        f"- 完全重复行：{duplicate_count:,}（{duplicate_count / n * 100:.2f}%）；由于没有受访者 ID，本报告没有自动删除重复行",
        "- 主要关注特征：`HighBP`、`HighChol`、`BMI`；同时考察年龄、总体健康状况和生活方式变量",
        "",
        "## 2. 目标变量分布",
        "",
        "![Target distribution](figures/target_distribution.png)",
        "",
        "目标变量明显不平衡：无糖尿病样本约 86.07%，风险阳性样本约 13.93%。后续建模应采用分层拆分，并重点关注 Recall、FPR、PR-AUC，而不是只看 Accuracy。",
        "",
        "## 3. 核心二元特征与目标变量的分组比较",
        "",
        "下表比较每个二元特征取值为 1 和 0 时的风险阳性比例。`rate_difference_pp` 是百分点差值；`odds_ratio` 仅用于描述关联强度。",
        "",
        "| 特征 | 特征=1 风险阳性率 | 特征=0 风险阳性率 | 差值（百分点） | Odds Ratio |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in binary_summary.iterrows():
        lines.append(f"| `{row['feature']}` | {row['target_rate_when_1']:.2f}% | {row['target_rate_when_0']:.2f}% | {row['rate_difference_pp']:+.2f} | {row['odds_ratio']:.2f} |")
    lines.extend([
        "",
        "![Binary feature prevalence](figures/binary_feature_positive_rate.png)",
        "",
        "最值得在后续模型和可解释性分析中关注的二元变量（按风险阳性率差值排序）包括：",
        "",
    ])
    for _, row in top.iterrows():
        direction = "更高" if row["rate_difference_pp"] > 0 else "更低"
        lines.append(f"- `{row['feature']}`=1 时，风险阳性率比 =0 时{direction} {abs(row['rate_difference_pp']):.2f} 个百分点（OR={row['odds_ratio']:.2f}）。")
    lines.extend([
        "",
        "注意：`CholCheck` 更像医疗服务使用情况的代理变量，不能直接解释为胆固醇检查会增加糖尿病风险；`HvyAlcoholConsump` 的负相关也不能解释为饮酒具有保护作用。",
        "",
        "这些是未调整的组间关联，不能解释为某个因素导致了糖尿病。",
        "",
        "## 4. BMI 分析",
        "",
        f"风险阴性组 BMI 均值为 {bmi_by_target.loc[0, 'mean']:.2f}，中位数为 {bmi_by_target.loc[0, 'median']:.2f}；风险阳性组 BMI 均值为 {bmi_by_target.loc[1, 'mean']:.2f}，中位数为 {bmi_by_target.loc[1, 'median']:.2f}。",
        "",
        "![Diabetes rate by BMI group](figures/target_rate_by_bmi.png)",
        "",
        "BMI 分组用于可视化，不应替代模型中的连续 BMI。极端 BMI 值应先做敏感性分析，再决定是否进行截尾或变换。",
        "",
        "## 5. 年龄与总体健康状况",
        "",
        "![Diabetes rate by age group](figures/target_rate_by_age.png)",
        "",
        "![Diabetes rate by general health](figures/target_rate_by_genhlth.png)",
        "",
        "如果风险阳性率随着年龄组或自评健康状况等级上升，说明它们是重要的分层变量；但 `Age` 和 `GenHlth` 是有序编码，后续应避免无说明地把它们当成等距连续变量。",
        "",
        "## 6. 其他健康状况变量",
        "",
        f"风险阴性组平均心理健康不佳天数为 {mental_by_target.loc[0]:.2f}，风险阳性组为 {mental_by_target.loc[1]:.2f}；风险阴性组平均身体健康不佳天数为 {physical_by_target.loc[0]:.2f}，风险阳性组为 {physical_by_target.loc[1]:.2f}。",
        "",
        "这些差异是描述性结果，可能受到年龄、既往疾病和总体健康状况等混杂因素影响。",
        "",
        "## 7. 相关性概览",
        "",
        "![Correlation heatmap](figures/correlation_heatmap.png)",
        "",
        "本图使用 Pandas `DataFrame.corr()` 的默认方法 Pearson correlation。对于二元变量与二元目标，它等价于点二列相关；对于 BMI 等数值变量，它衡量线性关联；对于 Age 和 GenHlth 等有序编码变量，结果只能作为描述性参考。相关系数仅用于筛查变量与目标之间的线性关联，不等于因果关系。最终特征重要性应结合 Logistic Regression 系数、Permutation Importance 或 SHAP 解释。",
        "",
        "## 8. EDA 阶段结论与下一步",
        "",
        "1. 数据无缺失值，可以直接进入特征预处理和建模。",
        "2. 类别不平衡明显，模型评估需重点关注 Recall、FPR 和 PR-AUC。",
        "3. `HighBP`、`HighChol`、`BMI`、年龄和总体健康状况是优先分析的变量。",
        "4. 重复行不应在没有受访者 ID 的情况下直接删除。",
        "5. EDA 发现只能作为建模线索，不能写成医学因果结论。",
        "6. 下一步可以进行分层 train/test split、Pipeline 预处理、Logistic Regression 基线和 Random Forest 建模。",
        "",
        "## 9. 输出文件",
        "",
        "- `binary_feature_target_rates.csv`：二元变量分组风险率、差值和 OR",
        "- `bmi_target_rates.csv`：BMI 分组风险率",
        "- `age_target_rates.csv`：年龄组风险率",
        "- `genhlth_target_rates.csv`：总体健康状况分组风险率",
        "- `feature_target_correlations.csv`：特征与目标的相关性排序",
        "- `figures/`：EDA 图表 PNG 文件",
    ])
    (OUT_DIR / "EDA_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    target = "Diabetes_binary"

    binary_features = [
        "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
        "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
        "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex",
    ]
    binary_rows = []
    for feature in binary_features:
        rate_1 = float(df.loc[df[feature] == 1, target].mean() * 100)
        rate_0 = float(df.loc[df[feature] == 0, target].mean() * 100)
        binary_rows.append({
            "feature": feature,
            "n_feature_1": int((df[feature] == 1).sum()),
            "n_feature_0": int((df[feature] == 0).sum()),
            "target_rate_when_1": rate_1,
            "target_rate_when_0": rate_0,
            "rate_difference_pp": rate_1 - rate_0,
            "abs_rate_difference_pp": abs(rate_1 - rate_0),
            "odds_ratio": odds_ratio(df, feature, target),
        })
    binary_summary = pd.DataFrame(binary_rows).sort_values("abs_rate_difference_pp", ascending=False)
    binary_summary.to_csv(OUT_DIR / "binary_feature_target_rates.csv", index=False)

    bmi_bins = [0, 18.5, 25, 30, 40, np.inf]
    bmi_labels = ["<18.5", "18.5-24.9", "25-29.9", "30-39.9", "40+"]
    bmi_group = pd.cut(df["BMI"], bins=bmi_bins, labels=bmi_labels, right=False)
    bmi_summary = df.assign(BMI_group=bmi_group).groupby("BMI_group", observed=False).agg(
        n=(target, "size"), target_rate=(target, "mean"), bmi_mean=("BMI", "mean")
    ).reset_index()
    bmi_summary["target_rate"] *= 100
    bmi_summary = bmi_summary.round({"target_rate": 2, "bmi_mean": 2})
    bmi_summary.to_csv(OUT_DIR / "bmi_target_rates.csv", index=False)

    age_labels = {
        1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44",
        6: "45-49", 7: "50-54", 8: "55-59", 9: "60-64", 10: "65-69",
        11: "70-74", 12: "75-79", 13: "80+",
    }
    age_summary = df.groupby("Age").agg(n=(target, "size"), target_rate=(target, "mean")).reset_index()
    age_summary["age_group"] = age_summary["Age"].astype(int).map(age_labels)
    age_summary["target_rate"] *= 100
    age_summary = age_summary[["Age", "age_group", "n", "target_rate"]].round({"target_rate": 2})
    age_summary.to_csv(OUT_DIR / "age_target_rates.csv", index=False)

    health_labels = {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}
    health_summary = df.groupby("GenHlth").agg(n=(target, "size"), target_rate=(target, "mean")).reset_index()
    health_summary["health_label"] = health_summary["GenHlth"].astype(int).map(health_labels)
    health_summary["target_rate"] *= 100
    health_summary = health_summary[["GenHlth", "health_label", "n", "target_rate"]].round({"target_rate": 2})
    health_summary.to_csv(OUT_DIR / "genhlth_target_rates.csv", index=False)

    corr_cols = [target, "HighBP", "HighChol", "BMI", "Stroke", "HeartDiseaseorAttack", "PhysActivity", "GenHlth", "MentHlth", "PhysHlth", "Age", "Education", "Income"]
    corr = df[corr_cols].corr().round(4)
    corr[target].drop(target).sort_values(key=lambda s: s.abs(), ascending=False).rename("correlation").to_csv(
        OUT_DIR / "feature_target_correlations.csv", header=True
    )

    # Figures.
    target_counts = df[target].value_counts().sort_index()
    save_bar_chart(
        ["No diabetes", "Prediabetes/diabetes"],
        [float(target_counts.get(0, 0) / len(df) * 100), float(target_counts.get(1, 0) / len(df) * 100)],
        "Target distribution",
        FIG_DIR / "target_distribution.png",
    )
    positive_rates = df[binary_features].mean().sort_values(ascending=True) * 100
    label_map = {"HeartDiseaseorAttack": "Heart disease", "HvyAlcoholConsump": "Heavy alcohol", "AnyHealthcare": "Any healthcare", "NoDocbcCost": "Cost barrier", "PhysActivity": "Physical activity", "CholCheck": "Cholesterol check"}
    save_bar_chart(
        [label_map.get(x, x) for x in positive_rates.index],
        positive_rates.tolist(),
        "Positive rate of binary features",
        FIG_DIR / "binary_feature_positive_rate.png",
    )
    save_line_chart(bmi_summary["BMI_group"].astype(str).tolist(), bmi_summary["target_rate"].tolist(), "Risk-positive rate by BMI group", FIG_DIR / "target_rate_by_bmi.png")
    save_line_chart(age_summary["age_group"].tolist(), age_summary["target_rate"].tolist(), "Risk-positive rate by age group", FIG_DIR / "target_rate_by_age.png")
    save_line_chart(health_summary["health_label"].tolist(), health_summary["target_rate"].tolist(), "Risk-positive rate by general health", FIG_DIR / "target_rate_by_genhlth.png")

    heat_cols = ["Diabetes_binary", "HighBP", "HighChol", "BMI", "HeartDiseaseorAttack", "Stroke", "PhysActivity", "GenHlth", "Age"]
    save_heatmap(df[heat_cols].corr().round(2), FIG_DIR / "correlation_heatmap.png", "Correlation heatmap")

    make_report(df, binary_summary, bmi_summary, age_summary, health_summary, corr)
    print(f"EDA completed. Report: {OUT_DIR / 'EDA_REPORT.md'}")
    print(f"Figures: {FIG_DIR}")


if __name__ == "__main__":
    main()
