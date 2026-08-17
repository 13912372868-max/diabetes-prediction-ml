"""Select classification thresholds using training-set OOF probabilities.

The test set is not used to choose thresholds. Thresholds are selected on
out-of-fold probabilities from the 80% training split, then evaluated once
on the held-out 20% test split.
"""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[1]
LOCAL_RUNTIME = ROOT / "runtime_packages2"
if LOCAL_RUNTIME.exists():
    sys.path.insert(0, str(LOCAL_RUNTIME))

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = ROOT / "data" / "diabetes_binary_health_indicators_BRFSS2015.csv"
OUT_DIR = ROOT / "reports" / "modeling"


def build_models(feature_names):
    scaler = ColumnTransformer(
        [("scale_numeric", StandardScaler(), feature_names)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return {
        "Logistic Regression": Pipeline([
            ("preprocess", scaler),
            ("model", LogisticRegression(max_iter=500, class_weight="balanced", solver="lbfgs", random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("model", RandomForestClassifier(
                n_estimators=100,
                max_depth=18,
                min_samples_leaf=2,
                max_features="sqrt",
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=1,
            )),
        ]),
    }


def metric_row(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def select_threshold(y_true, y_prob):
    # A threshold grid makes the selection auditable and avoids using the test set.
    grid = np.linspace(0.05, 0.95, 181)
    rows = [metric_row(y_true, y_prob, threshold) for threshold in grid]
    table = pd.DataFrame(rows)
    # Primary objective: maximize F1. Ties are resolved by higher recall, then lower FPR.
    best = table.sort_values(["f1", "recall", "fpr"], ascending=[False, False, True]).iloc[0]
    return float(best["threshold"]), table


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    target = "Diabetes_binary"
    X = df.drop(columns=[target])
    y = df[target].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    models = build_models(X.columns.tolist())
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    all_rows = []
    selected = {}

    for name, model in models.items():
        print(f"Generating OOF probabilities for {name}...", flush=True)
        oof_prob = np.zeros(len(X_train), dtype=float)
        for fold, (fit_idx, valid_idx) in enumerate(cv.split(X_train, y_train), start=1):
            fold_model = clone(model)
            fold_model.fit(X_train.iloc[fit_idx], y_train.iloc[fit_idx])
            oof_prob[valid_idx] = fold_model.predict_proba(X_train.iloc[valid_idx])[:, 1]

        threshold, oof_table = select_threshold(y_train.to_numpy(), oof_prob)
        oof_table.insert(0, "model", name)
        oof_table.to_csv(OUT_DIR / f"{name.lower().replace(' ', '_')}_threshold_oof_grid.csv", index=False)

        final_model = clone(model)
        final_model.fit(X_train, y_train)
        test_prob = final_model.predict_proba(X_test)[:, 1]
        default_metrics = metric_row(y_test.to_numpy(), test_prob, 0.5)
        optimized_metrics = metric_row(y_test.to_numpy(), test_prob, threshold)
        for label, metrics in [("default_0.5", default_metrics), ("optimized", optimized_metrics)]:
            all_rows.append({"model": name, "setting": label, **metrics})
        selected[name] = {
            "threshold": threshold,
            "oof_f1_at_threshold": float(oof_table.loc[oof_table["threshold"] == threshold, "f1"].iloc[0]),
            "oof_recall_at_threshold": float(oof_table.loc[oof_table["threshold"] == threshold, "recall"].iloc[0]),
            "oof_fpr_at_threshold": float(oof_table.loc[oof_table["threshold"] == threshold, "fpr"].iloc[0]),
        }

    comparison = pd.DataFrame(all_rows)
    comparison.to_csv(OUT_DIR / "threshold_optimization_comparison.csv", index=False)
    (OUT_DIR / "selected_thresholds.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")

    lines = [
        "# 分类阈值优化报告",
        "",
        "## 方法",
        "",
        "- 保持原实验设计：80% 训练集 / 20% 测试集，`stratify=y`，`random_state=42`。",
        "- 仅使用训练集内部的 5 折 OOF 概率选择阈值；测试集没有参与阈值选择。",
        "- 在 0.05–0.95 范围内按 0.005 搜索阈值。",
        "- 主要优化目标为 F1；若 F1 相同，优先 Recall 较高、FPR 较低的阈值。",
        "- ROC-AUC 和 PR-AUC 依赖概率排序，不随分类阈值改变；阈值优化主要改变 Precision、Recall、FPR、Specificity、F1 和 Accuracy。",
        "",
        "## 选择出的阈值",
        "",
        "| 模型 | 优化阈值 | OOF F1 | OOF Recall | OOF FPR |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, values in selected.items():
        lines.append(f"| {name} | {values['threshold']:.3f} | {values['oof_f1_at_threshold']:.4f} | {values['oof_recall_at_threshold']:.4f} | {values['oof_fpr_at_threshold']:.4f} |")
    lines.extend([
        "",
        "## 测试集比较",
        "",
        "| 模型 | 设置 | 阈值 | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Specificity | Accuracy | FP | FN |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    # Fix the Markdown separator as a separate line to avoid a multiline string.
    for _, row in comparison.iterrows():
        lines.append(f"| {row['model']} | {row['setting']} | {row['threshold']:.3f} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | {row['roc_auc']:.4f} | {row['pr_auc']:.4f} | {row['fpr']:.4f} | {row['specificity']:.4f} | {row['accuracy']:.4f} | {int(row['fp'])} | {int(row['fn'])} |")
    lines.extend([
        "",
        "## 解释",
        "",
        "阈值降低时，模型更容易把样本判为风险阳性，通常会提高 Recall、减少 FN，但也可能提高 FPR、减少 Precision。阈值升高通常产生相反的变化。",
        "",
        "如果项目强调早期筛查，可以在 F1 最优结果之外，再选择一个满足最低 Recall 要求的阈值。例如要求 Recall ≥ 0.80 时，需要额外报告该约束下的 Precision 和 FPR。",
    ])
    (OUT_DIR / "THRESHOLD_OPTIMIZATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Threshold optimization completed. Report: {OUT_DIR / 'THRESHOLD_OPTIMIZATION_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
