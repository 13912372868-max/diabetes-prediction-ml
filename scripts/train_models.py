"""Train Logistic Regression and Random Forest with 80/20 split + 5-fold CV."""

from pathlib import Path
import sys
import json
import time

# The project-local runtime is used because the bundled Python does not ship
# scikit-learn by default. A requirements.txt is also provided for portability.
ROOT = Path(__file__).resolve().parents[1]
LOCAL_RUNTIME = ROOT / "runtime_packages2"
if LOCAL_RUNTIME.exists():
    sys.path.insert(0, str(LOCAL_RUNTIME))

# Keep the local package directory ahead of any partially populated runtime
# paths that may already be present in the process environment.
sys.path = [p for p in sys.path if p != str(LOCAL_RUNTIME)]
if LOCAL_RUNTIME.exists():
    sys.path.insert(0, str(LOCAL_RUNTIME))

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = ROOT / "data" / "diabetes_binary_health_indicators_BRFSS2015.csv"
OUT_DIR = ROOT / "reports" / "modeling"
MODEL_DIR = ROOT / "models"


def false_positive_rate(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(fp / (fp + tn)) if (fp + tn) else 0.0


def specificity(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(tn / (tn + fp)) if (tn + fp) else 0.0


def build_models(feature_names):
    scaler = ColumnTransformer(
        [("scale_numeric", StandardScaler(), feature_names)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    logistic = Pipeline(
        [
            ("preprocess", scaler),
            (
                "model",
                LogisticRegression(
                    max_iter=500,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=42,
                ),
            ),
        ]
    )
    random_forest = Pipeline(
        [
            ("model", RandomForestClassifier(
                n_estimators=100,
                max_depth=18,
                min_samples_leaf=2,
                max_features="sqrt",
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=1,
            )),
        ]
    )
    return {"Logistic Regression": logistic, "Random Forest": random_forest}


def scoring():
    return {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "fpr": make_scorer(false_positive_rate, greater_is_better=False),
        "specificity": make_scorer(specificity),
    }


def evaluate_test(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "pr_auc": average_precision_score(y_test, y_prob),
        "fpr": false_positive_rate(y_test, y_pred),
        "specificity": specificity(y_test, y_pred),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def summarize_cv(cv_results):
    rows = []
    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "fpr", "specificity"]:
        test_values = np.asarray(cv_results[f"test_{metric}"], dtype=float)
        if metric == "fpr":
            test_values = -test_values
        train_values = np.asarray(cv_results[f"train_{metric}"], dtype=float)
        if metric == "fpr":
            train_values = -train_values
        rows.append({
            "metric": metric,
            "cv_mean": float(test_values.mean()),
            "cv_std": float(test_values.std(ddof=1)),
            "train_mean": float(train_values.mean()),
            "train_minus_cv": float(train_values.mean() - test_values.mean()),
        })
    return pd.DataFrame(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    target = "Diabetes_binary"
    X = df.drop(columns=[target])
    y = df[target].astype(int)
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )
    split_summary = {
        "random_state": 42,
        "test_size": 0.20,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_positive_rate": float(y_train.mean()),
        "test_positive_rate": float(y_test.mean()),
        "cv_folds": 5,
        "cv_method": "StratifiedKFold(shuffle=True, random_state=42)",
    }
    (OUT_DIR / "split_summary.json").write_text(json.dumps(split_summary, indent=2), encoding="utf-8")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = build_models(feature_names)
    scoring_dict = scoring()
    cv_rows = []
    test_rows = []
    cv_details = []
    for name, model in models.items():
        print(f"Training {name}...", flush=True)
        start = time.time()
        results = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring_dict,
            return_train_score=True,
            n_jobs=1,
        )
        summary = summarize_cv(results)
        summary.insert(0, "model", name)
        summary.to_csv(OUT_DIR / f"{name.lower().replace(' ', '_')}_cv_metrics.csv", index=False)
        cv_rows.extend(summary.to_dict(orient="records"))
        cv_details.append({
            "model": name,
            "fit_time_seconds": float(results["fit_time"].sum()),
            "score_time_seconds": float(results["score_time"].sum()),
            "elapsed_seconds": float(time.time() - start),
        })

        model.fit(X_train, y_train)
        metrics = evaluate_test(model, X_test, y_test)
        test_rows.append({"model": name, **metrics})
        joblib.dump(model, MODEL_DIR / f"{name.lower().replace(' ', '_')}.joblib")

        # Save fold-level CV values for reproducibility.
        fold_df = pd.DataFrame({
            "fold": np.arange(1, 6),
            **{metric: ((-results[f"test_{metric}"]) if metric == "fpr" else results[f"test_{metric}"]) for metric in scoring_dict},
        })
        fold_df.insert(0, "model", name)
        fold_df.to_csv(OUT_DIR / f"{name.lower().replace(' ', '_')}_cv_folds.csv", index=False)

    cv_table = pd.DataFrame(cv_rows)
    cv_table.to_csv(OUT_DIR / "cross_validation_summary.csv", index=False)
    test_table = pd.DataFrame(test_rows)
    test_table.to_csv(OUT_DIR / "test_set_metrics.csv", index=False)
    pd.DataFrame(cv_details).to_csv(OUT_DIR / "runtime_summary.csv", index=False)

    # Save RF impurity importances and LR coefficients after fitting.
    rf = models["Random Forest"].named_steps["model"]
    rf_importance = pd.DataFrame({"feature": feature_names, "importance": rf.feature_importances_}).sort_values("importance", ascending=False)
    rf_importance.to_csv(OUT_DIR / "random_forest_feature_importance.csv", index=False)
    lr = models["Logistic Regression"].named_steps["model"]
    lr_coef = pd.DataFrame({"feature": feature_names, "coefficient": lr.coef_[0], "abs_coefficient": np.abs(lr.coef_[0])}).sort_values("abs_coefficient", ascending=False)
    lr_coef.to_csv(OUT_DIR / "logistic_regression_coefficients.csv", index=False)

    report_lines = [
        "# 模型训练与评估报告",
        "",
        "## 实验设计",
        "",
        "- 数据：CDC BRFSS 2015 Diabetes Health Indicators",
        "- 任务：预测 `Diabetes_binary`（0 = 无糖尿病；1 = 糖尿病前期或糖尿病）",
        "- 数据划分：80% 训练集 / 20% 测试集",
        "- 划分方式：按目标变量分层，`random_state=42`",
        "- 交叉验证：仅在训练集内进行 5-fold StratifiedKFold，`shuffle=True`，`random_state=42`",
        "- 类别不平衡：Logistic Regression 使用 `class_weight='balanced'`；Random Forest 使用 `class_weight='balanced_subsample'`",
        "- 测试集：只用于最终一次评估，未参与模型选择或交叉验证",
        "",
        "## 指标定义",
        "",
        "- FPR = FP / (FP + TN)，表示非风险样本被误判为风险样本的比例",
        "- Recall = TP / (TP + FN)，表示风险样本被识别出来的比例",
        "- Specificity = TN / (TN + FP) = 1 - FPR",
        "- ROC-AUC：模型区分正负样本的排序能力",
        "- PR-AUC：类别不平衡场景下 Precision-Recall 曲线下面积",
        "",
        "## 交叉验证结果（训练集内部）",
        "",
        "| 模型 | 指标 | CV mean | CV std | Train mean | Train-CV gap |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, row in cv_table.iterrows():
        report_lines.append(f"| {row['model']} | {row['metric']} | {row['cv_mean']:.4f} | {row['cv_std']:.4f} | {row['train_mean']:.4f} | {row['train_minus_cv']:.4f} |")
    report_lines.extend([
        "",
        "其中 `Train-CV gap` 用于粗略观察过拟合：差距越大，说明模型在训练折上的表现相对验证折更好。",
        "",
        "## 测试集最终结果",
        "",
        "| 模型 | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Specificity | TN | FP | FN | TP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, row in test_table.iterrows():
        report_lines.append(
            f"| {row['model']} | {row['accuracy']:.4f} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | {row['roc_auc']:.4f} | {row['pr_auc']:.4f} | {row['fpr']:.4f} | {row['specificity']:.4f} | {int(row['tn'])} | {int(row['fp'])} | {int(row['fn'])} | {int(row['tp'])} |"
        )
    report_lines.extend([
        "",
        "## 结果解释",
        "",
        "- `Recall` 较高意味着漏掉风险阳性样本（FN）较少，适合早期筛查场景；但通常会伴随更多 FP。",
        "- `FPR` 较低意味着对非风险样本的误报较少。最终模型选择应根据漏诊和误诊的相对代价决定，而不是只看 Accuracy。",
        "- 如果 Random Forest 的训练指标明显高于 CV/test 指标，说明仍有过拟合迹象；可以进一步调小 `max_depth`、增大 `min_samples_leaf` 或进行参数搜索。",
        "- Logistic Regression 的系数和 Random Forest 的 feature importance 仅是模型解释，不代表医学因果关系。",
        "",
        "## 输出文件",
        "",
        "- `cross_validation_summary.csv`：两种模型各项 5 折 CV 均值、标准差和训练-CV 差距",
        "- `test_set_metrics.csv`：最终测试集指标和混淆矩阵四个计数",
        "- `logistic_regression_coefficients.csv`：标准化后的 Logistic Regression 系数",
        "- `random_forest_feature_importance.csv`：Random Forest 特征重要性",
        "- `models/*.joblib`：拟合后的模型 Pipeline",
    ])
    (OUT_DIR / "MODEL_REPORT.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Modeling completed. Report: {OUT_DIR / 'MODEL_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
