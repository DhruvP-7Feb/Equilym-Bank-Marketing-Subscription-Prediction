"""Tasks 2, 3, 4, and 5: Leakage-safe Preprocessing, Cross-Validation,
Evaluation, Threshold Analysis, and Model Serialization.

Trains Dummy, Logistic Regression, and Random Forest pipelines using 5-fold
StratifiedKFold on the 80% training split, selects the best model by Average
Precision (PR-AUC), evaluates once on the 20% held-out test set, generates
evaluation figures and metrics, and serializes the complete Pipeline to
model.joblib.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from schema import (
    ALLOWED_FEATURES,
    CATEGORICAL_FEATURES,
    DATA_PATH,
    DEFAULT_THRESHOLD,
    FIGURES_DIR,
    METRICS_DIR,
    MODEL_PATH,
    NUMERIC_FEATURES,
    POSITIVE_LABEL,
    RANDOM_STATE,
    TARGET_COLUMN,
    load_raw_dataset,
)

sns.set_theme(style="whitegrid", context="notebook")


def build_preprocessor() -> ColumnTransformer:
    """Build a leakage-safe ColumnTransformer for pre-call mixed-type features.

    - Standard numeric features: median imputation + standard scaling.
    - `pdays`: median NaN imputation, then sentinel 999 ('not previously contacted')
      replaced with 0 alongside an explicit binary indicator (`add_indicator=True`),
      followed by standard scaling.
    - Categorical features: constant 'unknown' imputation + OneHotEncoder with
      `handle_unknown='ignore'` so unseen categories at inference never crash.
    """
    standard_numeric = [col for col in NUMERIC_FEATURES if col != "pdays"]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    pdays_pipeline = Pipeline(
        steps=[
            ("nan_imputer", SimpleImputer(strategy="median")),
            (
                "sentinel_imputer",
                SimpleImputer(
                    missing_values=999,
                    strategy="constant",
                    fill_value=0,
                    add_indicator=True,
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, standard_numeric),
            ("pdays", pdays_pipeline, ["pdays"]),
            ("cat", categorical_pipeline, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )


def build_candidate_models() -> dict[str, object]:
    """Return candidate estimators required for Task 3 comparison."""
    return {
        "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
        "logreg_default": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "logreg_balanced": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "rf_default": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "rf_balanced": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def evaluate_cv(
    X_train: pd.DataFrame, y_train: pd.Series
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Run 5-fold StratifiedKFold cross-validation with preprocessing inside Pipelines."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "average_precision": "average_precision",
        "roc_auc": "roc_auc",
    }

    rows = []
    pipelines: dict[str, Pipeline] = {}

    for name, estimator in build_candidate_models().items():
        pipe = Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                ("model", estimator),
            ]
        )
        pipelines[name] = pipe
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)

        row: dict[str, float | str] = {"model": name}
        for metric in scoring:
            scores = cv_res[f"test_{metric}"]
            row[f"{metric}_mean"] = round(float(np.mean(scores)), 4)
            row[f"{metric}_std"] = round(float(np.std(scores)), 4)
        rows.append(row)

    cv_df = pd.DataFrame(rows).sort_values(
        by="average_precision_mean", ascending=False
    )
    return cv_df, pipelines


def compute_threshold_table(
    y_true: np.ndarray | pd.Series, y_prob: np.ndarray
) -> pd.DataFrame:
    """Compute outreach volume and classification metrics across probability thresholds."""
    thresholds = [0.20, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80]
    total = len(y_true)
    total_positives = int(np.sum(y_true))
    records = []

    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        contacted = int(np.sum(y_pred))
        tp = int(np.sum((y_pred == 1) & (y_true == 1)))
        records.append(
            {
                "threshold": thr,
                "customers_contacted": contacted,
                "outreach_pct": round(contacted / total * 100, 2),
                "true_positives_captured": tp,
                "total_actual_yes": total_positives,
                "precision_yes": round(
                    float(precision_score(y_true, y_pred, zero_division=0)), 4
                ),
                "recall_yes": round(
                    float(recall_score(y_true, y_pred, zero_division=0)), 4
                ),
                "f1_yes": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            }
        )

    return pd.DataFrame(records)


def plot_cv_comparison(cv_df: pd.DataFrame, out_path: Path) -> None:
    """Plot 5-fold CV score comparison across candidate models."""
    metrics = [
        ("average_precision", "Average Precision (PR-AUC)"),
        ("f1", "F1 Score (class=yes)"),
        ("recall", "Recall (class=yes)"),
        ("accuracy", "Accuracy"),
    ]
    plot_df = cv_df.sort_values("average_precision_mean", ascending=True)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for ax, (metric, title) in zip(axes.flat, metrics):
        means = plot_df[f"{metric}_mean"]
        stds = plot_df[f"{metric}_std"]
        bars = ax.barh(
            plot_df["model"],
            means,
            xerr=stds,
            color="#4C72B0",
            alpha=0.9,
            capsize=4,
        )
        for bar, mean_val, std_val in zip(bars, means, stds):
            label_x = min(mean_val + std_val + 0.02, 0.99)
            ax.text(
                label_x,
                bar.get_y() + bar.get_height() / 2,
                f"{mean_val:.3f}",
                va="center",
                fontsize=9,
            )
        ax.set_title(title, fontweight="bold")
        ax.set_xlim(0, 1.15)
        ax.set_xlabel("5-Fold CV Score (mean ± std)")

    fig.suptitle(
        "5-Fold Stratified Cross-Validation Comparison (Training Split, n=3,295)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_test_evaluation(
    y_test: pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
    out_path: Path,
) -> None:
    """Plot confusion matrix, Precision-Recall curve, and ROC curve on test set."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["no", "yes"])
    disp.plot(ax=axes[0], cmap="Blues", colorbar=False)
    axes[0].grid(False)
    axes[0].set_title(f"Confusion Matrix ({model_name}, thr=0.50)")

    # Precision-Recall Curve
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)
    baseline_ap = float(y_test.mean())
    axes[1].plot(rec, prec, color="#DD8452", lw=2, label=f"Model AP = {ap:.3f}")
    axes[1].axhline(
        baseline_ap,
        color="#4C72B0",
        linestyle="--",
        label=f"No-skill baseline = {baseline_ap:.3f}",
    )
    axes[1].set_title("Precision-Recall Curve (Held-out Test)")
    axes[1].set_xlabel("Recall (class=yes)")
    axes[1].set_ylabel("Precision (class=yes)")
    axes[1].set_xlim(0, 1.02)
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(loc="upper right")

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = roc_auc_score(y_test, y_prob)
    axes[2].plot(fpr, tpr, color="#55A868", lw=2, label=f"ROC-AUC = {roc_auc:.3f}")
    axes[2].plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random = 0.500")
    axes[2].set_title("ROC Curve (Held-out Test)")
    axes[2].set_xlabel("False Positive Rate")
    axes[2].set_ylabel("True Positive Rate")
    axes[2].set_xlim(0, 1.02)
    axes[2].set_ylim(0, 1.02)
    axes[2].legend(loc="lower right")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_threshold_tradeoff(thr_df: pd.DataFrame, out_path: Path) -> None:
    """Plot precision, recall, F1, and outreach volume across decision thresholds."""
    fig, ax1 = plt.subplots(figsize=(8.5, 5))

    ax1.plot(thr_df["threshold"], thr_df["precision_yes"], marker="o", label="Precision (yes)")
    ax1.plot(thr_df["threshold"], thr_df["recall_yes"], marker="s", label="Recall (yes)")
    ax1.plot(thr_df["threshold"], thr_df["f1_yes"], marker="^", label="F1 Score (yes)")
    ax1.set_xlabel("Decision Threshold P(y=yes) >= threshold")
    ax1.set_ylabel("Classification Score")
    ax1.set_ylim(0, 1.02)

    ax2 = ax1.twinx()
    ax2.plot(
        thr_df["threshold"],
        thr_df["outreach_pct"],
        color="#C44E52",
        linestyle="--",
        marker="d",
        label="Outreach Workload (% contacted)",
    )
    ax2.set_ylabel("Customers Contacted (%)", color="#C44E52")
    ax2.tick_params(axis="y", labelcolor="#C44E52")
    ax2.set_ylim(0, 100)
    ax2.grid(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5)
    ax1.set_title("Decision Threshold vs Outreach Workload & Subscription Capture")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(pipeline: Pipeline, out_path: Path, top_n: int = 15) -> list[dict]:
    """Extract and plot top feature importances from the fitted Random Forest pipeline."""
    preprocessor = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()
    importances = model.feature_importances_

    imp_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))
    plot_sorted = imp_df.sort_values("importance", ascending=True)
    ax.barh(plot_sorted["feature"], plot_sorted["importance"], color="#4C72B0")
    ax.set_title(f"Top {top_n} Pre-Call Feature Importances (Selected Random Forest)")
    ax.set_xlabel("Mean Decrease in Impurity")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    return [
        {"feature": str(r["feature"]), "importance": round(float(r["importance"]), 4)}
        for _, r in imp_df.iterrows()
    ]


def collect_misclassifications(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    limit: int = 3,
) -> dict:
    """Capture representative false positive and false negative examples for error analysis."""
    work = X_test.copy()
    work["actual_y"] = np.where(y_test.values == 1, "yes", "no")
    work["predicted_y"] = np.where(y_pred == 1, "yes", "no")
    work["prob_yes"] = np.round(y_prob, 4)

    fps = (
        work[(work["actual_y"] == "no") & (work["predicted_y"] == "yes")]
        .sort_values("prob_yes", ascending=False)
        .head(limit)
        .to_dict(orient="records")
    )
    fns = (
        work[(work["actual_y"] == "yes") & (work["predicted_y"] == "no")]
        .sort_values("prob_yes", ascending=True)
        .head(limit)
        .to_dict(orient="records")
    )
    return {"false_positives": fps, "false_negatives": fns}


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw_dataset(DATA_PATH)
    # Explicitly exclude 'duration' (post-call leakage) and target 'y'
    X = df[list(ALLOWED_FEATURES)].copy()
    y = (df[TARGET_COLUMN] == POSITIVE_LABEL).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    print(f"Train split: {X_train.shape[0]} rows (yes={int(y_train.sum())}, {y_train.mean()*100:.2f}%)")
    print(f"Test split:  {X_test.shape[0]} rows (yes={int(y_test.sum())}, {y_test.mean()*100:.2f}%)")

    # Task 3: 5-fold Stratified CV on training data
    cv_df, pipelines = evaluate_cv(X_train, y_train)
    cv_df.to_csv(METRICS_DIR / "cv_results.csv", index=False)
    (METRICS_DIR / "cv_results.json").write_text(
        cv_df.to_json(orient="records", indent=2), encoding="utf-8"
    )
    plot_cv_comparison(cv_df, FIGURES_DIR / "04_cv_model_comparison.png")

    print("\n=== 5-FOLD STRATIFIED CV RESULTS (TRAINING SET) ===")
    print(cv_df.to_string(index=False))

    # Select best model based on CV Average Precision (PR-AUC)
    selected_name = str(cv_df.iloc[0]["model"])
    selected_pipeline = pipelines[selected_name]

    # Out-of-fold CV probabilities for unbiased threshold analysis
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = cross_val_predict(
        selected_pipeline, X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    oof_thr_df = compute_threshold_table(y_train.values, oof_probs)
    oof_thr_df.to_csv(METRICS_DIR / "cv_oof_threshold_analysis.csv", index=False)

    # Fit selected pipeline on full 80% training split
    selected_pipeline.fit(X_train, y_train)

    # Task 4: Final evaluation on held-out 20% test set (used only once)
    test_probs = selected_pipeline.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= DEFAULT_THRESHOLD).astype(int)
    cm = confusion_matrix(y_test, test_preds)
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    test_metrics = {
        "selected_model": selected_name,
        "threshold": DEFAULT_THRESHOLD,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test_positive_count": int(y_test.sum()),
        "accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
        "precision_yes": round(float(precision_score(y_test, test_preds, zero_division=0)), 4),
        "recall_yes": round(float(recall_score(y_test, test_preds, zero_division=0)), 4),
        "f1_yes": round(float(f1_score(y_test, test_preds, zero_division=0)), 4),
        "average_precision": round(float(average_precision_score(y_test, test_probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "outreach_pct_at_default_threshold": round((tp + fp) / len(X_test) * 100, 2),
    }

    test_thr_df = compute_threshold_table(y_test.values, test_probs)
    test_thr_df.to_csv(METRICS_DIR / "threshold_analysis.csv", index=False)

    plot_test_evaluation(
        y_test,
        test_preds,
        test_probs,
        selected_name,
        FIGURES_DIR / "05_test_confusion_matrix_and_pr.png",
    )
    plot_threshold_tradeoff(
        test_thr_df, FIGURES_DIR / "06_threshold_workload_tradeoff.png"
    )
    top_features = plot_feature_importance(
        selected_pipeline, FIGURES_DIR / "07_feature_importance.png"
    )
    test_metrics["top_15_features"] = top_features

    (METRICS_DIR / "test_evaluation.json").write_text(
        json.dumps(test_metrics, indent=2), encoding="utf-8"
    )

    misclassifications = collect_misclassifications(
        X_test, y_test, test_preds, test_probs, limit=3
    )
    (METRICS_DIR / "sample_misclassifications.json").write_text(
        json.dumps(misclassifications, indent=2), encoding="utf-8"
    )

    # Task 5: Serialize complete preprocessing + model Pipeline
    joblib.dump(selected_pipeline, MODEL_PATH)

    # Save a valid pre-call example input (without duration or y) from X_test
    example_record = X_test.iloc[0].to_dict()
    Path("example_input.json").write_text(
        json.dumps(example_record, indent=2), encoding="utf-8"
    )

    print("\n=== HELD-OUT TEST EVALUATION ===")
    print(json.dumps({k: v for k, v in test_metrics.items() if k != "top_15_features"}, indent=2))
    print("\n=== THRESHOLD VS OUTREACH WORKLOAD (TEST SET) ===")
    print(test_thr_df.to_string(index=False))
    print(f"\nSaved complete pipeline to {MODEL_PATH} and example input to example_input.json")


if __name__ == "__main__":
    main()
