"""Task 1: Exploratory Data Analysis for Bank Marketing Subscription Prediction.

Loads the 4,119-row bank-additional.csv subset, audits data types, missing or
'unknown' categorical values, unusual numeric values (e.g., pdays=999 sentinel),
class imbalance, subscription-rate breakdowns, and post-call leakage risks.
Generates publication-ready figures in figures/ and a summary JSON in metrics/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from schema import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    FIGURES_DIR,
    LEAKAGE_COLUMNS,
    METRICS_DIR,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    load_raw_dataset,
)

sns.set_theme(style="whitegrid", context="notebook")


def compute_eda_summary(df: pd.DataFrame) -> dict:
    """Compute structured EDA statistics for logging and reporting."""
    target_counts = df[TARGET_COLUMN].value_counts().to_dict()
    total = len(df)
    yes_count = int(target_counts.get("yes", 0))
    no_count = int(target_counts.get("no", 0))

    unknown_counts = {
        col: {
            "count": int((df[col] == "unknown").sum()),
            "pct": round(float((df[col] == "unknown").mean() * 100), 2),
        }
        for col in CATEGORICAL_FEATURES
        if (df[col] == "unknown").any()
    }

    numeric_cols_all = list(NUMERIC_FEATURES) + list(LEAKAGE_COLUMNS)
    numeric_summary = {}
    for col in numeric_cols_all:
        s = df[col]
        numeric_summary[col] = {
            "dtype": str(s.dtype),
            "min": float(s.min()),
            "median": float(s.median()),
            "mean": round(float(s.mean()), 3),
            "max": float(s.max()),
            "std": round(float(s.std()), 3),
        }

    unusual_numeric = {
        "pdays_999_count": int((df["pdays"] == 999).sum()),
        "pdays_999_pct": round(float((df["pdays"] == 999).mean() * 100), 2),
        "pdays_real_min": int(df.loc[df["pdays"] != 999, "pdays"].min()),
        "pdays_real_max": int(df.loc[df["pdays"] != 999, "pdays"].max()),
        "duration_zero_count": int((df["duration"] == 0).sum()),
        "duration_max_seconds": int(df["duration"].max()),
        "campaign_gt_10_count": int((df["campaign"] > 10).sum()),
        "campaign_max": int(df["campaign"].max()),
    }

    housing_loan_unknown_overlap = int(
        ((df["housing"] == "unknown") & (df["loan"] == "unknown")).sum()
    )

    return {
        "n_rows": total,
        "n_columns": int(df.shape[1]),
        "n_input_features_raw": int(df.shape[1] - 1),
        "n_allowed_precall_features": len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES),
        "excluded_leakage_features": list(LEAKAGE_COLUMNS),
        "explicit_null_count": int(df.isna().sum().sum()),
        "duplicate_row_count": int(df.duplicated().sum()),
        "target_distribution": {
            "no": no_count,
            "yes": yes_count,
            "yes_rate_pct": round(yes_count / total * 100, 2),
            "imbalance_ratio_no_to_yes": round(no_count / yes_count, 2),
        },
        "unknown_categorical_values": unknown_counts,
        "housing_and_loan_unknown_overlap": housing_loan_unknown_overlap,
        "unusual_numeric_values": unusual_numeric,
        "numeric_summary": numeric_summary,
    }


def plot_class_distribution(df: pd.DataFrame, out_path: Path) -> None:
    """Plot target class counts and imbalance percentages."""
    counts = df[TARGET_COLUMN].value_counts().reindex(["no", "yes"])
    total = len(df)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    colors = ["#4C72B0", "#DD8452"]
    bars = ax.bar(counts.index, counts.values, color=colors, width=0.55)

    for bar, val in zip(bars, counts.values):
        pct = val / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 60,
            f"{val:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_title("Target Class Distribution (y: Term Deposit Subscription)", pad=12)
    ax.set_xlabel("Subscribed (y)")
    ax.set_ylabel("Number of Records")
    ax.set_ylim(0, counts.max() * 1.18)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_categorical_subscription_rates(df: pd.DataFrame, out_path: Path) -> None:
    """Plot subscription rates by poutcome, contact, month, and job."""
    work = df.copy()
    work["target"] = (work[TARGET_COLUMN] == "yes").astype(int)
    baseline = work["target"].mean() * 100

    features_to_plot = [
        ("poutcome", "Previous Campaign Outcome (poutcome)"),
        ("contact", "Contact Channel (contact)"),
        ("month", "Campaign Contact Month (month)"),
        ("job", "Customer Job Category (job)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    for ax, (col, title) in zip(axes.flat, features_to_plot):
        stats = (
            work.groupby(col, observed=False)["target"]
            .agg(["count", "mean"])
            .assign(rate_pct=lambda x: x["mean"] * 100)
            .sort_values("rate_pct", ascending=True)
        )
        bars = ax.barh(stats.index, stats["rate_pct"], color="#4C72B0", alpha=0.9)
        ax.axvline(
            baseline,
            color="#C44E52",
            linestyle="--",
            linewidth=1.3,
            label=f"Overall avg ({baseline:.1f}%)",
        )

        max_rate = stats["rate_pct"].max()
        for bar, (_, row) in zip(bars, stats.iterrows()):
            ax.text(
                bar.get_width() + max_rate * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{row['rate_pct']:.1f}% (n={int(row['count'])})",
                va="center",
                fontsize=8.5,
            )

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Subscription Rate (%)")
        ax.set_xlim(0, max_rate * 1.32)
        ax.legend(loc="lower right", fontsize=8.5)

    fig.suptitle(
        "Subscription Rate Breakdown Across Key Pre-Call Categorical Features",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_numeric_and_leakage(df: pd.DataFrame, out_path: Path) -> None:
    """Plot subscription rates across age/euribor3m and post-call duration leakage."""
    work = df.copy()
    work["target"] = (work[TARGET_COLUMN] == "yes").astype(int)
    baseline = work["target"].mean() * 100

    work["age_group"] = pd.cut(
        work["age"],
        bins=[17, 29, 39, 49, 59, 95],
        labels=["18-29", "30-39", "40-49", "50-59", "60+"],
    )
    work["euribor_bin"] = pd.qcut(work["euribor3m"], q=4, duplicates="drop")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel 1: Age group subscription rate
    age_stats = work.groupby("age_group", observed=False)["target"].agg(["count", "mean"])
    age_rates = age_stats["mean"] * 100
    bars1 = axes[0].bar(age_stats.index.astype(str), age_rates, color="#55A868")
    axes[0].axhline(baseline, color="#C44E52", linestyle="--", linewidth=1.2)
    for bar, (_, row) in zip(bars1, age_stats.iterrows()):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.6,
            f"{row['mean']*100:.1f}%\n(n={int(row['count'])})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[0].set_title("Subscription Rate by Age Group")
    axes[0].set_xlabel("Age Group")
    axes[0].set_ylabel("Subscription Rate (%)")
    axes[0].set_ylim(0, age_rates.max() * 1.28)

    # Panel 2: Euribor3m quartile subscription rate
    eur_stats = work.groupby("euribor_bin", observed=False)["target"].agg(["count", "mean"])
    eur_labels = [f"{iv.left:.2f}-{iv.right:.2f}" for iv in eur_stats.index]
    eur_rates = eur_stats["mean"] * 100
    bars2 = axes[1].bar(eur_labels, eur_rates, color="#4C72B0")
    axes[1].axhline(baseline, color="#C44E52", linestyle="--", linewidth=1.2)
    for bar, (_, row) in zip(bars2, eur_stats.iterrows()):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.6,
            f"{row['mean']*100:.1f}%\n(n={int(row['count'])})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[1].set_title("Subscription Rate by Euribor 3M Quartile")
    axes[1].set_xlabel("euribor3m Range")
    axes[1].set_ylabel("Subscription Rate (%)")
    axes[1].set_ylim(0, eur_rates.max() * 1.28)
    axes[1].tick_params(axis="x", rotation=15)

    # Panel 3: Duration leakage illustration
    sns.boxplot(
        data=work,
        x=TARGET_COLUMN,
        y="duration",
        order=["no", "yes"],
        palette={"no": "#4C72B0", "yes": "#DD8452"},
        hue=TARGET_COLUMN,
        legend=False,
        ax=axes[2],
    )
    axes[2].set_title("Excluded Post-Call Feature: duration vs y")
    axes[2].set_xlabel("Subscribed (y)")
    axes[2].set_ylabel("Call Duration (seconds)")
    axes[2].set_ylim(-50, 1800)
    axes[2].text(
        0.5,
        0.92,
        "EXCLUDED FROM MODEL\n(Known only after call ends)",
        transform=axes[2].transAxes,
        ha="center",
        va="top",
        fontsize=8.5,
        color="#C44E52",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF5F5", edgecolor="#C44E52"),
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw_dataset(DATA_PATH)
    summary = compute_eda_summary(df)

    plot_class_distribution(df, FIGURES_DIR / "01_class_distribution.png")
    plot_categorical_subscription_rates(
        df, FIGURES_DIR / "02_subscription_rates_categorical.png"
    )
    plot_numeric_and_leakage(df, FIGURES_DIR / "03_numeric_and_leakage_eda.png")

    summary_path = METRICS_DIR / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== EDA SUMMARY ===")
    print(f"Rows: {summary['n_rows']} | Columns: {summary['n_columns']}")
    print(f"Explicit NaNs: {summary['explicit_null_count']} | Duplicates: {summary['duplicate_row_count']}")
    td = summary["target_distribution"]
    print(f"Target y: no={td['no']} ({100 - td['yes_rate_pct']:.2f}%), yes={td['yes']} ({td['yes_rate_pct']:.2f}%)")
    print("Unknown categorical counts:", summary["unknown_categorical_values"])
    print("Unusual numeric values:", summary["unusual_numeric_values"])
    print(f"Saved EDA summary to {summary_path} and 3 figures to {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
