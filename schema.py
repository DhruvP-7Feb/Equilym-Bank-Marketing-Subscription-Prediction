"""Shared dataset schema, feature groups, and input validation helpers.

Defines the exact 19 pre-call allowed features (explicitly excluding `duration`
and the target `y`) so training, CLI inference, and FastAPI serving share one
consistent contract.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pandas as pd

DATA_PATH = Path("bank-additional.csv")
MODEL_PATH = Path("model.joblib")
FIGURES_DIR = Path("figures")
METRICS_DIR = Path("metrics")

TARGET_COLUMN = "y"
LEAKAGE_COLUMNS = ("duration",)

NUMERIC_FEATURES: tuple[str, ...] = (
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
)

ALLOWED_FEATURES: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

POSITIVE_LABEL = "yes"
NEGATIVE_LABEL = "no"
RANDOM_STATE = 42
DEFAULT_THRESHOLD = 0.50


def load_raw_dataset(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load the semicolon-delimited bank-additional CSV dataset."""
    df = pd.read_csv(path, sep=";")
    expected_cols = set(ALLOWED_FEATURES) | set(LEAKAGE_COLUMNS) | {TARGET_COLUMN}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing)}")
    return df


def prepare_inference_frame(record: Mapping[str, Any]) -> tuple[pd.DataFrame, bool]:
    """Validate and convert a single customer record into a 1-row DataFrame.

    Returns
    -------
    tuple[pd.DataFrame, bool]
        A DataFrame ordered by `ALLOWED_FEATURES` and a flag indicating whether
        the disallowed post-call `duration` field was present in input (and dropped).
    """
    duration_provided = "duration" in record
    missing = [feat for feat in ALLOWED_FEATURES if feat not in record]
    if missing:
        raise ValueError(f"Missing required pre-call features: {missing}")

    clean_row: dict[str, Any] = {}
    for feat in NUMERIC_FEATURES:
        val = record[feat]
        if val is None or val == "":
            clean_row[feat] = float("nan")
        else:
            try:
                clean_row[feat] = float(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Feature '{feat}' must be numeric, got {val!r}"
                ) from exc

    for feat in CATEGORICAL_FEATURES:
        val = record[feat]
        if val is None or (isinstance(val, float) and pd.isna(val)):
            clean_row[feat] = "unknown"
        else:
            clean_row[feat] = str(val).strip()

    return pd.DataFrame([clean_row], columns=list(ALLOWED_FEATURES)), duration_provided
