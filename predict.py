"""Task 5: Inference CLI for Bank Marketing Subscription Prediction.

Loads the serialized scikit-learn Pipeline (preprocessing + classifier) from
model.joblib, validates the 19 pre-call customer features (without requiring
post-call `duration`), safely handles unseen categorical values, and outputs
the predicted label ('yes'/'no') and estimated subscription probability.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import joblib

from schema import (
    ALLOWED_FEATURES,
    DEFAULT_THRESHOLD,
    MODEL_PATH,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    prepare_inference_frame,
)


def load_pipeline(model_path: Path | str = MODEL_PATH):
    """Load the serialized preprocessing + model Pipeline via joblib."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at '{path}'. Run `python train.py` first."
        )
    return joblib.load(path)


def predict_record(
    record: Mapping[str, Any],
    pipeline=None,
    threshold: float = DEFAULT_THRESHOLD,
    model_path: Path | str = MODEL_PATH,
) -> dict[str, Any]:
    """Predict term deposit subscription for a single pre-call customer record."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Threshold must be between 0 and 1, got {threshold}")

    if pipeline is None:
        pipeline = load_pipeline(model_path)

    features_df, duration_provided = prepare_inference_frame(record)
    probs = pipeline.predict_proba(features_df)[0]
    prob_no = float(probs[0])
    prob_yes = float(probs[1])
    prediction = POSITIVE_LABEL if prob_yes >= threshold else NEGATIVE_LABEL

    result: dict[str, Any] = {
        "prediction": prediction,
        "probability_yes": round(prob_yes, 4),
        "probability_no": round(prob_no, 4),
        "threshold": threshold,
        "duration_required": False,
        "duration_used": False,
    }
    if duration_provided:
        result["warning"] = (
            "Post-call feature 'duration' was present in input and ignored."
        )
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict bank term-deposit subscription using pre-call features."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--input",
        type=Path,
        help="Path to JSON file containing a single customer record (19 allowed features).",
    )
    group.add_argument(
        "--json",
        type=str,
        help="Inline JSON string containing a single customer record.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
        help=f"Path to serialized joblib pipeline (default: {MODEL_PATH}).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Decision threshold for 'yes' classification (default: {DEFAULT_THRESHOLD}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.input is not None:
        raw_text = args.input.read_text(encoding="utf-8")
    else:
        raw_text = args.json

    record = json.loads(raw_text)
    if not isinstance(record, dict):
        raise ValueError("Input JSON must represent a single customer object.")

    result = predict_record(
        record=record,
        threshold=args.threshold,
        model_path=args.model,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
