"""Verification tests for leakage safety, serialization, CLI, and FastAPI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from app import app
from predict import load_pipeline, predict_record
from schema import ALLOWED_FEATURES, DATA_PATH, LEAKAGE_COLUMNS, load_raw_dataset


def test_dataset_and_schema_exclude_duration() -> None:
    df = load_raw_dataset(DATA_PATH)
    assert len(df) == 4119
    assert df.shape[1] == 21
    for col in LEAKAGE_COLUMNS:
        assert col in df.columns
        assert col not in ALLOWED_FEATURES
    assert len(ALLOWED_FEATURES) == 19


def test_serialized_pipeline_does_not_require_duration() -> None:
    pipeline = load_pipeline()
    feature_names_in = list(pipeline.feature_names_in_)
    assert "duration" not in feature_names_in
    assert feature_names_in == list(ALLOWED_FEATURES)

    example = json.loads(Path("example_input.json").read_text(encoding="utf-8"))
    assert "duration" not in example
    result = predict_record(example, pipeline=pipeline)
    assert result["prediction"] in {"yes", "no"}
    assert 0.0 <= result["probability_yes"] <= 1.0
    assert result["duration_required"] is False
    assert result["duration_used"] is False


def test_unseen_categories_handled_without_crashing() -> None:
    example = json.loads(Path("example_input.json").read_text(encoding="utf-8"))
    example["job"] = "astronaut"
    example["education"] = "postdoc_mars"
    example["month"] = "jan"
    example["poutcome"] = "brand_new_campaign"

    result = predict_record(example)
    assert result["prediction"] in {"yes", "no"}
    assert 0.0 <= result["probability_yes"] <= 1.0


def test_predict_cli_execution() -> None:
    proc = subprocess.run(
        [sys.executable, "predict.py", "--input", "example_input.json"],
        capture_output=True,
        text=True,
        check=True,
    )
    output = json.loads(proc.stdout)
    assert output["prediction"] in {"yes", "no"}
    assert output["duration_used"] is False


def test_fastapi_predict_and_health() -> None:
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["required_precall_features"] == 19

        example = json.loads(Path("example_input.json").read_text(encoding="utf-8"))
        # Also verify an unseen category works via API
        example["job"] = "unseen_job_title"
        pred_resp = client.post("/predict", json=example)
        assert pred_resp.status_code == 200
        body = pred_resp.json()
        assert body["prediction"] in {"yes", "no"}
        assert 0.0 <= body["probability_yes"] <= 1.0
        assert body["duration_used"] is False
