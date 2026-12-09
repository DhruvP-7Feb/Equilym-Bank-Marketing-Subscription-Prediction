"""Optional Bonus: FastAPI inference service exposing /health and /predict."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from predict import load_pipeline, predict_record
from schema import ALLOWED_FEATURES, DEFAULT_THRESHOLD, MODEL_PATH


class CustomerRecord(BaseModel):
    """Schema for the 19 allowed pre-call features (excludes post-call duration)."""

    model_config = ConfigDict(
        extra="ignore",
        json_schema_extra={
            "example": {
                "age": 39,
                "job": "technician",
                "marital": "divorced",
                "education": "high.school",
                "default": "no",
                "housing": "no",
                "loan": "no",
                "contact": "cellular",
                "month": "mar",
                "day_of_week": "mon",
                "campaign": 1,
                "pdays": 12,
                "previous": 2,
                "poutcome": "success",
                "emp.var.rate": -1.8,
                "cons.price.idx": 93.369,
                "cons.conf.idx": -34.8,
                "euribor3m": 0.639,
                "nr.employed": 5008.7,
            }
        },
    )

    age: float = Field(..., ge=18, le=120)
    job: str
    marital: str
    education: str
    default: str
    housing: str
    loan: str
    contact: str
    month: str
    day_of_week: str
    campaign: float = Field(..., ge=1)
    pdays: float = Field(..., ge=0)
    previous: float = Field(..., ge=0)
    poutcome: str
    emp_var_rate: float = Field(..., alias="emp.var.rate")
    cons_price_idx: float = Field(..., alias="cons.price.idx")
    cons_conf_idx: float = Field(..., alias="cons.conf.idx")
    euribor3m: float
    nr_employed: float = Field(..., alias="nr.employed")


class PredictionResponse(BaseModel):
    prediction: str
    probability_yes: float
    probability_no: float
    threshold: float
    duration_required: bool
    duration_used: bool


_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = load_pipeline(MODEL_PATH)
    return _pipeline


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_pipeline()
    yield


app = FastAPI(
    title="Bank Marketing Subscription Prediction API",
    description=(
        "Pre-call propensity API estimating term-deposit subscription probability "
        "without post-call leakage features such as call duration."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    pipeline = get_pipeline()
    return {
        "status": "ok",
        "model_loaded": pipeline is not None,
        "required_precall_features": len(ALLOWED_FEATURES),
        "excluded_features": ["duration"],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_endpoint(
    record: CustomerRecord,
    threshold: float = Query(default=DEFAULT_THRESHOLD, ge=0.0, le=1.0),
) -> PredictionResponse:
    try:
        payload = record.model_dump(by_alias=True)
        result = predict_record(
            record=payload,
            pipeline=get_pipeline(),
            threshold=threshold,
        )
        return PredictionResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
