"""Optional Bonus (+5 marks): FastAPI service exposing /predict for Wine Cultivar Classification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from wine_utils import FEATURE_NAMES, TARGET_NAMES, validate_feature_vector

MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "model.joblib"

app = FastAPI(
    title="Wine Cultivar Classification API",
    description="Predicts one of three wine cultivars from 13 ordered chemical measurements.",
    version="1.0.0",
)

_cached_pipeline: Any = None

def get_pipeline() -> Any:
    """Load and cache the serialized scikit-learn inference Pipeline."""
    global _cached_pipeline
    if _cached_pipeline is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail=f"Model artifact not found at '{MODEL_PATH}'. Run 'python train.py' first.",
            )
        _cached_pipeline = joblib.load(MODEL_PATH)
    return _cached_pipeline


class PredictRequest(BaseModel):
    """Request schema requiring 13 ordered finite numeric chemical measurements."""

    features: list[Any] = Field(
        ...,
        description=f"13 ordered numeric chemical measurements: {list(FEATURE_NAMES)}",
    )

    @field_validator("features")
    @classmethod
    def check_features(cls, value: list[Any]) -> list[float]:
        validated = validate_feature_vector(value)
        return validated.ravel().tolist()


class PredictResponse(BaseModel):
    """Prediction response with cultivar ID, label, and class probabilities."""

    cultivar_id: int
    cultivar_label: str
    probabilities: dict[str, float]


@app.get("/health")
def health() -> dict[str, Any]:
    """Health check endpoint reporting model availability and expected feature order."""
    return {
        "status": "ok",
        "model_exists": MODEL_PATH.exists(),
        "expected_feature_count": len(FEATURE_NAMES),
        "feature_order": list(FEATURE_NAMES),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    """Predict wine cultivar ID and class probabilities from 13 ordered chemical features."""
    pipeline = get_pipeline()
    input_df = pd.DataFrame([payload.features], columns=list(FEATURE_NAMES))
    pred_id = int(pipeline.predict(input_df)[0])
    probs = pipeline.predict_proba(input_df)[0]

    return PredictResponse(
        cultivar_id=pred_id,
        cultivar_label=TARGET_NAMES[pred_id],
        probabilities={
            TARGET_NAMES[i]: round(float(probs[i]), 6) for i in range(len(TARGET_NAMES))
        },
    )
