"""Optional Bonus (+5 marks): FastAPI service exposing /predict and a single-page results dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from sklearn.datasets import load_wine

from wine_utils import FEATURE_NAMES, TARGET_NAMES, validate_feature_vector

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
UI_INDEX_PATH = BASE_DIR / "ui" / "index.html"

FIGURE_CATALOG: tuple[dict[str, str], ...] = (
    {
        "filename": "01_class_distribution.png",
        "title": "1. Cultivar Class Distribution",
        "caption": "Balanced yet non-uniform class counts across 178 samples (33.1% / 39.9% / 27.0%).",
    },
    {
        "filename": "02_feature_distributions.png",
        "title": "2. Chemical Feature Distributions",
        "caption": "alcohol, flavanoids, and proline span vastly different numeric scales.",
    },
    {
        "filename": "03_correlation_heatmap.png",
        "title": "3. Feature Correlation Heatmap",
        "caption": "Strong positive correlation between total_phenols and flavanoids (r = 0.86).",
    },
    {
        "filename": "04_discriminating_features_boxplot.png",
        "title": "4. Top 4 Discriminating Features",
        "caption": "Ranked by one-way ANOVA F-statistic: flavanoids, proline, OD280/OD315, alcohol.",
    },
    {
        "filename": "05_cv_model_comparison_and_scaling_ablation.png",
        "title": "5. 5-Fold CV & Scaling Ablation",
        "caption": "StandardScaler lifts KNN (k=5) Macro F1 from 0.6850 to 0.9512; Logistic Regression leads at 0.9796.",
    },
    {
        "filename": "06_confusion_matrix_and_oof_errors.png",
        "title": "6. Confusion Matrices (Test & OOF)",
        "caption": "Held-out test (35/36 = 97.22%) vs. 5-fold out-of-fold training (139/142).",
    },
)

app = FastAPI(
    title="Wine Cultivar Classification API & Dashboard",
    description="Single-page results dashboard and /predict endpoint for Set B Wine Cultivar Classification.",
    version="1.1.0",
)

if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")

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


@app.get("/", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    """Serve the single-page evaluation & live-inference UI."""
    if not UI_INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="Dashboard template ui/index.html not found.")
    return HTMLResponse(content=UI_INDEX_PATH.read_text(encoding="utf-8"))


@app.get("/api/results")
def get_results() -> dict[str, Any]:
    """Return structured EDA, CV, test evaluation, error analysis, and preset examples."""
    required = [
        ARTIFACTS_DIR / "metrics.json",
        ARTIFACTS_DIR / "eda_summary.json",
        ARTIFACTS_DIR / "cv_results.csv",
        BASE_DIR / "example_input.json",
    ]
    missing = [str(p.name) for p in required if not p.exists()]
    if missing:
        raise HTTPException(
            status_code=503,
            detail=f"Missing generated artifacts ({', '.join(missing)}). Run 'python train.py' first.",
        )

    metrics = json.loads((ARTIFACTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    eda = json.loads((ARTIFACTS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    cv_df = pd.read_csv(ARTIFACTS_DIR / "cv_results.csv")
    examples = json.loads((BASE_DIR / "example_input.json").read_text(encoding="utf-8"))

    # Include the single held-out borderline sample (dataset index 134, true class_2) as a live preset
    wine_data = load_wine()
    borderline_features = [round(float(v), 4) for v in wine_data.data[134].tolist()]

    return {
        "feature_names": list(FEATURE_NAMES),
        "target_names": list(TARGET_NAMES),
        "eda": eda,
        "cv_results": cv_df.to_dict(orient="records"),
        "metrics": metrics,
        "presets": {
            "class_0": examples["additional_examples"]["class_0"],
            "class_1": examples["additional_examples"]["class_1"],
            "class_2": examples["additional_examples"]["class_2"],
            "borderline_134": borderline_features,
        },
        "figures": [
            {
                **item,
                "url": f"/figures/{item['filename']}",
            }
            for item in FIGURE_CATALOG
            if (FIGURES_DIR / item["filename"]).exists()
        ],
    }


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
