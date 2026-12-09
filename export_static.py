"""Export a self-contained static bundle in netlify_drop/ for Netlify Drop hosting.

Netlify Drop serves static files only (no Python/FastAPI backend), so this script
bundles the results JSON, figure PNGs, and exact StandardScaler + LogisticRegression
weights directly into netlify_drop/index.html for zero-backend client-side inference.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import joblib
import pandas as pd
from sklearn.datasets import load_wine

from app import FIGURE_CATALOG
from wine_utils import FEATURE_NAMES, TARGET_NAMES

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
UI_INDEX_PATH = BASE_DIR / "ui" / "index.html"
OUT_DIR = BASE_DIR / "netlify_drop"


def main() -> None:
    model_path = ARTIFACTS_DIR / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError("model.joblib not found. Run 'python train.py' first.")

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    out_figures = OUT_DIR / "figures"
    out_figures.mkdir(parents=True, exist_ok=True)

    # Copy all figure PNGs
    for item in FIGURE_CATALOG:
        src = FIGURES_DIR / item["filename"]
        if src.exists():
            shutil.copy2(src, out_figures / item["filename"])

    metrics = json.loads((ARTIFACTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    eda = json.loads((ARTIFACTS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    cv_df = pd.read_csv(ARTIFACTS_DIR / "cv_results.csv")
    examples = json.loads((BASE_DIR / "example_input.json").read_text(encoding="utf-8"))
    borderline_features = [round(float(v), 4) for v in load_wine().data[134].tolist()]

    static_results = {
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
                "url": f"./figures/{item['filename']}",
            }
            for item in FIGURE_CATALOG
            if (FIGURES_DIR / item["filename"]).exists()
        ],
    }

    pipeline = joblib.load(model_path)
    scaler = pipeline.named_steps["scaler"]
    clf = pipeline.named_steps["clf"]
    static_model = {
        "feature_names": list(FEATURE_NAMES),
        "target_names": list(TARGET_NAMES),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": clf.coef_.tolist(),
        "intercept": clf.intercept_.tolist(),
    }

    html = UI_INDEX_PATH.read_text(encoding="utf-8")
    injection = (
        "<script>\n"
        f"window.__STATIC_RESULTS__ = {json.dumps(static_results)};\n"
        f"window.__STATIC_MODEL__ = {json.dumps(static_model)};\n"
        "</script>\n"
    )
    marker = "  <script>\n    let appData = null;"
    if marker not in html:
        raise RuntimeError("Expected script marker not found in ui/index.html.")

    bundled_html = html.replace(marker, injection + marker, 1)
    (OUT_DIR / "index.html").write_text(bundled_html, encoding="utf-8")
    print(f"Exported Netlify Drop static bundle to: {OUT_DIR}")


if __name__ == "__main__":
    main()
