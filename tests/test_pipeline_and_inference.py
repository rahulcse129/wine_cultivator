"""Unit and integration tests for Wine Cultivar Classification pipeline, CLI, and FastAPI."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import app  # noqa: E402
from predict import main as predict_main, predict_from_values  # noqa: E402
from wine_utils import EXPECTED_FEATURE_COUNT, TARGET_NAMES, validate_feature_vector  # noqa: E402

EXAMPLE_INPUT_PATH = PROJECT_ROOT / "example_input.json"
MODEL_PATH = PROJECT_ROOT / "artifacts" / "model.joblib"


@pytest.fixture(scope="module")
def sample_features() -> list[float]:
    data = json.loads(EXAMPLE_INPUT_PATH.read_text(encoding="utf-8"))
    return data["features"]


def test_serialized_pipeline_is_leakage_free() -> None:
    """Verify saved artifact is a Pipeline with StandardScaler fitted only on 142 train rows."""
    assert MODEL_PATH.exists(), "Run train.py before running tests."
    pipeline = joblib.load(MODEL_PATH)
    assert isinstance(pipeline, Pipeline)
    assert "scaler" in pipeline.named_steps
    scaler = pipeline.named_steps["scaler"]
    assert isinstance(scaler, StandardScaler)
    # 80% of 178 = 142 training samples
    assert int(np.ravel(scaler.n_samples_seen_)[0]) == 142


def test_validate_feature_vector_accepts_valid_input(sample_features: list[float]) -> None:
    arr = validate_feature_vector(sample_features)
    assert arr.shape == (1, EXPECTED_FEATURE_COUNT)
    assert arr.dtype == np.float64


@pytest.mark.parametrize(
    "bad_input",
    [
        [],
        [1.0] * 12,
        [1.0] * 14,
        [[1.0] * 13],
        {"alcohol": 13.0},
        "1,2,3",
    ],
)
def test_validate_feature_vector_rejects_bad_shape_or_type(bad_input: object) -> None:
    with pytest.raises(ValueError):
        validate_feature_vector(bad_input)


@pytest.mark.parametrize(
    "bad_element",
    [
        None,
        True,
        False,
        "13.0",
        "abc",
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_validate_feature_vector_rejects_invalid_elements(
    sample_features: list[float], bad_element: object
) -> None:
    corrupted = list(sample_features)
    corrupted[3] = bad_element  # type: ignore[call-overload]
    with pytest.raises(ValueError):
        validate_feature_vector(corrupted)


def test_predict_from_values_all_three_cultivars() -> None:
    data = json.loads(EXAMPLE_INPUT_PATH.read_text(encoding="utf-8"))
    for expected_label, feats in data["additional_examples"].items():
        res = predict_from_values(feats, model_path=MODEL_PATH)
        assert res["cultivar_label"] == expected_label
        assert res["cultivar_id"] == TARGET_NAMES.index(expected_label)
        prob_sum = sum(res["probabilities"].values())
        assert abs(prob_sum - 1.0) < 1e-4


def test_predict_cli_success_and_validation_errors(
    sample_features: list[float], capsys: pytest.CaptureFixture[str]
) -> None:
    exit_ok = predict_main(["--json-file", str(EXAMPLE_INPUT_PATH)])
    assert exit_ok == 0
    out = json.loads(capsys.readouterr().out)
    assert out["cultivar_id"] in {0, 1, 2}
    assert set(out["probabilities"].keys()) == set(TARGET_NAMES)

    # Wrong feature count -> exit 1
    exit_bad_count = predict_main(["--features", *[str(x) for x in sample_features[:12]]])
    assert exit_bad_count == 1
    _ = capsys.readouterr()

    # Non-numeric token -> exit 1
    bad_tokens = [str(x) for x in sample_features]
    bad_tokens[0] = "not_a_number"
    exit_bad_tok = predict_main(["--features", *bad_tokens])
    assert exit_bad_tok == 1
    _ = capsys.readouterr()

    # NaN token -> exit 1
    nan_tokens = [str(x) for x in sample_features]
    nan_tokens[0] = "nan"
    exit_nan = predict_main(["--features", *nan_tokens])
    assert exit_nan == 1


def test_fastapi_dashboard_results_and_figures() -> None:
    client = TestClient(app)

    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert "Wine Cultivar Classification Dashboard" in home_resp.text

    results_resp = client.get("/api/results")
    assert results_resp.status_code == 200
    payload = results_resp.json()
    assert payload["metrics"]["selected_model"] == "LogisticRegression (C=1.0, scaled)"
    assert len(payload["cv_results"]) == 9
    assert len(payload["figures"]) == 6
    assert set(payload["presets"].keys()) == {"class_0", "class_1", "class_2", "borderline_134"}

    fig_resp = client.get("/figures/01_class_distribution.png")
    assert fig_resp.status_code == 200
    assert fig_resp.headers["content-type"].startswith("image/png")


def test_fastapi_health_and_predict(sample_features: list[float]) -> None:
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["expected_feature_count"] == 13

    pred_resp = client.post("/predict", json={"features": sample_features})
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert body["cultivar_id"] in {0, 1, 2}
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-4

    # Invalid count -> 422
    bad_len = client.post("/predict", json={"features": sample_features[:10]})
    assert bad_len.status_code == 422

    # Boolean element -> 422
    bool_feats = list(sample_features)
    bool_feats[0] = True  # type: ignore[assignment]
    bad_bool = client.post("/predict", json={"features": bool_feats})
    assert bad_bool.status_code == 422

    # String element -> 422
    str_feats = list(sample_features)
    str_feats[1] = "bad"  # type: ignore[assignment]
    bad_str = client.post("/predict", json={"features": str_feats})
    assert bad_str.status_code == 422
