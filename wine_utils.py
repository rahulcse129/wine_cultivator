"""Shared constants and strict input validation for Wine Cultivar Classification."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

# Exact 13 chemical features in sklearn.datasets.load_wine() order.
FEATURE_NAMES: tuple[str, ...] = (
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280/od315_of_diluted_wines",
    "proline",
)

TARGET_NAMES: tuple[str, ...] = ("class_0", "class_1", "class_2")
EXPECTED_FEATURE_COUNT: int = len(FEATURE_NAMES)
RANDOM_STATE: int = 42


def validate_feature_vector(raw_values: Any) -> np.ndarray:
    """Validate and convert a raw 1D sequence of 13 chemical measurements.

    Rejects non-sequences, wrong dimensionality, wrong feature counts, booleans,
    strings/non-numeric entries, None/NaN, and +/-Inf values.

    Returns:
        np.ndarray of shape (1, 13) with dtype float64.
    """
    if isinstance(raw_values, (str, bytes, dict)):
        raise ValueError(
            "Input must be an ordered sequence of 13 numeric values, "
            f"got {type(raw_values).__name__}."
        )

    if not isinstance(raw_values, Sequence) and not isinstance(raw_values, np.ndarray):
        raise ValueError(
            "Input must be a list, tuple, or 1D numpy array of 13 numeric values, "
            f"got {type(raw_values).__name__}."
        )

    arr_obj = np.asarray(raw_values, dtype=object)
    if arr_obj.ndim != 1:
        raise ValueError(
            f"Expected a 1D vector of length {EXPECTED_FEATURE_COUNT}, "
            f"got shape {arr_obj.shape} (ndim={arr_obj.ndim})."
        )

    if arr_obj.shape[0] != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected exactly {EXPECTED_FEATURE_COUNT} features in order "
            f"{list(FEATURE_NAMES)}, got {arr_obj.shape[0]}."
        )

    validated: list[float] = []
    for idx, val in enumerate(arr_obj.tolist()):
        feature_name = FEATURE_NAMES[idx]
        if val is None or isinstance(val, bool):
            raise ValueError(
                f"Invalid value at index {idx} ({feature_name}): "
                f"expected real number, got {val!r} ({type(val).__name__})."
            )
        if isinstance(val, (int, float, np.integer, np.floating)):
            num = float(val)
        else:
            raise ValueError(
                f"Non-numeric value at index {idx} ({feature_name}): "
                f"{val!r} ({type(val).__name__})."
            )

        if not math.isfinite(num):
            raise ValueError(
                f"Non-finite value at index {idx} ({feature_name}): {val!r}."
            )
        validated.append(num)

    return np.asarray(validated, dtype=np.float64).reshape(1, EXPECTED_FEATURE_COUNT)
