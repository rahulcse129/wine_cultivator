"""Standalone inference script for Wine Cultivar Classification.

Accepts 13 ordered numeric chemical measurements via CLI flags or JSON input,
validates shape and numeric types strictly, and outputs predicted cultivar ID
and class probabilities.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from wine_utils import FEATURE_NAMES, TARGET_NAMES, validate_feature_vector

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "model.joblib"


def parse_cli_token(token: str) -> float:
    """Parse a single CLI token strictly into a float (rejecting booleans/strings)."""
    stripped = token.strip()
    if stripped.lower() in {"true", "false", "null", "none", "nan", "+nan", "-nan", "inf", "+inf", "-inf"}:
        raise ValueError(f"Invalid numeric token: {token!r}.")
    try:
        return float(stripped)
    except ValueError as exc:
        raise ValueError(f"Non-numeric token: {token!r}.") from exc


def predict_from_values(raw_values: Any, model_path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Validate 13 ordered measurements and return cultivar ID and probabilities."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Serialized pipeline not found at '{model_path}'. Run 'python train.py' first."
        )

    validated = validate_feature_vector(raw_values)
    input_df = pd.DataFrame(validated, columns=list(FEATURE_NAMES))

    pipeline = joblib.load(model_path)
    pred_id = int(pipeline.predict(input_df)[0])
    probs = pipeline.predict_proba(input_df)[0]

    return {
        "cultivar_id": pred_id,
        "cultivar_label": TARGET_NAMES[pred_id],
        "probabilities": {
            TARGET_NAMES[i]: round(float(probs[i]), 6) for i in range(len(TARGET_NAMES))
        },
    }


def load_values_from_args(args: argparse.Namespace) -> Any:
    """Extract raw feature sequence from parsed CLI arguments."""
    if args.json_file is not None:
        data = json.loads(Path(args.json_file).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            if "features" not in data:
                raise ValueError("JSON object must contain a 'features' key.")
            return data["features"]
        return data

    if args.json is not None:
        # Allow strict rejection of NaN/Infinity tokens in JSON strings
        def reject_constant(val: str) -> Any:
            raise ValueError(f"Non-finite JSON constant not allowed: {val}")

        data = json.loads(args.json, parse_constant=reject_constant)
        if isinstance(data, dict):
            if "features" not in data:
                raise ValueError("JSON object must contain a 'features' key.")
            return data["features"]
        return data

    raw_tokens = args.features if args.features is not None else args.positional
    if not raw_tokens:
        raise ValueError(
            "Provide 13 numeric measurements via --features, positional arguments, "
            "--json, or --json-file."
        )
    return [parse_cli_token(tok) for tok in raw_tokens]


def build_parser() -> argparse.ArgumentParser:
    """Create argument parser for Wine Cultivar prediction CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "Predict wine cultivar (0, 1, or 2) from 13 ordered chemical measurements: "
            + ", ".join(FEATURE_NAMES)
        )
    )
    parser.add_argument(
        "positional",
        nargs="*",
        help="13 ordered numeric chemical measurements.",
    )
    parser.add_argument(
        "--features",
        nargs="+",
        help="13 ordered numeric chemical measurements.",
    )
    parser.add_argument(
        "--json",
        type=str,
        help="JSON array of 13 numbers or JSON object with a 'features' array.",
    )
    parser.add_argument(
        "--json-file",
        type=str,
        help="Path to a JSON file containing a 13-element array or {'features': [...]}.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to serialized joblib pipeline (default: {DEFAULT_MODEL_PATH}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning exit code 0 on success, 1 on validation/runtime error."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        raw_values = load_values_from_args(args)
        result = predict_from_values(raw_values, model_path=args.model_path)
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
