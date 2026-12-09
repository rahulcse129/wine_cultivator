"""End-to-end training, EDA, cross-validation, evaluation, and serialization
for Set B: Wine Cultivar Classification.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from wine_utils import FEATURE_NAMES, RANDOM_STATE, TARGET_NAMES

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"

sns.set_theme(style="whitegrid", context="notebook")


def ensure_dirs() -> None:
    """Create artifact and figure directories if they do not exist."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def run_eda(df: pd.DataFrame) -> dict[str, Any]:
    """Perform Task 1 EDA, generate visualizations, and return structured summary."""
    print("=" * 72)
    print("TASK 1 | EXPLORATORY DATA ANALYSIS")
    print("=" * 72)
    print(f"Dataset shape: {df.shape[0]} samples x {df.shape[1] - 1} features (+1 target)")
    print(f"Target labels: {list(TARGET_NAMES)}")
    print("\nFirst 10 rows (subset of columns shown cleanly; full stats saved):")
    print(df.head(10).to_string())

    missing_counts = df.isna().sum().to_dict()
    total_missing = int(sum(missing_counts.values()))
    duplicate_count = int(df.duplicated().sum())
    class_counts = df["target"].value_counts().sort_index()
    class_balance = {
        TARGET_NAMES[int(k)]: {
            "count": int(v),
            "proportion": round(float(v / len(df)), 4),
        }
        for k, v in class_counts.items()
    }

    print(f"\nMissing values total: {total_missing}")
    print(f"Duplicate rows total: {duplicate_count}")
    print("Cultivar balance:", class_balance)

    # Discriminating feature ranking using one-way ANOVA F-statistic
    X_all = df[list(FEATURE_NAMES)]
    y_all = df["target"]
    f_vals, p_vals = f_classif(X_all, y_all)
    disc_df = pd.DataFrame(
        {
            "feature": list(FEATURE_NAMES),
            "anova_f_stat": np.round(f_vals, 3),
            "p_value": p_vals,
            "min": np.round(X_all.min().values, 3),
            "max": np.round(X_all.max().values, 3),
            "mean": np.round(X_all.mean().values, 3),
            "std": np.round(X_all.std().values, 3),
        }
    ).sort_values("anova_f_stat", ascending=False)

    print("\nTop discriminating features (by ANOVA F-statistic):")
    print(disc_df.head(6).to_string(index=False))

    # Figure 1: Class distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    palette = sns.color_palette("viridis", n_colors=3)
    counts = [class_counts[i] for i in range(3)]
    bars = ax.bar(TARGET_NAMES, counts, color=palette, edgecolor="black", linewidth=0.8)
    for bar, cnt in zip(bars, counts):
        pct = 100.0 * cnt / len(df)
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.2,
            f"{cnt} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Wine Cultivar Class Distribution (n = 178)", fontsize=13, pad=12)
    ax.set_xlabel("Cultivar Class")
    ax.set_ylabel("Sample Count")
    ax.set_ylim(0, max(counts) + 12)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "01_class_distribution.png", dpi=160)
    plt.close(fig)

    # Figure 2: Distributions of three chemical features across vastly different scales
    selected_three = ["alcohol", "flavanoids", "proline"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, feat in zip(axes, selected_three):
        for cls_idx, cls_name in enumerate(TARGET_NAMES):
            subset = df.loc[df["target"] == cls_idx, feat]
            sns.histplot(
                subset,
                kde=True,
                ax=ax,
                label=cls_name,
                alpha=0.45,
                bins=12,
                color=palette[cls_idx],
            )
        ax.set_title(f"{feat} distribution", fontsize=11)
        ax.set_xlabel(feat)
        ax.set_ylabel("Count")
        ax.legend(title="Cultivar", fontsize=8)
    fig.suptitle(
        "Distributions of Three Chemical Features (Highlighting Scale Differences)",
        fontsize=13,
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "02_feature_distributions.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Correlation heatmap across all 13 chemical features
    corr = X_all.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0.0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
        annot_kws={"size": 8},
    )
    ax.set_title("Feature Correlation Heatmap (13 Chemical Measurements)", fontsize=13, pad=12)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "03_correlation_heatmap.png", dpi=160)
    plt.close(fig)

    # Figure 4: Top 4 discriminating features by cultivar
    top4 = disc_df["feature"].head(4).tolist()
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3))
    for ax, feat in zip(axes, top4):
        sns.boxplot(
            data=df,
            x="target_name",
            y=feat,
            hue="target_name",
            palette=palette,
            legend=False,
            ax=ax,
        )
        sns.stripplot(
            data=df,
            x="target_name",
            y=feat,
            color="black",
            alpha=0.35,
            size=3,
            ax=ax,
        )
        ax.set_title(feat, fontsize=11)
        ax.set_xlabel("Cultivar")
        ax.set_ylabel("")
    fig.suptitle("Top 4 Discriminating Features by ANOVA F-Statistic", fontsize=13, y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "04_discriminating_features_boxplot.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    eda_summary = {
        "n_samples": int(df.shape[0]),
        "n_features": int(len(FEATURE_NAMES)),
        "feature_names": list(FEATURE_NAMES),
        "target_names": list(TARGET_NAMES),
        "total_missing_values": total_missing,
        "duplicate_rows": duplicate_count,
        "class_balance": class_balance,
        "top_discriminating_features": disc_df.to_dict(orient="records"),
        "feature_range_comparison": {
            "largest_range_feature": "proline",
            "proline_range": [float(X_all["proline"].min()), float(X_all["proline"].max())],
            "smallest_range_feature": "nonflavanoid_phenols",
            "nonflavanoid_phenols_range": [
                float(X_all["nonflavanoid_phenols"].min()),
                float(X_all["nonflavanoid_phenols"].max()),
            ],
        },
    }
    return eda_summary


def build_candidate_models() -> list[tuple[str, Any, bool]]:
    """Return (name, estimator, is_ablation) tuples for Task 3 comparison."""
    candidates: list[tuple[str, Any, bool]] = [
        (
            "Dummy (most_frequent)",
            DummyClassifier(strategy="most_frequent"),
            False,
        ),
        (
            "KNN (k=1, scaled)",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", KNeighborsClassifier(n_neighbors=1)),
                ]
            ),
            False,
        ),
        (
            "KNN (k=3, scaled)",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", KNeighborsClassifier(n_neighbors=3)),
                ]
            ),
            False,
        ),
        (
            "KNN (k=5, scaled)",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", KNeighborsClassifier(n_neighbors=5)),
                ]
            ),
            False,
        ),
        (
            "KNN (k=7, scaled)",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", KNeighborsClassifier(n_neighbors=7)),
                ]
            ),
            False,
        ),
        (
            "KNN (k=9, scaled)",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", KNeighborsClassifier(n_neighbors=9)),
                ]
            ),
            False,
        ),
        (
            "KNN (k=11, scaled)",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", KNeighborsClassifier(n_neighbors=11)),
                ]
            ),
            False,
        ),
        (
            "LogisticRegression (C=1.0, scaled)",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)),
                ]
            ),
            False,
        ),
        # Ablation study to empirically prove KNN scale sensitivity
        (
            "Ablation: KNN (k=5, unscaled)",
            KNeighborsClassifier(n_neighbors=5),
            True,
        ),
    ]
    return candidates


def wilson_confidence_interval(k_correct: int, n_total: int, z: float = 1.96) -> tuple[float, float]:
    """Compute the 95% Wilson score confidence interval for accuracy."""
    p = k_correct / n_total
    denom = 1.0 + (z**2) / n_total
    center = (p + (z**2) / (2.0 * n_total)) / denom
    half_width = (z * np.sqrt((p * (1.0 - p) + (z**2) / (4.0 * n_total)) / n_total)) / denom
    return (max(0.0, float(center - half_width)), min(1.0, float(center + half_width)))


def run_color_intensity_ablation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    best_scaled_pipe: Pipeline,
) -> dict[str, Any]:
    """Empirically demonstrate the Special Reasoning Question on color_intensity scaling."""
    scale_factor = 1000.0

    # Case 1: Unscaled KNN trained with color_intensity multiplied by 1000
    X_train_rescaled = X_train.copy()
    X_test_rescaled = X_test.copy()
    X_train_rescaled["color_intensity"] *= scale_factor
    X_test_rescaled["color_intensity"] *= scale_factor

    unscaled_orig = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
    unscaled_rescaled = KNeighborsClassifier(n_neighbors=5).fit(X_train_rescaled, y_train)

    preds_unscaled_orig = unscaled_orig.predict(X_test)
    preds_unscaled_rescaled = unscaled_rescaled.predict(X_test_rescaled)
    flips_unscaled_retrained = int(np.sum(preds_unscaled_orig != preds_unscaled_rescaled))

    # Case 2: Scaled KNN trained on rescaled color_intensity (StandardScaler preserves distances)
    scaled_rescaled_knn = Pipeline(
        [("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5))]
    ).fit(X_train_rescaled, y_train)
    scaled_orig_knn = Pipeline(
        [("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5))]
    ).fit(X_train, y_train)
    flips_scaled_retrained = int(
        np.sum(scaled_orig_knn.predict(X_test) != scaled_rescaled_knn.predict(X_test_rescaled))
    )

    # Case 3: Inference-only unit mismatch (model trained on original scale, test input has 1000x color_intensity)
    preds_best_orig = best_scaled_pipe.predict(X_test)
    preds_best_mismatch = best_scaled_pipe.predict(X_test_rescaled)
    flips_inference_mismatch = int(np.sum(preds_best_orig != preds_best_mismatch))

    return {
        "scale_factor_applied_to_color_intensity": scale_factor,
        "test_set_size": int(len(X_test)),
        "unscaled_knn_orig_test_accuracy": round(float(accuracy_score(y_test, preds_unscaled_orig)), 4),
        "unscaled_knn_rescaled_test_accuracy": round(
            float(accuracy_score(y_test, preds_unscaled_rescaled)), 4
        ),
        "unscaled_knn_prediction_flips_when_retrained": flips_unscaled_retrained,
        "scaled_knn_prediction_flips_when_retrained": flips_scaled_retrained,
        "best_model_prediction_flips_under_inference_unit_mismatch": flips_inference_mismatch,
        "best_model_accuracy_under_inference_unit_mismatch": round(
            float(accuracy_score(y_test, preds_best_mismatch)), 4
        ),
    }


def main() -> None:
    ensure_dirs()

    # Load dataset
    wine = load_wine(as_frame=True)
    df = wine.frame.copy()
    df["target_name"] = df["target"].map(lambda idx: TARGET_NAMES[int(idx)])

    # Task 1: EDA
    eda_summary = run_eda(df)
    with open(ARTIFACTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    # Task 2: Preprocessing & 80/20 Stratified Split
    print("\n" + "=" * 72)
    print("TASK 2 | STRATIFIED SPLIT & LEAKAGE-SAFE PIPELINE SETUP")
    print("=" * 72)
    X = df[list(FEATURE_NAMES)]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train shape: {X_train.shape} | Test shape: {X_test.shape}")
    print("Train class counts:", y_train.value_counts().sort_index().to_dict())
    print("Test class counts :", y_test.value_counts().sort_index().to_dict())

    # Task 3: 5-fold Stratified Cross-Validation
    print("\n" + "=" * 72)
    print("TASK 3 | 5-FOLD STRATIFIED CROSS-VALIDATION ON TRAINING SET")
    print("=" * 72)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "macro_f1": "f1_macro",
        "macro_precision": make_scorer(precision_score, average="macro", zero_division=0),
        "macro_recall": "recall_macro",
    }

    cv_rows: list[dict[str, Any]] = []
    fitted_candidates: dict[str, Any] = {}

    for name, estimator, is_ablation in build_candidate_models():
        scores = cross_validate(estimator, X_train, y_train, cv=cv, scoring=scoring)
        row = {
            "model": name,
            "is_ablation": is_ablation,
            "cv_accuracy_mean": round(float(np.mean(scores["test_accuracy"])), 4),
            "cv_accuracy_std": round(float(np.std(scores["test_accuracy"], ddof=1)), 4),
            "cv_macro_f1_mean": round(float(np.mean(scores["test_macro_f1"])), 4),
            "cv_macro_f1_std": round(float(np.std(scores["test_macro_f1"], ddof=1)), 4),
            "cv_macro_precision_mean": round(float(np.mean(scores["test_macro_precision"])), 4),
            "cv_macro_recall_mean": round(float(np.mean(scores["test_macro_recall"])), 4),
            "fit_time_ms_mean": round(float(np.mean(scores["fit_time"]) * 1000.0), 3),
        }
        cv_rows.append(row)
        fitted_candidates[name] = estimator

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(ARTIFACTS_DIR / "cv_results.csv", index=False)
    print(cv_df.to_string(index=False))

    # Plot CV comparison + Scaling Ablation
    fig, ax = plt.subplots(figsize=(11, 5.2))
    plot_df = cv_df.sort_values("cv_macro_f1_mean", ascending=True)
    colors = ["#d9534f" if abl else "#2b6cb0" for abl in plot_df["is_ablation"]]
    y_pos = np.arange(len(plot_df))
    ax.barh(
        y_pos,
        plot_df["cv_macro_f1_mean"],
        xerr=plot_df["cv_macro_f1_std"],
        color=colors,
        alpha=0.9,
        edgecolor="black",
        capsize=4,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["model"])
    ax.set_xlim(0.0, 1.15)
    ax.set_xlabel("5-Fold Stratified CV Macro F1 (mean ± std)")
    ax.set_title("Model Comparison & Feature-Scaling Ablation (Training Data CV)", fontsize=13)
    for idx, (_, r) in enumerate(plot_df.iterrows()):
        label_x = r["cv_macro_f1_mean"] + r["cv_macro_f1_std"] + 0.015
        ax.text(
            label_x,
            idx,
            f"{r['cv_macro_f1_mean']:.4f} ± {r['cv_macro_f1_std']:.4f}",
            va="center",
            fontsize=8.5,
        )
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "05_cv_model_comparison_and_scaling_ablation.png", dpi=160)
    plt.close(fig)

    # Select best non-ablation model strictly by CV macro_f1 (then lower std, then accuracy)
    eligible_df = cv_df[~cv_df["is_ablation"]].sort_values(
        by=["cv_macro_f1_mean", "cv_macro_f1_std", "cv_accuracy_mean"],
        ascending=[False, True, False],
    )
    best_model_name = str(eligible_df.iloc[0]["model"])
    best_pipeline = fitted_candidates[best_model_name]

    # Also fit best KNN (by CV macro F1 among KNN models) so we can compare KNN vs winner on test set
    knn_eligible = eligible_df[eligible_df["model"].str.startswith("KNN")]
    best_knn_name = str(knn_eligible.iloc[0]["model"])
    best_knn_pipeline = fitted_candidates[best_knn_name].fit(X_train, y_train)

    # Task 4: Final Evaluation on Held-Out Test Set & Error Analysis
    print("\n" + "=" * 72)
    print(f"TASK 4 | HELD-OUT TEST EVALUATION (SELECTED VIA CV: {best_model_name})")
    print("=" * 72)
    best_pipeline.fit(X_train, y_train)
    y_pred = best_pipeline.predict(X_test)
    y_prob = best_pipeline.predict_proba(X_test)

    test_acc = float(accuracy_score(y_test, y_pred))
    test_macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    test_macro_prec = float(precision_score(y_test, y_pred, average="macro"))
    test_macro_rec = float(recall_score(y_test, y_pred, average="macro"))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
    report_dict = classification_report(
        y_test, y_pred, target_names=list(TARGET_NAMES), output_dict=True, digits=4
    )
    print(classification_report(y_test, y_pred, target_names=list(TARGET_NAMES), digits=4))
    print("3x3 Confusion Matrix (rows=true, cols=pred):")
    print(pd.DataFrame(cm, index=TARGET_NAMES, columns=TARGET_NAMES).to_string())

    # Also record Best KNN held-out performance for transparent comparison
    y_pred_knn = best_knn_pipeline.predict(X_test)
    knn_test_metrics = {
        "model": best_knn_name,
        "test_accuracy": round(float(accuracy_score(y_test, y_pred_knn)), 4),
        "test_macro_f1": round(float(f1_score(y_test, y_pred_knn, average="macro")), 4),
    }

    # Small-dataset uncertainty quantification (36 test samples -> 1 error = 2.78%)
    n_test = len(y_test)
    n_correct = int(np.sum(y_test.values == y_pred))
    ci_low, ci_high = wilson_confidence_interval(n_correct, n_test)
    print(
        f"\nSmall-dataset uncertainty: {n_correct}/{n_test} correct "
        f"(1 sample = {100.0 / n_test:.2f}% accuracy). "
        f"95% Wilson CI: [{ci_low:.4f}, {ci_high:.4f}]."
    )

    # Error analysis: Test misclassifications + Out-of-Fold (OOF) CV misclassifications
    test_errors = []
    for pos, (orig_idx, true_lbl, pred_lbl) in enumerate(zip(X_test.index, y_test.values, y_pred)):
        if true_lbl != pred_lbl:
            test_errors.append(
                {
                    "dataset_index": int(orig_idx),
                    "true_class": TARGET_NAMES[int(true_lbl)],
                    "predicted_class": TARGET_NAMES[int(pred_lbl)],
                    "probabilities": [round(float(p), 4) for p in y_prob[pos]],
                }
            )

    oof_preds = cross_val_predict(best_pipeline, X_train, y_train, cv=cv)
    oof_probs = cross_val_predict(best_pipeline, X_train, y_train, cv=cv, method="predict_proba")
    oof_cm = confusion_matrix(y_train, oof_preds, labels=[0, 1, 2])
    oof_errors = []
    for pos, (orig_idx, true_lbl, pred_lbl) in enumerate(zip(X_train.index, y_train.values, oof_preds)):
        if true_lbl != pred_lbl:
            oof_errors.append(
                {
                    "dataset_index": int(orig_idx),
                    "true_class": TARGET_NAMES[int(true_lbl)],
                    "predicted_class": TARGET_NAMES[int(pred_lbl)],
                    "probabilities": [round(float(p), 4) for p in oof_probs[pos]],
                    "alcohol": float(X_train.loc[orig_idx, "alcohol"]),
                    "flavanoids": float(X_train.loc[orig_idx, "flavanoids"]),
                    "proline": float(X_train.loc[orig_idx, "proline"]),
                    "color_intensity": float(X_train.loc[orig_idx, "color_intensity"]),
                }
            )

    # Also track lowest-margin test predictions (closest boundary cases)
    sorted_probs = np.sort(y_prob, axis=1)
    margins = sorted_probs[:, -1] - sorted_probs[:, -2]
    lowest_margin_order = np.argsort(margins)[:3]
    lowest_margin_cases = [
        {
            "dataset_index": int(X_test.index[pos]),
            "true_class": TARGET_NAMES[int(y_test.iloc[pos])],
            "predicted_class": TARGET_NAMES[int(y_pred[pos])],
            "margin": round(float(margins[pos]), 4),
            "probabilities": [round(float(p), 4) for p in y_prob[pos]],
        }
        for pos in lowest_margin_order
    ]

    print(f"Held-out test errors: {len(test_errors)} | 5-fold OOF training errors: {len(oof_errors)}")
    if oof_errors:
        print("OOF CV misclassified samples:", oof_errors)
    print("Lowest-margin test predictions:", lowest_margin_cases)

    # Figure 6: Side-by-side Held-out Test Confusion Matrix & 5-fold OOF Confusion Matrix
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=TARGET_NAMES,
        yticklabels=TARGET_NAMES,
        ax=axes[0],
        cbar=False,
    )
    axes[0].set_title(f"Held-Out Test Confusion Matrix (n={n_test})\n{best_model_name}")
    axes[0].set_xlabel("Predicted Cultivar")
    axes[0].set_ylabel("True Cultivar")

    sns.heatmap(
        oof_cm,
        annot=True,
        fmt="d",
        cmap="Purples",
        xticklabels=TARGET_NAMES,
        yticklabels=TARGET_NAMES,
        ax=axes[1],
        cbar=False,
    )
    axes[1].set_title(f"5-Fold OOF Training Confusion Matrix (n={len(X_train)})\n{best_model_name}")
    axes[1].set_xlabel("Predicted Cultivar")
    axes[1].set_ylabel("True Cultivar")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "06_confusion_matrix_and_oof_errors.png", dpi=160)
    plt.close(fig)

    # Empirical Special Reasoning Question check
    color_ablation = run_color_intensity_ablation(
        X_train, y_train, X_test, y_test, best_pipeline
    )
    print("\nSpecial Reasoning Experiment (color_intensity x1000):")
    print(json.dumps(color_ablation, indent=2))

    # Task 5: Serialize selected pipeline + save example input
    model_path = ARTIFACTS_DIR / "model.joblib"
    joblib.dump(best_pipeline, model_path)
    print(f"\nSaved complete inference pipeline to: {model_path}")

    # Save valid example input(s) (correctly predicted test sample of each class for reproducibility)
    example_samples = {}
    for cls_idx, cls_name in enumerate(TARGET_NAMES):
        correct_mask = (y_test == cls_idx).values & (y_pred == cls_idx)
        pos = int(np.where(correct_mask)[0][0])
        idx = int(X_test.index[pos])
        example_samples[cls_name] = [float(v) for v in X_test.loc[idx].tolist()]

    example_payload = {
        "feature_order": list(FEATURE_NAMES),
        "features": example_samples["class_0"],
        "expected_cultivar_for_default": "class_0",
        "additional_examples": example_samples,
    }
    with open(PROJECT_ROOT / "example_input.json", "w", encoding="utf-8") as f:
        json.dump(example_payload, f, indent=2)

    metrics_payload = {
        "selected_model": best_model_name,
        "selection_criterion": "Highest 5-fold stratified CV macro_f1 on training data",
        "train_samples": int(len(X_train)),
        "test_samples": int(n_test),
        "held_out_test_metrics": {
            "accuracy": round(test_acc, 4),
            "macro_precision": round(test_macro_prec, 4),
            "macro_recall": round(test_macro_rec, 4),
            "macro_f1": round(test_macro_f1, 4),
            "wilson_95_ci_accuracy": [round(ci_low, 4), round(ci_high, 4)],
            "single_sample_accuracy_step": round(1.0 / n_test, 4),
            "confusion_matrix": cm.tolist(),
            "classification_report": report_dict,
        },
        "best_knn_held_out_comparison": knn_test_metrics,
        "error_analysis": {
            "held_out_test_errors": test_errors,
            "oof_cv_errors": oof_errors,
            "lowest_margin_test_predictions": lowest_margin_cases,
        },
        "color_intensity_scaling_experiment": color_ablation,
    }
    with open(ARTIFACTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print("Training, evaluation, and serialization complete.")


if __name__ == "__main__":
    main()
