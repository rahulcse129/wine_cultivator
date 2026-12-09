# Wine Cultivar Classification (Set B)

A reproducible, leakage-safe multiclass machine learning pipeline for classifying wine samples into three cultivars (`class_0`, `class_1`, `class_2`) from 13 chemical measurements using `sklearn.datasets.load_wine()`.

**Live Interactive Results & Inference Dashboard:** https://dainty-beijinho-cb3bfb.netlify.app

## Pipeline Architecture

```mermaid
flowchart LR
    A["load_wine() Dataset: 178 samples x 13 features"] --> B["Stratified 80/20 Split (random_state=42)"]
    B -->|"142 Train"| C["5-Fold StratifiedKFold: Pipeline(StandardScaler + Model)"]
    B -->|"36 Held-Out Test"| D["Final Evaluation: 35/36 Acc = 97.22%, Macro F1 = 0.9710"]
    C -->|"Select Best via CV Macro F1"| E["LogisticRegression (C=1.0, scaled): CV Macro F1 = 0.9796"]
    E --> D
    E --> F["artifacts/model.joblib"]
    F --> G["CLI: predict.py (13-feature validation)"]
    F --> H["FastAPI: app.py (/predict, /health, /)"]
    F --> I["Static Export: export_static.py (Netlify Drop)"]
```

---

## 1. System Requirements & Setup

- **Python:** 3.10+ (verified on Python `3.12.6`)
- **Hardware:** CPU only (no GPU required)
- **Dataset Source:** UCI Wine dataset via `scikit-learn` (`sklearn.datasets.load_wine()` — 178 samples, 13 numerical features, 3 classes)

### Installation

```bash
cd wine-cultivar-classification
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## 2. Exact Commands to Run

### Train, Evaluate, and Serialize Pipeline
```bash
python train.py
```
Outputs generated under `artifacts/`:
- `artifacts/model.joblib` — Complete `Pipeline(StandardScaler -> LogisticRegression)` fitted on the 142 training samples
- `artifacts/cv_results.csv` — 5-fold stratified CV comparison table
- `artifacts/metrics.json` — Held-out test metrics, 3×3 confusion matrix, 95% Wilson CI, error analysis, and scaling ablation results
- `artifacts/eda_summary.json` — Summary statistics, class balance, and ANOVA F-statistic rankings
- `artifacts/figures/` — 6 EDA, model comparison, and confusion-matrix plots

### CLI Inference (`predict.py`)
Using the provided example file:
```bash
python predict.py --json-file example_input.json
```
Passing 13 ordered chemical measurements directly:
```bash
python predict.py --features 14.1 2.16 2.3 18.0 105.0 2.95 3.32 0.22 2.38 5.75 1.25 3.17 1510.0
```
Required feature order (13 values):
`alcohol`, `malic_acid`, `ash`, `alcalinity_of_ash`, `magnesium`, `total_phenols`, `flavanoids`, `nonflavanoid_phenols`, `proanthocyanins`, `color_intensity`, `hue`, `od280/od315_of_diluted_wines`, `proline`.

### Optional Bonus (+5 Marks): FastAPI `/predict` Endpoint & Single-Page Dashboard (`app.py`)
Start the API & web UI server:
```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```
Open the single-page results & live-inference dashboard in your browser at `http://127.0.0.1:8000/`.
Test `/health` and `/predict` directly:
```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"features\": [14.1, 2.16, 2.3, 18.0, 105.0, 2.95, 3.32, 0.22, 2.38, 5.75, 1.25, 3.17, 1510.0]}"
```

### Static Deployment via Netlify Drop (`export_static.py`)
Netlify Drop hosts static assets without a Python backend. Running the exporter generates `netlify_drop/` with embedded metrics, all 6 figures, and exact `StandardScaler` + `LogisticRegression` weights for in-browser inference:
```bash
python export_static.py
```
Deployed live at: https://dainty-beijinho-cb3bfb.netlify.app

### Run Automated Tests
```bash
pytest -v tests/
```

---

## 3. Exploratory Data Analysis (Task 1)

- **Dimensions:** `178` samples × `13` continuous numerical features (`0` missing values, `0` duplicate rows).
- **Cultivar Balance:**
  - `class_0`: 59 samples (`33.15%`)
  - `class_1`: 71 samples (`39.89%`)
  - `class_2`: 48 samples (`26.97%`)
- **Top Discriminating Features (by one-way ANOVA F-statistic):**
  1. `flavanoids` (`F = 233.926`, range `0.34–5.08`)
  2. `proline` (`F = 207.920`, range `278.0–1680.0`)
  3. `od280/od315_of_diluted_wines` (`F = 189.972`, range `1.27–4.00`)
  4. `alcohol` (`F = 135.078`, range `11.03–14.83`)
  5. `color_intensity` (`F = 120.664`, range `1.28–13.00`)

### Two Data-Supported Observations
1. **Severe magnitude disparity across chemical features:** `proline` spans `278.0` to `1680.0` (std `314.91`), whereas `nonflavanoid_phenols` spans `0.13` to `0.66` (std `0.12`). Without standardization, `proline` completely dominates Euclidean distances.
2. **Strong collinearity among phenolic compounds and clear class separation:** `total_phenols` and `flavanoids` exhibit a high Pearson correlation (`r = 0.86`), and `flavanoids` strongly separates the three cultivars (`class_0` high, `class_1` intermediate, `class_2` low), while `proline` and `alcohol` further isolate `class_0` from `class_1` and `class_2`.

### EDA Diagrams

![Cultivar Class Distribution](artifacts/figures/01_class_distribution.png)

![Distributions of Three Chemical Features](artifacts/figures/02_feature_distributions.png)

![Feature Correlation Heatmap](artifacts/figures/03_correlation_heatmap.png)

![Top 4 Discriminating Features](artifacts/figures/04_discriminating_features_boxplot.png)

---

## 4. Preprocessing, Split & Scaling Justification (Task 2)

- **Train/Test Split:** Stratified `80/20` split (`random_state=42`) yielding **142 training samples** (`{0: 47, 1: 57, 2: 38}`) and **36 held-out test samples** (`{0: 12, 1: 14, 2: 10}`).
- **Leakage Prevention:** `StandardScaler` is encapsulated inside a scikit-learn `Pipeline`. During 5-fold CV, `mean_` and `scale_` are fitted exclusively on each training fold (`~113–114` rows); for final deployment, they are fitted only on the `142` training rows (verified by unit test checking `scaler.n_samples_seen_ == 142`).
- **Why KNN is Scale-Sensitive:** KNN classifies samples using Euclidean distance $d(x, x') = \sqrt{\sum_j (x_j - x'_j)^2}$. Because `proline` has variance $\approx 99{,}166$ while `nonflavanoid_phenols` has variance $\approx 0.015$, unscaled distances ignore chemical features with smaller numeric units. Standardizing each feature to zero mean and unit variance gives every measurement equal initial weight.

---

## 5. Model Development & 5-Fold Stratified CV (Task 3)

Evaluated using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the 142 training samples:

| Model | CV Accuracy (mean ± std) | CV Macro F1 (mean ± std) | CV Macro Precision | CV Macro Recall | Fit Time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dummy (`most_frequent`) | `0.4012 ± 0.0115` | `0.1909 ± 0.0039` | `0.1337` | `0.3333` | `0.996` |
| KNN (`k=1`, scaled) | `0.9227 ± 0.0375` | `0.9243 ± 0.0401` | `0.9294` | `0.9359` | `4.189` |
| KNN (`k=3`, scaled) | `0.9369 ± 0.0284` | `0.9387 ± 0.0299` | `0.9407` | `0.9480` | `5.597` |
| KNN (`k=5`, scaled) | `0.9507 ± 0.0394` | `0.9512 ± 0.0408` | `0.9526` | `0.9591` | `3.600` |
| KNN (`k=7`, scaled) | `0.9579 ± 0.0453` | `0.9579 ± 0.0463` | `0.9593` | `0.9652` | `4.796` |
| KNN (`k=9`, scaled) | `0.9507 ± 0.0394` | `0.9512 ± 0.0408` | `0.9526` | `0.9591` | `4.001` |
| KNN (`k=11`, scaled) | `0.9579 ± 0.0453` | `0.9579 ± 0.0463` | `0.9593` | `0.9652` | `5.197` |
| **LogisticRegression (`C=1.0`, scaled)** | **`0.9791 ± 0.0310`** | **`0.9796 ± 0.0305`** | **`0.9789`** | **`0.9828`** | `12.400` |
| *Ablation: KNN (`k=5`, unscaled)* | `0.7047 ± 0.0432` | `0.6850 ± 0.0384` | `0.7229` | `0.6950` | `2.201` |

**Selection Decision:** `LogisticRegression (C=1.0, scaled)` was selected **prior to looking at the test set** because it achieved the highest 5-fold CV Macro F1 (`0.9796`) and lowest fold-to-fold variance (`± 0.0305`) among all candidates. Notice that removing `StandardScaler` from KNN (`k=5`) drops CV Macro F1 by **26.62 percentage points** (`0.9512` → `0.6850`).

![5-Fold CV Model Comparison and Feature Scaling Ablation](artifacts/figures/05_cv_model_comparison_and_scaling_ablation.png)

---

## 6. Held-Out Test Evaluation & Error Analysis (Task 4)

Evaluated once on the 36 held-out test samples:

- **Overall Accuracy:** `0.9722` (`35 / 36` correct; **95% Wilson CI:** `[0.8583, 0.9951]`)
- **Macro Precision:** `0.9778` | **Macro Recall:** `0.9667` | **Macro F1:** `0.9710`
- *(Comparison: `KNN (k=7, scaled)` scored `1.0000` on this 36-sample test split, though it scored lower than Logistic Regression in 5-fold CV (`0.9579` vs. `0.9796`), demonstrating why model selection must rely on CV rather than test-set peeking.)*

### Per-Class Metrics & 3×3 Confusion Matrix

| Cultivar | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `class_0` | `1.0000` | `1.0000` | `1.0000` | `12` |
| `class_1` | `0.9333` | `1.0000` | `0.9655` | `14` |
| `class_2` | `1.0000` | `0.9000` | `0.9474` | `10` |

```text
True \ Pred   class_0  class_1  class_2
class_0            12        0        0
class_1             0       14        0
class_2             0        1        9
```

![Held-Out Test and 5-Fold OOF Confusion Matrices](artifacts/figures/06_confusion_matrix_and_oof_errors.png)

### Key Evaluation Discussions
1. **Macro F1 vs. Overall Accuracy:** Overall accuracy weights every sample equally, so majority classes (`class_1`, 39.9%) contribute more to accuracy than minority classes (`class_2`, 27.0%). **Macro F1** computes the unweighted arithmetic mean of per-class F1 scores, ensuring poor performance on the smallest cultivar (`class_2`) cannot be masked by strong performance on `class_1`.
2. **Small-Dataset Uncertainty:** With only **36** held-out test samples (`10`–`14` per class), **each individual sample represents `2.78%` (`1/36`) of overall accuracy** and `10.0%` (`1/10`) of `class_2` recall. That is why the 95% Wilson confidence interval for `35/36` accuracy spans `[85.83%, 99.51%]`, and why 5-fold CV (`n=142`) is more reliable for model selection than a single 36-sample test split.
3. **Misclassification & Boundary Analysis:**
   - **Held-out test error (1/36):** Dataset index `134` (true `class_2`, predicted `class_1` with probabilities `[0.0071, 0.5404, 0.4525]`, margin `0.0879`) sits directly on the linear decision boundary between `class_1` and `class_2`.
   - **5-fold OOF training errors (3/142):** Dataset indices `73` (`class_1` → `class_0`), `83` (`class_1` → `class_2`), and `68` (`class_1` → `class_0`) similarly reflect overlapping `proline`/`flavanoids`/`color_intensity` profiles in `class_1` boundary samples.

---

## 7. Special Reasoning Question

> **Question:** *Explain how the predicted class might change if `color_intensity` is recorded on a very different scale from the other attributes.*

There are two distinct cases—both verified empirically in `train.py` (`color_intensity × 1000` experiment):

1. **Both training and inference data use the larger scale (e.g., milli-units instead of standard units):**
   - **Without feature scaling (unscaled KNN):** Euclidean distance becomes dominated by $\Delta(\text{color\_intensity})^2$, effectively turning KNN into a 1D nearest-neighbor classifier on `color_intensity` alone. In our experiment, retraining unscaled KNN (`k=5`) with `color_intensity × 1000` flipped **12 out of 36** test predictions (`33.3%` of the test set).
   - **With `StandardScaler` inside the `Pipeline`:** Rescaling a feature by a positive constant $c$ scales both its mean and standard deviation by $c$, so the standardized value $z = \frac{cx - c\mu}{c\sigma} = \frac{x - \mu}{\sigma}$ is **mathematically invariant**. In our experiment, retraining scaled KNN with `color_intensity × 1000` produced **0 out of 36** prediction flips.
2. **Unit mismatch at inference time only (model trained on original scale, incoming test sample recorded at `×1000`):**
   - Even a scaled pipeline fails if the incoming sample violates the training units, because the saved `StandardScaler` divides by the original training $\sigma$, producing an extreme standardized outlier ($z \sim 10^3$). In our experiment, passing `color_intensity × 1000` only at test time flipped **27 out of 36** predictions and collapsed accuracy from **`97.22%` to `27.78%`**. Strict input unit governance is therefore mandatory in production.

---

## 8. Known Limitations & Integrity Disclosure

- **Limitations:** Small sample size (`n=178`) collected from a single Italian wine-growing region (3 cultivars); chemical ranges outside the training distribution or recorded in different measurement units will degrade predictions; no out-of-distribution/domain-shift detector is included beyond numeric/shape validation.
- **Integrity & References:** Dataset sourced from `scikit-learn` (`sklearn.datasets.load_wine()`, originally UCI Wine Data Set). Substantive AI coding assistance was used to structure scripts, plotting, tests, and documentation; all code, statistical analyses, and results have been verified end-to-end.
