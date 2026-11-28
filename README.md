# ZenoGuard: Credit Card Fraud Detection

Machine learning pipeline and web app for detecting fraudulent credit card transactions under extreme class imbalance.

### 🔗 Live app: **[zenoguard.streamlit.app](https://zenoguard.streamlit.app/)**

| Member | Reg. No. |
|---|---|
| Muhammad Ahmed | 23L-0733 |
| Izen Abbas | 23L-0748 |
| Rana Muhammad Abdullah | 23L-0805 |

> **Status: complete.** Phase 1 (data cleaning, EDA, preprocessing), Phase 2 (modelling, tuning, evaluation,
> error analysis) and the deployed web app.

## Contents

1. [Phase 1 vs Phase 2](#phase-1-vs-phase-2)
2. [Problem statement](#problem-statement)
3. [Dataset](#dataset)
4. [Repository structure](#repository-structure)
5. [Phase 1: Data cleaning, EDA and preprocessing](#phase-1-data-cleaning-eda-and-preprocessing)
6. [Phase 2: Modelling pipeline](#phase-2-modelling-pipeline)
7. [Final results](#final-results)
8. [Web app](#web-app)
9. [Conclusion](#conclusion)
10. [How to run](#how-to-run)

## Phase 1 vs Phase 2

| | Phase 1: data understanding and preparation | Phase 2: model building and the web app |
|---|---|---|
| **Question** | What is in the data, and how do we prepare it? | Which model detects fraud best, and can a user try it? |
| **Where** | [`notebooks/phase1/`](notebooks/phase1/) (notebooks 01-03) | [`notebooks/phase2/`](notebooks/phase2/) (notebooks 04-07) and [`webapp/`](webapp/) |
| **Work** | cleaning, EDA, feature engineering, scaling, stratified split | cross-validation, tuning, threshold choice, test evaluation, error analysis, conclusion, web app |
| **Outputs** | `data/processed/`, `images/` | `models/`, `reports/`, the deployed app |
| **Models trained?** | no | yes |

## Problem statement

Fraud is a tiny fraction of card transactions (< 0.2%), so a model that labels everything "legitimate" is
over 99.8% accurate and completely useless. Errors are also asymmetric: missing a fraud (false negative)
costs money, while flagging a genuine purchase (false positive) annoys customers. The goal is to build
classifiers that catch as much fraud as possible while keeping false alarms low, evaluated with
imbalance-aware metrics (PR-AUC, recall, precision, F1/F2) instead of accuracy.

## Dataset

| | |
|---|---|
| **Source** | [Credit Card Fraud Detection, Kaggle (ULB Machine Learning Group)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| **Direct download (mirror)** | https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv |
| **Size** | 284,807 transactions × 31 columns, ~150 MB (not committed; too large for GitHub) |
| **Period** | two days of European cardholder transactions (September 2013) |
| **Features** | `Time` (seconds since first transaction), `V1`–`V28` (anonymised PCA components), `Amount` (transaction value) |
| **Target** | `Class`: 1 = fraud, 0 = legitimate |
| **Class balance** | 492 fraud (0.172%) raw; 473 fraud (0.167%) after cleaning |

The dataset is downloaded automatically (by Phase 1 notebook 01, or by Phase 2 notebook 04 if it is missing). You do not need to fetch it by hand.

## Repository structure

```
ZenoGuard/
├── README.md
├── requirements.txt, requirements-dev.txt
├── Project Proposal.pdf
├── zenoguard_core.py       # the one small shared module (see "Why zenoguard_core.py exists" below)
│
├── notebooks/
│   ├── phase1/             # Phase 1: data understanding and preparation
│   │   ├── 01_data_cleaning.ipynb
│   │   ├── 02_eda.ipynb
│   │   └── 03_preprocessing.ipynb
│   └── phase2/             # Phase 2: the whole modelling pipeline
│       ├── 04_data_and_features.ipynb   # clean, split, features, proof the test set matches Phase 1
│       ├── 05_model_training.ipynb      # candidates, 5-fold CV, tuning, threshold, refit, save models
│       ├── 06_evaluation.ipynb          # test results, curves, SHAP, error analysis, report, sample CSV
│       └── 07_conclusion.ipynb          # what was achieved and what it means in practice
│
├── data/
│   ├── raw/                # creditcard.csv (downloaded, git-ignored)
│   └── processed/          # creditcard_clean.csv, train.csv, test.csv, robust_scaler.joblib (generated, git-ignored)
├── images/                 # Phase 1 figures + images/README.md with a note on each
│
├── models/
│   ├── best_model.joblib   # {"pipeline", "threshold", "name"}: raw features in, fraud probability out
│   └── candidates/         # every fitted candidate model
├── reports/
│   ├── evaluation_report.md          # full comparison, winner rationale, error analysis, next steps
│   ├── model_comparison.csv, cv_results.json, feature_importance.csv
│   ├── false_negatives.csv, false_positives.csv
│   └── figures/                      # comparison, PR/ROC, confusion matrices, SHAP, feature importance, threshold, errors
│
├── app.py                  # website: Streamlit entry point (navigation + sidebar)
├── .streamlit/config.toml  # theme (light and dark)
└── webapp/
    ├── loaders.py          # cached, read-only loading of models, reports and test data
    ├── scoring.py          # CSV validation, pasted-row parsing, scoring helpers (no Streamlit)
    ├── ui.py               # shared styling and components (CSS, headers, stat tiles, charts)
    ├── sample_transactions.csv   # 30 test transactions to try the CSV upload
    ├── assets/             # logo SVGs
    └── views/              # one file per page: overview, data_eda, pipeline, models, errors, best_model, score
```

## Phase 1: Data cleaning, EDA and preprocessing

### Data cleaning ([`01_data_cleaning.ipynb`](notebooks/phase1/01_data_cleaning.ipynb))

| Check | Finding | Action |
|---|---|---|
| Missing values | 0 in every column | nothing to impute |
| Duplicates | 1,081 exact duplicate rows (1,062 legitimate, 19 fraud) | dropped; they would otherwise leak between train and test |
| Formats / validity | all features float, `Class` ∈ {0,1}, `Time` sorted 0–172,792 s, no negatives or infinities; 1,808 zero-amount transactions (25 fraud) | `Class` cast to int; zero amounts kept (a known card-testing pattern) |
| Outliers | 48.6% of rows are an IQR outlier in some column, including **96.8% of all fraud** | **kept**: fraud lives in the tails. Handled with log transform + RobustScaler instead |

Result: **283,726 rows × 31 columns, 473 fraud (0.167%)** → `data/processed/creditcard_clean.csv`

### Key findings ([`02_eda.ipynb`](notebooks/phase1/02_eda.ipynb))

![Class distribution](images/class_distribution.png)

1. **Extreme class imbalance:** 1 fraud per 599 legitimate transactions. Accuracy is useless. We use
   PR-AUC (primary), recall, precision, F1/F2, stratified splits, and resampling only inside training folds.
2. **Amount is heavily right-skewed** (skew ≈ 17). Fraud amounts are typically *smaller* (median 9.82 vs 22.00;
   25% of frauds ≤ 1.00) and never above 2,126. Useful, but weak on its own.
3. **Fraud ignores the day/night cycle.** Legitimate volume drops at night, fraud does not, so the fraud rate
   peaks at night (1.45% of hour-2 transactions vs 0.167% overall). Hence the new `Hour` feature.

   ![Transactions over time](images/transactions_over_time.png)

4. **No multicollinearity:** V1–V28 are uncorrelated with each other (max |r| = 0.019, a PCA property).
5. **Most informative features:** V17, V14, V12, V10, V16, V3, V7 (lower for fraud) and V11, V4, V2 (higher
   for fraud). Their fraud distributions are clearly shifted from the legitimate peak at 0. V13, V15 and
   V22–V26 show almost no relationship with fraud.

   ![Top features](images/top_features_kde.png)

6. **Scaling needs:** V1–V28 are already centred (std 0.33–1.95); `Amount` and `Time` are on much larger
   scales and need transforming.

See [`images/README.md`](images/README.md) for a note on every figure.

### Preprocessing ([`03_preprocessing.ipynb`](notebooks/phase1/03_preprocessing.ipynb))

- **Features added:** `Hour = (Time // 3600) % 24` and `Amount_log = log1p(Amount)` (replaces `Amount`).
- **Stratified 80/20 split** (`random_state=42`) done before scaling: train 226,980 rows (378 fraud),
  test 56,746 rows (95 fraud). Fraud rate is the same in both.
- **RobustScaler** (median/IQR, robust to the outliers we kept), fitted on train only and applied to
  `Time`, `Hour`, `Amount_log`. `V1`–`V28` are left as-is.
- **Outputs:** `data/processed/train.csv`, `test.csv`, `robust_scaler.joblib`.
- Class imbalance (SMOTE / undersampling / class weights) is deliberately left to Phase 2, where it is
  applied inside cross-validation training folds only, to avoid leakage.

## Phase 2: Modelling pipeline

The whole Phase 2 pipeline is in four executed notebooks (outputs visible, a markdown cell before each step):

| Notebook | What it does |
|---|---|
| [`04_data_and_features.ipynb`](notebooks/phase2/04_data_and_features.ipynb) | loads and cleans the raw CSV, makes the stratified 80/20 split, defines feature engineering and scaling, and proves the test set equals Phase 1's (56,746 rows, 95 frauds) row for row |
| [`05_model_training.ipynb`](notebooks/phase2/05_model_training.ipynb) | the 6 candidate models and why each is there, 5-fold stratified CV, `RandomizedSearchCV` on the top-2, F2-optimal threshold from out-of-fold predictions, refit and save to `models/` and `reports/cv_results.json` |
| [`06_evaluation.ipynb`](notebooks/phase2/06_evaluation.ipynb) | test-set metrics, bootstrap CIs, comparison table, PR/ROC curves, confusion matrices, threshold trade-off, permutation + SHAP importance, error analysis, writes `reports/evaluation_report.md` and `webapp/sample_transactions.csv`; ends with "which model is best, where it fails, what to improve" |
| [`07_conclusion.ipynb`](notebooks/phase2/07_conclusion.ipynb) | the final summary: what the project achieved and what the results mean in practice |

**Pipeline per model:** `FeatureEngineer` → `ColumnTransformer` (RobustScaler on Time/Hour/Amount_log, V1–V28 passed
through) → [SMOTE] → estimator, all inside one `imblearn.Pipeline`.

**Leakage control.** The Phase 1 `train.csv`/`test.csv` are *not* used for modelling: their scaler was fitted on the
whole training set, which would leak into CV folds. Instead every scaler and SMOTE step is re-fitted inside each
fold's pipeline, and SMOTE never touches validation or test rows. The test split is identical to Phase 1's
(same 56,746 rows, 95 frauds), and notebook 04 checks that.

**Model selection.** Stratified 5-fold CV on the training set; the two best families are tuned with
`RandomizedSearchCV` (scoring = average precision). The winner is the highest mean CV PR-AUC, and each model's
decision threshold is the F2-optimal point on its out-of-fold training predictions. **The test set is used only to
report results**, never to choose a model or a threshold.

### Why `zenoguard_core.py` exists (the one exception)

All Phase 2 code lives in the notebooks, except one small file, [`zenoguard_core.py`](zenoguard_core.py). The saved models
are pickled scikit-learn pipelines containing our custom `FeatureEngineer` transformer, and `joblib` stores a class by its
module path. A class defined inside a notebook is saved as `__main__.FeatureEngineer`, which the Streamlit app cannot load.
So that transformer has to be in an importable module. The file also holds the few constants and helpers the app needs at run
time (paths, model display names, the PR-AUC/precision/recall helpers behind the Threshold Explorer, and `load_split()` for
the test set). Notebook 04 asserts that `load_split()` returns exactly the notebook's own split, so the two cannot drift.

## Final results

Test set: 56,746 transactions, 95 frauds. Threshold = F2-optimal on out-of-fold training predictions.

| Model | CV PR-AUC | Test PR-AUC | Test ROC-AUC | Precision | Recall | FP | FN |
|---|---|---|---|---|---|---|---|
| **LightGBM (tuned, selected)** | **0.853 ± 0.028** | 0.821 | 0.977 | 0.871 | 0.779 | 11 | 21 |
| XGBoost | 0.853 ± 0.030 | 0.836 | 0.978 | 0.882 | 0.789 | 10 | 20 |
| Random Forest | 0.837 ± 0.028 | 0.814 | 0.944 | 0.924 | 0.768 | 6 | 22 |
| Logistic Reg. + SMOTE | 0.756 ± 0.025 | 0.687 | 0.967 | 0.830 | 0.768 | 15 | 22 |
| Logistic Reg. (balanced, baseline) | 0.740 ± 0.026 | 0.680 | 0.966 | 0.849 | 0.768 | 13 | 22 |
| Dummy (prior) | 0.002 | 0.002 | 0.500 | n/a | n/a | n/a | n/a |

![Model comparison](reports/figures/model_comparison.png)

![PR and ROC curves](reports/figures/pr_roc_curves.png)

![Feature importance](reports/figures/feature_importance.png)

- **Winner: LightGBM.** Highest CV PR-AUC. LightGBM and XGBoost are statistically tied: the paired bootstrap 95% CI of
  their test PR-AUC difference ([-0.033, +0.003]) includes 0, so the pre-registered CV rule decides.
- **Trees beat linear models by about +0.11 PR-AUC**, because fraud lives in the *joint* tails of several components
  (very low V14 together with high V4 and low V12), which trees capture with a few splits.
- **Most important features:** V14, V4, V12 and V8 (SHAP and permutation importance), matching the Phase 1 EDA.
- **Threshold tuning matters:** the chosen threshold is 0.094, not 0.5, which raises recall from 0.747 to 0.779.
- **Errors:** most of the 21 missed frauds look like normal traffic in V1–V28, and 19 of them are missed by all three
  tree models.

More figures (confusion matrices, SHAP summary, threshold trade-off, error analysis) are in
[`reports/figures/`](reports/figures/). Full details: [`reports/evaluation_report.md`](reports/evaluation_report.md).

## Web app

**Live: [https://zenoguard.streamlit.app/](https://zenoguard.streamlit.app/)**, deployed on Streamlit Community Cloud
from this repository (main file: `app.py`).

The app presents the whole project, and lets a user give input and get a prediction from the trained model. The sidebar
groups seven pages:

| Group | Page | What it shows |
|---|---|---|
| Background | Overview | headline results |
| | Data | cleaning summary and Phase 1 figures |
| | Pipeline | the leakage-free modelling design |
| Results | Model Comparison | interactive metric chart and full results table |
| | Error Analysis | missed frauds and false alarms |
| Interactive | Threshold Explorer | move the alert threshold and watch recall, false alarms and the confusion matrix update live on the test set |
| | Score Transactions | give the model transactions (three ways, below) and get a fraud probability, a decision and a SHAP explanation |

### How the app takes input, and why

The dataset's features `V1`–`V28` are **anonymised PCA components**: they have no real-world meaning, so a person cannot
type a realistic transaction from scratch. In a real bank these features come from the card system automatically, not from a
person typing. That is why the main input is a file upload. **Score Transactions** has three modes:

1. **Upload a CSV (main mode).** A file with the columns `Time`, `V1`–`V28`, `Amount` (`Class` optional), up to 10,000 rows.
   The app validates it (required columns, numeric values, no missing or infinite values, no negative amounts, row limit) and
   shows a clear error otherwise. Every row is scored with the best model at its saved threshold. You get a results table
   (fraud probability, Flag/Approve, and correct/incorrect if `Class` was supplied), summary counts, a SHAP explanation for any
   row you click, and **Download results as CSV**. **Download sample CSV** gives
   [`webapp/sample_transactions.csv`](webapp/sample_transactions.csv): 30 held-out test transactions (frauds the model
   catches, two it misses, one false alarm, and legitimate ones) so you can test the upload in one click.
2. **Enter manually.** A form for `Amount` and the time (day, hour, minute). `V1`–`V28` sit in an *Advanced* expander,
   pre-filled with the median of legitimate training transactions, with a note that they are anonymised. You can also paste
   one comma-separated row of 30 values (`Time, V1 … V28, Amount`). The result shows the probability, decision and SHAP.
3. **Try a real example.** Draw a random fraud, a random legitimate transaction or a "hard case" from the held-out test set,
   then use the what-if controls to change its `Amount` and hour and watch the score move.

The interface follows the viewer's light or dark appearance. The first load of the example tab and the Threshold Explorer takes a
few seconds while the test set is scored; it is cached after that.

Website code: [`app.py`](app.py) (entry point) and [`webapp/`](webapp/) (pages, data loaders, scoring helpers, styling).

## Conclusion

ZenoGuard shows that card fraud can be detected reliably from anonymised transaction data, even when fraud is only
0.17% of all transactions.

(The same summary, computed live from the saved results, is in [`07_conclusion.ipynb`](notebooks/phase2/07_conclusion.ipynb).)

- **What we achieved.** A leakage-free pipeline that compares five model families with cross-validation and picks a
  winner without ever looking at the test set. The selected LightGBM model reaches a test PR-AUC of **0.821**
  (95% CI 0.748–0.892), against 0.002 for a model that guesses, and is served through a live web app.
- **What it means in practice.** On 56,746 unseen transactions the model **caught 74 of 95 frauds (78%)** while
  raising only **11 false alarms**, about 1 per 5,000 genuine transactions. When it flags a transaction, it is right
  87% of the time, so a review team would spend most of its time on real fraud and very few customers would have a
  genuine purchase blocked.
- **The threshold is a business decision.** Moving it trades caught fraud against false alarms. A bank that values
  catching fraud more can lower it, and the Threshold Explorer page shows exactly what that costs.
- **Limitations.** About 1 in 5 frauds is still missed. Most of these look like normal transactions in the available
  features, so a different model would not catch them. The test set has only 95 frauds, so every result carries
  noticeable uncertainty (each fraud is worth about 1.1 points of recall).
- **Next steps.** The biggest gain would come from behavioural features per card (spending history, transaction speed,
  location changes), which this anonymised dataset does not include, and from retraining on more recent data.

## How to run

### 1. Use the live app

Open [https://zenoguard.streamlit.app/](https://zenoguard.streamlit.app/). Nothing to install. Go to **Score Transactions** and
upload the sample CSV.

### 2. Run it locally

```bash
git clone https://github.com/IzenAbbas/ZenoGuard.git && cd ZenoGuard
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt   # includes requirements.txt + jupyter, nbconvert, kagglehub
```

**Phase 1: notebooks 01 → 02 → 03** (the first run downloads the dataset to `data/raw/` via `kagglehub`, with the public
mirror as fallback, and writes everything in `data/processed/` and `images/`):

```bash
jupyter notebook                  # open notebooks/phase1/ and run 01 → 02 → 03 in order
```

**Phase 2: notebooks 04 → 05 → 06 → 07**, in order (04 needs only the raw or cleaned CSV, so Phase 1 is not required):

```bash
jupyter notebook                  # open notebooks/phase2/ and run 04 → 05 → 06 → 07 in order
```

or run everything headless (about 25 minutes on 16 cores; notebook 05 does the cross-validation and tuning):

```bash
cd notebooks/phase2
for nb in 04_data_and_features 05_model_training 06_evaluation 07_conclusion; do
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$nb.ipynb"
done
cd ../..
```

The committed `models/`, `reports/` and `webapp/sample_transactions.csv` come from exactly these notebooks, so the app
works without re-running them.

**Website:**

```bash
streamlit run app.py     # opens http://localhost:8501
```

Tested with Python 3.14.
