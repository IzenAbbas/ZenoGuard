# ZenoGuard: Credit Card Fraud Detection

Machine learning pipeline for detecting fraudulent credit card transactions under extreme class imbalance.
Data Science Course Project (Project 10).

| Member | Reg. No. |
|---|---|
| Muhammad Ahmed | 23L-0733 |
| Izen Abbas | 23L-0748 |
| Rana Muhammad Abdullah | 23L-0805 |

> **Current status: Phase 1 complete:** data cleaning, EDA, insights and preprocessing.
> Modeling (Logistic Regression, Random Forest, XGBoost, LightGBM with SMOTE / class weighting) starts in Phase 2.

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

The dataset is downloaded automatically by the first notebook. You do not need to fetch it by hand.

## Repository structure

```
ZenoGuard/
├── README.md
├── requirements.txt
├── Project Proposal.pdf
├── data/
│   ├── raw/              # creditcard.csv (downloaded by notebook 01, git-ignored)
│   └── processed/        # creditcard_clean.csv, train.csv, test.csv, robust_scaler.joblib (generated, git-ignored)
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda.ipynb
│   └── 03_preprocessing.ipynb
└── images/               # all figures + images/README.md with a note on each
```

## Data cleaning summary ([`01_data_cleaning.ipynb`](notebooks/01_data_cleaning.ipynb))

| Check | Finding | Action |
|---|---|---|
| Missing values | 0 in every column | nothing to impute |
| Duplicates | 1,081 exact duplicate rows (1,062 legitimate, 19 fraud) | dropped; they would otherwise leak between train and test |
| Formats / validity | all features float, `Class` ∈ {0,1}, `Time` sorted 0–172,792 s, no negatives or infinities; 1,808 zero-amount transactions (25 fraud) | `Class` cast to int; zero amounts kept (a known card-testing pattern) |
| Outliers | 48.6% of rows are an IQR outlier in some column, including **96.8% of all fraud** | **kept**: fraud lives in the tails. Handled with log transform + RobustScaler instead |

Result: **283,726 rows × 31 columns, 473 fraud (0.167%)** → `data/processed/creditcard_clean.csv`

## Key findings ([`02_eda.ipynb`](notebooks/02_eda.ipynb))

![Class distribution](images/class_distribution.png)

1. **Extreme class imbalance:** 1 fraud per 599 legitimate transactions. Accuracy is useless. We will use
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

## Preprocessing ([`03_preprocessing.ipynb`](notebooks/03_preprocessing.ipynb))

- **Features added:** `Hour = (Time // 3600) % 24` and `Amount_log = log1p(Amount)` (replaces `Amount`).
- **Stratified 80/20 split** (`random_state=42`) done before scaling: train 226,980 rows (378 fraud),
  test 56,746 rows (95 fraud). Fraud rate is the same in both.
- **RobustScaler** (median/IQR, robust to the outliers we kept), fitted on train only and applied to
  `Time`, `Hour`, `Amount_log`. `V1`–`V28` are left as-is.
- **Outputs:** `data/processed/train.csv`, `test.csv`, `robust_scaler.joblib`.
- Class imbalance (SMOTE / undersampling / class weights) is deliberately left to Phase 2, where it is
  applied inside cross-validation training folds only, to avoid leakage.

## How to run

```bash
git clone <this-repo-url> && cd ZenoGuard
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook                  # then run notebooks 01 → 02 → 03 in order
```

Or run all three headless:

```bash
cd notebooks
for nb in 01_data_cleaning 02_eda 03_preprocessing; do
  jupyter nbconvert --to notebook --execute --inplace "$nb.ipynb"
done
```

Notebook 01 downloads the dataset to `data/raw/` on the first run (via `kagglehub`, falling back to the public
mirror above). Notebooks 01 and 03 generate everything in `data/processed/`. Tested with Python 3.14.
