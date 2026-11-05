# ZenoGuard: Credit Card Fraud Detection

Machine learning pipeline for detecting fraudulent credit card transactions under extreme class imbalance.
Data Science Course Project (Project 10).

| Member | Reg. No. |
|---|---|
| Muhammad Ahmed | 23L-0733 |
| Izen Abbas | 23L-0748 |
| Rana Muhammad Abdullah | 23L-0805 |

> **Current status: Initial repository setup and exploratory analysis.**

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
