"""Minimal shared code for the Phase 2 notebooks and the Streamlit app.

Why this file exists
--------------------
The saved models (``models/*.joblib``) are scikit-learn pipelines that contain our custom
``FeatureEngineer`` transformer. ``joblib``/``pickle`` store a class by its *module path*. A class defined
inside a notebook is pickled as ``__main__.FeatureEngineer``, which the Streamlit app cannot import.
So the transformer has to live in a normal importable module, and both the notebooks and the app import it
from here.

The rest of this file is only what the web app needs at run time (paths, display names, metric helpers
and a cached way to get the same held-out test set). All other Phase 2 code (data cleaning, candidate
models, cross-validation, tuning, evaluation, report writing) lives in ``notebooks/phase2/``.
"""
from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (average_precision_score, fbeta_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

# ----------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw" / "creditcard.csv"
DATA_CLEAN = ROOT / "data" / "processed" / "creditcard_clean.csv"
MODELS_DIR = ROOT / "models"
CANDIDATES_DIR = MODELS_DIR / "candidates"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RAW_URL_MIRROR = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"

# ----------------------------------------------------------------------------- settings
RANDOM_STATE = 42
TEST_SIZE = 0.20                       # stratified 80/20 split, same as Phase 1 notebook 03

TARGET = "Class"
V_COLS = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = V_COLS + ["Time", "Amount"]
# Columns after feature engineering (Amount -> Amount_log, + Hour)
ENGINEERED_FEATURES = V_COLS + ["Time", "Hour", "Amount_log"]
SCALE_COLS = ["Time", "Hour", "Amount_log"]
# Column order of an uploaded / pasted transaction
INPUT_COLUMNS = ["Time"] + V_COLS + ["Amount"]

LABELS = {"dummy_prior": "Dummy (prior)", "logreg": "Logistic Regression (balanced)",
          "logreg_smote": "Logistic Regression + SMOTE", "random_forest": "Random Forest",
          "xgboost": "XGBoost", "lightgbm": "LightGBM"}


# ----------------------------------------------------------------------------- the pickled transformer
class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless: add Hour = (Time // 3600) % 24 and replace Amount with Amount_log = log1p(Amount)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["Hour"] = (X["Time"] // 3600) % 24
        X["Amount_log"] = np.log1p(X["Amount"])
        return X[ENGINEERED_FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(ENGINEERED_FEATURES, dtype=object)


# ----------------------------------------------------------------------------- metrics the app shows
def threshold_free(y_true, y_score) -> dict:
    return {"pr_auc": average_precision_score(y_true, y_score),
            "roc_auc": roc_auc_score(y_true, y_score)}


def at_threshold(y_true, y_score, threshold: float) -> dict:
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    y_true = np.asarray(y_true)
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": fbeta_score(y_true, y_pred, beta=1, zero_division=0),
        "f2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "tp": int(((y_pred == 1) & (y_true == 1)).sum()),
        "fp": int(((y_pred == 1) & (y_true == 0)).sum()),
        "fn": int(((y_pred == 0) & (y_true == 1)).sum()),
        "tn": int(((y_pred == 0) & (y_true == 0)).sum()),
    }


# ----------------------------------------------------------------------------- the held-out test set
def _download_raw() -> None:
    if DATA_RAW.exists():
        return
    DATA_RAW.parent.mkdir(parents=True, exist_ok=True)
    try:
        import kagglehub
        src = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
        shutil.copy(f"{src}/creditcard.csv", DATA_RAW)
    except Exception as exc:  # kagglehub missing or no credentials
        print(f"kagglehub failed ({exc}); downloading from the public mirror.")
        urllib.request.urlretrieve(RAW_URL_MIRROR, DATA_RAW)


def load_split():
    """Return X_train, X_test, y_train, y_test with *raw* (unscaled) features.

    The same cleaning (drop exact duplicates) and stratified 80/20 split (``random_state=42``) as
    ``notebooks/phase2/04_data_and_features.ipynb``, which asserts that both give identical rows. The app
    needs this to show test-set results live (a Streamlit Cloud deployment has no ``data/`` folder, so the
    raw CSV is downloaded on first use).
    """
    if DATA_CLEAN.exists():
        df = pd.read_csv(DATA_CLEAN)
    else:
        _download_raw()
        df = pd.read_csv(DATA_RAW).drop_duplicates(keep="first").reset_index(drop=True)
        df[TARGET] = df[TARGET].astype(int)
        DATA_CLEAN.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(DATA_CLEAN, index=False)
    X, y = df[RAW_FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
