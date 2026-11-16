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

