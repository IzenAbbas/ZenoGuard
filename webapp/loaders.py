"""Cached, read-only loaders for the pipeline's artifacts.

Nothing here trains or writes anything: the app only displays what
notebooks/phase2/05_model_training.ipynb and notebooks/phase2/06_evaluation.ipynb already produced.
"""
from __future__ import annotations

import json
import re

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from zenoguard_core import CANDIDATES_DIR, FIGURES_DIR, LABELS, REPORTS_DIR, ROOT

IMAGES_DIR = ROOT / "images"
SAMPLE_CSV = ROOT / "webapp" / "sample_transactions.csv"
MODEL_ORDER = ["logreg", "logreg_smote", "random_forest", "xgboost", "lightgbm"]
COLORS = {"logreg": "#257de0", "logreg_smote": "#f47230", "random_forest": "#00b894",
          "xgboost": "#f2a600", "lightgbm": "#ee7fac", "dummy_prior": "#8c8c8c"}
SHORT = {"dummy_prior": "Dummy", "logreg": "LogReg (balanced)", "logreg_smote": "LogReg + SMOTE",
         "random_forest": "Random Forest", "xgboost": "XGBoost", "lightgbm": "LightGBM"}

RUN_HINT = ("Run the Phase 2 notebooks first:\n\n```bash\ncd notebooks/phase2\n"
            "jupyter nbconvert --to notebook --execute --inplace 05_model_training.ipynb\n"
            "jupyter nbconvert --to notebook --execute --inplace 06_evaluation.ipynb\n```")


def require(*paths) -> None:
    """Stop the page with a helpful message if an artifact is missing."""
    missing = [p for p in paths if not p.exists()]
    if missing:
        st.error("This page needs artifacts that haven't been generated yet: "
                 + ", ".join(f"`{p.relative_to(ROOT)}`" for p in missing))
        st.markdown(RUN_HINT)
        st.stop()


@st.cache_data
def comparison() -> pd.DataFrame:
    require(REPORTS_DIR / "model_comparison.csv")
    df = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    df["label"] = df.model.map(LABELS)
    return df


@st.cache_data
def cv_results() -> dict:
    require(REPORTS_DIR / "cv_results.json")
    return json.loads((REPORTS_DIR / "cv_results.json").read_text())


@st.cache_data
def report_csv(name: str, index_col=None) -> pd.DataFrame:
    require(REPORTS_DIR / name)
    return pd.read_csv(REPORTS_DIR / name, index_col=index_col)


def best_model_name() -> str:
    return cv_results()["best_model"]


@st.cache_resource
def bundle(name: str) -> dict:
    path = CANDIDATES_DIR / f"{name}.joblib"
    require(path)
    return joblib.load(path)

