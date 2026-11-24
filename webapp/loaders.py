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


@st.cache_data(show_spinner="Scoring the held-out test set. This happens once.")
def test_scores():
    """Return X_test, y_test and {model: test probabilities}, computed once and cached."""
    from zenoguard_core import load_split
    _, X_test, _, y_test = load_split()
    scores = {n: bundle(n)["pipeline"].predict_proba(X_test)[:, 1] for n in MODEL_ORDER
              if (CANDIDATES_DIR / f"{n}.joblib").exists()}
    return X_test, y_test.to_numpy(), scores


@st.cache_data(show_spinner=False)
def legit_medians() -> dict:
    """Median of V1..V28 over legitimate *training* transactions: the 'typical' values for the manual form."""
    from zenoguard_core import V_COLS, load_split
    X_train, _, y_train, _ = load_split()
    return X_train.loc[y_train == 0, V_COLS].median().to_dict()


@st.cache_resource
def shap_explainer(name: str):
    import shap
    return shap.TreeExplainer(bundle(name)["pipeline"].named_steps["model"])


def transformed(name: str, X: pd.DataFrame) -> pd.DataFrame:
    """The engineered + scaled matrix the estimator sees (FeatureEngineer -> preprocess)."""
    pipe = bundle(name)["pipeline"]
    return pipe.named_steps["preprocess"].transform(pipe.named_steps["features"].transform(X))


@st.cache_data
def image_captions() -> dict[str, str]:
    """Parse the `| file.png | caption |` table in images/README.md (single source of truth)."""
    path = IMAGES_DIR / "README.md"
    if not path.exists():
        return {}
    caps = {}
    for line in path.read_text().splitlines():
        m = re.match(r"\|\s*`([^`]+\.png)`\s*\|\s*(.+?)\s*\|\s*$", line)
        if m:
            caps[m.group(1)] = m.group(2)
    return caps


@st.cache_data
def report_section(heading: str) -> str:
    """Return the markdown under a `### heading` of the evaluation report, up to the next heading."""
    path = REPORTS_DIR / "evaluation_report.md"
    require(path)
    text = path.read_text()
    m = re.search(rf"^#+ (?:\d+\.\s*)?{re.escape(heading)}\n(.*?)(?=^#+ |\Z)", text, flags=re.S | re.M)
    return m.group(1).strip() if m else ""


def figure(name: str, caption: str | None = None):
    from webapp import ui
    ui.figure(FIGURES_DIR / name, caption)


def amount_buckets(X: pd.DataFrame, y: np.ndarray, pred: np.ndarray) -> pd.DataFrame:
    fr = pd.DataFrame({"Amount": X.Amount.to_numpy(), "pred": pred})[y == 1]
    fr["bucket"] = pd.cut(fr.Amount, [-0.01, 1, 10, 100, 500, 1e6], labels=["≤1", "1–10", "10–100", "100–500", ">500"])
    out = fr.groupby("bucket", observed=False).agg(frauds=("pred", "size"), caught=("pred", "sum"))
    out["recall"] = out.caught / out.frauds.replace(0, np.nan)
    return out
