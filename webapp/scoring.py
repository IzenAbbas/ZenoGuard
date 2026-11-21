"""Input validation and scoring for the "Score transactions" page.

Pure functions (no Streamlit), so they can be tested on their own. The page in
``webapp/views/score.py`` calls them and renders the results.

A transaction has 30 numeric inputs, in this order: ``Time, V1..V28, Amount``. ``Class`` (0 = legitimate,
1 = fraud) is optional in an upload and is only used to mark each decision correct or incorrect.
"""
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

from zenoguard_core import INPUT_COLUMNS, TARGET, V_COLS

MAX_ROWS = 10_000
MAX_SHOWN_ERRORS = 5


class InputError(ValueError):
    """Raised with a message meant to be shown to the user as is."""


def _rows(mask: pd.Series) -> str:
    """Human-readable list of 1-based data-row numbers (the header is not counted), at most a few shown."""
    idx = [int(i) + 1 for i in np.flatnonzero(mask.to_numpy())]
    shown = ", ".join(str(i) for i in idx[:MAX_SHOWN_ERRORS])
    return f"row {shown}" if len(idx) == 1 else f"rows {shown}" + (f" and {len(idx) - MAX_SHOWN_ERRORS} more"
                                                                    if len(idx) > MAX_SHOWN_ERRORS else "")


def read_csv_bytes(data: bytes) -> pd.DataFrame:
    """Parse uploaded bytes as CSV, turning parser failures into an InputError."""
    if not data or not data.strip():
        raise InputError("The file is empty.")
    try:
        df = pd.read_csv(io.BytesIO(data))
    except UnicodeDecodeError:
        raise InputError("The file is not a text CSV (it could not be decoded as text).") from None
    except pd.errors.EmptyDataError:
        raise InputError("The file is empty.") from None
    except pd.errors.ParserError as exc:
        raise InputError(f"The file is not a valid CSV: {str(exc).strip()}") from None
    return df


def validate_upload(df: pd.DataFrame, max_rows: int = MAX_ROWS) -> pd.DataFrame:
    """Check an uploaded table and return it as clean float columns (``INPUT_COLUMNS`` + optional ``Class``).

    Raises ``InputError`` with a clear message for: no rows, too many rows, missing columns, non-numeric values,
    missing values, infinite values, a negative Amount or Time, or a Class that is not 0/1.
    """
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if len(df) == 0:
        raise InputError("The file has a header but no rows.")
    if len(df) > max_rows:
        raise InputError(f"The file has {len(df):,} rows; the limit is {max_rows:,}. Please upload a smaller file.")

    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        listed = ", ".join(missing) if len(missing) <= 6 else ", ".join(missing[:4]) + f" and {len(missing) - 4} more"
        raise InputError(f"Missing {len(missing)} required column(s): {listed}. "
                         "The file needs a header row with the columns Time, V1 to V28 and Amount (Class is optional).")

    out = pd.DataFrame(index=df.index)
    problems = []
    for col in INPUT_COLUMNS:
        raw = df[col]
        num = pd.to_numeric(raw, errors="coerce")
        blank = raw.isna() | (raw.astype(str).str.strip() == "")
        bad_text = num.isna() & ~blank
        if bad_text.any():
            problems.append(f"column {col} has non-numeric values in {_rows(bad_text)}")
        if blank.any():
            problems.append(f"column {col} has missing values in {_rows(blank)}")
        inf = np.isinf(num.to_numpy(dtype=float, na_value=np.nan))
        if inf.any():
            problems.append(f"column {col} has infinite values in {_rows(pd.Series(inf, index=df.index))}")
        out[col] = num.astype(float)
    if problems:
        raise InputError("Invalid data: " + "; ".join(problems) + ".")

    for col in ("Amount", "Time"):
        neg = out[col] < 0
        if neg.any():
            raise InputError(f"Column {col} must not be negative ({_rows(neg)}).")

    if TARGET in df.columns:
        cls = pd.to_numeric(df[TARGET], errors="coerce")
        if cls.isna().any() or not cls.isin([0, 1]).all():
            raise InputError("The optional Class column must contain only 0 (legitimate) or 1 (fraud). "
                             "Remove the column or fix its values.")
        out[TARGET] = cls.astype(int)
    return out.reset_index(drop=True)


def parse_pasted_row(text: str) -> pd.DataFrame:
    """Parse one transaction pasted as 30 comma-separated values: Time, V1..V28, Amount.

    A header line (the column names) before the values is allowed and ignored.
    """
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        raise InputError("Paste a row of 30 comma-separated values: Time, V1 to V28, Amount.")
    if len(lines) > 2 or (len(lines) == 2 and not re.search(r"[A-Za-z]", lines[0])):
        raise InputError("Paste exactly one transaction (one line of values, optionally under a header line).")
    line = lines[-1]
    parts = [p for p in re.split(r"[,;\t]+|\s{2,}", line.strip().strip(",")) if p.strip() != ""]
    if len(parts) != len(INPUT_COLUMNS):
        raise InputError(f"Expected 30 values (Time, V1 to V28, Amount) but found {len(parts)}.")
    try:
        vals = [float(p) for p in parts]
    except ValueError as exc:
        raise InputError(f"All values must be numbers ({exc}).") from None
    if not np.isfinite(vals).all():
        raise InputError("Values must be finite numbers.")
    df = pd.DataFrame([vals], columns=INPUT_COLUMNS)
    if df.Amount.iloc[0] < 0 or df.Time.iloc[0] < 0:
        raise InputError("Time and Amount must not be negative.")
    return df


def build_manual_row(amount: float, day: int, hour: int, minute: int, v_values: dict[str, float]) -> pd.DataFrame:
    """One transaction from the manual form. Time is seconds since the first transaction in the dataset."""
    time_s = day * 86_400 + hour * 3_600 + minute * 60
    row = {"Time": float(time_s), **{c: float(v_values[c]) for c in V_COLS}, "Amount": float(amount)}
    return pd.DataFrame([row], columns=INPUT_COLUMNS)


def score_frame(pipe, threshold: float, df: pd.DataFrame) -> pd.DataFrame:
    """Score every row. Returns the inputs plus fraud_probability, decision and (if Class is given) check."""
    proba = pipe.predict_proba(df[INPUT_COLUMNS])[:, 1]
    out = df.copy()
    out.insert(0, "fraud_probability", proba)
    out.insert(1, "decision", np.where(proba >= threshold, "Flag", "Approve"))
    if TARGET in out.columns:
        flagged = proba >= threshold
        out["check"] = np.where(flagged == (out[TARGET] == 1), "correct", "incorrect")
    return out


def summarise(scored: pd.DataFrame) -> dict:
    """Counts for the summary tiles. Confusion counts only when the true Class was supplied."""
    flagged = scored.decision == "Flag"
    s = {"rows": len(scored), "flagged": int(flagged.sum()), "approved": int((~flagged).sum())}
    if TARGET in scored.columns:
        actual = scored[TARGET] == 1
        s.update(frauds=int(actual.sum()), caught=int((flagged & actual).sum()), missed=int((~flagged & actual).sum()),
                 false_alarms=int((flagged & ~actual).sum()), correct=int((scored.check == "correct").sum()))
    return s


def top_contributions(shap_row: np.ndarray, features: list[str], raw: dict, k: int = 8) -> pd.DataFrame:
    """The k largest SHAP contributions for one transaction, labelled with the raw input value."""
    contrib = pd.DataFrame({"feature": features, "shap": np.asarray(shap_row, dtype=float)})
    contrib["raw"] = contrib.feature.map(raw.get)
    top = contrib.reindex(contrib.shap.abs().sort_values(ascending=False).index).head(k).copy()
    top["direction"] = np.where(top.shap > 0, "Towards fraud", "Towards legitimate")
    top["label"] = [f"Hour = {int(v)}" if f == "Hour" else f"{'Amount' if f == 'Amount_log' else f} = {v:,.2f}"
                    for f, v in zip(top.feature, top.raw)]
    return top
