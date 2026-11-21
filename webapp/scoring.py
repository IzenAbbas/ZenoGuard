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

