import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from zenoguard_core import LABELS
from webapp import ui
from webapp.loaders import (amount_buckets, best_model_name, bundle, figure, report_csv, report_section,
                            test_scores)

best = best_model_name()
thr = float(bundle(best)["threshold"])
X_test, y, scores = test_scores()
s = scores[best]
pred = (s >= thr).astype(int)
fn_mask, fp_mask = (y == 1) & (pred == 0), (y == 0) & (pred == 1)
n_fn, n_conf = int(fn_mask.sum()), int((fn_mask & (s < 0.01)).sum())
others = [m for m in ["random_forest", "xgboost", "lightgbm"] if m in scores and m != best]
shared = fn_mask.copy()
for o in others:
    shared &= scores[o] < float(bundle(o)["threshold"])
t = ui.tokens()

ui.header(
    "Error analysis",
    f"{n_fn} frauds slip through, and most look ordinary.",
    f"At its alert threshold ({thr:.3f}), {LABELS[best]} misses {n_fn} of {int(y.sum())} test frauds. "
    f"<b>{n_conf} of them score below 0.01</b>: on the features the model relies on, they look like everyday "
    "transactions.")

ui.stats([
    ("Missed frauds", f"{n_fn}", "False negatives", "fraud"),
    ("Confidently missed", f"{n_conf}<small> / {n_fn}</small>", "Scored below 0.01"),
    ("Missed by every tree model", f"{int(shared.sum())}<small> / {n_fn}</small>", "So a better model alone won't fix them"),
    ("False alarms", f"{int(fp_mask.sum())}", "Legitimate, but flagged"),
])

ui.section("Where the misses sit",
           "Missed frauds (red) fall between legitimate traffic (grey) and caught fraud (blue) on the top SHAP features.")
figure("error_analysis.png")


def num_cols(df):
    fmt = {"score": "%.5f", "Amount": "%.2f", "Hour": "%d", "Time": "%d"}
    return {c: st.column_config.NumberColumn("Score" if c == "score" else c, format=fmt.get(c, "%.3f"))
            for c in df.columns}


ui.section("The cases themselves")
t1, t2 = st.tabs([f"Missed frauds ({n_fn})", f"False alarms ({int(fp_mask.sum())})"])
with t1:
    fn = report_csv("false_negatives.csv", index_col=0)
    fn.index.name = "Row"
    st.dataframe(fn, column_config=num_cols(fn), width="stretch")
    st.caption("Lowest score first. Caught frauds typically have V14 near −7; most of these sit close to 0, "
               "like legitimate traffic.")
with t2:
    fp = report_csv("false_positives.csv", index_col=0)
    fp.index.name = "Row"
    st.dataframe(fp, column_config=num_cols(fp), width="stretch")
    st.caption("Highest score first. These legitimate transactions look like fraud on V14, V12 and V4: unusual for "
               "everyone, though possibly normal for that customer.")

