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

ui.section("Recall by segment", f"Only {int(y.sum())} test frauds, so each bar rests on a handful of cases. "
                                "Treat these as hypotheses.")


def recall_bars(frame: pd.DataFrame, x: str, title: str, sort=None):
    frame = frame.assign(label=frame.caught.astype(int).astype(str) + " of " + frame.frauds.astype(int).astype(str))
    base = alt.Chart(frame).encode(x=alt.X(f"{x}:N", title=None, sort=sort,
                                           axis=alt.Axis(labelAngle=0, labelFontSize=12, ticks=False)))
    bars = base.mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, color=t["accent"],
                         width={"band": 0.55}).encode(
        y=alt.Y("recall:Q", scale=alt.Scale(domain=[0, 1.08]), title="Recall",
                axis=alt.Axis(format="%", tickCount=5, values=[0, .25, .5, .75, 1])),
        tooltip=[alt.Tooltip(f"{x}:N", title="Segment"), "frauds:Q", "caught:Q",
                 alt.Tooltip("recall:Q", format=".1%")])
    text = base.mark_text(dy=-9, fontSize=12, color=t["muted"]).encode(y="recall:Q", text="label:N")
    return (bars + text).properties(title=title)


b1, b2 = st.columns([1.5, 1], gap="large")
with b1:
    ab = amount_buckets(X_test, y, pred).reset_index().rename(columns={"bucket": "Amount"})
    ui.show_chart(recall_bars(ab, "Amount", "By transaction amount", sort=None), height=260)
with b2:
    hour = (X_test.Time.to_numpy() // 3600) % 24
    seg = (pd.DataFrame({"Time of day": np.where(hour <= 6, "Night, 0–6h", "Day, 7–23h"), "pred": pred})[y == 1]
           .groupby("Time of day").agg(frauds=("pred", "size"), caught=("pred", "sum")))
    seg["recall"] = seg.caught / seg.frauds
    ui.show_chart(recall_bars(seg.reset_index(), "Time of day", "By time of day",
                              sort=["Day, 7–23h", "Night, 0–6h"]), height=260)

ui.section("Why it fails")
st.markdown(report_section("Where and why it fails").split("| threshold")[0])

ui.section("What to build next", "Each step targets one of the failure modes above.")
st.markdown(report_section("Concrete improvements").replace("Each item is tied to the failure mode it targets.", "").strip())
