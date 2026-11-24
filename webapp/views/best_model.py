import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_recall_curve

from zenoguard_core import LABELS, at_threshold, threshold_free
from webapp import ui
from webapp.loaders import MODEL_ORDER, SHORT, best_model_name, bundle, figure, test_scores

ui.header(
    "Threshold explorer",
    "Where you draw the line decides who gets flagged.",
    "A model only outputs a risk score. The business chooses the cut-off. Move it and watch frauds caught and "
    "customers wrongly flagged trade places, recomputed live on <b>56,746</b> held-out transactions.")

X_test, y, scores = test_scores()
best = best_model_name()
models = [m for m in MODEL_ORDER if m in scores]
t = ui.tokens()

left, right = st.columns([1, 2.1], gap="large")
with left:
    name = st.selectbox("Model", models, index=models.index(best),
                        format_func=lambda m: LABELS[m] + ("  (selected)" if m == best else ""))
    s = scores[name]
    oof_thr = float(bundle(name)["threshold"])
    log_key, lin_key = f"thr_log_{name}", f"thr_lin_{name}"

    def _reset():
        st.session_state.pop(log_key, None)
        st.session_state.pop(lin_key, None)

    use_log = st.toggle("Fine control near zero", value=True,
                        help="Uses a logarithmic slider. Tree models put most useful thresholds below 0.3.")
    if use_log:
        exp = st.slider("Alert threshold (log₁₀)", -4.0, 0.0, float(np.clip(np.log10(max(oof_thr, 1e-4)), -4, 0)),
                        0.01, key=log_key, format="%.2f")
        thr = float(10 ** exp)
    else:
        thr = st.slider("Alert threshold", 0.0, 1.0, float(round(min(oof_thr, 1.0), 3)), 0.001, format="%.3f",
                        key=lin_key)
    ui.facts([("Current", f"<code>{thr:.4f}</code>"), ("F2-optimal", f"<code>{oof_thr:.4f}</code>")])
    st.write("")
    st.button("Reset to training threshold", on_click=_reset, disabled=np.isclose(thr, oof_thr, rtol=0.03))

m = at_threshold(y, s, thr)
tf = threshold_free(y, s)
n_fraud, n_legit = int(y.sum()), int(len(y) - y.sum())

with right:
    ui.stats([
        ("Frauds caught", f"{m['tp']}<small> / {n_fraud}</small>", f"Recall {m['recall']:.1%}"),
        ("False alarms", f"{m['fp']}", f"{1e4 * m['fp'] / n_legit:.1f} per 10,000 legitimate"),
        ("Precision", f"{m['precision']:.1%}", "Alerts that are fraud"),
        ("F2", f"{m['f2']:.3f}", f"MCC {m['mcc']:.3f}"),
    ])
    cm = pd.DataFrame([["Legitimate", "Approved", m["tn"]], ["Legitimate", "Flagged", m["fp"]],
                       ["Fraud", "Approved", m["fn"]], ["Fraud", "Flagged", m["tp"]]],
                      columns=["Actual", "Decision", "count"])
    cm["share"] = cm["count"] / cm.groupby("Actual")["count"].transform("sum")
    cm["label"] = cm.apply(lambda r: f"{r['count']:,}\n" + (f"{r.share:.2%}" if r.share < 0.001 or r.share > 0.999
                                                             else f"{r.share:.1%}"), axis=1)
    heat = alt.Chart(cm).encode(
        x=alt.X("Decision:N", sort=["Approved", "Flagged"], title=None,
                axis=alt.Axis(labelAngle=0, orient="top", labelFontSize=13, labelColor=t["text"], ticks=False)),
        y=alt.Y("Actual:N", sort=["Legitimate", "Fraud"], title=None,
                axis=alt.Axis(labelFontSize=13, labelColor=t["text"], ticks=False, labelPadding=10)))
    grid = heat.mark_rect(cornerRadius=8, stroke=t["bg"], strokeWidth=3).encode(
        color=alt.Color("share:Q", scale=alt.Scale(domain=[0, 1], range=[t["surface"], t["accent"]], interpolate="rgb"), legend=None),
        tooltip=["Actual", "Decision", alt.Tooltip("count:Q", format=","), alt.Tooltip("share:Q", title="Row share", format=".2%")])
    text = heat.mark_text(fontSize=16, lineBreak="\n", lineHeight=22, fontWeight=500).encode(
        text="label:N", color=alt.condition("datum.share > 0.5", alt.value("#ffffff"), alt.value(t["text"])))
    ui.show_chart((grid + text).properties(title="Decisions on the test set (row share)"), height=230)

