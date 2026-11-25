import altair as alt
import pandas as pd
import streamlit as st

from zenoguard_core import LABELS
from webapp import ui
from webapp.loaders import COLORS, SHORT, comparison, cv_results, figure, report_section

df = comparison()
cv = cv_results()
best = cv["best_model"]
idx = df.set_index("model")
trees = idx.loc[[m for m in ["random_forest", "xgboost", "lightgbm"] if m in idx.index]]
gain = trees.cv_pr_auc.max() - idx.loc["logreg", "cv_pr_auc"]
runner = trees.drop(index=best).cv_pr_auc.idxmax()

ui.header(
    "Model comparison",
    f"Tree ensembles beat the linear baseline by {gain:.2f} PR-AUC.",
    f"Six models, from a do-nothing baseline to tuned gradient boosting. <b>{LABELS[best]}</b> has the best "
    f"cross-validated PR-AUC, but it is statistically tied with {LABELS[runner]}.")

METRICS = {"Test PR-AUC": "test_pr_auc", "CV PR-AUC": "cv_pr_auc", "Recall": "test_recall",
           "Precision": "test_precision", "F2": "test_f2", "ROC-AUC": "test_roc_auc"}
metric = st.segmented_control("Metric", list(METRICS), default="Test PR-AUC", label_visibility="collapsed") \
    or "Test PR-AUC"
col = METRICS[metric]
plot = df[df.model != "dummy_prior"].assign(name=lambda d: d.model.map(SHORT), value=lambda d: d[col],
                                             err=lambda d: d.cv_pr_auc_std if col == "cv_pr_auc" else 0.0)
order = plot.sort_values("value", ascending=False).name.tolist()
base = alt.Chart(plot).encode(
    x=alt.X("name:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=13, ticks=False)),
    tooltip=[alt.Tooltip("name:N", title="Model"), alt.Tooltip("value:Q", title=metric, format=".4f")])
bars = base.mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, width={"band": 0.55}).encode(
    y=alt.Y("value:Q", title=metric, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(tickCount=5, format=".1f")),
    color=alt.Color("model:N", scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())), legend=None))
labels = base.mark_text(dy=-9, fontSize=13, fontWeight=600).encode(y="value:Q", text=alt.Text("value:Q", format=".3f"))
layers = bars + labels
if col == "cv_pr_auc":
    layers += base.mark_rule(color=ui.tokens()["muted"], strokeWidth=1.5).encode(y="lo:Q", y2="hi:Q").transform_calculate(
        lo="datum.value - datum.err", hi="datum.value + datum.err")
ui.show_chart(layers, height=360)
st.caption("Recall, precision and F2 use each model's own alert threshold, chosen on training data. "
           + ("Vertical lines show ± one standard deviation across the five folds." if col == "cv_pr_auc" else ""))

ui.section("Full results", f"Sorted by cross-validated PR-AUC, the selection rule. {LABELS[best]} was selected.")
tbl = df.sort_values("cv_pr_auc", ascending=False)
show = pd.DataFrame({
    "Model": tbl.label, "Tuned": tbl.tuned.map({True: "Yes", False: "No"}),
    "CV PR-AUC": tbl.cv_pr_auc, "± std": tbl.cv_pr_auc_std, "Test PR-AUC": tbl.test_pr_auc,
    "ROC-AUC": tbl.test_roc_auc, "Threshold": tbl.threshold, "Precision": tbl.test_precision,
    "Recall": tbl.test_recall, "F2": tbl.test_f2, "MCC": tbl.test_mcc,
    "Caught": tbl.tp.astype(int), "False alarms": tbl.fp.astype(int), "Missed": tbl.fn.astype(int)})
fmt = {c: st.column_config.NumberColumn(c, format="%.4f") for c in show.columns if show[c].dtype == float}
st.dataframe(show, hide_index=True, width="stretch", column_config={
    **fmt, "Model": st.column_config.TextColumn("Model", width="medium"),
    "Caught": st.column_config.NumberColumn("Caught", format="%d"),
    "False alarms": st.column_config.NumberColumn("False alarms", format="%d"),
    "Missed": st.column_config.NumberColumn("Missed", format="%d")})

ui.section("Curves and matrices")
t1, t2, t3 = st.tabs(["Precision–recall and ROC", "Confusion matrices", "Hyperparameter tuning"])
with t1:
    st.write("")
    figure("pr_roc_curves.png", "At 0.17% fraud, the precision–recall curve is the one that matters. The tree "
           "models hold about 95% precision up to about 75% recall; the linear models' precision falls much earlier.")
with t2:
    st.write("")
    figure("confusion_matrices.png", "Each model at its own training-chosen threshold, on the held-out test set.")
with t3:
    st.write("")
    rows = [{"Model": LABELS[n], "Default CV PR-AUC": m["default_cv_pr_auc"],
             "Tuned CV PR-AUC": m["cv_pr_auc_mean"] if m["tuned"] else m.get("tuned_cv_pr_auc_rejected"),
             "Kept": "Tuned" if m["tuned"] else "Default, tuning did not help"}
            for n, m in cv["models"].items() if "search_best_score" in m]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Default CV PR-AUC": st.column_config.NumberColumn(format="%.4f"),
        "Tuned CV PR-AUC": st.column_config.NumberColumn(format="%.4f")})
    if isinstance(cv["models"][best]["params"], dict):
        params = pd.DataFrame([(k, f"{v:.4g}" if isinstance(v, float) else str(v))
                               for k, v in cv["models"][best]["params"].items()], columns=["Parameter", "Value"])
        st.markdown(f"**{LABELS[best]}, tuned hyperparameters**")
        st.dataframe(params, hide_index=True, width=420)

ui.section("Is the lead real?", "The test set holds only 95 frauds, so every test score carries real uncertainty.")
st.markdown(report_section("Statistical uncertainty"))

ui.section("Why the winner wins")
st.markdown(report_section("Winner and rationale").split("![")[0])
