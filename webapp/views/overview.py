import altair as alt
import pandas as pd
import streamlit as st

from zenoguard_core import LABELS
from webapp import ui
from webapp.loaders import SHORT, best_model_name, comparison

df = comparison().set_index("model")
best = best_model_name()
b = df.loc[best]
n_fraud = int(b.tp + b.fn)
n_test = int(df.loc["dummy_prior", "tp"] + df.loc["dummy_prior", "fp"])  # the dummy flags every test row
dummy_acc = 1 - df.loc["dummy_prior", "test_pr_auc"]  # prevalence -> accuracy of "always legit"

ui.header(
    "ZenoGuard · Credit card fraud detection",
    "Finding the 0.17% of transactions that are fraud.",
    f"A model that calls every transaction legitimate is <b>{dummy_acc:.2%} accurate</b> and catches no fraud at all. "
    "ZenoGuard ranks transactions by risk and flags only the riskiest. It is judged on how well it finds fraud, "
    "not on accuracy.")

ui.stats([
    ("Test PR-AUC", f"{b.test_pr_auc:.3f}", f"No-skill baseline is {df.loc['dummy_prior', 'test_pr_auc']:.4f}"),
    ("Frauds caught", f"{int(b.tp)}<small> / {n_fraud}</small>", f"Recall {b.test_recall:.1%}"),
    ("False alarms", f"{int(b.fp)}", f"Out of {n_test - n_fraud:,} legitimate transactions"),
    ("Precision", f"{b.test_precision:.1%}", "Share of alerts that are real fraud"),
])
st.caption(f"{LABELS[best]}, the model selected by cross-validation, on {n_test:,} held-out test transactions.")

ui.section("The problem", "Three properties of the data shaped every decision in this project.")
c1, c2, c3 = st.columns(3, gap="large")
with c1:
    st.markdown("**Extreme imbalance**")
    st.markdown("One fraud for every 599 legitimate transactions. Accuracy is meaningless, so models are compared "
                "on PR-AUC and judged by recall and precision at a fixed alert threshold.")
with c2:
    st.markdown("**Asymmetric costs**")
    st.markdown("A missed fraud becomes a chargeback; a false alarm becomes a customer verification. The alert "
                "threshold weights recall twice as heavily as precision (F2).")
with c3:
    st.markdown("**No leakage**")
    st.markdown("Scaling and resampling are fitted inside each training fold only. The test set is used once, "
                "for reporting, and never for choosing a model or a threshold.")

ui.section("The data")
ui.facts([
    ("Source", "Kaggle <i>Credit Card Fraud Detection</i> (ULB). European cardholders, September 2013."),
    ("Size", "284,807 transactions, <b>283,726</b> after removing 1,081 exact duplicates."),
    ("Features", "<code>Time</code>, <code>Amount</code>, and <code>V1</code>–<code>V28</code>, anonymised PCA components."),
    ("Target", "<code>Class</code>: 473 fraud (0.167%) and 283,253 legitimate."),
    ("Evaluation", f"Stratified 80/20 split. The test set holds <b>{n_test:,}</b> transactions, <b>{n_fraud}</b> of them fraud."),
])

