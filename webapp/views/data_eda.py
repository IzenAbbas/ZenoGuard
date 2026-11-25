import streamlit as st

from webapp import ui
from webapp.loaders import IMAGES_DIR, image_captions

ui.header(
    "Data & exploratory analysis",
    "Fraud is rare, and it lives in the tails.",
    "283,726 transactions after cleaning, <b>473 of them fraud</b>. Most frauds are statistical outliers, so the "
    "outliers were kept, and the features were transformed to cope with them.")

ui.section("Cleaning", "Four checks from notebook 01. Only exact duplicates were removed.", first=True)
st.markdown(
    "| Check | Finding | Action |\n|---|---|---|\n"
    "| Missing values | None in any column | Nothing to impute |\n"
    "| Duplicates | 1,081 exact duplicate rows, 19 of them fraud | Dropped, so they cannot leak between train and test |\n"
    "| Validity | All numeric; `Class` ∈ {0, 1}; `Time` sorted; 1,808 zero-amount rows | Kept: zero amounts are a known card-testing pattern |\n"
    "| Outliers | 48.6% of rows are an IQR outlier somewhere, including **96.8% of all fraud** | Kept, and handled with a log transform and a robust scaler |"
)

ui.section("What the data shows", "Figures from notebooks 02 and 03. Each caption states what the figure means for the model.")
caps = image_captions()
sections = {
    "Imbalance and amount": ["class_distribution.png", "amount_distribution.png", "amount_by_class_boxplot.png"],
    "Time of day": ["transactions_over_time.png"],
    "Fraud signal": ["correlation_with_class.png", "top_features_kde.png", "top_features_boxplot.png"],
    "Correlation": ["correlation_heatmap.png", "feature_histograms.png"],
    "Scaling": ["scaling_before_after.png"],
}
for tab, files in zip(st.tabs(list(sections)), sections.values()):
    with tab:
        st.write("")
        for f in files:
            ui.figure(IMAGES_DIR / f, caps.get(f), missing_hint="Run the Phase 1 notebooks.")

ui.section("What carried into the model")
c1, c2 = st.columns(2, gap="large")
with c1:
    st.markdown("**One fraud per 599 transactions.** PR-AUC as the primary metric, stratified splits, and "
                "resampling only inside training folds.")
    st.markdown("**Fraud ignores the day/night cycle.** The fraud rate peaks at night, so an `Hour` feature "
                "was added.")
with c2:
    st.markdown("**Amount is heavily skewed** (skew ≈ 17). It is log-transformed, then robust-scaled.")
    st.markdown("**V17, V14, V12 and V10 (low) and V11 and V4 (high)** carry most of the signal. The final "
                "model's SHAP values later confirmed this ranking.")
