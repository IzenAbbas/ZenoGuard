import streamlit as st

from webapp import ui
from webapp.loaders import cv_results

cv = cv_results()

ui.header(
    "Modelling pipeline",
    "One pipeline, fitted only on what it is allowed to see.",
    "Every model is a single <b>imblearn Pipeline</b>. The same object runs in cross-validation, on the test set, "
    "and on this app's live scoring page, so there is exactly one definition of every transformation.")

ui.steps([
    ("Raw transaction", "Time, Amount and V1–V28, exactly as recorded."),
    ("Feature engineering", "Hour = (Time ÷ 3600) mod 24. Amount becomes log(1 + Amount)."),
    ("Robust scaling", "Median and IQR scaling for Time, Hour and Amount_log. V1–V28 pass through."),
    ("SMOTE", "Synthetic frauds, logistic-regression variant only. Applied when fitting, never when predicting.",
     "optional"),
    ("Classifier", "Logistic regression, Random Forest, XGBoost or LightGBM."),
    ("Alert threshold", "F2-optimal cut-off from out-of-fold training predictions. Above it, flag as fraud.",
     "accent"),
])
st.caption("Steps 2–5 are fitted inside every cross-validation fold. The outlined step applies to one model only.")

c1, c2 = st.columns(2, gap="large")
with c1:
    ui.section("Leakage control", first=True)
    st.markdown(
        "- The **stratified 80/20 split** (seed 42) happens before anything is fitted. It is the same test set "
        "used in Phase 1.\n"
        "- The scaler and SMOTE are **refitted inside every cross-validation training fold**. Validation and test "
        "rows are never seen while fitting.\n"
        "- SMOTE creates synthetic frauds only when fitting. It is skipped at prediction time.\n"
        "- The alert threshold is chosen on **out-of-fold training predictions**. The test set is used only to report.")
with c2:
    ui.section("Why these metrics", first=True)
    st.markdown(
        "- **PR-AUC** is the primary metric. It only rewards ranking frauds above legitimate traffic; its no-skill "
        "level is the fraud rate, 0.0017.\n"
        "- **ROC-AUC** is reported, but every reasonable model scores about 0.97 here, so it barely separates them.\n"
        "- **Recall, precision, F2 and MCC** are measured at the alert threshold. F2 weights recall twice as heavily, "
        "because a missed fraud costs more than a false alarm.\n"
        "- **Accuracy** is not used. The do-nothing baseline scores 99.83%.")

ui.section("Training procedure")
st.markdown(
    f"1. **Screen.** {cv['n_splits']}-fold stratified cross-validation of every candidate with default settings.\n"
    "2. **Tune.** `RandomizedSearchCV` (20 draws, scored on PR-AUC) on the two strongest non-baseline families. "
    "Tuned settings are kept only if they also win in 5-fold cross-validation.\n"
    "3. **Select.** Refit on the full training set and choose the model with the best cross-validated PR-AUC, "
    "before the test set is touched.")
st.code("notebooks/phase2/04_data_and_features.ipynb  # clean, split, features\n"
        "notebooks/phase2/05_model_training.ipynb     # cross-validation, tuning, refit  →  models/\n"
        "notebooks/phase2/06_evaluation.ipynb         # test metrics, figures, report    →  reports/\n"
        "notebooks/phase2/07_conclusion.ipynb         # what it all means", language="bash")
