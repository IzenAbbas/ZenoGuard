import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from zenoguard_core import INPUT_COLUMNS, LABELS, TARGET, V_COLS
from webapp import scoring, ui
from webapp.loaders import (SAMPLE_CSV, best_model_name, bundle, legit_medians, shap_explainer, test_scores,
                            transformed)
from webapp.scoring import InputError

best = best_model_name()
b = bundle(best)
pipe, thr = b["pipeline"], float(b["threshold"])
t = ui.tokens()
ss = st.session_state

ui.header(
    "Score transactions",
    "Score transactions, and see why.",
    f"<b>{LABELS[best]}</b> scores each transaction as a fraud probability and flags it when the score reaches the "
    f"alert threshold ({thr:.3f}). SHAP then shows which features moved the score.")
ui.note("Why is file upload the main input?",
        "In a real bank these features come from the card system automatically, not from a person typing; that's why "
        "<b>CSV upload is the main input</b>. The dataset's 28 features V1–V28 are anonymised PCA components, so they have "
        "no real-world meaning a person could type in. The other two tabs let you try a single transaction by hand, or "
        "explore real examples from the held-out test set.")
st.write("")


# --------------------------------------------------------------------------------------------- shared pieces
def shap_chart(row: pd.DataFrame):
    """Horizontal bar chart of the eight largest SHAP contributions for a one-row frame."""
    Xt = transformed(best, row)
    sv = shap_explainer(best).shap_values(Xt)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    raw = {c: row[c].iloc[0] for c in row.columns}
    raw.update({"Hour": int((row.Time.iloc[0] // 3600) % 24), "Amount_log": row.Amount.iloc[0]})
    top = scoring.top_contributions(sv[0], list(Xt.columns), raw)
    chart = alt.Chart(top).mark_bar(cornerRadius=4).encode(
        x=alt.X("shap:Q", title="Contribution to the fraud score (log-odds)", axis=alt.Axis(tickCount=6)),
        y=alt.Y("label:N", sort=None, title=None,
                axis=alt.Axis(labelLimit=240, labelFontSize=13, labelColor=t["text"], ticks=False,
                              labelOverlap=False, labelPadding=10)),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["Towards fraud", "Towards legitimate"],
                                                       range=[t["fraud"], t["legit"]])),
        tooltip=["label:N", alt.Tooltip("shap:Q", title="SHAP", format="+.3f"), "direction:N"])
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=t["hairline_strong"]).encode(x="x:Q")
    return (chart + zero).properties(height=alt.Step(34))


def render_result(row: pd.DataFrame, title: str, actual: int | None = None, outcome: str | None = None) -> None:
    """Score one transaction (a one-row frame with INPUT_COLUMNS) and show decision, score bar and SHAP."""
    p = float(pipe.predict_proba(row[INPUT_COLUMNS])[:, 1][0])
    flag = p >= thr
    left, right = st.columns([1, 1.35], gap="large")
    with left:
        ui.facts([("Transaction", title),
                  ("Amount", f"{row.Amount.iloc[0]:,.2f}"),
                  ("Time of day", f"{int((row.Time.iloc[0] // 3600) % 24):02d}:00")])
        ui.score_bar(p, thr)
        verdict = ('<div class="zg-verdict">'
                   f'<span class="k">Decision</span><span>'
                   f'{ui.pill("Flag as fraud", "fraud") if flag else ui.pill("Approve", "legit")}</span>')
        if actual is not None:
            verdict += (f'<span class="k">Actual</span><span>'
                        f'{ui.pill("Fraud", "fraud") if actual == 1 else ui.pill("Legitimate", "legit")}</span>')
        st.html(verdict + "</div>")
        if outcome is None and actual is not None:
            if flag == (actual == 1):
                outcome = "<b>Correct.</b> The model's decision matches the actual label."
            elif actual == 1:
                outcome = "<b>Missed fraud.</b> A false negative: on its key features it looks like legitimate traffic."
            else:
                outcome = "<b>False alarm.</b> A legitimate transaction that looks like fraud on its key features."
        if outcome:
            st.html(f'<p class="zg-outcome">{outcome}</p>')
    with right:
        st.html('<div class="zg-section first"><h2>Why this score</h2>'
                "<p>The eight largest SHAP contributions, in log-odds. Values shown are the raw inputs.</p></div>")
        try:
            ui.show_chart(shap_chart(row))
        except Exception as exc:   # SHAP is optional
            st.caption(f"SHAP explanation unavailable ({type(exc).__name__}).")


def download_sample_button(key: str) -> None:
    if SAMPLE_CSV.exists():
        st.download_button("Download sample CSV", SAMPLE_CSV.read_bytes(), file_name="sample_transactions.csv",
                           mime="text/csv", icon=":material/download:", key=key,
                           help="30 test-set transactions with their true Class, including missed frauds")
    else:
        st.caption("The sample file is generated by `notebooks/phase2/06_evaluation.ipynb`.")


@st.cache_data(show_spinner="Scoring the file…")
def score_upload(data: bytes) -> pd.DataFrame:
    clean = scoring.validate_upload(scoring.read_csv_bytes(data))
    return scoring.score_frame(bundle(best_model_name())["pipeline"], thr, clean)


# --------------------------------------------------------------------------------------------- the three modes
tab_up, tab_man, tab_ex = st.tabs(["Upload a CSV", "Enter manually", "Try a real example"],
                                  key="score_tabs", on_change="rerun")

# ---- 1. Upload ----------------------------------------------------------------------------------------------
with tab_up:
    if tab_up.open:
        ui.section("Upload a file of transactions",
                   f"One row per transaction, up to {scoring.MAX_ROWS:,} rows. Required columns: "
                   "<code>Time</code>, <code>V1</code> … <code>V28</code>, <code>Amount</code>. "
                   "<code>Class</code> (0 or 1) is optional; if present, each decision is checked against it.",
                   first=True)
        c_up, c_dl = st.columns([3, 1], gap="large", vertical_alignment="bottom")
        up = c_up.file_uploader("CSV file", type=["csv"], key="score_upload", label_visibility="collapsed")
        with c_dl:
            download_sample_button("dl_sample_up")

        if up is None:
            st.caption("No file yet. Try **Download sample CSV**, then upload it here.")
        else:
            try:
                scored = score_upload(up.getvalue())
            except InputError as exc:
                st.error(str(exc), icon=":material/error:")
                scored = None
            except Exception as exc:   # anything unexpected is still shown as a clear message, not a stack trace
                st.error(f"Could not process this file ({type(exc).__name__}: {exc}).", icon=":material/error:")
                scored = None

            if scored is not None:
                s = scoring.summarise(scored)
                items = [("Transactions", f"{s['rows']:,}"),
                         ("Flagged as fraud", f"{s['flagged']:,}", f"{100 * s['flagged'] / s['rows']:.1f}% of rows", "fraud"),
                         ("Approved", f"{s['approved']:,}", None, "legit")]
                if "frauds" in s:
                    items += [("Frauds caught", f"{s['caught']} <small>of {s['frauds']}</small>"),
                              ("False alarms", f"{s['false_alarms']}")]
                ui.stats(items)

                view = pd.DataFrame({"Row": np.arange(1, len(scored) + 1),
                                     "Fraud probability": scored.fraud_probability,
                                     "Decision": scored.decision})
                if "check" in scored.columns:
                    view["Actual"] = np.where(scored[TARGET] == 1, "Fraud", "Legitimate")
                    view["Check"] = scored.check
                view["Amount"] = scored.Amount
                view["Hour"] = ((scored.Time // 3600) % 24).astype(int)

                ui.section("Results", "Click a row to see why it was scored that way. The highest-scoring row is shown first.")
                event = st.dataframe(
                    view, hide_index=True, width="stretch", height=min(35 * len(view) + 40, 420),
                    on_select="rerun", selection_mode="single-row", key="score_table",
                    column_config={"Fraud probability": st.column_config.ProgressColumn(
                        min_value=0.0, max_value=1.0, format="%.4f"),
                        "Amount": st.column_config.NumberColumn(format="%.2f")})
                picked = event.selection.rows
                pos = int(picked[0]) if picked else int(scored.fraud_probability.to_numpy().argmax())

                st.download_button("Download results as CSV", scored.to_csv(index=False).encode(),
                                   file_name="zenoguard_results.csv", mime="text/csv",
                                   icon=":material/download:", key="dl_results")

                ui.section(f"Row {pos + 1}", "Selected transaction." if picked else
                           "Showing the highest-scoring transaction. Click any row above to change it.")
                actual = int(scored[TARGET].iloc[pos]) if TARGET in scored.columns else None
                render_result(scored.iloc[[pos]][INPUT_COLUMNS], f"row {pos + 1} of {len(scored):,}", actual)

