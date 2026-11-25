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

# ---- 2. Manual ----------------------------------------------------------------------------------------------
with tab_man:
    if tab_man.open:
        ui.section("Enter one transaction",
                   "Set the amount and the time. The 28 anonymised bank features start at the typical values of legitimate "
                   "transactions, so you can see what Amount and Time alone do.", first=True)
        medians = legit_medians()
        for c in V_COLS:
            ss.setdefault(f"v_{c}", round(float(medians[c]), 4))

        mode = st.radio("How do you want to enter it?", ["Form", "Paste a row of 30 values"], horizontal=True,
                        key="man_mode", label_visibility="collapsed")

        if mode == "Form":
            m1, m2, m3, m4 = st.columns(4, gap="large")
            amount = m1.number_input("Amount", min_value=0.0, max_value=30000.0, value=100.0, step=10.0, key="man_amount")
            day = m2.radio("Day", [1, 2], horizontal=True, key="man_day",
                           help="The dataset covers two days of transactions.")
            hour = m3.slider("Hour of day", 0, 23, 12, key="man_hour")
            minute = m4.slider("Minute", 0, 59, 0, key="man_min")

            def reset_v():
                for c in V_COLS:
                    ss[f"v_{c}"] = round(float(medians[c]), 4)

            with st.expander("Advanced: the 28 anonymised features V1–V28"):
                st.caption("These are anonymised bank features (PCA components of the original card data), so they have no "
                           "real-world meaning. They are pre-filled with the median of legitimate training transactions. "
                           "Fraud tends to show large negative values in V14, V12 and V10 and large positive values in V4 and V11.")
                st.button("Reset to typical values", on_click=reset_v, key="man_reset")
                cols = st.columns(4)
                for i, c in enumerate(V_COLS):
                    cols[i % 4].number_input(c, key=f"v_{c}", step=0.1, format="%.4f")
            try:
                row = scoring.build_manual_row(amount, int(day) - 1, int(hour), int(minute),
                                               {c: ss[f"v_{c}"] for c in V_COLS})
                ok = True
            except Exception as exc:
                st.error(f"Could not build the transaction ({exc}).")
                ok = False
            if ok:
                ui.section("Result")
                render_result(row, "manual entry",
                              outcome="Typical legitimate values are used for V1–V28 unless you change them, so a high score "
                                      "needs unusual values there.")
        else:
            example = ", ".join(["0"] + [f"{medians[c]:.4f}" for c in V_COLS] + ["100"])
            st.caption("Order: Time, V1 … V28, Amount, separated by commas. A header line with the column names is allowed.")

            def fill_example():
                ss["paste_text"] = example

            st.button("Insert an example row", on_click=fill_example, key="paste_example")
            text = st.text_area("Transaction row", key="paste_text", height=110,
                                placeholder="Time, V1, V2, …, V28, Amount")
            if text.strip():
                try:
                    row = scoring.parse_pasted_row(text)
                    ui.section("Result")
                    render_result(row, "pasted row")
                except InputError as exc:
                    st.error(str(exc), icon=":material/error:")
            else:
                st.caption("Paste a row to score it.")

# ---- 3. Real example ----------------------------------------------------------------------------------------
with tab_ex:
    if tab_ex.open:
        X_test, y, scores = test_scores()
        ui.section("Draw a real transaction from the held-out test set",
                   "These transactions were never used in training. Edit the amount or the hour to see a what-if; "
                   "V1–V28 stay as they were.", first=True)
        ss.setdefault("demo_draw", 0)
        ss.setdefault("demo_pool", "fraud")

        def draw(pool: str):
            ss.demo_pool = pool
            ss.demo_draw += 1
            for k in ("demo_amount", "demo_hour"):   # a new transaction resets the what-if controls
                ss.pop(k, None)

        c1, c2, c3, _ = st.columns([1, 1, 1, 1.6])
        c1.button("Random fraud", on_click=draw, args=("fraud",), width="stretch", type="primary", key="ex_fraud")
        c2.button("Random legitimate", on_click=draw, args=("legit",), width="stretch", key="ex_legit")
        c3.button("Hard case", on_click=draw, args=("tricky",), width="stretch", key="ex_hard",
                  help="A fraud the model misses, or a legitimate transaction it flags")

        s = scores[best]
        pools = {"fraud": np.where(y == 1)[0], "legit": np.where(y == 0)[0],
                 "tricky": np.where(((y == 1) & (s < thr)) | ((y == 0) & (s >= thr)))[0]}
        rng = np.random.default_rng(42 + ss.demo_draw)          # reproducible sequence of draws
        pos = int(rng.choice(pools[ss.demo_pool]))
        row = X_test.iloc[[pos]].copy()
        hour0 = int((row.Time.iloc[0] // 3600) % 24)

        amount = ss.get("demo_amount", float(row.Amount.iloc[0]))
        hour = ss.get("demo_hour", hour0)
        row["Amount"] = amount
        row["Time"] = row.Time.iloc[0] - (hour0 - hour) * 3600     # keeps Hour = (Time // 3600) % 24 consistent
        edited = not (np.isclose(amount, X_test.Amount.iloc[pos]) and hour == hour0)

        st.write("")
        render_result(row, f"<code>#{X_test.index[pos]}</code>", actual=None if edited else int(y[pos]),
                      outcome="<b>What-if mode.</b> The actual label belongs to the original, unedited transaction."
                      if edited else None)
        ui.section("What if?", "Change the amount or time of day and the transaction is re-scored instantly.")
        w1, w2, _ = st.columns([1, 1, 1], gap="large")
        w1.number_input("Amount", min_value=0.0, max_value=30000.0, value=float(X_test.Amount.iloc[pos]), step=1.0,
                        key="demo_amount")
        w2.slider("Hour of day", 0, 23, hour0, key="demo_hour")
        with st.expander("All 30 raw inputs for this transaction"):
            st.dataframe(row[INPUT_COLUMNS].T.rename(columns={row.index[0]: "Value"}), width="stretch",
                         column_config={"Value": st.column_config.NumberColumn(format="%.4f")})
