"""ZenoGuard presentation app.

    streamlit run app.py

Read-only: it displays the artifacts written by notebooks/phase2/05_model_training.ipynb and
notebooks/phase2/06_evaluation.ipynb, and scores the saved models live on the interactive pages.
"""
import streamlit as st

from webapp import ui

st.set_page_config(page_title="ZenoGuard", page_icon=":material/shield:", layout="wide",
                   initial_sidebar_state="expanded")
ui.inject_css()

V = "webapp/views"
pages = {
    "Background": [
        st.Page(f"{V}/overview.py", title="Overview", icon=":material/space_dashboard:", default=True),
        st.Page(f"{V}/data_eda.py", url_path="data", title="Data", icon=":material/bar_chart:"),
        st.Page(f"{V}/pipeline.py", url_path="pipeline", title="Pipeline", icon=":material/account_tree:"),
    ],
    "Results": [
        st.Page(f"{V}/models.py", url_path="models", title="Model Comparison", icon=":material/leaderboard:"),
        st.Page(f"{V}/errors.py", url_path="errors", title="Error Analysis", icon=":material/troubleshoot:"),
    ],
    "Interactive": [
        st.Page(f"{V}/best_model.py", url_path="threshold-explorer", title="Threshold Explorer",
                icon=":material/tune:"),
        st.Page(f"{V}/score.py", url_path="score", title="Score Transactions", icon=":material/upload_file:"),
    ],
}

ui.logo()
nav = st.navigation(pages)

with st.sidebar:
    st.write("")
    ui.sidebar_team([("Muhammad Ahmed", "23L-0733"), ("Izen Abbas", "23L-0748"),
                     ("Rana Muhammad Abdullah", "23L-0805")])

nav.run()
