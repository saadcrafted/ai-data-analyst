import os
import tempfile

import streamlit as st
import streamlit.components.v1 as components

from pipeline import run_pipeline

st.set_page_config(page_title="AI Data Analyst", layout="wide")
st.title("AI Data Analyst")
st.write("Upload a CSV or Excel file and get a clear analysis report, whatever the columns are.")
st.caption(
    "Privacy: the AI sees only a statistical summary (column types, ranges, most common "
    "category values), never your full rows. All numbers are calculated by code and "
    "checked against the text."
)

uploaded = st.file_uploader("Choose a file", type=["csv", "xlsx", "xls"])

if uploaded is not None and st.button("Analyze", type="primary"):
    suffix = os.path.splitext(uploaded.name)[1].lower()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "upload" + suffix)
        with open(path, "wb") as f:
            f.write(uploaded.getbuffer())
        with st.spinner("Analyzing your data..."):
            try:
                out = run_pipeline(
                    path, output_dir=os.path.join(tmp, "out"), title=uploaded.name
                )
                st.session_state["result"] = {
                    "html": out["html"],
                    "plan_mode": out["plan_mode"],
                    "report_mode": out["report_mode"],
                }
            except Exception as e:
                st.session_state.pop("result", None)
                st.error(f"Could not analyze this file: {e}")

result = st.session_state.get("result")
if result:
    if result["plan_mode"] == "fallback" or result["report_mode"] == "fallback":
        st.warning("The AI step was unavailable, so a standard analysis was used instead.")
    st.download_button(
        "Download report (HTML)",
        data=result["html"],
        file_name="analysis_report.html",
        mime="text/html",
    )
    components.html(result["html"], height=900, scrolling=True)
st.caption("Developed by SaadCrafted · © 2026 Saad")
