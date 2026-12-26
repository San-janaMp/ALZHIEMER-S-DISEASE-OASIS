# =============================================================================
# app.py — Entry Point for the Streamlit Dashboard
# =============================================================================
# Local-only dashboard for Alzheimer's Disease progression analysis.
# No external APIs, cloud uploads, or remote services are used.
#
# Run: streamlit run streamlit_app/app.py
# =============================================================================

import sys
from pathlib import Path
import streamlit as st

# Ensure the repository root is importable before loading app modules
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Must run before any other st.* calls
st.set_page_config(
    page_title="AD Prediction Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = {
    "📊 Overview": "streamlit_app.pages.overview",
    "📁 Upload Data": "streamlit_app.pages.upload_data",
    "📈 Patient Progression": "streamlit_app.pages.patient_progression",
    "⚠️ Risk Prediction": "streamlit_app.pages.risk_prediction",
    "📉 Performance": "streamlit_app.pages.performance",
}


def render_sidebar() -> str:
    """Render navigation, disclaimers, and privacy notice in the sidebar."""
    st.sidebar.title("🧠 AD Prediction")
    st.sidebar.divider()

    selected_page = st.sidebar.radio("Navigate", list(PAGES.keys()), index=0)

    st.sidebar.divider()
    st.sidebar.warning(
        "⚠️ **DEMO DATA — NOT A REAL PATIENT OR CLINICAL PREDICTION.**"
    )
    st.sidebar.markdown(
        "*Academic research prototype only; not validated for clinical decisions.*"
    )
    st.sidebar.divider()
    st.sidebar.caption("Local execution only — no data leaves this machine.")
    return selected_page


def main() -> None:
    """Bootstrap navigation and delegate rendering to the active page."""
    selected_page = render_sidebar()
    module_name = PAGES[selected_page]

    module = __import__(module_name, fromlist=["render"])
    module.render()


if __name__ == "__main__":
    main()