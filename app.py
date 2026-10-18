"""MediAlert — Predictive Healthcare Analytics Using Machine Learning and Explainable AI.

Launch locally with:  streamlit run app.py
"""
import streamlit as st

from medialert.service import get_artifacts
from medialert.ui import DISCLAIMER, inject_css

st.set_page_config(page_title="MediAlert · Predictive Healthcare Analytics", page_icon="🩺", layout="wide",
                   initial_sidebar_state="expanded")
inject_css()

pages = {
    "MediAlert": [
        st.Page("views/overview.py", title="Overview", icon="🏠", default=True),
        st.Page("views/assess.py", title="Patient Risk Assessment", icon="🩺"),
        st.Page("views/batch.py", title="Batch Screening", icon="📋"),
    ],
    "Analytics & XAI": [
        st.Page("views/performance.py", title="Model Performance", icon="📊"),
        st.Page("views/explainability.py", title="Explainability (SHAP)", icon="🔍"),
        st.Page("views/data_explorer.py", title="Data Explorer", icon="🗂️"),
    ],
    "Project": [
        st.Page("views/about.py", title="About & Methodology", icon="ℹ️"),
    ],
}
nav = st.navigation(pages)

with st.sidebar:
    art = get_artifacts()
    st.caption(f"Models trained {art['trained_at'][:10]} · scikit-learn {art['versions']['scikit-learn']} · "
               f"XGBoost {art['versions']['xgboost']} · SHAP {art['versions']['shap']}")
    st.caption("⚕️ " + DISCLAIMER)

nav.run()
