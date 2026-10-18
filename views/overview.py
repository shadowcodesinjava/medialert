import streamlit as st

from medialert.config import DISEASE_KEYS, DISEASES, FEATURES
from medialert.service import get_cohort, get_metrics
from medialert.ui import DISCLAIMER, step_card

metrics = get_metrics()
cohort = get_cohort()

st.markdown('<div class="ma-hero"><h1>🩺 MediAlert</h1>'
            '<p>Predictive healthcare analytics with machine learning and explainable AI — early-warning risk '
            'scores for chronic disease, with a transparent reason behind every alert.</p></div>',
            unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Patients in training cohort", f"{len(cohort):,}")
c2.metric("Conditions monitored", len(DISEASES))
c3.metric("Clinical features per patient", len(FEATURES))
c4.metric("Models compared per condition", 3, help="Logistic Regression, Random Forest, XGBoost")

st.subheader("Champion model per condition")
cols = st.columns(len(DISEASE_KEYS))
for col, key in zip(cols, DISEASE_KEYS):
    d = metrics["diseases"][key]
    m = d["models"][d["champion"]]
    with col.container(border=True):
        st.markdown(f"**{DISEASES[key]['icon']} {DISEASES[key]['label']}**  \n"
                    f"<span style='opacity:.65;font-size:.85rem'>{DISEASES[key]['horizon']} · "
                    f"prevalence {d['prevalence']:.1%}</span>", unsafe_allow_html=True)
        a, b, c = st.columns(3)
        a.metric("ROC-AUC", f"{m['roc_auc']:.3f}")
        b.metric("Sensitivity", f"{m['recall']:.0%}")
        c.metric("Specificity", f"{m['specificity']:.0%}")
        st.caption(f"Champion: **{d['champion']}** (best 5-fold CV AUC {m['cv_auc_mean']:.3f} ± {m['cv_auc_std']:.3f})")

st.subheader("How MediAlert works")
steps = [
    ("Patient data", "Demographics, vitals, labs and lifestyle factors — 15 routinely collected features."),
    ("ML risk models", "Logistic Regression, Random Forest and XGBoost trained per condition; the best "
                       "cross-validated model is promoted to champion."),
    ("Risk scoring", "Calibrated probabilities are mapped to Low / Moderate / High / Critical alert tiers, "
                     "alongside rule-based vital-sign flags."),
    ("Explainable AI", "SHAP values show exactly which factors pushed each patient's risk up or down."),
    ("Action", "Personalised recommendations and a what-if simulator quantify the benefit of change."),
]
cols = st.columns(len(steps))
for i, (col, (title, desc)) in enumerate(zip(cols, steps), start=1):
    col.markdown(step_card(i, title, desc), unsafe_allow_html=True)

st.subheader("Get started")
a, b, c = st.columns(3)
with a.container(border=True):
    st.markdown("**🩺 Assess a patient**  \nEnter vitals and labs to get three risk scores, alerts and a SHAP "
                "explanation for each.")
    st.page_link("views/assess.py", label="Open risk assessment", icon="➡️")
with b.container(border=True):
    st.markdown("**📋 Screen a population**  \nUpload a CSV of patients and get a ranked alert list you can "
                "download.")
    st.page_link("views/batch.py", label="Open batch screening", icon="➡️")
with c.container(border=True):
    st.markdown("**🔍 Inspect the models**  \nCompare ROC, precision-recall and calibration, and see global "
                "SHAP drivers.")
    st.page_link("views/explainability.py", label="Open explainability", icon="➡️")

st.info(DISCLAIMER, icon="⚕️")
