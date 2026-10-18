import streamlit as st

from medialert.config import FEATURES, RISK_TIERS
from medialert.service import get_artifacts
from medialert.ui import DISCLAIMER, page_header

page_header("ℹ️ About & Methodology", "MediAlert: Predictive Healthcare Analytics Using Machine Learning and "
                                      "Explainable AI")

st.markdown("""
### Problem
Chronic conditions such as **type 2 diabetes, cardiovascular disease and stroke** develop silently for years.
Routine data — vitals, basic labs and lifestyle history — already carry strong early-warning signals, but
clinicians rarely have time to combine them into a personalised risk estimate. Black-box predictions are also
hard to trust. MediAlert addresses both: it **predicts** risk and **explains** every prediction.

### Pipeline
1. **Data** — a reproducible synthetic cohort of 12,000 adults with 15 features. Outcomes are simulated from
   published risk-factor directions with non-linear thresholds (e.g. glucose, blood pressure ≥ 140/160 mmHg)
   and interactions (e.g. age × smoking, BMI × family history, sex × age).
2. **Modelling** — for each condition, three models are trained on an 80/20 stratified split:
   Logistic Regression (scaled, interpretable baseline), Random Forest and XGBoost.
3. **Model selection** — 5-fold stratified cross-validation on the training set; the model with the best mean
   ROC-AUC becomes the **champion**. The test set is used only for final reporting.
4. **Thresholding** — each model's decision threshold maximises F1 on out-of-fold predictions.
5. **Risk tiers & alerts** — predicted probabilities map to alert tiers, combined with deterministic
   guideline-style flags for dangerous vital signs and lab values.
6. **Explainable AI** — SHAP values (TreeExplainer for tree models, permutation explainer for logistic
   regression), all in probability units, power local waterfalls, global importance, beeswarm and dependence plots.
7. **Actionability** — recommendations rank the modifiable factors currently adding the most risk, and a what-if
   simulator re-scores the patient under changed values.
""")

st.markdown("### Alert tiers")
lo = 0.0
lines = []
for upper, name, _, icon in RISK_TIERS:
    lines.append(f"- {icon} **{name}** — predicted risk {lo:.0%} to {min(upper, 1):.0%}")
    lo = upper
st.markdown("\n".join(lines))

st.markdown("### Features")
st.markdown("\n".join(f"- **{s['label']}**{' (' + s['unit'] + ')' if s['unit'] else ''} — {s['help']}"
                      for s in FEATURES.values()))

art = get_artifacts()
st.markdown(f"""
### Technology
Python · Streamlit · scikit-learn {art['versions']['scikit-learn']} · XGBoost {art['versions']['xgboost']} ·
SHAP {art['versions']['shap']} · Plotly · pandas · NumPy

### Limitations
- Trained on synthetic data; performance on real populations would need external validation.
- Associations are not causal: what-if results show model behaviour, not guaranteed clinical outcomes.
- Risk tiers are illustrative, not clinically validated cut-offs.
""")
st.warning(DISCLAIMER, icon="⚕️")
