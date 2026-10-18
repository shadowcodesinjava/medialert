import pandas as pd
import streamlit as st

from medialert import charts
from medialert.config import DISEASE_KEYS, DISEASES, FEATURE_LABELS, FEATURE_NAMES, MODEL_NAMES
from medialert.explain import global_importance
from medialert.service import champion, global_shap
from medialert.ui import page_header, plot

page_header("🔍 Explainability (SHAP)",
            "Which factors drive each model — globally across patients, and how each factor's effect changes with "
            "its value.")

with st.expander("What are SHAP values?", icon="💡"):
    st.markdown(
        "**SHAP** (SHapley Additive exPlanations) comes from cooperative game theory. For each prediction it "
        "splits the difference between the patient's predicted risk and the cohort-average risk fairly among the "
        "input features, so that the contributions **add up exactly** to the prediction.\n\n"
        "- A SHAP value of **+5%** means that feature raised this patient's predicted risk by 5 percentage points.\n"
        "- Averaging the absolute SHAP values over many patients gives a **global importance** ranking.\n"
        "- Plotting SHAP against the feature value reveals **non-linear effects and thresholds** the model learned.\n\n"
        "Tree models (Random Forest, XGBoost) use the exact *interventional TreeExplainer*; Logistic Regression uses "
        "the model-agnostic *permutation explainer*. Both report values in probability units.")

labels = {k: f"{DISEASES[k]['icon']} {DISEASES[k]['label']}" for k in DISEASE_KEYS}
c1, c2 = st.columns([3, 2])
with c1:
    disease = st.segmented_control("Condition", DISEASE_KEYS, format_func=labels.get, default=DISEASE_KEYS[0],
                                   key="xai_disease") or DISEASE_KEYS[0]
with c2:
    champ = champion(disease)
    model_name = st.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(champ),
                              format_func=lambda n: f"{n} 🏆" if n == champ else n, key=f"xai_model_{disease}")

values, X, base = global_shap(disease, model_name)
imp = global_importance(values, FEATURE_NAMES)
st.caption(f"Explaining {len(X)} held-out test patients · cohort baseline risk {base:.1%}.")

left, right = st.columns(2)
with left:
    st.markdown("##### Global feature importance")
    plot(charts.importance_bar(imp), key="imp")
with right:
    st.markdown("##### SHAP summary (beeswarm)")
    plot(charts.beeswarm(values, X, list(imp.index), top_n=10), key="bees")
    st.caption("Each dot is one patient. Position = effect on risk; colour = the feature's value (light = low, "
               "dark = high).")

st.markdown("##### Dependence plot")
feat = st.selectbox("Feature", list(imp.index), format_func=FEATURE_LABELS.get, key="dep_feat")
plot(charts.dependence(values, X, feat), key="dep")
st.caption("How the model's use of one feature varies across its range. Vertical spread at the same value reflects "
           "interactions with other features.")

st.markdown("##### Top drivers across conditions")
rank = {}
for k in DISEASE_KEYS:
    v, Xk, _ = global_shap(k, champion(k))
    rank[f"{DISEASES[k]['short']} ({champion(k)})"] = global_importance(v, FEATURE_NAMES)
ranked = pd.DataFrame(rank)
ranked.index = [FEATURE_LABELS[f] for f in ranked.index]
ranked = ranked.sort_values(ranked.columns[0], ascending=False)
st.dataframe(ranked, column_config={c: st.column_config.ProgressColumn(c, format="percent", min_value=0.0,
                                                                       max_value=float(ranked.max().max()))
                                    for c in ranked.columns})
st.caption("Mean |SHAP| for each champion model — the average number of percentage points each feature moves "
           "a patient's predicted risk.")
