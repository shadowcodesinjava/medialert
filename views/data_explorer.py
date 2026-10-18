import streamlit as st

from medialert import charts
from medialert.config import DISEASE_KEYS, DISEASES, FEATURE_LABELS, FEATURE_NAMES
from medialert.service import get_cohort
from medialert.ui import page_header, plot

page_header("🗂️ Data Explorer", "Explore the synthetic training cohort behind the models.")

df = get_cohort()
st.info("The cohort is **synthetic**: generated from published risk-factor relationships (age, adiposity, "
        "glycaemia, blood pressure, lipids, smoking, activity, family history) including thresholds and interactions. "
        "It contains no real patient data.", icon="🧬")

cols = st.columns(len(DISEASE_KEYS) + 1)
cols[0].metric("Patients", f"{len(df):,}")
for col, k in zip(cols[1:], DISEASE_KEYS):
    col.metric(f"{DISEASES[k]['icon']} {DISEASES[k]['short']} prevalence", f"{df[k].mean():.1%}")

labels = {k: f"{DISEASES[k]['icon']} {DISEASES[k]['label']}" for k in DISEASE_KEYS}
c1, c2 = st.columns(2)
with c1:
    disease = st.segmented_control("Outcome", DISEASE_KEYS, format_func=labels.get, default=DISEASE_KEYS[0],
                                   key="eda_disease") or DISEASE_KEYS[0]
with c2:
    feat = st.selectbox("Feature", FEATURE_NAMES, index=FEATURE_NAMES.index("age"), format_func=FEATURE_LABELS.get,
                        key="eda_feat")

left, right = st.columns(2)
with left:
    st.markdown(f"##### Distribution of {FEATURE_LABELS[feat].lower()} by outcome")
    plot(charts.outcome_histogram(df, feat, disease, DISEASES[disease]["short"]), key="eda_hist")
with right:
    st.markdown(f"##### {DISEASES[disease]['short']} prevalence across {FEATURE_LABELS[feat].lower()}")
    plot(charts.prevalence_by_band(df, feat, disease), key="eda_band")

st.markdown("##### Correlation matrix")
plot(charts.correlation_heatmap(df, FEATURE_NAMES + DISEASE_KEYS), key="corr")
st.caption("Pearson correlation. Red = positive, blue = negative, gray = no linear relationship.")

st.markdown("##### Summary statistics")
desc = df[FEATURE_NAMES].describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
desc.index = [FEATURE_LABELS[f] for f in desc.index]
st.dataframe(desc.style.format("{:.1f}"))

with st.expander("Raw data"):
    st.dataframe(df, hide_index=True)
    st.download_button("Download cohort (CSV)", df.to_csv(index=False), "medialert_cohort.csv", "text/csv",
                       icon="⬇️")
