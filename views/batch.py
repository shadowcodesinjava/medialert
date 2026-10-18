import pandas as pd
import streamlit as st

from medialert import charts
from medialert.config import DISEASE_KEYS, DISEASES, FEATURE_NAMES, RISK_TIERS
from medialert.risk import clinical_flags
from medialert.service import explain_rows, get_sample_batch, predict, tiers_for, validate_batch
from medialert.ui import page_header, plot

page_header("📋 Batch Screening",
            "Score a whole patient list at once and surface the people who need attention first.")

template = get_sample_batch().head(3)
c1, c2 = st.columns([3, 2])
with c1:
    upload = st.file_uploader("Upload patient CSV", type=["csv"],
                              help="One row per patient. Required columns: " + ", ".join(FEATURE_NAMES))
with c2:
    st.markdown("**Need a starting point?**")
    st.download_button("Download CSV template", template.to_csv(index=False), "medialert_template.csv",
                       "text/csv", icon="⬇️")
    st.caption("Codes: sex 0 = female, 1 = male · smoking 0 = never, 1 = former, 2 = current · "
               "family history 0 = no, 1 = yes.")

if upload is not None:
    try:
        raw = pd.read_csv(upload)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read that file as CSV: {exc}")
        st.stop()
    source = f"uploaded file **{upload.name}**"
else:
    raw = get_sample_batch()
    source = "the built-in **sample batch** of 40 synthetic patients (upload a CSV to score your own)"

df, problems = validate_batch(raw)
for p in problems:
    st.warning(p, icon="⚠️")
if df is None or df.empty:
    st.stop()

probs = predict(df)
tiers = tiers_for(probs)
order = [t[1] for t in RISK_TIERS]
results = df[["patient_id"]].copy()
for k in DISEASE_KEYS:
    results[f"{k}_risk"] = probs[k]
    results[f"{k}_tier"] = tiers[k]
results["max_risk"] = probs.max(axis=1)
results["highest_tier"] = tiers.apply(lambda r: max(r, key=order.index), axis=1)
results["flags"] = [len(clinical_flags(row)) for _, row in df[FEATURE_NAMES].iterrows()]
results = results.sort_values("max_risk", ascending=False).reset_index(drop=True)

st.markdown(f"Scored {len(df):,} patients from {source}.")
n_crit = int((results["highest_tier"] == "Critical").sum())
n_high = int((results["highest_tier"] == "High").sum())
m1, m2, m3, m4 = st.columns(4)
m1.metric("Patients screened", f"{len(results):,}")
m2.metric("🚨 Critical alerts", n_crit)
m3.metric("🔶 High-risk alerts", n_high)
m4.metric("Patients with clinical flags", int((results["flags"] > 0).sum()))

left, right = st.columns([3, 2])
with left:
    st.markdown("##### Alert tiers by condition")
    plot(charts.tier_distribution(tiers, {k: DISEASES[k]["short"] for k in DISEASE_KEYS}), key="tiers")
with right:
    st.markdown("##### Tier thresholds")
    lo = 0.0
    rows = []
    for upper, name, _, icon in RISK_TIERS:
        rows.append({"Tier": f"{icon} {name}", "Predicted risk": f"{lo:.0%} – {min(upper, 1):.0%}"})
        lo = upper
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("A patient's overall tier is the most severe tier across the three conditions.")

st.markdown("##### Prioritised patient list")
show = st.multiselect("Show overall tiers", order[::-1], default=order[::-1])
view = results[results["highest_tier"].isin(show)]
col_cfg = {"patient_id": st.column_config.TextColumn("Patient"),
           "max_risk": None,
           "highest_tier": st.column_config.TextColumn("Overall tier"),
           "flags": st.column_config.NumberColumn("Clinical flags", help="Rule-based guideline flags")}
for k in DISEASE_KEYS:
    col_cfg[f"{k}_risk"] = st.column_config.ProgressColumn(f"{DISEASES[k]['short']} risk", format="percent",
                                                           min_value=0.0, max_value=1.0)
    col_cfg[f"{k}_tier"] = st.column_config.TextColumn(f"{DISEASES[k]['short']} tier")
event = st.dataframe(view, hide_index=True, column_config=col_cfg, on_select="rerun", selection_mode="single-row",
                     key="batch_table")
st.download_button("Download results (CSV)", results.merge(df, on="patient_id").to_csv(index=False),
                   "medialert_screening_results.csv", "text/csv", type="primary", icon="⬇️")

st.markdown("##### Explain a patient")
selected = event.selection.rows if event and event.selection else []
default_id = view.iloc[selected[0]]["patient_id"] if selected else results.iloc[0]["patient_id"]
ids = results["patient_id"].tolist()
pid = st.selectbox("Patient (or click a row above)", ids, index=ids.index(default_id))
row = df[df["patient_id"] == pid].iloc[[0]]
cols = st.columns(len(DISEASE_KEYS))
for col, k in zip(cols, DISEASE_KEYS):
    exp = explain_rows(row, k)
    with col:
        p = probs.loc[row.index[0], k]
        st.markdown(f"**{DISEASES[k]['icon']} {DISEASES[k]['short']}: {p:.1%}** · "
                    f"{tiers.loc[row.index[0], k]}")
        plot(charts.contribution_bars(pd.Series(exp.values[0], index=FEATURE_NAMES), top_n=6), key=f"bx_{k}")
