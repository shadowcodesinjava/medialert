from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from medialert import charts
from medialert.config import DISEASE_KEYS, DISEASES, FEATURE_LABELS, FEATURE_NAMES, FEATURES
from medialert.report import build_report
from medialert.risk import clinical_flags, healthy_scenario, recommendations, risk_tier
from medialert.service import champion, cohort_baseline, explain_rows, get_cohort, predict
from medialert.ui import flag_html, page_header, plot, risk_card

page_header("🩺 Patient Risk Assessment",
            "Enter a patient's profile to get early-warning risk scores, alerts and an explanation for each.")

PRESETS = {
    "Average adult": {f: s["default"] for f, s in FEATURES.items()},
    "Healthy young adult": dict(age=29, sex=0, bmi=22.0, systolic_bp=112, diastolic_bp=72, glucose=86, hba1c=5.1,
                                total_cholesterol=170, hdl=64, heart_rate=62, smoking=0, physical_activity=6.0,
                                alcohol=2, family_history_diabetes=0, family_history_cvd=0),
    "Metabolic syndrome": dict(age=54, sex=1, bmi=34.5, systolic_bp=142, diastolic_bp=90, glucose=118, hba1c=6.2,
                               total_cholesterol=225, hdl=36, heart_rate=80, smoking=0, physical_activity=0.5,
                               alcohol=6, family_history_diabetes=1, family_history_cvd=0),
    "High cardiovascular risk": dict(age=67, sex=1, bmi=29.0, systolic_bp=165, diastolic_bp=95, glucose=105,
                                     hba1c=5.9, total_cholesterol=260, hdl=34, heart_rate=88, smoking=2,
                                     physical_activity=1.0, alcohol=12, family_history_diabetes=0,
                                     family_history_cvd=1),
    "Random patient from cohort": None,
}


def _cast(f, v):
    return float(v) if isinstance(FEATURES[f]["step"], float) else int(round(float(v)))


def _load_preset():
    name = st.session_state["preset"]
    values = PRESETS[name]
    if values is None:
        values = get_cohort().sample(1).iloc[0][FEATURE_NAMES].to_dict()
    for f in FEATURE_NAMES:
        st.session_state[f"in_{f}"] = _cast(f, values[f])


if "in_age" not in st.session_state:
    st.session_state["preset"] = "Average adult"
    _load_preset()

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
top = st.columns([2, 3])
top[0].selectbox("Load an example patient", list(PRESETS), key="preset", on_change=_load_preset,
                 help="Pre-fills the form. You can then edit any value.")


def num(f):
    s = FEATURES[f]
    unit = f" ({s['unit']})" if s["unit"] else ""
    st.number_input(f"{s['label']}{unit}", min_value=s["min"], max_value=s["max"], step=s["step"],
                    key=f"in_{f}", help=s["help"], format="%.1f" if isinstance(s["step"], float) else "%d")


def choice(f, horizontal=True):
    s = FEATURES[f]
    st.radio(s["label"], list(s["choices"]), format_func=s["choices"].get, key=f"in_{f}", horizontal=horizontal,
             help=s["help"])


c1, c2, c3 = st.columns(3)
with c1.container(border=True):
    st.markdown("**👤 Profile & history**")
    num("age")
    choice("sex")
    choice("smoking")
    choice("family_history_diabetes")
    choice("family_history_cvd")
with c2.container(border=True):
    st.markdown("**💓 Vitals & lifestyle**")
    num("bmi")
    a, b = st.columns(2)
    with a:
        num("systolic_bp")
    with b:
        num("diastolic_bp")
    num("heart_rate")
    num("physical_activity")
    num("alcohol")
with c3.container(border=True):
    st.markdown("**🧪 Laboratory results**")
    num("glucose")
    num("hba1c")
    num("total_cholesterol")
    num("hdl")

patient = pd.Series({f: st.session_state[f"in_{f}"] for f in FEATURE_NAMES})


@st.cache_data(show_spinner=False, max_entries=256)
def assess(values: tuple):
    X = pd.DataFrame([values], columns=FEATURE_NAMES)
    probs = predict(X).iloc[0]
    contrib, bases = {}, {}
    for k in DISEASE_KEYS:
        exp = explain_rows(X, k)
        contrib[k] = pd.Series(exp.values[0], index=FEATURE_NAMES)
        bases[k] = exp.base_value
    return probs, contrib, bases


probs, contrib, bases = assess(tuple(patient.tolist()))
tiers = {k: risk_tier(probs[k]) for k in DISEASE_KEYS}

# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------
st.divider()
st.subheader("Risk summary")
severity = ["good", "warning", "serious", "critical"]
worst = max(DISEASE_KEYS, key=lambda k: (severity.index(tiers[k].role), probs[k]))
wt = tiers[worst]
msg = (f"**{wt.name} alert** — highest risk is **{DISEASES[worst]['label']}** at **{probs[worst]:.1%}** "
       f"({DISEASES[worst]['horizon']}).")
{"critical": st.error, "serious": st.warning, "warning": st.warning, "good": st.success}[wt.role](msg, icon=wt.icon)

cols = st.columns(len(DISEASE_KEYS))
for col, k in zip(cols, DISEASE_KEYS):
    col.markdown(risk_card(k, probs[k], tiers[k], cohort_baseline(k), champion(k)), unsafe_allow_html=True)

flags = clinical_flags(patient)
st.markdown("##### Rule-based clinical flags")
if flags:
    st.markdown("".join(flag_html(f.severity, f.title, f.detail) for f in flags), unsafe_allow_html=True)
else:
    st.caption("✅ No vital-sign or laboratory values outside guideline ranges.")

# ---------------------------------------------------------------------------
# Explanation, what-if, recommendations, report
# ---------------------------------------------------------------------------
st.divider()
tab_why, tab_whatif, tab_recs, tab_report = st.tabs(
    ["🔍 Why this risk? (SHAP)", "🧪 What-if simulator", "💡 Recommendations", "📄 Patient report"])

with tab_why:
    labels = {k: f"{DISEASES[k]['icon']} {DISEASES[k]['short']}" for k in DISEASE_KEYS}
    sel = st.segmented_control("Condition", DISEASE_KEYS, format_func=labels.get, default=worst, key="why_disease")
    sel = sel or worst
    c = contrib[sel]
    left, right = st.columns([3, 2])
    with left:
        plot(charts.shap_waterfall(c.values, patient, bases[sel], top_n=10), key="waterfall")
    with right:
        up = c[c >= 0.001].sort_values(ascending=False)[:4]
        down = c[c <= -0.001].sort_values()[:3]
        st.markdown(f"**How to read this.** The model starts from its average prediction over a reference sample "
                    f"of patients (**{bases[sel]:.1%}**). Each bar shows how much one of this patient's values "
                    f"moved the prediction, ending at **{probs[sel]:.1%}**.")
        if len(up):
            st.markdown("**Raising risk** 🔺  \n" + "  \n".join(
                f"• {FEATURE_LABELS[f]} ({charts.fmt_value(f, patient[f])}): **{v * 100:+.1f} pts**"
                for f, v in up.items()))
        if len(down):
            st.markdown("**Lowering risk** 🔻  \n" + "  \n".join(
                f"• {FEATURE_LABELS[f]} ({charts.fmt_value(f, patient[f])}): **{v * 100:+.1f} pts**"
                for f, v in down.items()))
        st.caption(f"Model: {champion(sel)} · SHAP values in percentage points of predicted probability. "
                   "Red bars increase risk, blue bars decrease it.")
    with st.expander("Table view — all feature contributions"):
        table = pd.DataFrame({
            "Feature": [FEATURE_LABELS[f] for f in FEATURE_NAMES],
            "Patient value": [charts.fmt_value(f, patient[f]) for f in FEATURE_NAMES],
            **{DISEASES[k]["short"]: contrib[k].values for k in DISEASE_KEYS},
        })
        st.dataframe(table, hide_index=True, column_config={
            DISEASES[k]["short"]: st.column_config.NumberColumn(format="percent") for k in DISEASE_KEYS})

with tab_whatif:
    st.markdown("Adjust the **modifiable** risk factors to see how the predicted risks would change.")
    modifiable = [f for f, s in FEATURES.items() if s.get("modifiable")]
    sig = tuple(patient.tolist())
    if st.session_state.get("wi_sig") != sig:
        for f in modifiable:
            st.session_state[f"wi_{f}"] = _cast(f, patient[f])
        st.session_state["wi_sig"] = sig

    def _apply_healthy():
        target = healthy_scenario(patient)
        for f in modifiable:
            st.session_state[f"wi_{f}"] = _cast(f, target[f])

    def _reset():
        for f in modifiable:
            st.session_state[f"wi_{f}"] = _cast(f, patient[f])

    b1, b2, _ = st.columns([1, 1, 3])
    b1.button("Apply healthy targets", on_click=_apply_healthy, type="primary", icon="🎯")
    b2.button("Reset to current", on_click=_reset, icon="↩️")

    cols = st.columns(3)
    for i, f in enumerate(modifiable):
        s = FEATURES[f]
        with cols[i % 3]:
            if "choices" in s:
                st.select_slider(s["label"], options=list(s["choices"]), format_func=s["choices"].get,
                                 key=f"wi_{f}")
            else:
                unit = f" ({s['unit']})" if s["unit"] else ""
                st.slider(f"{s['label']}{unit}", min_value=s["min"], max_value=s["max"], step=s["step"],
                          key=f"wi_{f}")

    scenario = patient.copy()
    for f in modifiable:
        scenario[f] = st.session_state[f"wi_{f}"]
    s_probs = predict(pd.DataFrame([scenario]))
    s_probs = s_probs.iloc[0]
    mcols = st.columns(len(DISEASE_KEYS))
    for col, k in zip(mcols, DISEASE_KEYS):
        delta = s_probs[k] - probs[k]
        col.metric(f"{DISEASES[k]['icon']} {DISEASES[k]['short']}", f"{s_probs[k]:.1%}",
                   delta=f"{delta * 100:+.1f} pts", delta_color="inverse",
                   help=f"Current {probs[k]:.1%} → scenario {s_probs[k]:.1%} ({risk_tier(s_probs[k]).name})")
    plot(charts.scenario_compare({DISEASES[k]["short"]: probs[k] for k in DISEASE_KEYS},
                                 {DISEASES[k]["short"]: s_probs[k] for k in DISEASE_KEYS}), key="scenario")
    st.caption("What-if estimates are model associations, not causal effects — they indicate direction and rough "
               "magnitude, not a guaranteed outcome.")

with tab_recs:
    recs = recommendations(patient, contrib)
    if recs:
        st.markdown("Ranked by how much each modifiable factor is currently adding to this patient's predicted "
                    "risk (sum of positive SHAP contributions across all three conditions).")
        for i, (label, advice) in enumerate(recs, start=1):
            st.markdown(f"**{i}. {label}** — {advice}")
    else:
        st.success("No modifiable factor is materially raising this patient's risk. Maintain current habits and "
                   "routine screening.", icon="✅")
    target = healthy_scenario(patient)
    t_probs = predict(pd.DataFrame([target])).iloc[0]
    gain = {k: probs[k] - t_probs[k] for k in DISEASE_KEYS}
    if any(v > 0.005 for v in gain.values()):
        st.markdown("##### Estimated benefit of reaching every healthy target")
        gcols = st.columns(len(DISEASE_KEYS))
        for col, k in zip(gcols, DISEASE_KEYS):
            col.metric(DISEASES[k]["short"], f"{t_probs[k]:.1%}", delta=f"{-gain[k] * 100:+.1f} pts",
                       delta_color="inverse")
    st.caption("Recommendations are generic lifestyle guidance generated from model explanations. "
               "Always defer to a qualified clinician.")

with tab_report:
    report = build_report(patient, probs, tiers, contrib, bases, flags, recommendations(patient, contrib),
                          {k: champion(k) for k in DISEASE_KEYS})
    st.markdown("Download a self-contained HTML summary of this assessment (opens in any browser, printable "
                "to PDF).")
    st.download_button("Download patient report (HTML)", report,
                       file_name=f"medialert_report_{datetime.now():%Y%m%d_%H%M}.html", mime="text/html",
                       type="primary", icon="📄")
    with st.expander("Preview"):
        st.html(report)
