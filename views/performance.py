import pandas as pd
import streamlit as st

from medialert import charts
from medialert.config import DISEASE_KEYS, DISEASES, MODEL_NAMES
from medialert.service import get_metrics
from medialert.ui import page_header, plot

page_header("📊 Model Performance",
            "Held-out test-set evaluation of every model, for every condition.")

metrics = get_metrics()
labels = {k: f"{DISEASES[k]['icon']} {DISEASES[k]['label']}" for k in DISEASE_KEYS}
disease = st.segmented_control("Condition", DISEASE_KEYS, format_func=labels.get, default=DISEASE_KEYS[0],
                               key="perf_disease") or DISEASE_KEYS[0]
d = metrics["diseases"][disease]
models = d["models"]
champ = d["champion"]

st.caption(f"Training set {d['n_train']:,} patients · test set {d['n_test']:,} patients · "
           f"prevalence {d['prevalence']:.1%}. Classification threshold per model chosen to maximise F1 on "
           f"out-of-fold training predictions (never on the test set).")

rows = []
for name in MODEL_NAMES:
    m = models[name]
    rows.append({"Model": ("🏆 " if name == champ else "") + name,
                 "CV ROC-AUC": f"{m['cv_auc_mean']:.3f} ± {m['cv_auc_std']:.3f}",
                 "Test ROC-AUC": m["roc_auc"], "PR-AUC": m["pr_auc"], "Brier": m["brier"],
                 "Threshold": m["threshold"], "Accuracy": m["accuracy"], "Sensitivity": m["recall"],
                 "Specificity": m["specificity"], "Precision": m["precision"], "F1": m["f1"]})
table = pd.DataFrame(rows)
st.dataframe(table, hide_index=True, column_config={
    **{c: st.column_config.NumberColumn(format="%.3f") for c in ["Test ROC-AUC", "PR-AUC", "Brier", "Threshold", "F1"]},
    **{c: st.column_config.NumberColumn(format="percent") for c in ["Accuracy", "Sensitivity", "Specificity",
                                                                       "Precision"]},
})
st.caption("🏆 = champion model used for live predictions (highest mean 5-fold cross-validated ROC-AUC). "
           "Brier score: lower is better.")

t1, t2, t3 = st.tabs(["ROC curve", "Precision–recall", "Calibration"])
with t1:
    plot(charts.roc_curves(models), key="roc")
    st.caption("ROC-AUC is the probability the model ranks a random patient who develops the condition above one "
               "who does not.")
with t2:
    plot(charts.pr_curves(models, d["prevalence"]), key="pr")
    st.caption("With imbalanced outcomes, precision–recall is the more demanding view: the gray line is what "
               "random guessing would achieve.")
with t3:
    plot(charts.calibration_plot(models), key="cal")
    st.caption("A well-calibrated model's predicted risks match observed event rates — essential when the "
               "probability itself drives an alert tier.")

st.markdown("##### Confusion matrix")
cm_model = st.radio("Model", MODEL_NAMES, index=MODEL_NAMES.index(champ), horizontal=True, key="cm_model")
m = models[cm_model]
left, right = st.columns([3, 2])
with left:
    plot(charts.confusion_heatmap(m["confusion"]), key="cm")
with right:
    (tn, fp), (fn, tp) = m["confusion"]
    st.metric("Sensitivity (recall)", f"{m['recall']:.1%}", help="Share of true cases the model flags.")
    st.metric("Specificity", f"{m['specificity']:.1%}", help="Share of non-cases correctly left un-flagged.")
    st.metric("Positive predictive value", f"{m['precision']:.1%}", help="Share of flagged patients who are true cases.")
    st.caption(f"At threshold {m['threshold']:.3f}: {tp} cases caught, {fn} missed, {fp} false alarms.")
