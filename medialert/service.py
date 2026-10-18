"""Cached access to models, metrics and data for the Streamlit pages."""
from __future__ import annotations

import json
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st
import xgboost

from .config import ARTIFACT_PATH, DISEASE_KEYS, FEATURE_NAMES, FEATURES, METRICS_PATH, SAMPLE_BATCH_PATH
from .data import load_cohort, save_datasets
from .explain import LocalExplanation, build_explainer, explain
from .risk import risk_tier


def _artifacts_usable(art: dict | None) -> bool:
    if not art:
        return False
    v = art.get("versions", {})
    return v.get("scikit-learn") == sklearn.__version__ and v.get("xgboost") == xgboost.__version__


@st.cache_resource(show_spinner="Loading MediAlert models…")
def get_artifacts() -> dict:
    art = None
    if ARTIFACT_PATH.exists():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                art = joblib.load(ARTIFACT_PATH)
        except Exception:
            art = None
    if not _artifacts_usable(art) or not METRICS_PATH.exists():
        # Library versions differ from the ones the models were saved with: retrain in place.
        from .train import train_all
        with st.spinner("First run on this server — training models (about a minute)…"):
            art, _ = train_all(verbose=False)
    return art


@st.cache_data(show_spinner=False)
def get_metrics() -> dict:
    get_artifacts()
    return json.loads(METRICS_PATH.read_text())


@st.cache_data(show_spinner=False)
def get_cohort() -> pd.DataFrame:
    return load_cohort()


@st.cache_data(show_spinner=False)
def get_sample_batch() -> pd.DataFrame:
    if not SAMPLE_BATCH_PATH.exists():
        save_datasets()
    return pd.read_csv(SAMPLE_BATCH_PATH)


def champion(disease: str) -> str:
    return get_artifacts()["diseases"][disease]["champion"]


def get_model(disease: str, model_name: str | None = None):
    d = get_artifacts()["diseases"][disease]
    return d["models"][model_name or d["champion"]]


@st.cache_resource(show_spinner=False)
def get_explainer(disease: str, model_name: str):
    d = get_artifacts()["diseases"][disease]
    return build_explainer(d["models"][model_name], d["background"])


def predict(X: pd.DataFrame) -> pd.DataFrame:
    """Champion-model risk probabilities for every condition."""
    X = X[FEATURE_NAMES]
    return pd.DataFrame({k: get_model(k).predict_proba(X)[:, 1] for k in DISEASE_KEYS}, index=X.index)


def explain_rows(X: pd.DataFrame, disease: str, model_name: str | None = None) -> LocalExplanation:
    name = model_name or champion(disease)
    return explain(get_explainer(disease, name), X[FEATURE_NAMES])


@st.cache_data(show_spinner="Computing SHAP values for the test sample…")
def global_shap(disease: str, model_name: str) -> tuple[np.ndarray, pd.DataFrame, float]:
    d = get_artifacts()["diseases"][disease]
    if model_name == d["champion"]:
        return d["shap_values"], d["shap_X"], d["shap_base"]
    X = d["shap_X"].iloc[:250]
    exp = explain(get_explainer(disease, model_name), X)
    return exp.values, exp.data, exp.base_value


def cohort_baseline(disease: str) -> float:
    return float(get_cohort()[disease].mean())


def tiers_for(probs: pd.DataFrame) -> pd.DataFrame:
    return probs.apply(lambda col: col.map(lambda p: risk_tier(p).name))


def validate_batch(df: pd.DataFrame) -> tuple[pd.DataFrame | None, list[str]]:
    """Check an uploaded CSV, coerce types, clip to supported ranges. Returns (clean_df, problems)."""
    problems = []
    missing = [f for f in FEATURE_NAMES if f not in df.columns]
    if missing:
        return None, [f"Missing required column(s): {', '.join(missing)}"]
    out = df.copy()
    for f in FEATURE_NAMES:
        out[f] = pd.to_numeric(out[f], errors="coerce")
    bad_rows = out[FEATURE_NAMES].isna().any(axis=1)
    if bad_rows.any():
        problems.append(f"Dropped {int(bad_rows.sum())} row(s) with missing or non-numeric values.")
        out = out.loc[~bad_rows]
    clipped = []
    for f in FEATURE_NAMES:
        lo, hi = FEATURES[f]["min"], FEATURES[f]["max"]
        n = int(((out[f] < lo) | (out[f] > hi)).sum())
        if n:
            clipped.append(f"{FEATURES[f]['label']} ({n})")
            out[f] = out[f].clip(lo, hi)
    if clipped:
        problems.append("Values outside the supported range were clipped for: " + ", ".join(clipped) + ".")
    if "patient_id" not in out.columns:
        out.insert(0, "patient_id", [f"ROW{i + 1:04d}" for i in range(len(out))])
    return out.reset_index(drop=True), problems
