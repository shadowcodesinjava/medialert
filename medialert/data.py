"""Synthetic patient cohort generator.

MediAlert ships with a *synthetic* cohort so the project is fully reproducible and
contains no protected health information. Feature distributions and outcome
mechanisms follow the direction and rough magnitude of well-established risk
factors (age, adiposity, glycaemia, blood pressure, lipids, smoking, activity,
family history), including threshold effects and interactions so that
non-linear models have real structure to learn.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DATA_PATH, DISEASES, FEATURE_NAMES, N_PATIENTS, RANDOM_STATE, SAMPLE_BATCH_PATH


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _calibrate_intercept(logit_wo_intercept: np.ndarray, target: float) -> float:
    """Find the intercept giving the requested mean prevalence (bisection)."""
    lo, hi = -20.0, 20.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _sigmoid(logit_wo_intercept + mid).mean() > target:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def generate_features(n: int, rng: np.random.Generator) -> pd.DataFrame:
    age = np.clip(rng.normal(52, 15, n), 18, 90)
    sex = rng.binomial(1, 0.49, n)
    smoking = rng.choice([0, 1, 2], size=n, p=[0.56, 0.25, 0.19])
    activity = np.clip(rng.gamma(2.0, 1.6, n) - 0.04 * (age - 50).clip(0), 0, 20)
    alcohol = np.clip(np.round(rng.gamma(1.1, 3.5, n) + 2.5 * sex), 0, 40)
    fh_diab = rng.binomial(1, 0.25, n)
    fh_cvd = rng.binomial(1, 0.22, n)

    bmi = (27.0 + 0.04 * (age - 50) - 0.35 * (activity - 3) + 1.2 * fh_diab
           + rng.normal(0, 4.8, n))
    bmi = np.clip(bmi, 15, 55)

    # Glycaemia: latent insulin resistance drives glucose and HbA1c together.
    insulin_res = (0.09 * (bmi - 27) + 0.02 * (age - 50) + 0.5 * fh_diab - 0.07 * activity
                   + rng.normal(0, 1.0, n))
    glucose = 93 + 7.5 * insulin_res + 20 * np.maximum(insulin_res - 1.0, 0) ** 1.5 + rng.normal(0, 8, n)
    glucose = np.clip(glucose, 60, 300)
    hba1c = 2.2 + 0.034 * glucose + rng.normal(0, 0.3, n)
    hba1c = np.clip(hba1c, 4.0, 12.0)

    systolic = (118 + 0.45 * (age - 50) + 0.75 * (bmi - 27) + 3 * sex + 0.12 * alcohol
                + 2.5 * fh_cvd + rng.normal(0, 13, n))
    systolic = np.clip(systolic, 85, 220)
    diastolic = np.clip(0.48 * systolic + 18 + 0.25 * (bmi - 27) + rng.normal(0, 7, n), 45, 130)

    total_chol = np.clip(195 + 0.45 * (age - 50) + 0.9 * (bmi - 27) + rng.normal(0, 34, n), 110, 350)
    hdl = np.clip(54 - 7 * sex - 0.55 * (bmi - 27) + 1.1 * activity + 0.25 * alcohol
                  - 2.5 * (smoking == 2) + rng.normal(0, 10, n), 20, 100)
    heart_rate = np.clip(73 - 1.1 * activity + 3.5 * (smoking == 2) + 0.25 * (bmi - 27)
                         + rng.normal(0, 9, n), 40, 130)

    df = pd.DataFrame({
        "age": np.round(age).astype(int),
        "sex": sex.astype(int),
        "bmi": np.round(bmi, 1),
        "systolic_bp": np.round(systolic).astype(int),
        "diastolic_bp": np.round(diastolic).astype(int),
        "glucose": np.round(glucose).astype(int),
        "hba1c": np.round(hba1c, 1),
        "total_cholesterol": np.round(total_chol).astype(int),
        "hdl": np.round(hdl).astype(int),
        "heart_rate": np.round(heart_rate).astype(int),
        "smoking": smoking.astype(int),
        "physical_activity": np.round(activity * 2) / 2,
        "alcohol": alcohol.astype(int),
        "family_history_diabetes": fh_diab.astype(int),
        "family_history_cvd": fh_cvd.astype(int),
    })
    return df[FEATURE_NAMES]


def outcome_logits(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Disease logits *without* intercepts (intercepts are calibrated to prevalence)."""
    a, s = df["age"].to_numpy(float), df["sex"].to_numpy(float)
    bmi, sbp = df["bmi"].to_numpy(float), df["systolic_bp"].to_numpy(float)
    glu, a1c = df["glucose"].to_numpy(float), df["hba1c"].to_numpy(float)
    tc, hdl = df["total_cholesterol"].to_numpy(float), df["hdl"].to_numpy(float)
    hr, act = df["heart_rate"].to_numpy(float), df["physical_activity"].to_numpy(float)
    alc = df["alcohol"].to_numpy(float)
    cur_smoke = (df["smoking"] == 2).to_numpy(float)
    ex_smoke = (df["smoking"] == 1).to_numpy(float)
    fh_d, fh_c = df["family_history_diabetes"].to_numpy(float), df["family_history_cvd"].to_numpy(float)
    dysglycaemia = ((a1c >= 6.5) | (glu >= 126)).astype(float)

    ratio = tc / hdl                       # total/HDL cholesterol ratio
    male_premenopause_gap = s * np.where(a < 55, 0.9, 0.25)

    diabetes = (0.022 * (a - 50) + 0.04 * (bmi - 27) + 0.08 * np.maximum(bmi - 32, 0)
                + 2.2 * _sigmoid((glu - 110) / 5) + 1.3 * (a1c >= 6.0)
                + 0.45 * fh_d + 0.9 * fh_d * (bmi >= 30) + 0.3 * cur_smoke
                - 0.18 * np.minimum(act, 5) + 0.35 * (sbp >= 140) - 0.01 * (hdl - 50))

    heart = (0.06 * (a - 50) + male_premenopause_gap + 0.012 * (sbp - 125) + 0.55 * (sbp >= 140)
             + 0.75 * np.maximum(ratio - 4.0, 0) ** 0.8 + 0.75 * cur_smoke + 0.25 * ex_smoke
             + 0.015 * (a - 50) * cur_smoke + 0.7 * dysglycaemia + 0.6 * fh_c
             + 0.015 * (hr - 72) - 0.06 * act + 0.04 * np.maximum(bmi - 30, 0))

    stroke = (0.06 * (a - 50) + 0.0012 * np.maximum(a - 50, 0) ** 2 + 0.014 * (sbp - 125)
              + 0.75 * (sbp >= 160) + 0.55 * cur_smoke + 0.5 * dysglycaemia + 0.35 * fh_c + 0.15 * s
              + 0.9 * (hr >= 100) + 0.07 * np.maximum(alc - 14, 0) - 0.04 * act)

    return {"diabetes": diabetes, "heart_disease": heart, "stroke": stroke}


def generate_cohort(n: int = N_PATIENTS, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = generate_features(n, rng)
    for key, z in outcome_logits(df).items():
        b = _calibrate_intercept(z, DISEASES[key]["target_prevalence"])
        df[key] = rng.binomial(1, _sigmoid(z + b)).astype(int)
    df.insert(0, "patient_id", [f"P{i:05d}" for i in range(1, n + 1)])
    return df


def build_sample_batch(n: int = 40, seed: int = 7) -> pd.DataFrame:
    """A small unlabeled batch for the screening page demo."""
    rng = np.random.default_rng(seed)
    df = generate_features(n, rng)
    df.insert(0, "patient_id", [f"NEW{i:03d}" for i in range(1, n + 1)])
    return df


def save_datasets() -> pd.DataFrame:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    cohort = generate_cohort()
    cohort.to_csv(DATA_PATH, index=False)
    build_sample_batch().to_csv(SAMPLE_BATCH_PATH, index=False)
    return cohort


def load_cohort() -> pd.DataFrame:
    if not DATA_PATH.exists():
        return save_datasets()
    return pd.read_csv(DATA_PATH)
