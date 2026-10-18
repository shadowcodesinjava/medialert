"""Alerting logic: risk tiers, rule-based clinical flags, recommendations and what-if scenarios."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import FEATURES, RISK_TIERS

# Direction in which a modifiable feature becomes healthier.
IMPROVES_WHEN = {"hdl": "up", "physical_activity": "up"}


@dataclass
class Tier:
    name: str
    role: str
    icon: str


def risk_tier(p: float) -> Tier:
    for upper, name, role, icon in RISK_TIERS:
        if p < upper:
            return Tier(name, role, icon)
    upper, name, role, icon = RISK_TIERS[-1]
    return Tier(name, role, icon)


@dataclass
class Flag:
    severity: str   # "critical" | "serious" | "warning"
    title: str
    detail: str


def clinical_flags(row: pd.Series) -> list[Flag]:
    """Deterministic guideline-style checks that fire regardless of the ML score."""
    flags: list[Flag] = []
    sbp, dbp = row["systolic_bp"], row["diastolic_bp"]
    if sbp >= 180 or dbp >= 120:
        flags.append(Flag("critical", "Hypertensive crisis range",
                          f"BP {sbp:.0f}/{dbp:.0f} mmHg — urgent clinical evaluation recommended."))
    elif sbp >= 140 or dbp >= 90:
        flags.append(Flag("serious", "Stage 2 hypertension range", f"BP {sbp:.0f}/{dbp:.0f} mmHg."))
    elif sbp >= 130 or dbp >= 80:
        flags.append(Flag("warning", "Stage 1 hypertension range", f"BP {sbp:.0f}/{dbp:.0f} mmHg."))

    glu, a1c = row["glucose"], row["hba1c"]
    if glu >= 250:
        flags.append(Flag("critical", "Severe hyperglycaemia", f"Fasting glucose {glu:.0f} mg/dL."))
    elif glu >= 126 or a1c >= 6.5:
        flags.append(Flag("serious", "Diabetes-range glycaemia",
                          f"Fasting glucose {glu:.0f} mg/dL, HbA1c {a1c:.1f}% — confirm with repeat testing."))
    elif glu >= 100 or a1c >= 5.7:
        flags.append(Flag("warning", "Prediabetes range", f"Fasting glucose {glu:.0f} mg/dL, HbA1c {a1c:.1f}%."))

    bmi = row["bmi"]
    if bmi >= 40:
        flags.append(Flag("serious", "Class III obesity", f"BMI {bmi:.1f} kg/m²."))
    elif bmi >= 30:
        flags.append(Flag("warning", "Obesity", f"BMI {bmi:.1f} kg/m²."))

    if row["total_cholesterol"] >= 240:
        flags.append(Flag("warning", "High total cholesterol", f"{row['total_cholesterol']:.0f} mg/dL."))
    if row["hdl"] < 40:
        flags.append(Flag("warning", "Low HDL cholesterol", f"{row['hdl']:.0f} mg/dL."))

    hr = row["heart_rate"]
    if hr >= 100:
        flags.append(Flag("serious", "Resting tachycardia", f"Heart rate {hr:.0f} bpm — consider ECG for arrhythmia."))
    elif hr < 50:
        flags.append(Flag("warning", "Resting bradycardia", f"Heart rate {hr:.0f} bpm."))

    if row["smoking"] == 2:
        flags.append(Flag("warning", "Current smoker", "Smoking cessation is the single largest modifiable gain."))
    if row["alcohol"] > 14:
        flags.append(Flag("warning", "Alcohol above low-risk limit", f"{row['alcohol']:.0f} drinks/week."))
    order = {"critical": 0, "serious": 1, "warning": 2}
    return sorted(flags, key=lambda f: order[f.severity])


_ADVICE = {
    "bmi": "Work toward a healthier weight — a 5–10% reduction meaningfully lowers metabolic risk.",
    "systolic_bp": "Bring blood pressure under control: reduce sodium, stay active, and review medication.",
    "diastolic_bp": "Monitor diastolic pressure at home and review antihypertensive therapy if persistently high.",
    "glucose": "Address elevated fasting glucose through diet, exercise and clinical review.",
    "hba1c": "HbA1c is elevated — consider a structured diabetes-prevention or management programme.",
    "total_cholesterol": "Lower total cholesterol: reduce saturated fat; discuss statin eligibility.",
    "hdl": "Raise HDL with regular aerobic exercise and by stopping smoking.",
    "heart_rate": "An elevated resting heart rate improves with aerobic conditioning; rule out arrhythmia.",
    "smoking": "Stop smoking — support services and nicotine replacement roughly double quit rates.",
    "physical_activity": "Aim for at least 150 minutes (2.5 h) of moderate activity per week.",
    "alcohol": "Keep alcohol within low-risk limits (≤14 drinks per week, spread over several days).",
}


def is_worse_than_healthy(feature: str, value: float) -> bool:
    target = FEATURES[feature].get("healthy")
    if target is None:
        return False
    return value < target if IMPROVES_WHEN.get(feature) == "up" else value > target


def recommendations(row: pd.Series, contributions: dict[str, pd.Series], limit: int = 5) -> list[tuple[str, str]]:
    """Rank modifiable features by their total positive SHAP contribution across diseases."""
    total = pd.Series(0.0, index=list(_ADVICE))
    for contrib in contributions.values():
        total = total.add(contrib.reindex(total.index).clip(lower=0), fill_value=0)
    ranked = [f for f in total.sort_values(ascending=False).index
              if total[f] > 0.002 and is_worse_than_healthy(f, row[f])]
    return [(FEATURES[f]["label"], _ADVICE[f]) for f in ranked[:limit]]


def healthy_scenario(row: pd.Series, features: list[str] | None = None) -> pd.Series:
    """Move every modifiable feature that is worse than its healthy target onto that target."""
    out = row.copy()
    for f, spec in FEATURES.items():
        if not spec.get("modifiable") or (features is not None and f not in features):
            continue
        if is_worse_than_healthy(f, row[f]):
            out[f] = spec["healthy"]
    return out
