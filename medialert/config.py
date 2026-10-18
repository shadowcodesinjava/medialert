"""Central configuration: features, target diseases, risk tiers and chart palette."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
DATA_PATH = DATA_DIR / "patients.csv"
SAMPLE_BATCH_PATH = DATA_DIR / "sample_batch.csv"
ARTIFACT_PATH = MODEL_DIR / "medialert_artifacts.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

RANDOM_STATE = 42
N_PATIENTS = 12_000

# ---------------------------------------------------------------------------
# Features. Every feature is numeric so SHAP values map 1:1 onto inputs.
# ---------------------------------------------------------------------------
FEATURES: dict[str, dict] = {
    "age": dict(label="Age", unit="years", min=18, max=90, default=52, step=1, modifiable=False,
                help="Patient age in years."),
    "sex": dict(label="Sex", unit="", min=0, max=1, default=0, step=1, modifiable=False,
                choices={0: "Female", 1: "Male"}, help="Biological sex."),
    "bmi": dict(label="BMI", unit="kg/m²", min=15.0, max=55.0, default=27.0, step=0.1, modifiable=True,
                healthy=24.0, help="Body-mass index."),
    "systolic_bp": dict(label="Systolic BP", unit="mmHg", min=85, max=220, default=124, step=1, modifiable=True,
                        healthy=118, help="Resting systolic blood pressure."),
    "diastolic_bp": dict(label="Diastolic BP", unit="mmHg", min=45, max=130, default=78, step=1, modifiable=True,
                         healthy=76, help="Resting diastolic blood pressure."),
    "glucose": dict(label="Fasting glucose", unit="mg/dL", min=60, max=300, default=98, step=1, modifiable=True,
                    healthy=90, help="Fasting plasma glucose."),
    "hba1c": dict(label="HbA1c", unit="%", min=4.0, max=12.0, default=5.5, step=0.1, modifiable=True,
                  healthy=5.3, help="Glycated haemoglobin (3-month average glucose)."),
    "total_cholesterol": dict(label="Total cholesterol", unit="mg/dL", min=110, max=350, default=200, step=1,
                              modifiable=True, healthy=180, help="Total serum cholesterol."),
    "hdl": dict(label="HDL cholesterol", unit="mg/dL", min=20, max=100, default=50, step=1, modifiable=True,
                healthy=60, help="High-density lipoprotein ('good' cholesterol)."),
    "heart_rate": dict(label="Resting heart rate", unit="bpm", min=40, max=130, default=72, step=1, modifiable=True,
                       healthy=66, help="Resting pulse."),
    "smoking": dict(label="Smoking status", unit="", min=0, max=2, default=0, step=1, modifiable=True, healthy=0,
                    choices={0: "Never", 1: "Former", 2: "Current"}, help="Tobacco smoking history."),
    "physical_activity": dict(label="Physical activity", unit="h/week", min=0.0, max=20.0, default=3.0, step=0.5,
                              modifiable=True, healthy=5.0, help="Moderate-to-vigorous exercise per week."),
    "alcohol": dict(label="Alcohol", unit="drinks/week", min=0, max=40, default=3, step=1, modifiable=True,
                    healthy=2, help="Standard drinks per week."),
    "family_history_diabetes": dict(label="Family history of diabetes", unit="", min=0, max=1, default=0, step=1,
                                    modifiable=False, choices={0: "No", 1: "Yes"},
                                    help="First-degree relative with type 2 diabetes."),
    "family_history_cvd": dict(label="Family history of CVD", unit="", min=0, max=1, default=0, step=1,
                               modifiable=False, choices={0: "No", 1: "Yes"},
                               help="First-degree relative with early heart disease or stroke."),
}
FEATURE_NAMES = list(FEATURES)
FEATURE_LABELS = {k: v["label"] for k, v in FEATURES.items()}

# ---------------------------------------------------------------------------
# Target conditions (each predicted by its own model).
# ---------------------------------------------------------------------------
DISEASES: dict[str, dict] = {
    "diabetes": dict(label="Type 2 Diabetes", short="Diabetes", horizon="5-year onset risk", icon="🩸",
                     target_prevalence=0.16),
    "heart_disease": dict(label="Cardiovascular Disease", short="Heart disease", horizon="10-year event risk",
                          icon="❤️", target_prevalence=0.13),
    "stroke": dict(label="Stroke", short="Stroke", horizon="10-year event risk", icon="🧠",
                   target_prevalence=0.07),
}
DISEASE_KEYS = list(DISEASES)

MODEL_NAMES = ["Logistic Regression", "Random Forest", "XGBoost"]

# ---------------------------------------------------------------------------
# Alert tiers (applied to predicted probability).
# ---------------------------------------------------------------------------
RISK_TIERS = [
    # (upper bound, name, status role, icon)
    (0.10, "Low", "good", "✅"),
    (0.20, "Moderate", "warning", "⚠️"),
    (0.40, "High", "serious", "🔶"),
    (1.01, "Critical", "critical", "🚨"),
]

# ---------------------------------------------------------------------------
# Chart palette (validated reference palette; light / dark steps).
# ---------------------------------------------------------------------------
PALETTE = {
    "light": dict(
        series=["#2a78d6", "#eb6834", "#1baf7a"],
        increase="#e34948",   # diverging warm pole: pushes risk up
        decrease="#2a78d6",   # diverging cool pole: pushes risk down
        neutral="#c3c2b7",
        ink="#0b0b0b", ink2="#52514e", muted="#898781", grid="#e1e0d9", axis="#c3c2b7",
        seq=["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
    ),
    "dark": dict(
        series=["#3987e5", "#d95926", "#199e70"],
        increase="#e66767",
        decrease="#3987e5",
        neutral="#383835",
        ink="#ffffff", ink2="#c3c2b7", muted="#898781", grid="#2c2c2a", axis="#383835",
        seq=["#104281", "#184f95", "#1c5cab", "#256abf", "#3987e5", "#6da7ec", "#9ec5f4"],
    ),
}
STATUS_COLORS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}
MODEL_COLOR_INDEX = {name: i for i, name in enumerate(MODEL_NAMES)}
