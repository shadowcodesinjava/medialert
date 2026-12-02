# 🩺 MediAlert

**Predictive Healthcare Analytics Using Machine Learning and Explainable AI**

MediAlert is a Streamlit web app that predicts a patient's risk of **type 2 diabetes**, **cardiovascular disease** and
**stroke** from 15 routinely collected features. It raises tiered alerts, and uses **SHAP** to explain each
prediction: which factors raised the patient's risk, which lowered it, and what changes would help most.

> ⚕️ Research and educational prototype trained on a **synthetic** cohort. It is not a medical device.

## Features

| Page | What it does |
|---|---|
| 🏠 **Overview** | Project summary and the champion model's metrics for each condition |
| 🩺 **Patient Risk Assessment** | Patient form → three risk scores, Low/Moderate/High/Critical alerts, rule-based clinical flags, a SHAP waterfall explanation, a what-if simulator, ranked recommendations and a downloadable HTML report |
| 📋 **Batch Screening** | Upload a CSV, get a list of patients ranked by risk, see alert-tier counts, explain any patient and download the results |
| 📊 **Model Performance** | Compare Logistic Regression, Random Forest and XGBoost: ROC, precision-recall, calibration, confusion matrix, cross-validated AUC |
| 🔍 **Explainability (SHAP)** | Global importance, beeswarm summary and dependence plots for any model, plus a comparison of the top drivers across conditions |
| 🗂️ **Data Explorer** | Distributions by outcome, prevalence across feature ranges, correlation matrix, raw data |
| ℹ️ **About** | Methodology, alert tiers, limitations |

## Method

1. **Data**: a reproducible synthetic cohort of 12,000 adults (`medialert/data.py`). Outcomes are simulated from
   established risk-factor directions. The simulation includes non-linear thresholds and interactions such as
   age × smoking, BMI × family history and sex × age.
2. **Models**: for each condition, Logistic Regression, Random Forest and XGBoost are trained on an 80/20
   stratified split.
3. **Selection**: 5-fold stratified cross-validation picks the **champion** with the best mean ROC-AUC. The
   test set is used only for reporting.
4. **Thresholds**: each model's decision threshold maximises F1 on out-of-fold predictions.
5. **Explainability**: SHAP values in probability units. Tree models use the interventional `TreeExplainer`.
   Logistic Regression uses the permutation explainer.
6. **Alerts**: predicted risk maps to an alert tier (<10% Low, 10–20% Moderate, 20–40% High, ≥40% Critical).
   Deterministic guideline checks run alongside it, covering blood pressure, glycaemia, BMI, lipids, heart rate,
   smoking and alcohol.

### Results (held-out test set)

| Condition | Champion | ROC-AUC | PR-AUC |
|---|---|---|---|
| Type 2 Diabetes | Random Forest | ≈0.87 | ≈0.69 |
| Cardiovascular Disease | XGBoost | ≈0.84 | ≈0.54 |
| Stroke | Logistic Regression | ≈0.84 | ≈0.39 |

Exact values are in `models/metrics.json` and on the Model Performance page.

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

To regenerate the dataset and retrain every model (about 1 minute):

```bash
python -m medialert.train
```

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. Go to **share.streamlit.io**, then **Create app** → **Deploy a public app from GitHub**.
3. Choose the repository and branch, and set **Main file path** to `app.py`.
4. Under **Advanced settings**, choose **Python 3.12** or newer, then click **Deploy**.

The trained models in `models/` are committed with the code, so the app starts in seconds. If the server has
different scikit-learn or XGBoost versions, the app retrains itself automatically on first launch.

## Project structure

```
MediAlert/
├── app.py                    # Streamlit entry point and navigation
├── views/                    # one file per page
├── medialert/
│   ├── config.py             # features, conditions, alert tiers, palette
│   ├── data.py               # synthetic cohort generator
│   ├── train.py              # training, evaluation, model selection, SHAP precompute
│   ├── explain.py            # SHAP explainers (probability units)
│   ├── risk.py               # alert tiers, clinical flags, recommendations, what-if
│   ├── charts.py             # Plotly figures
│   ├── report.py             # HTML patient report
│   ├── service.py            # cached model/data access for the app
│   └── ui.py                 # shared UI components
├── data/                     # generated cohort + sample batch CSV
├── models/                   # trained artifacts + metrics.json
├── requirements.txt
└── .streamlit/config.toml
```

## Tech stack

Python · Streamlit · scikit-learn · XGBoost · SHAP · Plotly · pandas · NumPy

## Limitations

- Trained on synthetic data. Real-world use would require external validation on real patient cohorts.
- The models capture associations, not causes. What-if results show how the model responds, not guaranteed
  clinical outcomes.
- The alert-tier cut-offs are illustrative and have not been clinically validated.

