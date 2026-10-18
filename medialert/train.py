"""Train, evaluate and persist the MediAlert models.

Run with:  python -m medialert.train
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .config import (ARTIFACT_PATH, DISEASE_KEYS, DISEASES, FEATURE_NAMES, METRICS_PATH, MODEL_DIR, MODEL_NAMES,
                     RANDOM_STATE)
from .data import load_cohort, save_datasets
from .explain import build_explainer, explain

N_BACKGROUND = 100
N_SHAP_SAMPLE = 400


def make_models() -> dict:
    return {
        "Logistic Regression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, C=1.0)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=9, min_samples_leaf=8, max_features="sqrt",
            n_jobs=-1, random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(
            n_estimators=350, learning_rate=0.04, max_depth=3, subsample=0.85, colsample_bytree=0.85,
            min_child_weight=3, reg_lambda=1.0, eval_metric="logloss", n_jobs=-1, random_state=RANDOM_STATE),
    }


def _thin(xs: np.ndarray, ys: np.ndarray, n: int = 120) -> tuple[list, list]:
    """Down-sample a curve for compact JSON storage."""
    if len(xs) > n:
        idx = np.unique(np.linspace(0, len(xs) - 1, n).astype(int))
        xs, ys = xs[idx], ys[idx]
    return [round(float(v), 4) for v in xs], [round(float(v), 4) for v in ys]


def best_f1_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(y_true, proba, threshold) -> dict:
    pred = (proba >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_true, proba)
    prec, rec, _ = precision_recall_curve(y_true, proba)
    prob_true, prob_pred = calibration_curve(y_true, proba, n_bins=10, strategy="quantile")
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    roc_x, roc_y = _thin(fpr, tpr)
    pr_x, pr_y = _thin(rec[::-1], prec[::-1])
    return {
        "threshold": round(threshold, 4),
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "pr_auc": round(average_precision_score(y_true, proba), 4),
        "accuracy": round(accuracy_score(y_true, pred), 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, pred), 4),
        "specificity": round(tn / (tn + fp), 4),
        "f1": round(f1_score(y_true, pred), 4),
        "brier": round(brier_score_loss(y_true, proba), 4),
        "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "roc": {"fpr": roc_x, "tpr": roc_y},
        "pr": {"recall": pr_x, "precision": pr_y},
        "calibration": {"predicted": [round(float(v), 4) for v in prob_pred],
                        "observed": [round(float(v), 4) for v in prob_true]},
    }


def train_all(verbose: bool = True) -> tuple[dict, dict]:
    t0 = time.time()
    cohort = load_cohort()
    X = cohort[FEATURE_NAMES]
    artifacts = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "feature_names": FEATURE_NAMES,
        "versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
                     "shap": shap.__version__},
        "diseases": {},
    }
    metrics: dict = {"trained_at": artifacts["trained_at"], "n_patients": len(cohort), "diseases": {}}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for key in DISEASE_KEYS:
        y = cohort[key]
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
        fold_ids = np.zeros(len(y_tr), dtype=int)
        for i, (_, val_idx) in enumerate(cv.split(X_tr, y_tr)):
            fold_ids[val_idx] = i

        d_metrics = {"prevalence": round(float(y.mean()), 4), "n_train": len(X_tr), "n_test": len(X_te),
                     "models": {}}
        fitted = {}
        for name, model in make_models().items():
            oof = cross_val_predict(model, X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
            fold_auc = [roc_auc_score(y_tr[fold_ids == f], oof[fold_ids == f]) for f in range(cv.n_splits)]
            threshold = best_f1_threshold(y_tr.to_numpy(), oof)
            model.fit(X_tr, y_tr)
            proba = model.predict_proba(X_te)[:, 1]
            m = evaluate(y_te.to_numpy(), proba, threshold)
            m["cv_auc_mean"] = round(float(np.mean(fold_auc)), 4)
            m["cv_auc_std"] = round(float(np.std(fold_auc)), 4)
            d_metrics["models"][name] = m
            fitted[name] = model
            if verbose:
                print(f"[{key:13s}] {name:20s} CV AUC {m['cv_auc_mean']:.3f}±{m['cv_auc_std']:.3f} | "
                      f"test AUC {m['roc_auc']:.3f} | PR-AUC {m['pr_auc']:.3f} | F1 {m['f1']:.3f}")

        # Champion = best cross-validated AUC (test set is kept for honest reporting only).
        champion = max(MODEL_NAMES, key=lambda n: d_metrics["models"][n]["cv_auc_mean"])
        d_metrics["champion"] = champion

        # Outcome-stratified background so the SHAP baseline reflects true prevalence.
        background, _ = train_test_split(X_tr, train_size=N_BACKGROUND, stratify=y_tr, random_state=RANDOM_STATE)
        background = background.reset_index(drop=True)
        shap_X = X_te.sample(min(N_SHAP_SAMPLE, len(X_te)), random_state=RANDOM_STATE).reset_index(drop=True)
        exp = explain(build_explainer(fitted[champion], background), shap_X)
        if verbose:
            print(f"[{key:13s}] champion = {champion}; SHAP computed for {len(shap_X)} patients")

        artifacts["diseases"][key] = {
            "models": fitted,
            "champion": champion,
            "thresholds": {n: d_metrics["models"][n]["threshold"] for n in MODEL_NAMES},
            "background": background,
            "shap_X": shap_X,
            "shap_values": exp.values.astype(np.float32),
            "shap_base": exp.base_value,
        }
        metrics["diseases"][key] = d_metrics

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, ARTIFACT_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(metrics, indent=1))
    if verbose:
        size_mb = ARTIFACT_PATH.stat().st_size / 1e6
        print(f"Saved {ARTIFACT_PATH.name} ({size_mb:.1f} MB) and {METRICS_PATH.name} in {time.time() - t0:.0f}s")
    return artifacts, metrics


if __name__ == "__main__":
    save_datasets()
    print("Cohort prevalence:", {k: DISEASES[k]["target_prevalence"] for k in DISEASE_KEYS})
    train_all()
