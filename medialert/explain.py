"""Explainable-AI helpers built on SHAP.

All explanations are expressed in *probability* units, so a SHAP value of +0.05
means "this feature raised the predicted risk by 5 percentage points relative to
the cohort baseline". Tree models use the exact interventional TreeExplainer;
the logistic-regression pipeline uses the model-agnostic permutation explainer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


@dataclass
class LocalExplanation:
    base_value: float          # expected risk over the background cohort
    values: np.ndarray         # (n_samples, n_features) contributions in probability units
    data: pd.DataFrame         # the explained rows


def _is_tree(model) -> bool:
    return isinstance(model, (RandomForestClassifier, XGBClassifier))


def build_explainer(model, background: pd.DataFrame):
    if _is_tree(model):
        return shap.TreeExplainer(model, data=background, model_output="probability",
                                  feature_perturbation="interventional")
    predict = lambda X: model.predict_proba(pd.DataFrame(X, columns=background.columns))[:, 1]  # noqa: E731
    masker = shap.maskers.Independent(background, max_samples=len(background))
    return shap.Explainer(predict, masker, algorithm="permutation", feature_names=list(background.columns))


def explain(explainer, X: pd.DataFrame) -> LocalExplanation:
    if isinstance(explainer, shap.TreeExplainer):
        values = np.asarray(explainer.shap_values(X, check_additivity=False))
        base = np.asarray(explainer.expected_value)
        if values.ndim == 3:            # (n, p, classes) -> positive class
            values = values[..., 1]
        if base.ndim and base.size > 1:
            base = base[1]
        return LocalExplanation(float(np.ravel(base)[0]), values, X.reset_index(drop=True))

    max_evals = max(2 * X.shape[1] + 1, 64)
    exp = explainer(X, max_evals=max_evals, silent=True)
    base = float(np.ravel(exp.base_values)[0])
    return LocalExplanation(base, np.asarray(exp.values), X.reset_index(drop=True))


def global_importance(values: np.ndarray, feature_names: list[str]) -> pd.Series:
    """Mean absolute SHAP value per feature, descending."""
    return pd.Series(np.abs(values).mean(axis=0), index=feature_names).sort_values(ascending=False)
