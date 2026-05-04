"""
XGBoost binary classifier predicting whether CSAT (review_score) >= 4 (good review).

Public API
----------
get_or_train(df)          -> tuple[model, dict]  (dict has auc, precision, recall, fi)
train(df)                 -> tuple[model, dict]
get_shap_values(model, X) -> np.ndarray | None
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from shared.config import CSAT_MODEL_PATH

try:
    import xgboost as xgb
    _XGB_AVAILABLE = True
except ImportError:
    _XGB_AVAILABLE = False

try:
    import shap as _shap_lib
    _SHAP_AVAILABLE = True
except ImportError:
    _SHAP_AVAILABLE = False

# ── Feature list ──────────────────────────────────────────────────────────────
FEATURES = [
    "delay_days",
    "is_late_int",
    "freight_ratio",
    "delivery_days",
    "sla_breach_int",
]


def _prepare_X(df: pd.DataFrame) -> pd.DataFrame:
    """Build the classification feature matrix."""
    return pd.DataFrame(
        {
            "delay_days": df["delay_days"].values,
            "is_late_int": df["is_late"].astype(int).values,
            "freight_ratio": df["freight_ratio"].values,
            "delivery_days": df["delivery_days"].values,
            "sla_breach_int": df["sla_breach"].astype(int).values,
        }
    )


# ── Core functions ────────────────────────────────────────────────────────────

def train(df: pd.DataFrame) -> tuple[Any, dict]:
    """
    Train the CSAT classifier.

    Returns
    -------
    model : trained classifier
    metrics : dict with keys auc, precision, recall, feature_importances
    """
    X = _prepare_X(df)
    y = (df["review_score"] >= 4).astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    if _XGB_AVAILABLE:
        pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
        model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
            eval_metric="logloss",
        )
        model.fit(X_train, y_train)
        raw_imp = model.feature_importances_
    else:
        from sklearn.ensemble import GradientBoostingClassifier
        model = GradientBoostingClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42
        )
        model.fit(X_train, y_train)
        raw_imp = model.feature_importances_

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "auc": float(roc_auc_score(y_test, y_prob)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "feature_importances": dict(zip(FEATURES, raw_imp.tolist())),
    }

    return model, metrics


def get_or_train(df: pd.DataFrame) -> tuple[Any, dict]:
    """
    Load cached CSAT model from disk, or train and save.

    Returns
    -------
    model, metrics
    """
    CSAT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    if CSAT_MODEL_PATH.exists():
        try:
            with open(CSAT_MODEL_PATH, "rb") as f:
                saved = pickle.load(f)
            return saved["model"], saved["metrics"]
        except Exception:
            pass

    model, metrics = train(df)

    with open(CSAT_MODEL_PATH, "wb") as f:
        pickle.dump({"model": model, "metrics": metrics}, f)

    return model, metrics


def get_shap_values(model: Any, df: pd.DataFrame) -> np.ndarray | None:
    """
    Compute SHAP values for the given dataframe.

    Returns an (n_samples, n_features) array, or None if shap is unavailable.
    """
    if not _SHAP_AVAILABLE:
        return None

    X = _prepare_X(df)

    try:
        if _XGB_AVAILABLE and isinstance(model, xgb.XGBClassifier):
            explainer = _shap_lib.TreeExplainer(model)
        else:
            explainer = _shap_lib.Explainer(model, X)

        shap_values = explainer.shap_values(X)

        # For binary classifiers shap_values may be a list [neg_class, pos_class]
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        return np.array(shap_values)
    except Exception:
        return None
