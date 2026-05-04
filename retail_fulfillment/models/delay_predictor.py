"""
XGBoost regression model that predicts delay_days for a given order.

Public API
----------
get_or_train(df)  -> tuple[xgb.XGBRegressor, dict]
train(df)         -> tuple[xgb.XGBRegressor, dict]
predict(model, X) -> np.ndarray
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from shared.config import DELAY_MODEL_PATH

try:
    import xgboost as xgb
    _XGB_AVAILABLE = True
except ImportError:
    _XGB_AVAILABLE = False

# ── Feature list ──────────────────────────────────────────────────────────────
FEATURES = [
    "delivery_days",
    "estimated_days",
    "freight_ratio",
    "purchase_month_num",
    "purchase_dayofweek",
    "seller_state_enc",
    "customer_state_enc",
]

# ── State encoder (fit on known states once) ──────────────────────────────────
_STATE_ENCODER: LabelEncoder | None = None


def _get_state_encoder(series: pd.Series) -> LabelEncoder:
    global _STATE_ENCODER
    if _STATE_ENCODER is None:
        _STATE_ENCODER = LabelEncoder()
        _STATE_ENCODER.fit(series.unique())
    return _STATE_ENCODER


def _prepare_X(df: pd.DataFrame) -> pd.DataFrame:
    """Build the feature matrix from a raw enriched dataframe."""
    enc = _get_state_encoder(df["seller_state"])

    # Encode unseen states as 0
    def safe_transform(le: LabelEncoder, s: pd.Series) -> np.ndarray:
        known = set(le.classes_)
        return np.array([le.transform([v])[0] if v in known else 0 for v in s])

    X = pd.DataFrame(
        {
            "delivery_days": df["delivery_days"].values,
            "estimated_days": df["estimated_days"].values,
            "freight_ratio": df["freight_ratio"].values,
            "purchase_month_num": pd.to_datetime(
                df["purchase_month"] + "-01", errors="coerce"
            ).dt.month.fillna(1).astype(int).values
            if "purchase_month" in df.columns
            else np.ones(len(df), dtype=int),
            "purchase_dayofweek": df["purchase_dayofweek"].values,
            "seller_state_enc": safe_transform(enc, df["seller_state"]),
            "customer_state_enc": safe_transform(enc, df["customer_state"]),
        }
    )
    return X


# ── Core functions ────────────────────────────────────────────────────────────

def train(df: pd.DataFrame) -> tuple[Any, dict]:
    """
    Train an XGBoost regressor on delay_days.

    Returns
    -------
    model : trained XGBRegressor (or fallback RandomForest)
    feature_importances : dict mapping feature name → importance score
    """
    X = _prepare_X(df)
    y = df["delay_days"].values

    X_train, _X_test, y_train, _y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    if _XGB_AVAILABLE:
        model = xgb.XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
        model.fit(X_train, y_train)
        raw_imp = model.feature_importances_
    else:
        from sklearn.ensemble import GradientBoostingRegressor
        model = GradientBoostingRegressor(
            n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42
        )
        model.fit(X_train, y_train)
        raw_imp = model.feature_importances_

    feature_importances = dict(zip(FEATURES, raw_imp.tolist()))
    return model, feature_importances


def predict(model: Any, df_or_X: pd.DataFrame) -> np.ndarray:
    """
    Generate delay_days predictions.

    Accepts either a raw enriched df or a pre-built feature matrix.
    """
    if set(FEATURES).issubset(set(df_or_X.columns)):
        X = df_or_X[FEATURES]
    else:
        X = _prepare_X(df_or_X)
    return model.predict(X)


def get_or_train(df: pd.DataFrame) -> tuple[Any, dict]:
    """
    Load a cached delay model from disk, or train and save a new one.

    Returns
    -------
    model, feature_importances
    """
    DELAY_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    if DELAY_MODEL_PATH.exists():
        try:
            with open(DELAY_MODEL_PATH, "rb") as f:
                saved = pickle.load(f)
            return saved["model"], saved["feature_importances"]
        except Exception:
            pass  # retrain if corrupt

    model, fi = train(df)

    with open(DELAY_MODEL_PATH, "wb") as f:
        pickle.dump({"model": model, "feature_importances": fi}, f)

    return model, fi
