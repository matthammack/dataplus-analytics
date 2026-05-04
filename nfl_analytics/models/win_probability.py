"""
XGBoost Win Probability Model
Predicts in-game win probability from game state features.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, Any, Optional

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "wp_model.pkl"

FEATURE_COLS = [
    "score_differential",
    "seconds_remaining",
    "field_position",
    "down",
    "distance",
    "is_home",
]


def _prepare_training_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Prepare feature matrix and labels from play-by-play data."""
    required = ["score_differential", "game_seconds_remaining",
                "yardline_100", "down", "ydstogo", "posteam", "home_team"]

    # Build feature df from available columns
    feat_df = pd.DataFrame()

    if "score_differential" in df.columns:
        feat_df["score_differential"] = pd.to_numeric(df["score_differential"], errors="coerce").fillna(0)
    else:
        feat_df["score_differential"] = 0.0

    if "game_seconds_remaining" in df.columns:
        feat_df["seconds_remaining"] = pd.to_numeric(df["game_seconds_remaining"], errors="coerce").fillna(1800)
    else:
        feat_df["seconds_remaining"] = 1800.0

    if "yardline_100" in df.columns:
        feat_df["field_position"] = pd.to_numeric(df["yardline_100"], errors="coerce").fillna(75)
    else:
        feat_df["field_position"] = 75.0

    if "down" in df.columns:
        feat_df["down"] = pd.to_numeric(df["down"], errors="coerce").fillna(1).clip(1, 4)
    else:
        feat_df["down"] = 1.0

    if "ydstogo" in df.columns:
        feat_df["distance"] = pd.to_numeric(df["ydstogo"], errors="coerce").fillna(10).clip(1, 30)
    else:
        feat_df["distance"] = 10.0

    if "posteam" in df.columns and "home_team" in df.columns:
        feat_df["is_home"] = (df["posteam"] == df["home_team"]).astype(int)
    else:
        feat_df["is_home"] = 0

    # Label: did the possession team win?
    # Approximate using score_differential at end of game
    if "result" in df.columns:
        # result = home_score - away_score
        is_home = feat_df["is_home"].values
        result = pd.to_numeric(df["result"], errors="coerce").fillna(0)
        labels = np.where(is_home == 1, (result > 0).astype(int), (result < 0).astype(int))
    else:
        # Synthetic label: team with positive score_differential more likely to win
        # Use a logistic curve
        prob = 1 / (1 + np.exp(-feat_df["score_differential"].values * 0.15))
        rng = np.random.default_rng(42)
        labels = (rng.random(len(prob)) < prob).astype(int)

    return feat_df.fillna(0), pd.Series(labels)


def train(df: pd.DataFrame) -> Tuple[Any, float]:
    """
    Train the XGBoost win probability model.
    Returns (model, auc_score).
    """
    try:
        from xgboost import XGBClassifier
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import roc_auc_score
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
    except ImportError:
        # Fallback to logistic regression if xgboost not installed
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import roc_auc_score
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline

        X, y = _prepare_training_data(df)
        if len(X) == 0 or y.nunique() < 2:
            return None, 0.5

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, random_state=42))
        ])
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        _save_model(model)
        return model, auc

    from xgboost import XGBClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score

    X, y = _prepare_training_data(df)
    if len(X) == 0 or y.nunique() < 2:
        return None, 0.5

    # Downsample if very large
    if len(X) > 200_000:
        idx = np.random.default_rng(42).choice(len(X), 200_000, replace=False)
        X = X.iloc[idx].reset_index(drop=True)
        y = y.iloc[idx].reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    _save_model(model)
    return model, auc


def _save_model(model: Any) -> None:
    """Persist model to artifacts directory."""
    import pickle
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)


def _load_model() -> Optional[Any]:
    """Load model from artifacts directory."""
    import pickle
    if MODEL_PATH.exists():
        try:
            with open(MODEL_PATH, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None
    return None


def get_or_train(df: pd.DataFrame) -> Tuple[Any, float]:
    """Load existing model or train a new one."""
    model = _load_model()
    if model is not None:
        # Compute approximate AUC on a sample
        try:
            from sklearn.metrics import roc_auc_score
            X, y = _prepare_training_data(df.sample(min(5000, len(df)), random_state=42))
            if y.nunique() >= 2:
                proba = model.predict_proba(X)[:, 1]
                auc = roc_auc_score(y, proba)
            else:
                auc = 0.5
        except Exception:
            auc = 0.5
        return model, auc
    return train(df)


def predict_proba(model: Any, game_state: Dict[str, float]) -> float:
    """
    Predict win probability from a game state dictionary.
    Keys: score_differential, seconds_remaining, field_position,
          down, distance, is_home
    Returns probability 0-1 that the possession team wins.
    """
    if model is None:
        # Fallback: logistic curve on score differential
        sd = game_state.get("score_differential", 0)
        sr = game_state.get("seconds_remaining", 1800)
        urgency = 1 - sr / 3600
        return float(np.clip(0.5 + sd * 0.025 * (1 + urgency), 0.02, 0.98))

    row = pd.DataFrame([{
        "score_differential": game_state.get("score_differential", 0),
        "seconds_remaining": game_state.get("seconds_remaining", 1800),
        "field_position": game_state.get("field_position", 75),
        "down": game_state.get("down", 1),
        "distance": game_state.get("distance", 10),
        "is_home": int(game_state.get("is_home", 1)),
    }])

    try:
        prob = model.predict_proba(row)[0, 1]
        return float(np.clip(prob, 0.01, 0.99))
    except Exception:
        sd = game_state.get("score_differential", 0)
        return float(np.clip(0.5 + sd * 0.025, 0.02, 0.98))


def simulate_game(model: Any, plays_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute win probability for each play in a game.
    Returns plays_df with added 'win_probability' column.
    """
    df = plays_df.copy()
    X, _ = _prepare_training_data(df)

    if model is None:
        # Fallback
        sd = X["score_differential"].values
        sr = X["seconds_remaining"].values
        urgency = 1 - sr / 3600
        wp = np.clip(0.5 + sd * 0.025 * (1 + urgency), 0.02, 0.98)
    else:
        try:
            wp = model.predict_proba(X)[:, 1]
            wp = np.clip(wp, 0.01, 0.99)
        except Exception:
            sd = X["score_differential"].values
            wp = np.clip(0.5 + sd * 0.025, 0.02, 0.98)

    df["win_probability"] = wp
    df["play_index"] = range(len(df))
    return df


def get_calibration_data(model: Any, df: pd.DataFrame,
                          n_bins: int = 10) -> pd.DataFrame:
    """
    Compute calibration curve data for plotting.
    Returns DataFrame with mean_predicted_prob and fraction_of_positives.
    """
    try:
        from sklearn.calibration import calibration_curve
        X, y = _prepare_training_data(
            df.sample(min(10000, len(df)), random_state=42)
        )
        if model is None or y.nunique() < 2:
            return pd.DataFrame({"mean_pred": [], "frac_pos": []})

        proba = model.predict_proba(X)[:, 1]
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y, proba, n_bins=n_bins, strategy="uniform"
        )
        return pd.DataFrame({
            "mean_pred": mean_predicted_value,
            "frac_pos": fraction_of_positives
        })
    except Exception:
        return pd.DataFrame({"mean_pred": [], "frac_pos": []})
