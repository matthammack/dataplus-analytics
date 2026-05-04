"""
Drive Outcome Prediction Model
Predicts TD / FG / Punt / Turnover probability from drive starting conditions.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, Any, Optional

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "drive_model.pkl"

FEATURE_COLS = [
    "starting_field_position",
    "time_remaining",
    "score_differential",
    "offense_epa_avg",
    "starting_down",
]

OUTCOME_LABELS = ["touchdown", "field_goal", "punt", "turnover"]


def _build_synthetic_drive_data(n: int = 10000) -> pd.DataFrame:
    """Generate synthetic drive training data."""
    rng = np.random.default_rng(42)

    field_pos = rng.integers(1, 99, n)  # yards to endzone
    time_rem = rng.integers(0, 3600, n)
    score_diff = rng.integers(-35, 35, n)
    epa_avg = rng.normal(0, 0.15, n)
    starting_down = rng.choice([1, 2, 3], n, p=[0.85, 0.10, 0.05])

    # Outcome probabilities depend on field position and epa
    td_prob = np.clip(0.20 + (99 - field_pos) / 99 * 0.35 + epa_avg * 0.5, 0.02, 0.65)
    fg_prob = np.clip(0.15 + (99 - field_pos) / 99 * 0.15, 0.05, 0.35)
    turn_prob = np.clip(0.10 - epa_avg * 0.3, 0.02, 0.25)
    punt_prob = np.clip(1 - td_prob - fg_prob - turn_prob, 0.05, 0.75)

    # Normalize
    total = td_prob + fg_prob + turn_prob + punt_prob
    td_prob /= total
    fg_prob /= total
    turn_prob /= total
    punt_prob /= total

    outcomes = np.array([
        rng.choice(4, p=[td_prob[i], fg_prob[i], punt_prob[i], turn_prob[i]])
        for i in range(n)
    ])

    return pd.DataFrame({
        "starting_field_position": field_pos,
        "time_remaining": time_rem,
        "score_differential": score_diff,
        "offense_epa_avg": epa_avg,
        "starting_down": starting_down,
        "outcome": outcomes,
    })


def _extract_drive_features(pbp_df: pd.DataFrame) -> pd.DataFrame:
    """Extract first play of each drive from PBP data."""
    if pbp_df.empty:
        return _build_synthetic_drive_data()

    required = ["game_id", "drive", "play_type", "yardline_100",
                 "game_seconds_remaining", "score_differential", "epa"]
    missing = [c for c in required if c not in pbp_df.columns]
    if missing:
        return _build_synthetic_drive_data()

    df = pbp_df.dropna(subset=["game_id", "drive"]).copy()

    # Compute per-team EPA average as proxy
    team_epa = df.groupby("posteam")["epa"].mean().to_dict() if "posteam" in df.columns else {}

    first_plays = df.groupby(["game_id", "drive"]).first().reset_index()

    drive_data = pd.DataFrame({
        "starting_field_position": pd.to_numeric(first_plays.get("yardline_100", 75), errors="coerce").fillna(75),
        "time_remaining": pd.to_numeric(first_plays.get("game_seconds_remaining", 1800), errors="coerce").fillna(1800),
        "score_differential": pd.to_numeric(first_plays.get("score_differential", 0), errors="coerce").fillna(0),
        "offense_epa_avg": first_plays.get("posteam", pd.Series(dtype=str)).map(team_epa).fillna(0),
        "starting_down": pd.to_numeric(first_plays.get("down", 1), errors="coerce").fillna(1).clip(1, 4),
    })

    # Approximate outcome from last play of each drive
    last_plays = df.groupby(["game_id", "drive"]).last().reset_index()
    if "play_type" in last_plays.columns:
        play_type = last_plays["play_type"].fillna("")
        has_td = last_plays.get("touchdown", pd.Series(0, index=last_plays.index)).astype(int)

        def classify(row_idx):
            pt = play_type.iloc[row_idx].lower() if row_idx < len(play_type) else ""
            td = has_td.iloc[row_idx] if row_idx < len(has_td) else 0
            if td or "touchdown" in pt:
                return 0  # TD
            elif "field_goal" in pt or "fg" in pt:
                return 1  # FG
            elif "punt" in pt:
                return 2  # Punt
            else:
                return 3  # Turnover / other

        drive_data["outcome"] = [classify(i) for i in range(len(drive_data))]
    else:
        rng = np.random.default_rng(42)
        drive_data["outcome"] = rng.choice(4, len(drive_data), p=[0.22, 0.17, 0.47, 0.14])

    return drive_data.dropna()


def train(pbp_df: pd.DataFrame) -> Tuple[Any, Dict[str, float]]:
    """
    Train the drive outcome prediction model.
    Returns (model, metrics_dict).
    """
    try:
        from xgboost import XGBClassifier
    except ImportError:
        from sklearn.ensemble import GradientBoostingClassifier as _GBC
        XGBClassifier = None

    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.preprocessing import LabelEncoder

    drive_df = _extract_drive_features(pbp_df)

    X = drive_df[FEATURE_COLS].fillna(0)
    y = drive_df["outcome"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    if XGBClassifier is not None:
        model = XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.8,
            use_label_encoder=False,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
            objective="multi:softprob",
            num_class=4,
        )
    else:
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    metrics = {"accuracy": round(acc, 3)}
    _save_model(model)
    return model, metrics


def _save_model(model: Any) -> None:
    import pickle
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)


def _load_model() -> Optional[Any]:
    import pickle
    if MODEL_PATH.exists():
        try:
            with open(MODEL_PATH, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None
    return None


def get_or_train(pbp_df: pd.DataFrame) -> Tuple[Any, Dict[str, float]]:
    """Load saved model or train a new one."""
    model = _load_model()
    if model is not None:
        return model, {"accuracy": 0.0}
    return train(pbp_df)


def predict(model: Any, drive_features: Dict[str, float]) -> Dict[str, float]:
    """
    Predict drive outcome probabilities.

    Parameters
    ----------
    model : trained sklearn-compatible model
    drive_features : dict with keys:
        starting_field_position, time_remaining, score_differential,
        offense_epa_avg, starting_down

    Returns
    -------
    dict with keys: touchdown, field_goal, punt, turnover (probabilities summing to 1)
    """
    if model is None:
        # Heuristic fallback
        fp = drive_features.get("starting_field_position", 75)
        epa = drive_features.get("offense_epa_avg", 0)
        td = float(np.clip(0.20 + (99 - fp) / 99 * 0.35 + epa * 0.5, 0.02, 0.65))
        fg = float(np.clip(0.15 + (99 - fp) / 99 * 0.15, 0.05, 0.35))
        to = float(np.clip(0.10 - epa * 0.3, 0.02, 0.25))
        pu = max(0.05, 1 - td - fg - to)
        total = td + fg + pu + to
        return {
            "touchdown": round(td / total, 3),
            "field_goal": round(fg / total, 3),
            "punt": round(pu / total, 3),
            "turnover": round(to / total, 3),
        }

    row = pd.DataFrame([{
        "starting_field_position": drive_features.get("starting_field_position", 75),
        "time_remaining": drive_features.get("time_remaining", 1800),
        "score_differential": drive_features.get("score_differential", 0),
        "offense_epa_avg": drive_features.get("offense_epa_avg", 0),
        "starting_down": drive_features.get("starting_down", 1),
    }])

    try:
        proba = model.predict_proba(row)[0]
        # proba has shape (4,) for classes 0..3
        if len(proba) < 4:
            proba = np.pad(proba, (0, 4 - len(proba)))
        return {
            "touchdown": round(float(proba[0]), 3),
            "field_goal": round(float(proba[1]), 3),
            "punt": round(float(proba[2]), 3),
            "turnover": round(float(proba[3]), 3),
        }
    except Exception:
        fp = drive_features.get("starting_field_position", 75)
        td = float(np.clip(0.20 + (99 - fp) / 99 * 0.35, 0.05, 0.60))
        fg = 0.18
        pu = max(0.05, 1 - td - fg - 0.12)
        return {"touchdown": td, "field_goal": fg, "punt": pu, "turnover": 0.12}
