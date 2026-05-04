"""
LightGBM default probability model — industry-standard gradient boosting for credit risk.
Includes SHAP explainability and model persistence.
"""

import sys
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).parent.parent))

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

MODEL_PATH = ARTIFACTS_DIR / "lgbm_model.pkl"
ENCODERS_PATH = ARTIFACTS_DIR / "lgbm_encoders.pkl"

# Model feature set
NUMERIC_FEATURES = [
    "age_years",
    "debt_to_income",
    "annuity_to_income",
    "employed_years",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "ext_source_mean",
    "REGION_RATING_CLIENT",
    "bureau_active_credits",
    "bureau_avg_days_overdue",
    "prev_approved_rate",
    "AMT_CREDIT",
    "AMT_INCOME_TOTAL",
    "credit_duration_years",
]

CATEGORICAL_FEATURES = [
    "CODE_GENDER",
    "NAME_EDUCATION_TYPE",
    "NAME_INCOME_TYPE",
    "NAME_CONTRACT_TYPE",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _prepare_X(df: pd.DataFrame, encoders: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """
    Prepare feature matrix.
    If encoders is None, fit new LabelEncoders. Otherwise reuse existing ones.
    Returns (X, encoders).
    """
    X = df[ALL_FEATURES].copy()

    # Fill numeric NaNs with median
    for col in NUMERIC_FEATURES:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce")
            X[col] = X[col].fillna(X[col].median())

    # Encode categoricals
    if encoders is None:
        encoders = {}
        for col in CATEGORICAL_FEATURES:
            if col in X.columns:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str).fillna("Unknown"))
                encoders[col] = le
    else:
        for col in CATEGORICAL_FEATURES:
            if col in X.columns and col in encoders:
                le = encoders[col]
                known = set(le.classes_)
                X[col] = X[col].astype(str).fillna("Unknown").apply(
                    lambda v: v if v in known else le.classes_[0]
                )
                X[col] = le.transform(X[col])
            elif col in X.columns:
                X[col] = 0

    return X, encoders


def train(df: pd.DataFrame) -> tuple:
    """
    Train LightGBM classifier.

    Returns
    -------
    model : lgb.LGBMClassifier
    auc : float
    feature_importances : pd.DataFrame  (feature, importance)
    encoders : dict
    """
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise ImportError(
            "LightGBM is required. Install with: pip install lightgbm"
        ) from exc

    X, encoders = _prepare_X(df)
    y = df["TARGET"].values

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=63,
        min_child_samples=30,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        scale_pos_weight=(y_train == 0).sum() / max((y_train == 1).sum(), 1),
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
    )

    val_preds = model.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val, val_preds)

    importances = pd.DataFrame({
        "feature": X.columns.tolist(),
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    return model, auc, importances, encoders


def predict_proba(model, X: pd.DataFrame, encoders: dict) -> np.ndarray:
    """Return probability of default (class=1) for each row."""
    X_prep, _ = _prepare_X(X, encoders=encoders)
    return model.predict_proba(X_prep)[:, 1]


def get_or_train(df: pd.DataFrame) -> tuple:
    """
    Load model from artifacts if cached, otherwise train and save.

    Returns
    -------
    model, auc, feature_importances, encoders, pd_series
    """
    if MODEL_PATH.exists() and ENCODERS_PATH.exists():
        try:
            with open(MODEL_PATH, "rb") as f:
                model = pickle.load(f)
            with open(ENCODERS_PATH, "rb") as f:
                saved = pickle.load(f)
            encoders = saved["encoders"]
            auc = saved.get("auc", 0.0)
            feature_importances = saved.get("feature_importances", pd.DataFrame())
            pd_series = predict_proba(model, df, encoders)
            return model, auc, feature_importances, encoders, pd_series
        except Exception:
            # Cache corrupt — retrain
            pass

    model, auc, feature_importances, encoders = train(df)

    # Save artifacts
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(ENCODERS_PATH, "wb") as f:
        pickle.dump(
            {"encoders": encoders, "auc": auc, "feature_importances": feature_importances},
            f,
        )

    pd_series = predict_proba(model, df, encoders)
    return model, auc, feature_importances, encoders, pd_series


def get_shap_values(model, df: pd.DataFrame, encoders: dict, n_sample: int = 2000) -> tuple:
    """
    Compute SHAP values for model explainability.

    Returns
    -------
    shap_values : np.ndarray  shape (n_sample, n_features)
    X_sample : pd.DataFrame  the sample used
    feature_names : list[str]
    """
    try:
        import shap
    except ImportError as exc:
        raise ImportError("shap is required. Install with: pip install shap") from exc

    rng = np.random.default_rng(42)
    idx = rng.choice(len(df), size=min(n_sample, len(df)), replace=False)
    sample = df.iloc[idx].copy()

    X_sample, _ = _prepare_X(sample, encoders=encoders)

    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_sample)

    # LightGBM binary: shap_values is list [neg_class, pos_class] or single array
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    return shap_vals, X_sample, X_sample.columns.tolist()


def compute_roc_curve(df: pd.DataFrame, pd_series: np.ndarray) -> pd.DataFrame:
    """
    Compute ROC curve points.

    Returns
    -------
    pd.DataFrame with columns: fpr, tpr, threshold
    """
    from sklearn.metrics import roc_curve
    y_true = df["TARGET"].values
    fpr, tpr, thresholds = roc_curve(y_true, pd_series)
    return pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thresholds})


def compute_ks_statistic(df: pd.DataFrame, pd_series: np.ndarray) -> float:
    """KS statistic = max separation between default and non-default CDF."""
    from scipy.stats import ks_2samp
    defaults = pd_series[df["TARGET"] == 1]
    non_defaults = pd_series[df["TARGET"] == 0]
    ks_stat, _ = ks_2samp(defaults, non_defaults)
    return float(ks_stat)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from pipelines.data_loader import load_data

    df, is_real = load_data()
    print(f"Training on {'real' if is_real else 'synthetic'} data ({len(df):,} rows)")
    model, auc, importances, encoders, pd_series = get_or_train(df)
    print(f"Validation AUC: {auc:.4f}")
    print("Top 10 features:")
    print(importances.head(10))
