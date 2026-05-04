"""
Traditional credit scorecard using logistic regression with Weight of Evidence (WoE) encoding.
Standard banking scorecard scaling: base score 600, PDO 20, 50:1 odds ratio.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent.parent))

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Scorecard scaling parameters (industry standard)
BASE_SCORE = 600
PDO = 20        # Points to double the odds
BASE_ODDS = 50  # Odds at base score (50:1 good:bad)

# Factor and offset for scaling
FACTOR = PDO / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)

SCORECARD_FEATURES = [
    "age_years",
    "debt_to_income",
    "annuity_to_income",
    "employed_years",
    "EXT_SOURCE_2",
    "ext_source_mean",
    "REGION_RATING_CLIENT",
    "bureau_active_credits",
    "prev_approved_rate",
]

CATEGORICAL_SC_FEATURES = [
    "CODE_GENDER",
    "NAME_EDUCATION_TYPE",
    "NAME_INCOME_TYPE",
]


def compute_woe_iv(
    df: pd.DataFrame, feature: str, target: str = "TARGET", bins: int = 10
) -> tuple[pd.Series, float, pd.DataFrame]:
    """
    Compute Weight of Evidence (WoE) encoding and Information Value (IV).

    Parameters
    ----------
    df : DataFrame with feature and target columns
    feature : column name to encode
    target : binary target column (0/1)
    bins : number of bins for continuous features

    Returns
    -------
    woe_series : WoE-encoded series (same index as df)
    iv : Information Value scalar
    bin_table : DataFrame with binning stats
    """
    eps = 1e-6
    total_events = df[target].sum()
    total_non_events = len(df) - total_events

    if total_events == 0 or total_non_events == 0:
        return pd.Series(0.0, index=df.index), 0.0, pd.DataFrame()

    # Bin the feature
    if df[feature].dtype in [object, "category"] or df[feature].nunique() <= bins:
        df_bin = df[[feature, target]].copy()
        df_bin["bin"] = df_bin[feature].astype(str).fillna("Missing")
    else:
        try:
            df_bin = df[[feature, target]].copy()
            df_bin["bin"] = pd.qcut(
                df_bin[feature].fillna(df_bin[feature].median()),
                q=bins, duplicates="drop"
            ).astype(str)
        except Exception:
            df_bin = df[[feature, target]].copy()
            df_bin["bin"] = pd.cut(
                df_bin[feature].fillna(df_bin[feature].median()),
                bins=bins, duplicates="drop"
            ).astype(str)

    stats = df_bin.groupby("bin")[target].agg(["sum", "count"])
    stats.columns = ["events", "total"]
    stats["non_events"] = stats["total"] - stats["events"]

    stats["pct_events"] = stats["events"] / max(total_events, eps)
    stats["pct_non_events"] = stats["non_events"] / max(total_non_events, eps)

    # Clip to avoid log(0)
    stats["pct_events"] = stats["pct_events"].clip(eps, 1)
    stats["pct_non_events"] = stats["pct_non_events"].clip(eps, 1)

    stats["woe"] = np.log(stats["pct_events"] / stats["pct_non_events"])
    stats["iv_component"] = (stats["pct_events"] - stats["pct_non_events"]) * stats["woe"]
    iv = stats["iv_component"].sum()

    # Map WoE back to original rows
    bin_to_woe = stats["woe"].to_dict()
    woe_series = df_bin["bin"].map(bin_to_woe).fillna(0.0)
    woe_series.index = df.index

    stats = stats.reset_index()
    stats["feature"] = feature
    stats["iv_total"] = iv

    return woe_series, float(iv), stats


def build_scorecard(df: pd.DataFrame) -> tuple:
    """
    Build a logistic regression-based credit scorecard with WoE encoding.

    Returns
    -------
    model : LogisticRegression
    scorecard_df : DataFrame with scorecard points
    woe_maps : dict of WoE mappings per feature
    iv_summary : DataFrame with IV per feature
    auc : float validation AUC
    """
    features_to_encode = SCORECARD_FEATURES + CATEGORICAL_SC_FEATURES
    features_to_encode = [f for f in features_to_encode if f in df.columns]

    woe_maps = {}
    iv_records = []
    X_woe = pd.DataFrame(index=df.index)

    for feat in features_to_encode:
        woe_series, iv, bin_table = compute_woe_iv(df, feat, target="TARGET")
        X_woe[feat] = woe_series
        woe_maps[feat] = bin_table
        iv_records.append({"feature": feat, "iv": iv})

    iv_summary = pd.DataFrame(iv_records).sort_values("iv", ascending=False)

    # Use features with IV >= 0.02 (some predictive power)
    useful_features = iv_summary[iv_summary["iv"] >= 0.02]["feature"].tolist()
    if not useful_features:
        useful_features = features_to_encode[:5]

    X_model = X_woe[useful_features].fillna(0)
    y = df["TARGET"].values

    X_train, X_val, y_train, y_val = train_test_split(
        X_model, y, test_size=0.20, random_state=42, stratify=y
    )

    model = LogisticRegression(
        C=0.1, solver="lbfgs", max_iter=1000, random_state=42,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)

    val_preds = model.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val, val_preds)

    # Build scorecard points table
    # Score = OFFSET + FACTOR * (intercept + sum(beta_i * WoE_i))
    # Points per feature = FACTOR * beta_i * WoE_i
    coefs = dict(zip(useful_features, model.coef_[0]))
    intercept_score = OFFSET + FACTOR * model.intercept_[0]

    scorecard_rows = []
    for feat in useful_features:
        beta = coefs[feat]
        # Show a few representative WoE bins and their points
        if feat in woe_maps and not woe_maps[feat].empty:
            for _, row in woe_maps[feat].iterrows():
                points = FACTOR * beta * float(row["woe"])
                scorecard_rows.append({
                    "Feature": feat,
                    "Bin": row["bin"],
                    "WoE": round(float(row["woe"]), 4),
                    "Events (%)": f"{100*float(row['pct_events']):.1f}%",
                    "Non-Events (%)": f"{100*float(row['pct_non_events']):.1f}%",
                    "Points": round(points, 1),
                })

    scorecard_df = pd.DataFrame(scorecard_rows)

    return model, scorecard_df, woe_maps, iv_summary, auc, useful_features, intercept_score, coefs


def score_applicants(df: pd.DataFrame, model, woe_maps: dict,
                     useful_features: list, intercept_score: float,
                     coefs: dict) -> pd.Series:
    """Apply scorecard to compute scorecard_points for each applicant."""
    X_woe = pd.DataFrame(index=df.index)
    for feat in useful_features:
        if feat in df.columns:
            woe_s, _, _ = compute_woe_iv(df, feat)
            X_woe[feat] = woe_s

    X_woe = X_woe.fillna(0)

    # Compute raw score
    scores = pd.Series(intercept_score, index=df.index)
    for feat in useful_features:
        if feat in X_woe.columns:
            scores = scores + FACTOR * coefs[feat] * X_woe[feat]

    return scores.clip(300, 900).round(0)


def score_to_pd(score: float) -> float:
    """
    Convert scorecard points to probability of default.
    Uses inverse of scorecard scaling formula.
    """
    # log_odds = (score - OFFSET) / FACTOR
    # odds = exp(log_odds)  → odds = good/bad
    # PD = 1 / (1 + odds)
    log_odds = (score - OFFSET) / FACTOR
    odds = np.exp(log_odds)
    pd_val = 1.0 / (1.0 + odds)
    return float(pd_val)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from pipelines.data_loader import load_data

    df, _ = load_data()
    print("Building scorecard...")
    model, scorecard_df, woe_maps, iv_summary, auc, useful_features, intercept_score, coefs = \
        build_scorecard(df)
    print(f"Scorecard AUC: {auc:.4f}")
    print("\nInformation Values:")
    print(iv_summary)
    print("\nScorecard (first 20 rows):")
    print(scorecard_df.head(20))

    scores = score_applicants(df, model, woe_maps, useful_features, intercept_score, coefs)
    print(f"\nScore distribution: mean={scores.mean():.0f}, std={scores.std():.0f}")
    print(f"Score at 600 → PD = {score_to_pd(600):.2%}")
    print(f"Score at 650 → PD = {score_to_pd(650):.2%}")
    print(f"Score at 550 → PD = {score_to_pd(550):.2%}")
