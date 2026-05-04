"""
Data loading and feature engineering pipeline.
Loads Home Credit Default Risk data from CSV files if available,
otherwise generates realistic synthetic credit data.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

DATA_DIR = Path(__file__).parent.parent / "data"

SEED = 42
N_SYNTHETIC = 50_000


def _generate_synthetic_data(n: int = N_SYNTHETIC, seed: int = SEED) -> pd.DataFrame:
    """Generate realistic synthetic credit application data."""
    rng = np.random.default_rng(seed)

    # Unique applicant IDs
    sk_id = np.arange(100001, 100001 + n)

    # External credit scores (strong negative correlation with default)
    ext1 = rng.beta(3, 1.5, n)  # skew toward higher values
    ext2 = rng.beta(3, 1.5, n)
    ext3 = rng.beta(2.5, 1.5, n)

    # Add some missingness (~30% for EXT_SOURCE_1, ~10% for others)
    mask1 = rng.random(n) < 0.30
    mask3 = rng.random(n) < 0.10
    ext1_with_nan = ext1.copy().astype(float)
    ext3_with_nan = ext3.copy().astype(float)
    ext1_with_nan[mask1] = np.nan
    ext3_with_nan[mask3] = np.nan

    # Default probability driven by ext sources + noise
    ext_mean = np.nanmean(np.stack([ext1, ext2, ext3], axis=1), axis=1)
    logit = -4.5 + 3.5 * (1 - ext_mean) + rng.normal(0, 0.6, n)
    prob_default = 1 / (1 + np.exp(-logit))
    target = (rng.random(n) < prob_default).astype(int)

    # Loan and income amounts — log-normal
    amt_income = np.exp(rng.normal(np.log(150_000), 0.6, n)).clip(30_000, 500_000)
    amt_credit = np.exp(rng.normal(np.log(500_000), 0.7, n)).clip(50_000, 3_000_000)
    # Annuity: credit / (term in months, 24-120)
    term_months = rng.integers(24, 121, n)
    amt_annuity = amt_credit / term_months

    # Age in days (negative)
    age_days = -rng.integers(7_000, 20_001, n)

    # Days employed: negative = employed, 365243 = unemployed (~15%)
    employed_raw = -rng.integers(0, 10_001, n)
    unemployed_mask = rng.random(n) < 0.15
    days_employed = np.where(unemployed_mask, 365243, employed_raw)

    # Categorical features
    genders = rng.choice(["M", "F"], n, p=[0.40, 0.60])

    education_types = rng.choice(
        ["Secondary / secondary special", "Higher education",
         "Incomplete higher", "Lower secondary", "Academic degree"],
        n, p=[0.55, 0.30, 0.09, 0.05, 0.01]
    )

    income_types = rng.choice(
        ["Working", "Commercial associate", "Pensioner", "State servant", "Unemployed"],
        n, p=[0.52, 0.23, 0.17, 0.07, 0.01]
    )

    contract_types = rng.choice(
        ["Cash loans", "Revolving loans"],
        n, p=[0.90, 0.10]
    )

    region_ratings = rng.choice([1, 2, 3], n, p=[0.15, 0.55, 0.30])

    # Bureau features
    bureau_active_credits = rng.integers(0, 11, n)
    # Defaults tend to have more overdue days
    bureau_avg_days_overdue = np.where(
        target == 1,
        rng.exponential(20, n),
        rng.exponential(3, n)
    ).clip(0, 200)

    # Previous application features
    prev_app_count = rng.integers(0, 16, n)
    prev_approved_rate = rng.beta(5, 2, n)  # skew toward approval
    # Reduce approval rate for high-risk
    prev_approved_rate = np.where(
        target == 1,
        prev_approved_rate * rng.uniform(0.4, 0.9, n),
        prev_approved_rate
    ).clip(0, 1)

    df = pd.DataFrame({
        "SK_ID_CURR": sk_id,
        "TARGET": target,
        "AMT_CREDIT": amt_credit.round(2),
        "AMT_INCOME_TOTAL": amt_income.round(2),
        "AMT_ANNUITY": amt_annuity.round(2),
        "DAYS_BIRTH": age_days,
        "DAYS_EMPLOYED": days_employed,
        "CODE_GENDER": genders,
        "NAME_EDUCATION_TYPE": education_types,
        "NAME_INCOME_TYPE": income_types,
        "NAME_CONTRACT_TYPE": contract_types,
        "REGION_RATING_CLIENT": region_ratings,
        "EXT_SOURCE_1": ext1_with_nan.round(6),
        "EXT_SOURCE_2": ext2.round(6),
        "EXT_SOURCE_3": ext3_with_nan.round(6),
        "bureau_active_credits": bureau_active_credits,
        "bureau_avg_days_overdue": bureau_avg_days_overdue.round(2),
        "prev_application_count": prev_app_count,
        "prev_approved_rate": prev_approved_rate.round(4),
    })

    return df


def _load_real_data() -> pd.DataFrame | None:
    """Try to load real Home Credit CSV files. Returns None if not found."""
    train_path = DATA_DIR / "application_train.csv"
    if not train_path.exists():
        return None

    print("Loading real Home Credit data...")
    df = pd.read_csv(train_path)

    # Join bureau summary if available
    bureau_path = DATA_DIR / "bureau.csv"
    if bureau_path.exists():
        bureau = pd.read_csv(bureau_path)
        bureau_agg = bureau.groupby("SK_ID_CURR").agg(
            bureau_active_credits=("CREDIT_ACTIVE", lambda x: (x == "Active").sum()),
            bureau_avg_days_overdue=("CREDIT_DAY_OVERDUE", "mean"),
        ).reset_index()
        df = df.merge(bureau_agg, on="SK_ID_CURR", how="left")
    else:
        df["bureau_active_credits"] = 0
        df["bureau_avg_days_overdue"] = 0.0

    # Join previous application summary if available
    prev_path = DATA_DIR / "previous_application.csv"
    if prev_path.exists():
        prev = pd.read_csv(prev_path)
        prev_agg = prev.groupby("SK_ID_CURR").agg(
            prev_application_count=("SK_ID_PREV", "count"),
            prev_approved_rate=("NAME_CONTRACT_STATUS",
                                lambda x: (x == "Approved").mean()),
        ).reset_index()
        df = df.merge(prev_agg, on="SK_ID_CURR", how="left")
    else:
        df["prev_application_count"] = 0
        df["prev_approved_rate"] = 0.5

    # Fill NaN bureau columns
    df["bureau_active_credits"] = df["bureau_active_credits"].fillna(0)
    df["bureau_avg_days_overdue"] = df["bureau_avg_days_overdue"].fillna(0.0)
    df["prev_application_count"] = df["prev_application_count"].fillna(0)
    df["prev_approved_rate"] = df["prev_approved_rate"].fillna(0.5)

    return df


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features to dataframe."""
    df = df.copy()

    # Age
    df["age_years"] = np.abs(df["DAYS_BIRTH"]) / 365.25

    # Debt and payment ratios
    df["debt_to_income"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"].replace(0, np.nan)
    df["annuity_to_income"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"].replace(0, np.nan)
    df["credit_duration_years"] = (
        df["AMT_CREDIT"] / df["AMT_ANNUITY"].replace(0, np.nan) / 12
    )

    # Employment years (cap at 40, 0 if unemployed)
    employed_flag = df["DAYS_EMPLOYED"] != 365243
    df["employed_years"] = np.where(
        employed_flag,
        (np.abs(df["DAYS_EMPLOYED"]) / 365.25).clip(0, 40),
        0.0
    )

    # Income per person (placeholder — would use CNT_FAM_MEMBERS if real data)
    df["income_per_person"] = df["AMT_INCOME_TOTAL"]

    # External source mean (handle missingness)
    ext_cols = [c for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"] if c in df.columns]
    df["ext_source_mean"] = df[ext_cols].mean(axis=1)

    # Fill individual ext sources with their median for modelling
    for col in ext_cols:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)

    # Risk tier based on ext_source_mean percentiles
    p20 = df["ext_source_mean"].quantile(0.20)
    p40 = df["ext_source_mean"].quantile(0.40)
    p60 = df["ext_source_mean"].quantile(0.60)
    p80 = df["ext_source_mean"].quantile(0.80)

    # Lower ext_source_mean = higher risk
    def _assign_tier(val):
        if val >= p80:
            return "Low"
        elif val >= p60:
            return "Medium"
        elif val >= p40:
            return "High"
        else:
            return "Critical"

    df["risk_tier"] = df["ext_source_mean"].apply(_assign_tier)

    # Clip extreme ratios
    df["debt_to_income"] = df["debt_to_income"].clip(0, 20).fillna(5.0)
    df["annuity_to_income"] = df["annuity_to_income"].clip(0, 1).fillna(0.1)
    df["credit_duration_years"] = df["credit_duration_years"].clip(0, 30).fillna(5.0)

    return df


def load_data() -> tuple[pd.DataFrame, bool]:
    """
    Load and engineer credit data.

    Returns
    -------
    df : pd.DataFrame
        Fully engineered dataframe ready for modelling.
    is_real_data : bool
        True if loaded from real Home Credit CSV files.
    """
    raw = _load_real_data()
    is_real = raw is not None

    if raw is None:
        raw = _generate_synthetic_data()

    df = _engineer_features(raw)
    return df, is_real


# Streamlit-cached version
try:
    import streamlit as st

    @st.cache_data(show_spinner="Loading credit data...")
    def load_data_cached() -> tuple[pd.DataFrame, bool]:
        return load_data()

except ImportError:
    load_data_cached = load_data


if __name__ == "__main__":
    df, is_real = load_data()
    print(f"Loaded {'REAL' if is_real else 'SYNTHETIC'} data: {len(df):,} rows")
    print(f"Default rate: {df['TARGET'].mean():.2%}")
    print(f"Columns: {list(df.columns)}")
    print(df[["AMT_CREDIT", "AMT_INCOME_TOTAL", "age_years",
              "debt_to_income", "risk_tier"]].describe())
