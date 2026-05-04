"""
Data loading and feature engineering pipeline for Last Mile Fulfillment Analytics.

Attempts to load the real Olist Brazilian E-Commerce CSVs from data/.
Falls back to deterministic synthetic data (seed=42) if any file is missing.

Public API
----------
get_data() -> tuple[pd.DataFrame, bool]
    Returns (df, is_real_data).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"

sys.path.insert(0, str(ROOT))
from shared.config import BRAZIL_STATES, SLA_BREACH_THRESHOLD_DAYS

# ── Required CSV files ────────────────────────────────────────────────────────
REQUIRED_FILES = {
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
}


# ── Public entry point ────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading fulfillment data…")
def get_data() -> tuple[pd.DataFrame, bool]:
    """
    Load and feature-engineer the fulfillment dataset.

    Returns
    -------
    df : pd.DataFrame
        Merged, feature-engineered dataframe.
    is_real_data : bool
        True if loaded from Olist CSVs, False if synthetic.
    """
    all_present = all((DATA_DIR / fname).exists() for fname in REQUIRED_FILES.values())

    if all_present:
        try:
            df = _load_real_data()
            df = _engineer_features(df)
            return df, True
        except Exception:
            pass  # fall through to synthetic

    df = _generate_synthetic_data()
    df = _engineer_features(df)
    return df, False


# ── Real data loader ──────────────────────────────────────────────────────────

def _load_real_data() -> pd.DataFrame:
    """Merge the five Olist CSVs into a single raw dataframe."""
    orders = pd.read_csv(DATA_DIR / REQUIRED_FILES["orders"], low_memory=False)
    items = pd.read_csv(DATA_DIR / REQUIRED_FILES["items"], low_memory=False)
    reviews = pd.read_csv(DATA_DIR / REQUIRED_FILES["reviews"], low_memory=False)
    customers = pd.read_csv(DATA_DIR / REQUIRED_FILES["customers"], low_memory=False)
    sellers = pd.read_csv(DATA_DIR / REQUIRED_FILES["sellers"], low_memory=False)

    # Keep only delivered orders with full timestamp information
    orders = orders[orders["order_status"] == "delivered"].copy()

    ts_cols = [
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    for col in ts_cols:
        orders[col] = pd.to_datetime(orders[col])

    orders = orders.dropna(subset=ts_cols)

    # Aggregate items: sum price + freight per order, take first seller_id
    items_agg = (
        items.groupby("order_id")
        .agg(
            price=("price", "sum"),
            freight_value=("freight_value", "sum"),
            seller_id=("seller_id", "first"),
        )
        .reset_index()
    )

    # Aggregate reviews: take the first (most recent) review score per order
    reviews_agg = (
        reviews.sort_values("review_creation_date", ascending=False)
        .drop_duplicates("order_id")
        [["order_id", "review_score"]]
    )

    # Merge everything
    df = (
        orders
        .merge(items_agg, on="order_id", how="left")
        .merge(reviews_agg, on="order_id", how="left")
        .merge(
            customers[["customer_id", "customer_state"]],
            on="customer_id",
            how="left",
        )
        .merge(
            sellers[["seller_id", "seller_state"]],
            on="seller_id",
            how="left",
        )
    )

    df["review_score"] = df["review_score"].fillna(3.0)
    df["price"] = df["price"].fillna(df["price"].median())
    df["freight_value"] = df["freight_value"].fillna(df["freight_value"].median())
    df["customer_state"] = df["customer_state"].fillna("SP")
    df["seller_state"] = df["seller_state"].fillna("SP")

    # Rename timestamps for uniform downstream usage
    df = df.rename(
        columns={
            "order_purchase_timestamp": "purchase_timestamp",
            "order_delivered_customer_date": "delivery_timestamp",
            "order_estimated_delivery_date": "estimated_delivery_timestamp",
        }
    )

    return df


# ── Synthetic data generator ──────────────────────────────────────────────────

def _generate_synthetic_data(n_orders: int = 100_000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a realistic synthetic fulfillment dataset.

    Statistical properties
    ----------------------
    - Delivery days: mean ~12, std ~5, range 1–60
    - ~25% late delivery rate
    - CSAT 1-5 inversely correlated with delay
    - 5 Brazilian states with SP being the largest
    - 200 unique sellers
    - Purchase dates spanning ~2 years ending 2023-09-01
    """
    rng = np.random.default_rng(seed)

    # ── Order IDs ─────────────────────────────────────────────────────────────
    order_ids = [f"ORD{str(i).zfill(8)}" for i in range(n_orders)]

    # ── Purchase timestamps ───────────────────────────────────────────────────
    # Span 2021-09-01 to 2023-08-31 (731 days)
    base_date = pd.Timestamp("2021-09-01")
    purchase_offsets_days = rng.integers(0, 730, size=n_orders)

    # Inject intra-day hour with business-hours peak (9am–9pm)
    hour_weights = np.array(
        [0.5, 0.3, 0.2, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 4.0,   # 0–9
         5.0, 5.5, 6.0, 5.5, 5.0, 5.5, 6.0, 6.5, 6.0, 5.0,   # 10–19
         4.0, 3.0, 2.0, 1.0]                                     # 20–23
    )
    hour_weights /= hour_weights.sum()
    purchase_hours = rng.choice(24, size=n_orders, p=hour_weights)
    purchase_minutes = rng.integers(0, 60, size=n_orders)

    purchase_timestamps = [
        base_date
        + pd.Timedelta(days=int(d))
        + pd.Timedelta(hours=int(h))
        + pd.Timedelta(minutes=int(m))
        for d, h, m in zip(purchase_offsets_days, purchase_hours, purchase_minutes)
    ]

    # ── Estimated delivery days (from purchase) ───────────────────────────────
    # Sellers promise 8–20 days depending on state pair complexity
    estimated_days = rng.integers(8, 21, size=n_orders).astype(float)

    # ── Actual delivery days ──────────────────────────────────────────────────
    # Base: log-normal centred at ~12 days
    base_delivery = rng.lognormal(mean=np.log(10), sigma=0.45, size=n_orders)
    base_delivery = np.clip(base_delivery, 1, 60)

    # ~25% of orders are late (delivery > estimated)
    is_late_mask = rng.random(n_orders) < 0.25
    # Late orders: add extra delay drawn from exponential distribution
    extra_delay = rng.exponential(scale=4.0, size=n_orders)
    extra_delay = np.clip(extra_delay, 0, 30)

    delivery_days_raw = np.where(
        is_late_mask,
        estimated_days + extra_delay + rng.uniform(0.5, 2, size=n_orders),
        base_delivery,
    )
    delivery_days_raw = np.clip(delivery_days_raw, 1, 60)

    # ── Geographic distribution ───────────────────────────────────────────────
    state_probs = [0.40, 0.20, 0.15, 0.13, 0.12]  # SP dominant
    customer_states = rng.choice(BRAZIL_STATES, size=n_orders, p=state_probs)
    seller_states = rng.choice(BRAZIL_STATES, size=n_orders, p=state_probs)

    # ── Sellers ───────────────────────────────────────────────────────────────
    n_sellers = 200
    seller_ids = [f"SEL{str(i).zfill(4)}" for i in range(n_sellers)]
    # Pareto-like distribution: top 20% of sellers handle 80% of orders
    seller_weights = rng.exponential(scale=1.0, size=n_sellers)
    seller_weights /= seller_weights.sum()
    order_seller_ids = rng.choice(seller_ids, size=n_orders, p=seller_weights)

    # ── Price and freight ─────────────────────────────────────────────────────
    prices = rng.lognormal(mean=np.log(80), sigma=0.8, size=n_orders)
    prices = np.clip(prices, 5, 2000)
    # Freight loosely correlated with delivery days (longer distance = more freight)
    freight_base = rng.lognormal(mean=np.log(18), sigma=0.5, size=n_orders)
    freight_values = freight_base * (1 + 0.03 * delivery_days_raw)
    freight_values = np.clip(freight_values, 3, 200)

    # ── CSAT (review_score) ───────────────────────────────────────────────────
    # Start with a base score inversely correlated with delay
    delay_days_raw = delivery_days_raw - estimated_days
    # Normalise delay impact: each extra day reduces base score
    base_score = 4.5 - 0.15 * np.clip(delay_days_raw, 0, 20)
    base_score += rng.normal(0, 0.5, size=n_orders)
    base_score = np.clip(base_score, 1.0, 5.0)
    review_scores = np.round(base_score).astype(int)
    review_scores = np.clip(review_scores, 1, 5)

    # ── Assemble raw dataframe ────────────────────────────────────────────────
    delivery_timestamps = [
        pt + pd.Timedelta(days=float(d))
        for pt, d in zip(purchase_timestamps, delivery_days_raw)
    ]
    estimated_delivery_timestamps = [
        pt + pd.Timedelta(days=float(d))
        for pt, d in zip(purchase_timestamps, estimated_days)
    ]

    df = pd.DataFrame(
        {
            "order_id": order_ids,
            "seller_id": order_seller_ids,
            "customer_id": [f"CUS{str(i).zfill(8)}" for i in range(n_orders)],
            "purchase_timestamp": purchase_timestamps,
            "delivery_timestamp": delivery_timestamps,
            "estimated_delivery_timestamp": estimated_delivery_timestamps,
            "price": prices,
            "freight_value": freight_values,
            "review_score": review_scores,
            "customer_state": customer_states,
            "seller_state": seller_states,
        }
    )

    return df


# ── Feature engineering ───────────────────────────────────────────────────────

def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all derived columns used downstream by models and pages.

    Adds
    ----
    delivery_days, estimated_days, delay_days, is_late, sla_breach,
    freight_ratio, purchase_month, purchase_dayofweek, purchase_hour
    """
    df = df.copy()

    # Ensure datetime types
    for col in ["purchase_timestamp", "delivery_timestamp", "estimated_delivery_timestamp"]:
        df[col] = pd.to_datetime(df[col])

    # Core delivery metrics
    df["delivery_days"] = (
        (df["delivery_timestamp"] - df["purchase_timestamp"])
        .dt.total_seconds() / 86_400
    ).round(2)

    df["estimated_days"] = (
        (df["estimated_delivery_timestamp"] - df["purchase_timestamp"])
        .dt.total_seconds() / 86_400
    ).round(2)

    df["delay_days"] = (df["delivery_days"] - df["estimated_days"]).round(2)
    df["is_late"] = df["delay_days"] > 0
    df["sla_breach"] = df["delay_days"] > SLA_BREACH_THRESHOLD_DAYS

    # Cost ratio
    df["freight_ratio"] = (df["freight_value"] / (df["price"] + 0.01)).round(4)
    df["freight_ratio"] = df["freight_ratio"].clip(upper=5.0)

    # Temporal features
    df["purchase_month"] = df["purchase_timestamp"].dt.to_period("M").astype(str)
    df["purchase_dayofweek"] = df["purchase_timestamp"].dt.dayofweek   # 0=Mon
    df["purchase_hour"] = df["purchase_timestamp"].dt.hour

    # State columns (ensure str)
    df["customer_state"] = df["customer_state"].astype(str).str.upper().str.strip()
    df["seller_state"] = df["seller_state"].astype(str).str.upper().str.strip()

    # Numeric review score (some real-data rows may be float)
    df["review_score"] = pd.to_numeric(df["review_score"], errors="coerce").fillna(3).clip(1, 5)

    # Guard against edge-case negatives from timestamp noise
    df["delivery_days"] = df["delivery_days"].clip(lower=0.5)
    df["estimated_days"] = df["estimated_days"].clip(lower=0.5)

    return df
