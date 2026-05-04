"""
Player Clustering Model
K-means clustering of NFL players by performance profile.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from typing import Tuple, Dict, List, Optional, Any
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"

POSITION_FEATURES = {
    "QB": [
        "passer_rating",
        "yards_per_attempt",
        "td_int_ratio",
        "completion_pct",
    ],
    "RB": [
        "yards_per_carry",
        "receiving_yards",
        "td_rate_rush",
    ],
    "WR": [
        "yards_per_reception",
        "catch_rate",
        "td_rate_rec",
        "targets",
    ],
    "TE": [
        "yards_per_reception",
        "catch_rate",
        "td_rate_rec",
        "targets",
    ],
}

CLUSTER_NAMES = {
    "QB": {
        0: "Elite Pocket Passer",
        1: "Game Manager",
        2: "Dual Threat Playmaker",
        3: "Developmental",
    },
    "RB": {
        0: "Workhorse Back",
        1: "Pass-Catching Specialist",
        2: "Power Runner",
        3: "Change of Pace",
    },
    "WR": {
        0: "Alpha Receiver",
        1: "Slot Technician",
        2: "Deep Threat Burner",
        3: "Role Player",
    },
    "TE": {
        0: "Receiving TE",
        1: "Blocking TE",
        2: "Flex Weapon",
        3: "Developmental",
    },
}

CLUSTER_DESCRIPTIONS = {
    "QB": {
        0: "High completion %, excellent yards/attempt, elite passer rating. Consistent pocket presence.",
        1: "Conservative decision-making, lower volume, limits turnovers. Manages the offense.",
        2: "Adds rushing dimension, dynamic playmaker, varies by situation.",
        3: "Inconsistent metrics, still developing NFL-level skills.",
    },
    "RB": {
        0: "High carry volume, strong yards/carry, touchdown producer. Every-down back.",
        1: "Excellent receiving skills, lower rushing volume, mismatch in pass game.",
        2: "Physical runner, short-yardage specialist, high yards-after-contact.",
        3: "Rotational role, situational usage, part of a committee.",
    },
    "WR": {
        0: "High target share, top receiving yards, go-to option in the passing game.",
        1: "Precision routes in the slot, high catch rate, YAC specialist.",
        2: "Big play threat, deep routes, high air yards per target.",
        3: "Limited snaps, roster filler, special teams contributor.",
    },
    "TE": {
        0: "Primary passing target, big receiving numbers, matchup nightmare.",
        1: "Run-blocking specialist, limited receiving role, physical presence.",
        2: "Versatile H-back, used in multiple alignments, solid contributor.",
        3: "Roster depth, minimal statistical impact.",
    },
}


def _get_features_for_position(df: pd.DataFrame, position: str) -> List[str]:
    """Return available feature columns for a given position."""
    wanted = POSITION_FEATURES.get(position, POSITION_FEATURES["WR"])
    return [f for f in wanted if f in df.columns]


def _prepare_clustering_data(df: pd.DataFrame, position: str,
                              min_games: int = 4) -> Tuple[pd.DataFrame, List[str]]:
    """Filter and prepare data for clustering."""
    pos_df = df[df["position"] == position].copy()

    if "games" in pos_df.columns:
        pos_df = pos_df[pos_df["games"] >= min_games]

    features = _get_features_for_position(pos_df, position)

    if not features:
        return pd.DataFrame(), []

    # Drop rows with all-NaN features
    pos_df = pos_df.dropna(subset=features, how="all")
    pos_df[features] = pos_df[features].fillna(0)

    # Clip extreme outliers (3 IQR)
    for feat in features:
        q1 = pos_df[feat].quantile(0.01)
        q99 = pos_df[feat].quantile(0.99)
        pos_df[feat] = pos_df[feat].clip(q1, q99)

    return pos_df, features


def cluster_players(
    df: pd.DataFrame,
    position: str,
    n_clusters: int = 4,
    season: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[int, str], Dict[int, str]]:
    """
    Cluster players at a given position using K-means.

    Parameters
    ----------
    df : DataFrame of season-aggregated player stats
    position : 'QB', 'RB', 'WR', or 'TE'
    n_clusters : number of clusters (default 4)
    season : if provided, filter to that season only

    Returns
    -------
    result_df : df with 'cluster', 'cluster_name', 'pca_x', 'pca_y' added
    cluster_names : dict mapping cluster_id -> name
    cluster_descriptions : dict mapping cluster_id -> description
    """
    if season is not None and "season" in df.columns:
        df_filtered = df[df["season"] == season].copy()
    else:
        df_filtered = df.copy()

    pos_df, features = _prepare_clustering_data(df_filtered, position)

    if pos_df.empty or len(pos_df) < n_clusters:
        # Return input with placeholder clusters
        fallback = df_filtered[df_filtered["position"] == position].copy()
        if fallback.empty:
            return fallback, CLUSTER_NAMES.get(position, {}), CLUSTER_DESCRIPTIONS.get(position, {})
        fallback["cluster"] = 0
        fallback["cluster_name"] = "Insufficient Data"
        fallback["pca_x"] = 0.0
        fallback["pca_y"] = 0.0
        return fallback, {0: "Insufficient Data"}, {0: "Not enough players to cluster."}

    X = pos_df[features].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # K-means clustering
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    raw_labels = km.fit_predict(X_scaled)

    # Sort clusters by first feature (highest = cluster 0)
    # This makes cluster 0 consistently the "best" cluster
    centers = km.cluster_centers_
    center_scores = centers[:, 0]  # first feature as proxy for quality
    sorted_order = np.argsort(-center_scores)  # descending
    remap = {old: new for new, old in enumerate(sorted_order)}
    labels = np.array([remap[lbl] for lbl in raw_labels])

    # PCA for 2D visualization
    n_components = min(2, X_scaled.shape[1])
    pca = PCA(n_components=2, random_state=42)
    if X_scaled.shape[1] >= 2:
        coords = pca.fit_transform(X_scaled)
    else:
        coords = np.column_stack([X_scaled[:, 0], np.zeros(len(X_scaled))])

    pos_df = pos_df.copy()
    pos_df["cluster"] = labels
    pos_df["pca_x"] = coords[:, 0]
    pos_df["pca_y"] = coords[:, 1]

    # Assign cluster names and descriptions
    names = CLUSTER_NAMES.get(position, {i: f"Cluster {i}" for i in range(n_clusters)})
    descs = CLUSTER_DESCRIPTIONS.get(position, {i: "" for i in range(n_clusters)})

    pos_df["cluster_name"] = pos_df["cluster"].map(names).fillna("Other")

    return pos_df, names, descs


def get_player_profile(df: pd.DataFrame, player_name: str,
                        position: str) -> Dict[str, Any]:
    """Return a player's statistics and cluster assignment."""
    player_df = df[
        (df["player_name"] == player_name) & (df["position"] == position)
    ].sort_values("season", ascending=False)

    if player_df.empty:
        return {}

    latest = player_df.iloc[0]
    features = _get_features_for_position(player_df, position)

    profile = {
        "player_name": player_name,
        "position": position,
        "team": latest.get("team", "N/A"),
        "season": latest.get("season", "N/A"),
        "cluster": int(latest.get("cluster", 0)) if "cluster" in latest.index else None,
        "cluster_name": latest.get("cluster_name", "N/A"),
        "stats": {f: float(latest.get(f, 0)) for f in features},
    }
    return profile


def get_cluster_centroids(df: pd.DataFrame, position: str,
                           n_clusters: int = 4) -> pd.DataFrame:
    """Return centroid stat values for each cluster as a summary table."""
    pos_df, features = _prepare_clustering_data(df, position)
    if pos_df.empty or "cluster" not in pos_df.columns:
        return pd.DataFrame()

    centroid_df = pos_df.groupby("cluster")[features].mean().reset_index()
    names = CLUSTER_NAMES.get(position, {})
    centroid_df["cluster_name"] = centroid_df["cluster"].map(names)
    return centroid_df
