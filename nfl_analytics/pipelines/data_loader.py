"""
NFL Data Loading Pipeline
Loads real data via nfl_data_py, falls back to synthetic data if unavailable.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any

SEASONS = [2021, 2022, 2023, 2024]

NFL_TEAMS = [
    ("ARI", "Arizona Cardinals", "NFC West"),
    ("ATL", "Atlanta Falcons", "NFC South"),
    ("BAL", "Baltimore Ravens", "AFC North"),
    ("BUF", "Buffalo Bills", "AFC East"),
    ("CAR", "Carolina Panthers", "NFC South"),
    ("CHI", "Chicago Bears", "NFC North"),
    ("CIN", "Cincinnati Bengals", "AFC North"),
    ("CLE", "Cleveland Browns", "AFC North"),
    ("DAL", "Dallas Cowboys", "NFC East"),
    ("DEN", "Denver Broncos", "AFC West"),
    ("DET", "Detroit Lions", "NFC North"),
    ("GB", "Green Bay Packers", "NFC North"),
    ("HOU", "Houston Texans", "AFC South"),
    ("IND", "Indianapolis Colts", "AFC South"),
    ("JAX", "Jacksonville Jaguars", "AFC South"),
    ("KC", "Kansas City Chiefs", "AFC West"),
    ("LAC", "Los Angeles Chargers", "AFC West"),
    ("LA", "Los Angeles Rams", "NFC West"),
    ("LV", "Las Vegas Raiders", "AFC West"),
    ("MIA", "Miami Dolphins", "AFC East"),
    ("MIN", "Minnesota Vikings", "NFC North"),
    ("NE", "New England Patriots", "AFC East"),
    ("NO", "New Orleans Saints", "NFC South"),
    ("NYG", "New York Giants", "NFC East"),
    ("NYJ", "New York Jets", "AFC East"),
    ("PHI", "Philadelphia Eagles", "NFC East"),
    ("PIT", "Pittsburgh Steelers", "AFC North"),
    ("SEA", "Seattle Seahawks", "NFC West"),
    ("SF", "San Francisco 49ers", "NFC West"),
    ("TB", "Tampa Bay Buccaneers", "NFC South"),
    ("TEN", "Tennessee Titans", "AFC South"),
    ("WAS", "Washington Commanders", "NFC East"),
]

TEAM_ABBREVS = [t[0] for t in NFL_TEAMS]
TEAM_NAMES = {t[0]: t[1] for t in NFL_TEAMS}
TEAM_DIVISIONS = {t[0]: t[2] for t in NFL_TEAMS}

# Conferences derived from division
TEAM_CONFERENCES = {t[0]: t[2].split(" ")[0] for t in NFL_TEAMS}

QB_NAMES = [
    ("KC", "Patrick Mahomes"), ("BUF", "Josh Allen"), ("PHI", "Jalen Hurts"),
    ("SF", "Brock Purdy"), ("DAL", "Dak Prescott"), ("CIN", "Joe Burrow"),
    ("LAC", "Justin Herbert"), ("MIA", "Tua Tagovailoa"), ("MIN", "Kirk Cousins"),
    ("GB", "Jordan Love"), ("TB", "Baker Mayfield"), ("DET", "Jared Goff"),
    ("BAL", "Lamar Jackson"), ("HOU", "C.J. Stroud"), ("SEA", "Geno Smith"),
    ("LV", "Aidan O'Connell"), ("DEN", "Bo Nix"), ("NE", "Drake Maye"),
    ("NYJ", "Aaron Rodgers"), ("ATL", "Kirk Cousins"), ("IND", "Anthony Richardson"),
    ("CHI", "Caleb Williams"), ("ARI", "Kyler Murray"), ("NO", "Derek Carr"),
    ("NYG", "Daniel Jones"), ("CAR", "Bryce Young"), ("WAS", "Jayden Daniels"),
    ("TEN", "Will Levis"), ("JAX", "Trevor Lawrence"), ("LA", "Matthew Stafford"),
    ("CLE", "Deshaun Watson"), ("PIT", "Russell Wilson"),
]

RB_NAMES = [
    ("SF", "Christian McCaffrey"), ("DAL", "Tony Pollard"), ("MIA", "Raheem Mostert"),
    ("PHI", "D'Andre Swift"), ("NYG", "Saquon Barkley"), ("DET", "David Montgomery"),
    ("TEN", "Derrick Henry"), ("MIN", "Aaron Jones"), ("JAX", "Travis Etienne"),
    ("CLE", "Nick Chubb"), ("BUF", "James Cook"), ("LA", "Kyren Williams"),
    ("HOU", "Dameon Pierce"), ("TB", "Rachaad White"), ("BAL", "Justice Hill"),
    ("CIN", "Joe Mixon"), ("KC", "Isiah Pacheco"), ("LV", "Josh Jacobs"),
    ("DEN", "Jaleel McLaughlin"), ("NYJ", "Breece Hall"), ("SEA", "Zach Charbonnet"),
    ("GB", "AJ Dillon"), ("CHI", "Roschon Johnson"), ("ARI", "James Conner"),
    ("NO", "Alvin Kamara"), ("CAR", "Miles Sanders"), ("WAS", "Brian Robinson"),
    ("IND", "Jonathan Taylor"), ("ATL", "Bijan Robinson"), ("LAC", "Austin Ekeler"),
    ("PIT", "Najee Harris"), ("NE", "Rhamondre Stevenson"),
]

WR_NAMES = [
    ("MIA", "Tyreek Hill"), ("SF", "Deebo Samuel"), ("DAL", "CeeDee Lamb"),
    ("PHI", "A.J. Brown"), ("MIN", "Justin Jefferson"), ("CIN", "Ja'Marr Chase"),
    ("NYJ", "Davante Adams"), ("LAC", "Keenan Allen"), ("KC", "Rashee Rice"),
    ("DET", "Amon-Ra St. Brown"), ("GB", "Romeo Doubs"), ("SEA", "DK Metcalf"),
    ("BUF", "Stefon Diggs"), ("LA", "Cooper Kupp"), ("TB", "Mike Evans"),
    ("TEN", "DeAndre Hopkins"), ("CHI", "DJ Moore"), ("ARI", "Marquise Brown"),
    ("HOU", "Nico Collins"), ("BAL", "Zay Flowers"), ("DEN", "Courtland Sutton"),
    ("NO", "Chris Olave"), ("ATL", "Drake London"), ("NYG", "Wan'Dale Robinson"),
    ("CAR", "Adam Thielen"), ("IND", "Michael Pittman"), ("JAX", "Calvin Ridley"),
    ("PIT", "Diontae Johnson"), ("WAS", "Terry McLaurin"), ("CLE", "Amari Cooper"),
    ("LV", "Davante Adams"), ("NE", "JuJu Smith-Schuster"),
]


def _generate_synthetic_pbp(seasons: list, rng: np.random.Generator) -> pd.DataFrame:
    """Generate synthetic play-by-play data."""
    rows = []
    team_skill = {abbr: rng.normal(0, 0.15) for abbr in TEAM_ABBREVS}

    for season in seasons:
        for week in range(1, 19):
            matchups = [(TEAM_ABBREVS[i], TEAM_ABBREVS[i + 1])
                        for i in range(0, 32, 2)]
            for home_team, away_team in matchups:
                n_plays = rng.integers(130, 170)
                for play_num in range(n_plays):
                    is_pass = rng.random() < 0.58
                    play_type = "pass" if is_pass else "run"
                    offense = home_team if play_num % 2 == 0 else away_team
                    defense = away_team if play_num % 2 == 0 else home_team
                    skill_bonus = team_skill.get(offense, 0) - team_skill.get(defense, 0)
                    epa = rng.normal(skill_bonus * 0.3, 0.8)
                    down = rng.choice([1, 2, 3, 4], p=[0.42, 0.33, 0.20, 0.05])
                    ydstogo = rng.choice([10, 7, 5, 3, 1], p=[0.55, 0.15, 0.13, 0.10, 0.07])
                    yardline_100 = int(rng.integers(5, 95))
                    seconds_remaining = int(rng.integers(0, 3600))
                    score_diff = int(rng.normal(0, 10))
                    yards = int(rng.normal(5.5 if is_pass else 4.2, 8 if is_pass else 4))
                    rows.append({
                        "season": season,
                        "week": week,
                        "game_id": f"{season}_{week:02d}_{home_team}_{away_team}",
                        "home_team": home_team,
                        "away_team": away_team,
                        "posteam": offense,
                        "defteam": defense,
                        "play_type": play_type,
                        "down": down,
                        "ydstogo": ydstogo,
                        "yardline_100": yardline_100,
                        "yards_gained": yards,
                        "epa": epa,
                        "wpa": epa * 0.02 + rng.normal(0, 0.01),
                        "success": int(epa > 0),
                        "score_differential": score_diff,
                        "game_seconds_remaining": seconds_remaining,
                        "pass_attempt": int(is_pass),
                        "rush_attempt": int(not is_pass),
                        "touchdown": int(rng.random() < 0.04),
                        "interception": int(rng.random() < 0.02 and is_pass),
                        "sack": int(rng.random() < 0.07 and is_pass),
                        "fumble": int(rng.random() < 0.01),
                        "third_down_converted": int(down == 3 and epa > 0),
                        "third_down_failed": int(down == 3 and epa <= 0),
                        "goal_to_go": int(yardline_100 <= 10),
                        "air_yards": int(rng.normal(8, 6)) if is_pass else 0,
                        "yards_after_catch": max(0, int(rng.normal(4, 3))) if is_pass else 0,
                        "qb_scramble": int(rng.random() < 0.03 and is_pass),
                        "penalty": int(rng.random() < 0.10),
                    })
    df = pd.DataFrame(rows)
    return df


def _generate_synthetic_weekly(seasons: list, rng: np.random.Generator) -> pd.DataFrame:
    """Generate synthetic weekly player stats."""
    rows = []
    for season in seasons:
        for week in range(1, 19):
            for abbr, name in QB_NAMES:
                games_played_prob = 0.92
                if rng.random() > games_played_prob:
                    continue
                attempts = int(rng.normal(35, 7))
                comp_pct = rng.normal(0.64, 0.06)
                completions = int(attempts * comp_pct)
                ypa = rng.normal(7.5, 1.5)
                yards = int(attempts * ypa * comp_pct)
                tds = int(rng.poisson(1.8))
                ints = int(rng.poisson(0.6))
                rating = min(158.3, max(0.0,
                    ((comp_pct - 0.3) / 0.2 * 100 +
                     (ypa - 3) / 4 * 100 +
                     tds / attempts / 0.05 * 100 +
                     (0.095 - ints / max(attempts, 1)) / 0.04 * 100) / 4 * 158.3 / 100
                ))
                rush_yards = int(rng.exponential(15))
                rows.append({
                    "season": season, "week": week, "team": abbr,
                    "player_name": name, "position": "QB",
                    "completions": completions, "attempts": attempts,
                    "passing_yards": yards, "passing_tds": tds,
                    "interceptions": ints, "passer_rating": round(rating, 1),
                    "sacks": int(rng.poisson(1.5)), "sack_yards": int(rng.poisson(1.5) * 7),
                    "air_yards_complete": int(rng.normal(220, 50)),
                    "yards_after_catch": int(rng.normal(80, 20)),
                    "rushing_yards": rush_yards, "rushing_tds": int(rush_yards > 20),
                    "carries": int(rush_yards / 6),
                    "targets": 0, "receptions": 0, "receiving_yards": 0, "receiving_tds": 0,
                    "games": 1,
                })
            for abbr, name in RB_NAMES:
                if rng.random() > 0.88:
                    continue
                carries = int(rng.normal(15, 5))
                ypc = rng.normal(4.3, 1.2)
                rush_yards = int(max(0, carries * ypc))
                rush_tds = int(rng.poisson(0.5))
                targets = int(rng.poisson(4))
                receptions = int(targets * rng.normal(0.75, 0.1))
                rec_yards = int(receptions * rng.normal(8, 3))
                rows.append({
                    "season": season, "week": week, "team": abbr,
                    "player_name": name, "position": "RB",
                    "completions": 0, "attempts": 0,
                    "passing_yards": 0, "passing_tds": 0,
                    "interceptions": 0, "passer_rating": 0.0,
                    "sacks": 0, "sack_yards": 0,
                    "air_yards_complete": 0, "yards_after_catch": rec_yards,
                    "rushing_yards": rush_yards, "rushing_tds": rush_tds,
                    "carries": carries,
                    "targets": targets, "receptions": receptions,
                    "receiving_yards": rec_yards, "receiving_tds": int(rng.poisson(0.2)),
                    "games": 1,
                })
            for abbr, name in WR_NAMES:
                if rng.random() > 0.87:
                    continue
                targets = int(rng.normal(7, 3))
                targets = max(0, targets)
                catch_rate = rng.normal(0.65, 0.10)
                receptions = int(targets * catch_rate)
                ypr = rng.normal(13, 4)
                rec_yards = int(max(0, receptions * ypr))
                rows.append({
                    "season": season, "week": week, "team": abbr,
                    "player_name": name, "position": "WR",
                    "completions": 0, "attempts": 0,
                    "passing_yards": 0, "passing_tds": 0,
                    "interceptions": 0, "passer_rating": 0.0,
                    "sacks": 0, "sack_yards": 0,
                    "air_yards_complete": int(rng.normal(rec_yards * 0.6, 20)),
                    "yards_after_catch": int(rng.normal(rec_yards * 0.4, 15)),
                    "rushing_yards": 0, "rushing_tds": 0, "carries": 0,
                    "targets": targets, "receptions": receptions,
                    "receiving_yards": rec_yards,
                    "receiving_tds": int(rng.poisson(0.5)),
                    "games": 1,
                })
    return pd.DataFrame(rows)


def _generate_synthetic_team_stats(seasons: list, rng: np.random.Generator) -> pd.DataFrame:
    """Generate synthetic team-level statistics."""
    rows = []
    team_strength = {abbr: rng.normal(0, 1.0) for abbr in TEAM_ABBREVS}
    elite = ["KC", "BUF", "PHI", "SF", "DAL", "BAL", "CIN", "DET"]
    weak = ["CAR", "ARI", "NE", "NYJ", "LV", "TEN", "CHI", "NYG"]
    for abbr in elite:
        team_strength[abbr] += rng.normal(1.0, 0.3)
    for abbr in weak:
        team_strength[abbr] -= rng.normal(0.8, 0.3)

    for season in seasons:
        for abbr in TEAM_ABBREVS:
            strength = team_strength[abbr]
            wins_base = 8.5 + strength * 2.5
            wins = int(np.clip(rng.normal(wins_base, 2.0), 2, 15))
            losses = 17 - wins
            ties = 0
            pts_for = int(rng.normal(24 + strength * 3, 4))
            pts_against = int(rng.normal(24 - strength * 2, 4))
            pts_for = max(12, min(pts_for, 42))
            pts_against = max(12, min(pts_against, 42))
            rows.append({
                "season": season,
                "team": abbr,
                "team_name": TEAM_NAMES[abbr],
                "division": TEAM_DIVISIONS[abbr],
                "conference": TEAM_CONFERENCES[abbr],
                "wins": wins,
                "losses": losses,
                "ties": ties,
                "win_pct": round(wins / 17, 3),
                "points_for": pts_for * 17,
                "points_against": pts_against * 17,
                "point_differential": (pts_for - pts_against) * 17,
                "pts_for_per_game": pts_for,
                "pts_against_per_game": pts_against,
                "off_epa_per_play": round(rng.normal(strength * 0.05, 0.08), 4),
                "def_epa_per_play": round(rng.normal(-strength * 0.04, 0.08), 4),
                "pass_epa": round(rng.normal(strength * 0.06, 0.10), 4),
                "rush_epa": round(rng.normal(strength * 0.03, 0.07), 4),
                "yards_per_play_off": round(rng.normal(5.6 + strength * 0.3, 0.5), 2),
                "yards_per_play_def": round(rng.normal(5.6 - strength * 0.2, 0.5), 2),
                "third_down_pct": round(rng.normal(0.41 + strength * 0.02, 0.05), 3),
                "red_zone_td_pct": round(rng.normal(0.58 + strength * 0.03, 0.07), 3),
                "turnover_diff": int(rng.normal(strength * 3, 5)),
                "sacks_for": int(rng.normal(40 + strength * 5, 8)),
                "sacks_against": int(rng.normal(40 - strength * 4, 8)),
                "sos": round(rng.normal(0.500, 0.030), 3),
                "time_of_possession_avg": round(rng.normal(30.0, 2.5), 1),
            })
    return pd.DataFrame(rows)


def _engineer_pbp_features(pbp_df: pd.DataFrame) -> pd.DataFrame:
    """Engineer features from play-by-play data."""
    df = pbp_df.copy()

    # Ensure numeric columns
    numeric_cols = ["epa", "yards_gained", "pass_attempt", "rush_attempt",
                    "success", "down", "ydstogo", "yardline_100",
                    "third_down_converted", "third_down_failed",
                    "touchdown", "interception", "sack", "goal_to_go"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Distance buckets for heatmap analysis
    df["distance_bucket"] = pd.cut(
        df["ydstogo"].clip(1, 20),
        bins=[0, 2, 5, 9, 14, 20],
        labels=["1-2", "3-5", "6-9", "10-14", "15+"]
    )

    # Yardline zone
    df["field_zone"] = pd.cut(
        df["yardline_100"],
        bins=[0, 20, 40, 60, 80, 100],
        labels=["Opp 0-20", "Opp 21-40", "Midfield", "Own 21-40", "Own 0-20"]
    )

    # Quarter from seconds remaining
    if "game_seconds_remaining" in df.columns:
        df["quarter"] = pd.cut(
            df["game_seconds_remaining"],
            bins=[-1, 900, 1800, 2700, 3600],
            labels=["Q4", "Q3", "Q2", "Q1"]
        )

    return df


def _compute_team_pbp_stats(pbp_df: pd.DataFrame) -> pd.DataFrame:
    """Compute team-level EPA stats from PBP data."""
    if pbp_df.empty:
        return pd.DataFrame()

    off_stats = pbp_df.groupby(["season", "posteam"]).agg(
        off_epa_per_play=("epa", "mean"),
        off_success_rate=("success", "mean"),
        off_yards_per_play=("yards_gained", "mean"),
        pass_attempts=("pass_attempt", "sum"),
        rush_attempts=("rush_attempt", "sum"),
        third_down_conv=("third_down_converted", "sum"),
        third_down_total=("third_down_failed", lambda x:
            x.sum() + pbp_df.loc[x.index, "third_down_converted"].sum()),
        total_plays=("epa", "count"),
    ).reset_index().rename(columns={"posteam": "team"})

    def_stats = pbp_df.groupby(["season", "defteam"]).agg(
        def_epa_per_play=("epa", "mean"),
        def_success_rate=("success", "mean"),
        def_yards_per_play=("yards_gained", "mean"),
    ).reset_index().rename(columns={"defteam": "team"})

    merged = off_stats.merge(def_stats, on=["season", "team"], how="outer")

    # Pass-run ratio
    merged["pass_ratio"] = merged["pass_attempts"] / (
        merged["pass_attempts"] + merged["rush_attempts"]
    ).replace(0, np.nan)

    # Third down pct
    merged["third_down_pct"] = merged["third_down_conv"] / merged["third_down_total"].replace(0, np.nan)

    return merged


def _compute_player_season_totals(weekly_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate weekly stats to season totals with efficiency metrics."""
    if weekly_df.empty:
        return pd.DataFrame()

    agg_dict = {
        "games": "sum",
        "completions": "sum",
        "attempts": "sum",
        "passing_yards": "sum",
        "passing_tds": "sum",
        "interceptions": "sum",
        "rushing_yards": "sum",
        "rushing_tds": "sum",
        "carries": "sum",
        "targets": "sum",
        "receptions": "sum",
        "receiving_yards": "sum",
        "receiving_tds": "sum",
        "passer_rating": "mean",
    }
    # Only aggregate columns that exist
    agg_dict = {k: v for k, v in agg_dict.items() if k in weekly_df.columns}

    season_df = weekly_df.groupby(
        ["season", "player_name", "position", "team"]
    ).agg(agg_dict).reset_index()

    # Efficiency metrics
    with np.errstate(divide="ignore", invalid="ignore"):
        if all(c in season_df.columns for c in ["passing_yards", "attempts"]):
            season_df["yards_per_attempt"] = np.where(
                season_df["attempts"] > 0,
                season_df["passing_yards"] / season_df["attempts"], 0
            )
            season_df["completion_pct"] = np.where(
                season_df["attempts"] > 0,
                season_df["completions"] / season_df["attempts"], 0
            )
            season_df["td_int_ratio"] = np.where(
                season_df["interceptions"] > 0,
                season_df["passing_tds"] / season_df["interceptions"],
                season_df["passing_tds"].astype(float)
            )
            season_df["air_yards_per_attempt"] = np.where(
                season_df["attempts"] > 0,
                season_df.get("air_yards_complete", pd.Series(0, index=season_df.index)) / season_df["attempts"],
                0
            )

        if all(c in season_df.columns for c in ["rushing_yards", "carries"]):
            season_df["yards_per_carry"] = np.where(
                season_df["carries"] > 0,
                season_df["rushing_yards"] / season_df["carries"], 0
            )
            season_df["td_rate_rush"] = np.where(
                season_df["carries"] > 0,
                season_df["rushing_tds"] / season_df["carries"], 0
            )

        if all(c in season_df.columns for c in ["receiving_yards", "receptions"]):
            season_df["yards_per_reception"] = np.where(
                season_df["receptions"] > 0,
                season_df["receiving_yards"] / season_df["receptions"], 0
            )
            season_df["catch_rate"] = np.where(
                season_df["targets"] > 0,
                season_df["receptions"] / season_df["targets"], 0
            )
            season_df["td_rate_rec"] = np.where(
                season_df["targets"] > 0,
                season_df["receiving_tds"] / season_df["targets"], 0
            )

        # Per-game averages for key stats
        if "games" in season_df.columns:
            for stat in ["passing_yards", "rushing_yards", "receiving_yards",
                         "passing_tds", "rushing_tds", "receiving_tds"]:
                if stat in season_df.columns:
                    season_df[f"{stat}_per_game"] = np.where(
                        season_df["games"] > 0,
                        season_df[stat] / season_df["games"], 0
                    )

    return season_df


def load_nfl_data(seasons: list = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool]:
    """
    Load NFL data. Returns (pbp_df, weekly_df, team_df, is_real_data).
    Falls back to synthetic data if nfl_data_py is unavailable.
    """
    if seasons is None:
        seasons = SEASONS

    # Attempt real data load
    try:
        import nfl_data_py as nfl

        pbp_df = nfl.import_pbp_data(seasons)
        weekly_df = nfl.import_weekly_data(seasons)
        team_df = nfl.import_team_stats(seasons)

        real_data = True

        # Validate we actually got data
        if pbp_df is None or len(pbp_df) == 0:
            raise ValueError("PBP data empty")
        if weekly_df is None or len(weekly_df) == 0:
            raise ValueError("Weekly data empty")

        # Standardize column names for PBP
        col_map = {}
        if "posteam" not in pbp_df.columns and "off_team" in pbp_df.columns:
            col_map["off_team"] = "posteam"
        if col_map:
            pbp_df = pbp_df.rename(columns=col_map)

        # Ensure epa column exists
        if "epa" not in pbp_df.columns and "EPA" in pbp_df.columns:
            pbp_df = pbp_df.rename(columns={"EPA": "epa"})

        # Engineer features
        pbp_df = _engineer_pbp_features(pbp_df)

        # Build team stats from PBP if team_df is missing key columns
        pbp_team_stats = _compute_team_pbp_stats(pbp_df)
        if team_df is not None and len(team_df) > 0:
            team_df_cols = team_df.columns.tolist()
            # Merge computed EPA stats in if not already there
            if "off_epa_per_play" not in team_df_cols and not pbp_team_stats.empty:
                team_df = team_df.merge(
                    pbp_team_stats[["season", "team", "off_epa_per_play",
                                    "def_epa_per_play", "pass_ratio",
                                    "third_down_pct"]],
                    on=["season", "team"], how="left"
                )
        else:
            team_df = pbp_team_stats

        # Compute player season totals
        if "player_name" not in weekly_df.columns and "player_display_name" in weekly_df.columns:
            weekly_df = weekly_df.rename(columns={"player_display_name": "player_name"})

        weekly_df = _compute_player_season_totals(weekly_df)

    except Exception:
        real_data = False
        rng = np.random.default_rng(42)
        pbp_df = _generate_synthetic_pbp(seasons, rng)
        pbp_df = _engineer_pbp_features(pbp_df)
        weekly_df_raw = _generate_synthetic_weekly(seasons, rng)
        weekly_df = _compute_player_season_totals(weekly_df_raw)
        team_df = _generate_synthetic_team_stats(seasons, rng)

        # Add pbp-derived stats to team_df
        pbp_team_stats = _compute_team_pbp_stats(pbp_df)
        if not pbp_team_stats.empty and not team_df.empty:
            for col in ["off_epa_per_play", "def_epa_per_play", "off_success_rate",
                        "pass_ratio", "third_down_pct"]:
                if col in pbp_team_stats.columns and col not in team_df.columns:
                    team_df = team_df.merge(
                        pbp_team_stats[["season", "team", col]],
                        on=["season", "team"], how="left"
                    )

    return pbp_df, weekly_df, team_df, real_data


def get_weekly_player_data(weekly_df: pd.DataFrame, season: int,
                            position: str = None) -> pd.DataFrame:
    """Filter weekly data by season and optional position."""
    df = weekly_df[weekly_df["season"] == season].copy()
    if position:
        df = df[df["position"] == position]
    return df


def get_team_season_data(team_df: pd.DataFrame, season: int) -> pd.DataFrame:
    """Filter team data to a specific season."""
    return team_df[team_df["season"] == season].copy()


def get_pbp_for_game(pbp_df: pd.DataFrame, game_id: str) -> pd.DataFrame:
    """Return all plays for a specific game."""
    if "game_id" in pbp_df.columns:
        return pbp_df[pbp_df["game_id"] == game_id].copy()
    return pd.DataFrame()
