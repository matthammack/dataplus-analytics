# NFL Analytics Data

## Data Source

All NFL data is loaded automatically via the [`nfl-data-py`](https://github.com/nflverse/nfl_data_py) Python library. No manual downloads or API keys are required.

## Seasons Loaded

The app loads data for seasons **2021, 2022, 2023, and 2024**.

| Dataset | Function | Description |
|---------|----------|-------------|
| Play-by-Play | `import_pbp_data(seasons)` | Granular play-level data with EPA, WPA, down/distance, field position |
| Weekly Player Stats | `import_weekly_data(seasons)` | Per-player, per-week statistics for all skill positions |
| Team Stats | `import_team_stats(seasons)` | Aggregated team-level offensive and defensive statistics |

## Caching

- Data is cached in memory via Streamlit's `@st.cache_data` with a **1-hour TTL**.
- On first load, `nfl_data_py` fetches from the nflverse data repository hosted on GitHub releases. Subsequent requests within the TTL window use the in-memory cache.
- The cache directory used by `nfl_data_py` itself defaults to the system temp folder. You can override this by setting `NFL_DATA_CACHE_DIR` environment variable.

## Fallback Behavior

If `nfl_data_py` is not installed or returns empty DataFrames (e.g., network unavailable), the app automatically falls back to **synthetic data** generated with `seed=42`. Synthetic data mirrors realistic NFL distributions:

- 32 teams with real names and abbreviations
- 4 seasons of weekly player stats (QB, RB, WR positions)
- EPA values normally distributed around 0 with a team skill factor
- Win-loss records following a bell-curve distribution

A **"Synthetic Data"** badge is shown in the UI whenever the fallback is active.

## Installation

```bash
pip install nfl-data-py
```

The full requirements are in `requirements.txt` at the project root.
