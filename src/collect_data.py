from nba_api.stats.endpoints import leaguegamelog
import pandas as pd
import time
from pathlib import Path

# Define the NBA seasons for historical game data collection
seasons = ["2023-24", "2024-25", "2025-26", "2026-27"]

# Define and create the raw data directory
raw_folder = Path(__file__).resolve().parent.parent / "data" / "raw"
raw_folder.mkdir(parents=True, exist_ok=True)

def collect_game_logs(data_type):
    all_data = []

    for season in seasons:
        print("Collecting", season, data_type, "data...")

        # Request regular season game statistics from the NBA API
        game_log = leaguegamelog.LeagueGameLog(
            season=season,
            player_or_team_abbreviation=data_type,
            season_type_all_star="Regular Season",
            timeout=60
        )

        # Preserve the source season before combining datasets
        df = game_log.get_data_frames()[0]
        df["SEASON"] = season
        all_data.append(df)

        print("Records collected:", len(df))

        # Space out API requests to reduce the risk of rate limiting
        time.sleep(3)

    combined_data = pd.concat(all_data, ignore_index=True)

    return combined_data

# Collect and export team and player game statistics
team_data = collect_game_logs("T")
team_data.to_csv(raw_folder / "team_game_logs.csv", index=False)

player_data = collect_game_logs("P")
player_data.to_csv(raw_folder / "player_game_logs.csv", index=False)

# Report final record counts for data collection verification
print("\nData collection complete!")
print("Total team records:", len(team_data))
print("Total player records:", len(player_data))