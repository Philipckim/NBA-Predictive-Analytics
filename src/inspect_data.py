import pandas as pd
from pathlib import Path

# Load raw datasets while preserving game ID formatting
raw_folder = Path(__file__).resolve().parent.parent / "data" / "raw"

team_data = pd.read_csv(
    raw_folder / "team_game_logs.csv",
    dtype={"GAME_ID": str}
)

player_data = pd.read_csv(
    raw_folder / "player_game_logs.csv",
    dtype={"GAME_ID": str}
)

# Inspect dataset structure, completeness, and potential data quality issues
def inspect_data(df, name):
    print("\n==========", name, "==========")

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nRecords per season:")
    print(df["SEASON"].value_counts())

    print("\nFirst five records:")
    print(df.head())

# Perform initial data quality assessments on both datasets
inspect_data(team_data, "TEAM DATA")
inspect_data(player_data, "PLAYER DATA")

print("\nUnique games:", team_data["GAME_ID"].nunique())

# Check if any player or team has multiple records for the same game
print("\nDuplicate team-game keys:")
print(team_data.duplicated(
    subset=["GAME_ID", "TEAM_ID"]
).sum())

print("\nDuplicate player-game keys:")
print(player_data.duplicated(
    subset=["GAME_ID", "PLAYER_ID"]
).sum())