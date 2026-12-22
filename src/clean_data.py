import pandas as pd
from pathlib import Path

# Define file paths relative to the project directory
data_folder = Path(__file__).resolve().parent.parent / "data"
raw_folder = data_folder / "raw"
processed_folder = data_folder / "processed"

processed_folder.mkdir(parents=True, exist_ok=True)

# Load raw datasets, preserving the original formatting of game IDs
team_data = pd.read_csv(
    raw_folder / "team_game_logs.csv",
    dtype={"GAME_ID": str}
)

player_data = pd.read_csv(
    raw_folder / "player_game_logs.csv",
    dtype={"GAME_ID": str}
)


def clean_data(df, name, keys):
    print("\nCleaning", name)

    # Standardize column names, date formats, and remove duplicates
    df.columns = df.columns.str.lower()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df = df.drop_duplicates(subset=keys).copy()

    shooting_stats = [
        ("fg_pct", "fga"),
        ("fg3_pct", "fg3a"),
        ("ft_pct", "fta")
    ]

    # Distinguish expected missing percentages (zero shot attempts) from potential data quality issues
    for percentage, attempts in shooting_stats:
 
        missing = df[percentage].isna()
        zero_attempts = df[missing & (df[attempts] == 0)]
        unexpected = df[missing & (df[attempts] != 0)]

        print("\nColumn:", percentage)
        print("Missing values:", missing.sum())
        print("Missing with zero attempts:", len(zero_attempts))
        print("Unexpected missing values:", len(unexpected))

    # Derive home game, opponent, and win indicators for further analysis
    df["is_home"] = df["matchup"].str.contains(
        "vs.", regex=False
    ).astype(int)

    df["opponent"] = df["matchup"].str.split().str[-1]
    df["win"] = (df["wl"] == "W").astype(int)

    # Maintain chronological order for time-based analysis
    df = df.sort_values(
        by=["game_date", "game_id"]
    ).reset_index(drop=True)

    print("\nFinal dataset shape:", df.shape)

    return df


# Clean each dataset using its respective composite key
team_data = clean_data(
    team_data,
    "Team Data",
    ["game_id", "team_id"]
)

player_data = clean_data(
    player_data,
    "Player Data",
    ["game_id", "player_id"]
)

# Export cleaned datasets for database storage and further analysis
team_data.to_csv(
    processed_folder / "team_game_logs.csv",
    index=False
)

player_data.to_csv(
    processed_folder / "player_game_logs.csv",
    index=False
)

print("\nData cleaning complete!")