import sqlite3
import pandas as pd
from pathlib import Path

data_folder = Path(__file__).resolve().parent.parent / "data"
processed_folder = data_folder / "processed"

conn = sqlite3.connect(data_folder / "nba.db")

# Retrieve game statistics and related information from SQLite
team_data = pd.read_sql_query("""
    SELECT
        s.*,
        g.game_date,
        g.season,
        t.team_abbreviation
    FROM team_game_stats s
    JOIN games g ON s.game_id = g.game_id
    JOIN teams t ON s.team_id = t.team_id
""", conn)

player_data = pd.read_sql_query("""
    SELECT
        s.*,
        g.game_date,
        g.season,
        p.player_name,
        t.team_abbreviation
    FROM player_game_stats s
    JOIN games g ON s.game_id = g.game_id
    JOIN players p ON s.player_id = p.player_id
    JOIN teams t ON s.team_id = t.team_id
""", conn)

conn.close()

team_data["game_date"] = pd.to_datetime(
    team_data["game_date"]
)

player_data["game_date"] = pd.to_datetime(
    player_data["game_date"]
)

print("Data loaded from SQLite.")

# Incorporate team and opponent context into player level features
home_counts = team_data.groupby("game_id")["is_home"].sum()

neutral_games = home_counts[home_counts == 0].index

team_data["is_neutral"] = team_data["game_id"].isin(
    neutral_games
).astype(int)

player_data["is_neutral"] = player_data["game_id"].isin(
    neutral_games
).astype(int)

# Match each team with its opponent to determine points allowed
opponent_scores = team_data[
    ["game_id", "team_id", "pts"]
].rename(columns={
    "team_id": "opponent_id",
    "pts": "points_allowed"
})

team_data = team_data.merge(
    opponent_scores,
    on="game_id"
)

team_data = team_data[
    team_data["team_id"] != team_data["opponent_id"]
].copy()

# Sort each team's games chronologically
team_data = team_data.sort_values(
    ["team_id", "game_date", "game_id"]
).reset_index(drop=True)

team_stats = [
    "pts",
    "points_allowed",
    "reb",
    "ast",
    "tov",
    "win",
    "fga",
    "fta",
    "fg3a"
]

# Calculate rolling averages within each season using only previous games
# Shift by one game to prevent data leakage from the current game
for stat in team_stats:
    for window in [5, 10, 20]:

        column = f"{stat}_last_{window}"

        team_data[column] = team_data.groupby(
            ["team_id", "season"]
        )[stat].transform(
            lambda x: x.shift(1).rolling(window).mean()
        )

# Capture team scheduling and potential fatigue through rest intervals
team_data["rest_days"] = team_data.groupby(
    ["team_id", "season"]
)["game_date"].diff().dt.days

# Identify back-to-back games
team_data["back_to_back"] = (
    team_data["rest_days"] == 1
).astype(int)

# Estimate possessions and recent game pace
team_data["possessions"] = (
    team_data["fga"]
    - team_data["oreb"]
    + team_data["tov"]
    + 0.44 * team_data["fta"]
)

team_data["possessions_last_10"] = team_data.groupby(
    ["team_id", "season"]
)["possessions"].transform(
    lambda x: x.shift(1).rolling(10).mean()
)

print("Team rolling features created.")

# Incorporate opponent performance, pace, and rest into team features
opponent_features = team_data[
    [
        "game_id",
        "team_id",
        "pts_last_10",
        "points_allowed_last_10",
        "win_last_10",
        "possessions_last_10",
        "rest_days"
    ]
].rename(columns={
    "team_id": "opponent_id",
    "pts_last_10": "opp_pts_last_10",
    "points_allowed_last_10": "opp_allowed_last_10",
    "win_last_10": "opp_win_last_10",
    "possessions_last_10": "opp_possessions_last_10",
    "rest_days": "opp_rest_days"
})

team_data = team_data.merge(
    opponent_features,
    on=["game_id", "opponent_id"],
    how="left",
    validate="one_to_one"
)

# Derive actual game totals and score margins for evaluation
team_data["game_total"] = (
    team_data["pts"] + team_data["points_allowed"]
)

team_data["score_margin"] = (
    team_data["pts"] - team_data["points_allowed"]
)

print("Opponent features created.")

player_data = player_data.sort_values(
    ["player_id", "game_date", "game_id"]
).reset_index(drop=True)

player_stats = [
    "pts",
    "reb",
    "ast",
    "min",
    "fga",
    "fta",
    "fg3a",
    "stl",
    "blk",
    "tov"
]

# Calculate recent player performance without including current game statistics
for stat in player_stats:
    for window in [5, 10, 20]:

        column = f"{stat}_last_{window}"

        player_data[column] = player_data.groupby(
            ["player_id", "season"]
        )[stat].transform(
            lambda x: x.shift(1).rolling(window).mean()
        )

player_data["rest_days"] = player_data.groupby(
    ["player_id", "season"]
)["game_date"].diff().dt.days

# Calculate historical opponent-specific averages and prior appearances
for stat in ["pts", "reb", "ast"]:

    column = f"{stat}_vs_opponent"

    player_data[column] = player_data.groupby(
        ["player_id", "opponent"]
    )[stat].transform(
        lambda x: x.shift(1).expanding().mean()
    )

player_data["previous_opponent_games"] = (
    player_data.groupby(
        ["player_id", "opponent"]
    ).cumcount()
)

# Incorporate team and opponent context into player level features
team_context = team_data[
    [
        "game_id",
        "team_id",
        "opp_pts_last_10",
        "opp_allowed_last_10",
        "opp_possessions_last_10",
        "possessions_last_10",
        "back_to_back"
    ]
]

player_data = player_data.merge(
    team_context,
    on=["game_id", "team_id"],
    how="left",
    validate="many_to_one"
)

# Create the combined points, rebounds, and assists target
player_data["pra"] = (
    player_data["pts"]
    + player_data["reb"]
    + player_data["ast"]
)

# Export engineered datasets for model training and evaluation
team_data.to_csv(
    processed_folder / "team_features.csv",
    index=False
)

player_data.to_csv(
    processed_folder / "player_features.csv",
    index=False
)

# Review dataset dimensions and sample features for validation
print("\n========== FEATURE SUMMARY ==========")

print("Neutral-site games:", len(neutral_games))
print("Team dataset shape:", team_data.shape)
print("Player dataset shape:", player_data.shape)

print("\nTeam feature sample:")

print(team_data[
    [
        "team_abbreviation",
        "game_date",
        "pts",
        "pts_last_5",
        "pts_last_10",
        "opp_allowed_last_10",
        "rest_days"
    ]
].tail(10).to_string(index=False))

print("\nPlayer feature sample:")

print(player_data[
    [
        "player_name",
        "game_date",
        "pts",
        "pts_last_5",
        "pts_last_10",
        "pts_vs_opponent",
        "min_last_10"
    ]
].tail(10).to_string(index=False))

print("\nFeature engineering complete!")