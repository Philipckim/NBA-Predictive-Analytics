import sqlite3
import pandas as pd
from pathlib import Path

# Connect to the NBA database
data_folder = Path(__file__).resolve().parent.parent / "data"

conn = sqlite3.connect(data_folder / "nba.db")

# Identify games that do not have exactly one designated home team
query = """
    SELECT
        g.game_id,
        g.game_date,
        g.season,
        SUM(s.is_home) AS home_teams,
        COUNT(*) AS total_teams
    FROM team_game_stats s
    JOIN games g ON s.game_id = g.game_id
    GROUP BY g.game_id, g.game_date, g.season
    HAVING SUM(s.is_home) != 1
"""

invalid_games = pd.read_sql_query(query, conn)

print("Games with unusual home/away assignments:")
print(invalid_games.to_string(index=False))

print("\nTotal unusual games:", len(invalid_games))

conn.close()

# Load the original team data to investigate unusual games
team_data = pd.read_csv(
    data_folder / "raw" / "team_game_logs.csv",
    dtype={"GAME_ID": str}
)

# Retrieve the original matchup records for the identified games
unusual_records = team_data[
    team_data["GAME_ID"].isin(invalid_games["game_id"])
]

print("\nOriginal matchup records:")

print(unusual_records[
    ["GAME_ID", "GAME_DATE", "TEAM_ABBREVIATION", "MATCHUP"]
].to_string(index=False))