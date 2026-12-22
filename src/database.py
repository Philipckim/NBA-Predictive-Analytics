import sqlite3
import pandas as pd
from pathlib import Path

# Load cleaned team and player datasets
data_folder = Path(__file__).resolve().parent.parent / "data"
processed_folder = data_folder / "processed"

team_data = pd.read_csv(
    processed_folder / "team_game_logs.csv",
    dtype={"game_id": str}
)

player_data = pd.read_csv(
    processed_folder / "player_game_logs.csv",
    dtype={"game_id": str}
)

# Initialize the SQLite database and enforce valid relationships between tables
db_path = data_folder / "nba.db"

conn = sqlite3.connect(db_path)
conn.execute("PRAGMA foreign_keys = ON")

cursor = conn.cursor()

# Rebuild the relational schema using primary and foreign key constraints
# Drop dependent tables first to allow the script to be rerun
cursor.executescript("""
DROP TABLE IF EXISTS player_game_stats;
DROP TABLE IF EXISTS team_game_stats;
DROP TABLE IF EXISTS players;
DROP TABLE IF EXISTS games;
DROP TABLE IF EXISTS teams;

CREATE TABLE teams (
    team_id INTEGER PRIMARY KEY,
    team_name TEXT NOT NULL,
    team_abbreviation TEXT NOT NULL
);

CREATE TABLE players (
    player_id INTEGER PRIMARY KEY,
    player_name TEXT NOT NULL
);

CREATE TABLE games (
    game_id TEXT PRIMARY KEY NOT NULL,
    game_date TEXT NOT NULL,
    season TEXT NOT NULL
);

CREATE TABLE team_game_stats (
    game_id TEXT NOT NULL,
    team_id INTEGER NOT NULL,
    opponent TEXT NOT NULL,
    is_home INTEGER NOT NULL,
    win INTEGER NOT NULL,
    min INTEGER,
    pts INTEGER,
    reb INTEGER,
    ast INTEGER,
    stl INTEGER,
    blk INTEGER,
    tov INTEGER,
    pf INTEGER,
    fgm INTEGER,
    fga INTEGER,
    fg_pct REAL,
    fg3m INTEGER,
    fg3a INTEGER,
    fg3_pct REAL,
    ftm INTEGER,
    fta INTEGER,
    ft_pct REAL,
    oreb INTEGER,
    dreb INTEGER,
    plus_minus INTEGER,

    PRIMARY KEY (game_id, team_id),
    FOREIGN KEY (game_id) REFERENCES games(game_id),
    FOREIGN KEY (team_id) REFERENCES teams(team_id)
);

CREATE TABLE player_game_stats (
    game_id TEXT NOT NULL,
    player_id INTEGER NOT NULL,
    team_id INTEGER NOT NULL,
    opponent TEXT NOT NULL,
    is_home INTEGER NOT NULL,
    win INTEGER NOT NULL,
    min INTEGER,
    pts INTEGER,
    reb INTEGER,
    ast INTEGER,
    stl INTEGER,
    blk INTEGER,
    tov INTEGER,
    pf INTEGER,
    fgm INTEGER,
    fga INTEGER,
    fg_pct REAL,
    fg3m INTEGER,
    fg3a INTEGER,
    fg3_pct REAL,
    ftm INTEGER,
    fta INTEGER,
    ft_pct REAL,
    oreb INTEGER,
    dreb INTEGER,
    plus_minus INTEGER,
    fantasy_pts REAL,

    PRIMARY KEY (game_id, player_id),
    FOREIGN KEY (game_id) REFERENCES games(game_id),
    FOREIGN KEY (player_id) REFERENCES players(player_id),
    FOREIGN KEY (team_id) REFERENCES teams(team_id),
    FOREIGN KEY (game_id, team_id)
        REFERENCES team_game_stats(game_id, team_id)
);
""")

print("Database tables created.")

# Extract unique team, player, and game records to reduce redundancy
teams = team_data[
    ["team_id", "team_name", "team_abbreviation"]
].drop_duplicates(subset=["team_id"], keep="last")

players = player_data[
    ["player_id", "player_name"]
].drop_duplicates(subset=["player_id"], keep="last")

games = team_data[
    ["game_id", "game_date", "season"]
].drop_duplicates(subset=["game_id"])

# Populate parent tables before inserting dependent statistics
teams.to_sql(
    "teams", conn, if_exists="append", index=False
)

players.to_sql(
    "players", conn, if_exists="append", index=False
)

games.to_sql(
    "games", conn, if_exists="append", index=False
)

# Define shared and dataset-specific statistical columns
stat_columns = [
    "opponent", "is_home", "win", "min",
    "pts", "reb", "ast", "stl", "blk",
    "tov", "pf", "fgm", "fga", "fg_pct",
    "fg3m", "fg3a", "fg3_pct",
    "ftm", "fta", "ft_pct",
    "oreb", "dreb", "plus_minus"
]

team_columns = [
    "game_id", "team_id"
] + stat_columns

player_columns = [
    "game_id", "player_id", "team_id"
] + stat_columns + ["fantasy_pts"]

# Insert team and player statistics into their respective tables
team_data[team_columns].to_sql(
    "team_game_stats",
    conn,
    if_exists="append",
    index=False
)

player_data[player_columns].to_sql(
    "player_game_stats",
    conn,
    if_exists="append",
    index=False
)

conn.commit()

print("Data successfully inserted.")

# Verify record counts across all database tables
tables = [
    "teams",
    "players",
    "games",
    "team_game_stats",
    "player_game_stats"
]

print("\n========== DATABASE SUMMARY ==========")

for table in tables:
    cursor.execute(f"SELECT COUNT(*) FROM {table}")
    count = cursor.fetchone()[0]

    print(table, ":", count)

# Validate database integrity and foreign key relationships
cursor.execute("PRAGMA integrity_check")
print("\nIntegrity check:", cursor.fetchone()[0])

cursor.execute("PRAGMA foreign_key_check")
violations = cursor.fetchall()

print("Foreign key violations:", len(violations))

# Verify that each recorded game contains exactly two team records
cursor.execute("""
    SELECT COUNT(*)
    FROM (
        SELECT game_id
        FROM team_game_stats
        GROUP BY game_id
        HAVING COUNT(*) != 2
    )
""")

print("Games without exactly two teams:",
      cursor.fetchone()[0])

conn.close()

print("\nDatabase creation complete!")
print("Database location:", db_path)