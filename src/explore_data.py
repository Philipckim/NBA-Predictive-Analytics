import sqlite3
import pandas as pd
from pathlib import Path

data_folder = Path(__file__).resolve().parent.parent / "data"

conn = sqlite3.connect(data_folder / "nba.db")

# Reusable function for executing SQL queries and displaying results
def run_query(title, query):
    print("\n==========", title, "==========")

    df = pd.read_sql_query(query, conn)

    print(df.to_string(index=False))

    return df


# Rank scoring leaders with a minimum of 50 games to limit small samples
run_query("TOP 10 SCORING PLAYERS", """
    SELECT
        p.player_name,
        COUNT(*) AS games_played,
        ROUND(AVG(s.pts), 2) AS avg_points,
        ROUND(AVG(s.reb), 2) AS avg_rebounds,
        ROUND(AVG(s.ast), 2) AS avg_assists
    FROM player_game_stats s
    JOIN players p ON s.player_id = p.player_id
    GROUP BY p.player_id, p.player_name
    HAVING COUNT(*) >= 50
    ORDER BY avg_points DESC
    LIMIT 10
""")


# Compare team scoring averages and winning percentages
run_query("TOP 10 SCORING TEAMS", """
    SELECT
        t.team_name,
        COUNT(*) AS games_played,
        ROUND(AVG(s.pts), 2) AS avg_points,
        ROUND(AVG(s.win) * 100, 2) AS win_pct
    FROM team_game_stats s
    JOIN teams t ON s.team_id = t.team_id
    GROUP BY t.team_id, t.team_name
    ORDER BY avg_points DESC
    LIMIT 10
""")


# Examine scoring and winning percentages by home game classification
run_query("HOME VS AWAY PERFORMANCE", """
    SELECT
        CASE
            WHEN is_home = 1 THEN 'Home'
            ELSE 'Away'
        END AS location,
        COUNT(*) AS games,
        ROUND(AVG(pts), 2) AS avg_points,
        ROUND(AVG(win) * 100, 2) AS win_pct
    FROM team_game_stats
    GROUP BY is_home
""")


# Use a self join to calculate average points allowed by each team
run_query("TOP 10 DEFENSIVE TEAMS", """
    SELECT
        t.team_name,
        ROUND(AVG(opp.pts), 2) AS avg_points_allowed
    FROM team_game_stats s
    JOIN team_game_stats opp
        ON s.game_id = opp.game_id
        AND s.team_id != opp.team_id
    JOIN teams t ON s.team_id = t.team_id
    GROUP BY t.team_id, t.team_name
    ORDER BY avg_points_allowed ASC
    LIMIT 10
""")


# Analyze opponent specific performance with at least three games
run_query("STEPHEN CURRY VS OPPONENTS", """
    SELECT
        s.opponent,
        COUNT(*) AS games_played,
        ROUND(AVG(s.pts), 2) AS avg_points,
        ROUND(AVG(s.reb), 2) AS avg_rebounds,
        ROUND(AVG(s.ast), 2) AS avg_assists,
        ROUND(AVG(s.min), 2) AS avg_minutes
    FROM player_game_stats s
    JOIN players p ON s.player_id = p.player_id
    WHERE p.player_name = 'Stephen Curry'
    GROUP BY s.opponent
    HAVING COUNT(*) >= 3
    ORDER BY avg_points DESC
""")


# Identify changes in league wide scoring across seasons
run_query("LEAGUE SCORING BY SEASON", """
    SELECT
        g.season,
        COUNT(DISTINCT g.game_id) AS total_games,
        ROUND(AVG(s.pts), 2) AS avg_team_points,
        ROUND(AVG(s.pts) * 2, 2) AS avg_game_total
    FROM team_game_stats s
    JOIN games g ON s.game_id = g.game_id
    GROUP BY g.season
    ORDER BY g.season
""")


conn.close()

print("\nExploratory data analysis complete!")