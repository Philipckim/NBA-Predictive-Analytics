from nba_api.stats.endpoints import leaguegamelog

game_log = leaguegamelog.LeagueGameLog(
    season="2025-26",
    player_or_team_abbreviation="T",
    season_type_all_star="Regular Season",
    timeout=60
)

df = game_log.get_data_frames()[0]

print(df.head())
print(df.columns)
print("Total records:", len(df))