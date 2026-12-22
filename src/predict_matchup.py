import pandas as pd
import joblib

from pathlib import Path

project_folder = Path(__file__).resolve().parent.parent

processed_folder = project_folder / "data" / "processed"
models_folder = project_folder / "models"

# Load historical team and player data in chronological order
team_data = pd.read_csv(
    processed_folder / "team_features.csv",
    dtype={"game_id": str}
)

player_data = pd.read_csv(
    processed_folder / "player_features.csv",
    dtype={"game_id": str}
)

team_data["game_date"] = pd.to_datetime(
    team_data["game_date"]
)

player_data["game_date"] = pd.to_datetime(
    player_data["game_date"]
)

team_data = team_data.sort_values(
    ["game_date", "game_id"]
)

player_data = player_data.sort_values(
    ["game_date", "game_id"]
)

# Load previously trained models for future predictions
team_model = joblib.load(
    models_folder / "team_model.joblib"
)

player_models = joblib.load(
    models_folder / "player_models.joblib"
)

latest_season = team_data.iloc[-1]["season"]

latest_date = team_data["game_date"].max()

# Retrieve a team's games from the latest season before the prediction date
def get_team_history(team, game_date):

    history = team_data[
        (team_data["team_abbreviation"] == team)
        & (team_data["season"] == latest_season)
        & (team_data["game_date"] < game_date)
    ]

    return history

# Recreate the features used during team model training
def get_team_features(
    team,
    opponent,
    game_date,
    is_home,
    is_neutral=0
):

    game_date = pd.Timestamp(game_date).normalize()

    history = get_team_history(team, game_date)

    opponent_history = get_team_history(
        opponent, game_date
    )

    # Ensure enough historical games are available for rolling averages
    if len(history) < 20:
        raise ValueError(
            f"{team} needs at least 20 previous games."
        )

    if len(opponent_history) < 10:
        raise ValueError(
            f"{opponent} needs at least 10 previous games."
        )

    features = {
        "is_home": is_home,
        "is_neutral": is_neutral
    }

    stats = [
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

    # Calculate recent team performance using completed games
    for stat in stats:

        for window in [5, 10, 20]:

            features[f"{stat}_last_{window}"] = (
                history[stat].tail(window).mean()
            )

    features["possessions_last_10"] = (
        history["possessions"].tail(10).mean()
    )

    features["rest_days"] = (
        game_date - history["game_date"].max()
    ).days

    features["back_to_back"] = int(
        features["rest_days"] == 1
    )

    # Include the opponent's recent performance, pace, and rest days
    features["opp_pts_last_10"] = (
        opponent_history["pts"].tail(10).mean()
    )

    features["opp_allowed_last_10"] = (
        opponent_history["points_allowed"]
        .tail(10).mean()
    )

    features["opp_win_last_10"] = (
        opponent_history["win"].tail(10).mean()
    )

    features["opp_possessions_last_10"] = (
        opponent_history["possessions"]
        .tail(10).mean()
    )

    features["opp_rest_days"] = (
        game_date - opponent_history["game_date"].max()
    ).days

    return features

# Predict team scoring using the selected model or historical baseline
def predict_team_score(features):

    feature_df = pd.DataFrame([features])

    if team_model["model"] is None:

        prediction = (
            features["pts_last_10"]
            + features["opp_allowed_last_10"]
        ) / 2

    else:

        prediction = team_model["model"].predict(
            feature_df[team_model["features"]]
        )[0]

    return float(prediction)


def predict_game(
    home_team,
    away_team,
    game_date,
    neutral=False
):

    game_date = pd.Timestamp(game_date).normalize()

    # Reject invalid matchups and dates within the historical dataset
    if home_team == away_team:
        raise ValueError(
            "A team cannot play against itself."
        )

    if game_date <= latest_date:
        raise ValueError(
            "Select a date after the latest recorded game."
        )

    # Generate features for both teams while accounting for game location
    home_features = get_team_features(
        home_team,
        away_team,
        game_date,
        is_home=int(not neutral),
        is_neutral=int(neutral)
    )

    away_features = get_team_features(
        away_team,
        home_team,
        game_date,
        is_home=0,
        is_neutral=int(neutral)
    )

    # Use predicted team scores to determine the winner, total, and spread
    home_score = predict_team_score(home_features)

    away_score = predict_team_score(away_features)

    margin = home_score - away_score

    if margin > 0:
        winner = home_team
    elif margin < 0:
        winner = away_team
    else:
        winner = "Tie"

    return {
        "home_team": home_team,
        "away_team": away_team,
        "home_score": round(home_score, 2),
        "away_score": round(away_score, 2),
        "projected_total": round(
            home_score + away_score, 2
        ),
        "home_spread": round(-margin, 2),
        "away_spread": round(margin, 2),
        "projected_winner": winner
    }

def predict_player(
    player_name,
    opponent,
    game_date,
    is_home=1,
    is_neutral=0
):

    game_date = pd.Timestamp(game_date).normalize()

    if game_date <= latest_date:
        raise ValueError(
            "Select a date after the latest recorded game."
        )

    # Retrieve available player history and separate games from the latest season
    all_history = player_data[
        (player_data["player_name"] == player_name)
        & (player_data["game_date"] < game_date)
    ]

    history = all_history[
        all_history["season"] == latest_season
    ]

    # Validate player identity, matchup, and available historical data
    if len(history) < 10:
        raise ValueError(
            "Player needs at least 10 previous appearances."
        )

    if all_history["player_id"].nunique() != 1:
        raise ValueError(
            "Player name matches multiple player IDs."
        )

    team = history.iloc[-1]["team_abbreviation"]

    if team == opponent:
        raise ValueError(
            "Opponent cannot be the player's own team."
        )

    team_history = get_team_history(team, game_date)

    opponent_history = get_team_history(
        opponent, game_date
    )

    if len(team_history) < 10:
        raise ValueError(
            "Insufficient team history."
        )

    if len(opponent_history) < 10:
        raise ValueError(
            "Insufficient opponent history."
        )

    features = {
        "is_home": 0 if is_neutral else is_home,
        "is_neutral": is_neutral
    }

    stats = [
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

    # Recreate recent player performance features used during training
    for stat in stats:

        for window in [5, 10]:

            features[f"{stat}_last_{window}"] = (
                history[stat].tail(window).mean()
            )

    # Calculate performance against the selected opponent 
    # use recent averages if the player has no previous matchup history
    opponent_games = all_history[
        all_history["opponent"] == opponent
    ]

    features["previous_opponent_games"] = len(
        opponent_games
    )

    for stat in ["pts", "reb", "ast"]:

        if len(opponent_games) > 0:

            features[f"{stat}_vs_opponent"] = (
                opponent_games[stat].mean()
            )

        else:

            features[f"{stat}_vs_opponent"] = (
                features[f"{stat}_last_10"]
            )

    # Account for player rest, team scheduling, and opponent performance
    features["rest_days"] = (
        game_date - history["game_date"].max()
    ).days

    team_rest = (
        game_date - team_history["game_date"].max()
    ).days

    features["back_to_back"] = int(
        team_rest == 1
    )

    features["opp_pts_last_10"] = (
        opponent_history["pts"].tail(10).mean()
    )

    features["opp_allowed_last_10"] = (
        opponent_history["points_allowed"]
        .tail(10).mean()
    )

    features["opp_possessions_last_10"] = (
        opponent_history["possessions"]
        .tail(10).mean()
    )

    features["possessions_last_10"] = (
        team_history["possessions"]
        .tail(10).mean()
    )

    feature_df = pd.DataFrame([features])

    predictions = {}

    # Predict each statistic using its selected model or historical average
    for target in ["pts", "reb", "ast"]:

        model_info = player_models[target]

        if model_info["model"] is None:

            prediction = features[
                f"{target}_last_10"
            ]

        else:

            prediction = model_info["model"].predict(
                feature_df[model_info["features"]]
            )[0]

        predictions[target] = max(
            float(prediction), 0
        )

    # Combine individual predictions and return the final player results
    pra = (
        predictions["pts"]
        + predictions["reb"]
        + predictions["ast"]
    )

    return {
        "player": player_name,
        "team": team,
        "opponent": opponent,
        "predicted_points": round(
            predictions["pts"], 2
        ),
        "predicted_rebounds": round(
            predictions["reb"], 2
        ),
        "predicted_assists": round(
            predictions["ast"], 2
        ),
        "predicted_pra": round(pra, 2),
        "previous_opponent_games": len(opponent_games),
        "avg_minutes_last_10": round(
            features["min_last_10"], 2
        )
    }

# Run sample predictions when the script is executed directly
if __name__ == "__main__":

    prediction_date = latest_date + pd.Timedelta(days=1)

    print("Latest recorded game:", latest_date.date())

    print("Prediction date:", prediction_date.date())

    print("\n========== TEAM PREDICTION ==========")

    game_prediction = predict_game(
        "BOS",
        "DEN",
        prediction_date
    )

    for key, value in game_prediction.items():
        print(key, ":", value)

    print("\n========== PLAYER PREDICTION ==========")

    player_prediction = predict_player(
        "Stephen Curry",
        "LAL",
        prediction_date,
        is_home=1
    )

    for key, value in player_prediction.items():
        print(key, ":", value)

    print("\nFuture prediction engine complete!")