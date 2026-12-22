import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

# Load historical test predictions and prepared features
project_folder = Path(__file__).resolve().parent.parent

processed_folder = project_folder / "data" / "processed"

team_predictions = pd.read_csv(
    processed_folder / "team_test_predictions.csv",
    dtype={"game_id": str}
)

player_predictions = pd.read_csv(
    processed_folder / "player_test_predictions.csv",
    dtype={"game_id": str}
)

team_features = pd.read_csv(
    processed_folder / "team_features.csv",
    dtype={"game_id": str}
)

player_features = pd.read_csv(
    processed_folder / "player_features.csv",
    dtype={"game_id": str}
)

print("Historical predictions loaded.")

# Establish a baseline using recent team scoring and opponent defense
team_features["baseline_points"] = (
    team_features["pts_last_10"]
    + team_features["opp_allowed_last_10"]
) / 2

team_predictions = team_predictions.merge(
    team_features[
        ["game_id", "team_id", "baseline_points"]
    ],
    on=["game_id", "team_id"],
    validate="one_to_one"
)

print("\n========== TEAM SCORING ACCURACY ==========")

# Compare model and baseline team scoring errors
model_mae = mean_absolute_error(
    team_predictions["pts"],
    team_predictions["predicted_points"]
)

baseline_mae = mean_absolute_error(
    team_predictions["pts"],
    team_predictions["baseline_points"]
)

print("Model MAE:", round(model_mae, 4))
print("Baseline MAE:", round(baseline_mae, 4))

# Evaluate only complete games containing both team records
game_results = []

for game_id, game in team_predictions.groupby("game_id"):

    if len(game) != 2:
        continue

    # Maintain consistent team ordering for score margin calculations
    game = game.sort_values(
        ["is_home", "team_id"],
        ascending=[False, True]
    )

    team1 = game.iloc[0]
    team2 = game.iloc[1]

    # Calculate actual, predicted, and baseline game totals and margins
    actual_total = team1["pts"] + team2["pts"]

    predicted_total = (
        team1["predicted_points"]
        + team2["predicted_points"]
    )

    baseline_total = (
        team1["baseline_points"]
        + team2["baseline_points"]
    )

    actual_margin = team1["pts"] - team2["pts"]

    predicted_margin = (
        team1["predicted_points"]
        - team2["predicted_points"]
    )

    baseline_margin = (
        team1["baseline_points"]
        - team2["baseline_points"]
    )

    # Compare margin signs to determine winner prediction accuracy
    correct_winner = (
        np.sign(actual_margin)
        == np.sign(predicted_margin)
    )

    baseline_correct = (
        np.sign(actual_margin)
        == np.sign(baseline_margin)
    )

    game_results.append({
        "game_id": game_id,
        "game_date": team1["game_date"],
        "team1": team1["team_abbreviation"],
        "team2": team2["team_abbreviation"],
        "actual_total": actual_total,
        "predicted_total": predicted_total,
        "baseline_total": baseline_total,
        "actual_margin": actual_margin,
        "predicted_margin": predicted_margin,
        "baseline_margin": baseline_margin,
        "correct_winner": correct_winner,
        "baseline_correct": baseline_correct
    })

games_df = pd.DataFrame(game_results)

print("\n========== GAME LEVEL ACCURACY ==========")

print("Complete games evaluated:", len(games_df))

# Evaluate game level winner accuracy, scoring totals, and margins
winner_accuracy = games_df["correct_winner"].mean() * 100

baseline_accuracy = (
    games_df["baseline_correct"].mean() * 100
)

total_mae = mean_absolute_error(
    games_df["actual_total"],
    games_df["predicted_total"]
)

baseline_total_mae = mean_absolute_error(
    games_df["actual_total"],
    games_df["baseline_total"]
)

margin_mae = mean_absolute_error(
    games_df["actual_margin"],
    games_df["predicted_margin"]
)

baseline_margin_mae = mean_absolute_error(
    games_df["actual_margin"],
    games_df["baseline_margin"]
)

print("Winner accuracy:", round(winner_accuracy, 2), "%")
print("Baseline winner accuracy:", round(baseline_accuracy, 2), "%")

print("Game total MAE:", round(total_mae, 4))
print("Baseline total MAE:", round(baseline_total_mae, 4))

print("Score margin MAE:", round(margin_mae, 4))
print("Baseline margin MAE:", round(baseline_margin_mae, 4))

games_df.to_csv(
    processed_folder / "game_backtest_results.csv",
    index=False
)

# Use historical player averages as baseline predictions
player_predictions = player_predictions.merge(
    player_features[
        [
            "game_id",
            "player_id",
            "pts_last_10",
            "reb_last_10",
            "ast_last_10",
            "min_last_10"
        ]
    ],
    on=["game_id", "player_id"],
    validate="one_to_one"
)

player_predictions["pra_last_10"] = (
    player_predictions["pts_last_10"]
    + player_predictions["reb_last_10"]
    + player_predictions["ast_last_10"]
)

print("\n========== PLAYER BACKTEST RESULTS ==========")

player_results = []

# Define acceptable prediction error thresholds for each statistic
thresholds = {
    "pts": 5,
    "reb": 2,
    "ast": 2,
    "pra": 7
}

# Evaluate points, rebounds, assists, and combined PRA predictions
for target in ["pts", "reb", "ast", "pra"]:

    actual = player_predictions[target]

    predicted = player_predictions[
        f"predicted_{target}"
    ]

    baseline = player_predictions[
        f"{target}_last_10"
    ]

    model_mae = mean_absolute_error(
        actual, predicted
    )

    baseline_mae = mean_absolute_error(
        actual, baseline
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    # Measure relative error reduction compared to the baseline
    improvement = (
        (baseline_mae - model_mae)
        / baseline_mae
    ) * 100

    # Measure the percentage of predictions within the error threshold
    errors = abs(actual - predicted)

    threshold = thresholds[target]

    within_threshold = (
        errors <= threshold
    ).mean() * 100

    player_results.append({
        "target": target,
        "model_mae": model_mae,
        "baseline_mae": baseline_mae,
        "rmse": rmse,
        "improvement_pct": improvement,
        "error_threshold": threshold,
        "within_threshold_pct": within_threshold
    })

player_results_df = pd.DataFrame(player_results)

print(
    player_results_df.round(4).to_string(index=False)
)

player_results_df.to_csv(
    processed_folder / "player_backtest_metrics.csv",
    index=False
)

print("\n========== PLAYER SCORING GROUPS ==========")

# Group players by recent scoring averages to evaluate performance across different scoring levels
player_predictions["scoring_group"] = pd.cut(
    player_predictions["pts_last_10"],
    bins=[-np.inf, 10, 20, 25, np.inf],
    labels=[
        "Under 10 PPG",
        "10-20 PPG",
        "20-25 PPG",
        "25+ PPG"
    ],
    right=False
)

group_results = []

for group, records in player_predictions.groupby(
    "scoring_group",
    observed=True
):

    mae = mean_absolute_error(
        records["pts"],
        records["predicted_pts"]
    )

    baseline_mae = mean_absolute_error(
        records["pts"],
        records["pts_last_10"]
    )

    group_results.append({
        "scoring_group": group,
        "records": len(records),
        "model_mae": mae,
        "baseline_mae": baseline_mae,
        "avg_actual_points": records["pts"].mean(),
        "avg_predicted_points": records[
            "predicted_pts"
        ].mean()
    })

group_results_df = pd.DataFrame(group_results)

print(
    group_results_df.round(4).to_string(index=False)
)

group_results_df.to_csv(
    processed_folder / "player_group_metrics.csv",
    index=False
)

print("\nComprehensive backtesting complete!")