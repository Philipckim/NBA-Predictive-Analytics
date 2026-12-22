import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

project_folder = Path(__file__).resolve().parent.parent

processed_folder = project_folder / "data" / "processed"
models_folder = project_folder / "models"

models_folder.mkdir(parents=True, exist_ok=True)

# Load player features and arrange games in chronological order
df = pd.read_csv(
    processed_folder / "player_features.csv",
    dtype={"game_id": str}
)

df["game_date"] = pd.to_datetime(df["game_date"])

df = df.sort_values(
    ["game_date", "game_id"]
).reset_index(drop=True)

print("Player feature data loaded.")

# Define the input variables and statistics the models will predict
features = [
    "is_home",
    "is_neutral",

    "pts_last_5",
    "pts_last_10",

    "reb_last_5",
    "reb_last_10",

    "ast_last_5",
    "ast_last_10",

    "min_last_5",
    "min_last_10",

    "fga_last_5",
    "fga_last_10",

    "fta_last_10",
    "fg3a_last_10",

    "pts_vs_opponent",
    "reb_vs_opponent",
    "ast_vs_opponent",

    "previous_opponent_games",

    "rest_days",
    "back_to_back",

    "opp_pts_last_10",
    "opp_allowed_last_10",
    "opp_possessions_last_10",
    "possessions_last_10"
]

targets = ["pts", "reb", "ast"]

# Use recent averages when a player has no previous games against an opponent
for stat in targets:

    column = f"{stat}_vs_opponent"

    df[column] = df[column].fillna(
        df[f"{stat}_last_10"]
    )

# Remove records that are missing required inputs or target values
original_rows = len(df)

df = df.dropna(
    subset=features + targets
).copy()

print("\n========== PLAYER TRAINING DATA ==========")

print("Original records:", original_rows)
print("Usable records:", len(df))
print("Excluded records:", original_rows - len(df))
print("Number of features:", len(features))

# Split data by season so models are evaluated on future games
train_data = df[
    df["season"].isin(["2023-24", "2024-25"])
].copy()

validation_data = df[
    df["season"] == "2025-26"
].copy()

test_data = df[
    df["season"] == "2026-27"
].copy()

X_train = train_data[features]
X_validation = validation_data[features]
X_test = test_data[features]

combined_data = pd.concat(
    [train_data, validation_data],
    ignore_index=True
)

X_combined = combined_data[features]

print("\n========== DATA SPLIT ==========")

print("Training records:", len(train_data))
print("Validation records:", len(validation_data))
print("Testing records:", len(test_data))

# Reusable function for measuring model prediction performance
def evaluate_model(name, actual, predicted):

    return {
        "model": name,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted)
    }

all_results = []
final_results = []
saved_models = {}

predictions_df = test_data[
    [
        "game_id",
        "game_date",
        "player_id",
        "player_name",
        "team_abbreviation",
        "opponent",
        "pts",
        "reb",
        "ast",
        "pra"
    ]
].copy()

# Train and compare models separately for points, rebounds, and assists
for target in targets:

    print("\n===================================")
    print("Training models for:", target.upper())
    print("===================================")

    y_train = train_data[target]
    y_validation = validation_data[target]
    y_test = test_data[target]

    results = []

    # Use the player's average over the last 10 games as a baseline for comparison
    baseline_predictions = validation_data[
        f"{target}_last_10"
    ]

    results.append(
        evaluate_model(
            "Historical Baseline",
            y_validation,
            baseline_predictions
        )
    )

    # Train linear regression and prevent negative statistical predictions
    print("Training Linear Regression...")

    linear_model = LinearRegression()

    linear_model.fit(X_train, y_train)

    linear_predictions = np.maximum(
        linear_model.predict(X_validation),
        0
    )

    results.append(
        evaluate_model(
            "Linear Regression",
            y_validation,
            linear_predictions
        )
    )

    # Train random forest to capture more complex relationships
    print("Training Random Forest...")

    forest_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_leaf=15,
        random_state=42,
        n_jobs=-1
    )

    forest_model.fit(X_train, y_train)

    forest_predictions = forest_model.predict(
        X_validation
    )

    results.append(
        evaluate_model(
            "Random Forest",
            y_validation,
            forest_predictions
        )
    )

    # Select the approach with the lowest validation MAE
    results_df = pd.DataFrame(results)

    results_df["target"] = target

    results_df = results_df.sort_values("MAE")

    print("\nValidation results:")

    print(
        results_df.round(4).to_string(index=False)
    )

    all_results.append(results_df)

    best_model_name = results_df.iloc[0]["model"]

    print("\nBest model:", best_model_name)

    y_combined = combined_data[target]

    # Retrain the selected model using training and validation data
    # Use the historical baseline if it performed better than both models
    if best_model_name == "Linear Regression":

        best_model = linear_model

        best_model.fit(X_combined, y_combined)

        test_predictions = np.maximum(
            best_model.predict(X_test),
            0
        )

    elif best_model_name == "Random Forest":

        best_model = forest_model

        best_model.fit(X_combined, y_combined)

        test_predictions = best_model.predict(X_test)

    else:

        best_model = None

        test_predictions = test_data[
            f"{target}_last_10"
        ].to_numpy()

    # Evaluate the selected approach on previously unseen test data
    test_results = evaluate_model(
        best_model_name,
        y_test,
        test_predictions
    )

    test_results["target"] = target

    final_results.append(test_results)

    print("\nFinal test results:")

    print(
        pd.DataFrame([test_results])
        .round(4)
        .to_string(index=False)
    )

    # Store individual predictions, prediction errors, and model information
    predictions_df[f"predicted_{target}"] = (
        test_predictions
    )

    predictions_df[f"{target}_absolute_error"] = abs(
        predictions_df[target] - test_predictions
    )

    saved_models[target] = {
        "model": best_model,
        "model_name": best_model_name,
        "features": features
    }

# Combine individual predictions to calculate and evaluate PRA
predictions_df["predicted_pra"] = (
    predictions_df["predicted_pts"]
    + predictions_df["predicted_reb"]
    + predictions_df["predicted_ast"]
)

predictions_df["pra_absolute_error"] = abs(
    predictions_df["pra"]
    - predictions_df["predicted_pra"]
)

pra_results = evaluate_model(
    "Combined Predictions",
    predictions_df["pra"],
    predictions_df["predicted_pra"]
)

pra_results["target"] = "pra"

final_results.append(pra_results)

# Save selected models and their information for future predictions
joblib.dump(
    saved_models,
    models_folder / "player_models.joblib"
)

# Export model comparisons, final evaluation metrics, and test predictions
pd.concat(
    all_results,
    ignore_index=True
).to_csv(
    processed_folder / "player_model_comparison.csv",
    index=False
)

final_results_df = pd.DataFrame(final_results)

final_results_df.to_csv(
    processed_folder / "player_model_metrics.csv",
    index=False
)

predictions_df.to_csv(
    processed_folder / "player_test_predictions.csv",
    index=False
)

print("\n========== FINAL PLAYER MODEL SUMMARY ==========")

print(
    final_results_df.round(4).to_string(index=False)
)

print("\n========== SAMPLE PLAYER PREDICTIONS ==========")

sample_columns = [
    "player_name",
    "opponent",
    "pts",
    "predicted_pts",
    "reb",
    "predicted_reb",
    "ast",
    "predicted_ast",
    "pra",
    "predicted_pra"
]

print(
    predictions_df[sample_columns]
    .tail(15)
    .round(2)
    .to_string(index=False)
)

print("\nPlayer model training complete!")
print("Models saved to:", models_folder)