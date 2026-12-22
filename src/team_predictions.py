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

# Load team features and arrange games in chronological order
df = pd.read_csv(
    processed_folder / "team_features.csv",
    dtype={"game_id": str}
)

df["game_date"] = pd.to_datetime(df["game_date"])

df = df.sort_values(
    ["game_date", "game_id"]
).reset_index(drop=True)

print("Team feature data loaded.")

# Define the input variables used to predict team scoring
features = [
    "is_home",
    "is_neutral",

    "pts_last_5",
    "pts_last_10",
    "pts_last_20",

    "points_allowed_last_5",
    "points_allowed_last_10",
    "points_allowed_last_20",

    "reb_last_10",
    "ast_last_10",
    "tov_last_10",
    "win_last_10",

    "fga_last_10",
    "fta_last_10",
    "fg3a_last_10",

    "possessions_last_10",

    "rest_days",
    "back_to_back",

    "opp_pts_last_10",
    "opp_allowed_last_10",
    "opp_win_last_10",
    "opp_possessions_last_10",
    "opp_rest_days"
]

target = "pts"

# Remove records that are missing required inputs or scoring values
original_rows = len(df)

df = df.dropna(
    subset=features + [target]
).copy()

print("\n========== TRAINING DATA ==========")

print("Original records:", original_rows)
print("Usable records:", len(df))
print("Excluded records:", original_rows - len(df))
print("Number of features:", len(features))

# Split data by season to train on past games and evaluate on later games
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
y_train = train_data[target]

X_validation = validation_data[features]
y_validation = validation_data[target]

X_test = test_data[features]
y_test = test_data[target]

print("\n========== DATA SPLIT ==========")

print("Training records:", len(train_data))
print("Validation records:", len(validation_data))
print("Testing records:", len(test_data))

print("\nTraining dates:")
print(train_data["game_date"].min())
print(train_data["game_date"].max())

print("\nTesting dates:")
print(test_data["game_date"].min())
print(test_data["game_date"].max())

# Reusable function for measuring model prediction performance
def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    return {
        "model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


results = []

# Establish a baseline using recent team scoring and opponent points allowed
baseline_predictions = (
    validation_data["pts_last_10"]
    + validation_data["opp_allowed_last_10"]
) / 2

results.append(
    evaluate_model(
        "Historical Baseline",
        y_validation,
        baseline_predictions
    )
)

# Train linear regression to identify linear relationships between statistics
print("\nTraining Linear Regression...")

linear_model = LinearRegression()

linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(
    X_validation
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
    n_estimators=200,
    max_depth=10,
    min_samples_leaf=10,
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

results_df = results_df.sort_values("MAE")

print("\n========== VALIDATION RESULTS ==========")

print(results_df.round(4).to_string(index=False))

best_model_name = results_df.iloc[0]["model"]

print("\nBest model:", best_model_name)

# Combine training and validation data for final model training
combined_data = pd.concat(
    [train_data, validation_data],
    ignore_index=True
)

X_combined = combined_data[features]
y_combined = combined_data[target]

# Retrain the selected model or use the baseline if it performed best
if best_model_name == "Linear Regression":

    best_model = linear_model

    best_model.fit(X_combined, y_combined)

    test_predictions = best_model.predict(X_test)

elif best_model_name == "Random Forest":

    best_model = forest_model

    best_model.fit(X_combined, y_combined)

    test_predictions = best_model.predict(X_test)

else:

    best_model = None

    test_predictions = (
        test_data["pts_last_10"]
        + test_data["opp_allowed_last_10"]
    ) / 2

# Evaluate the selected approach on previously unseen test data
test_results = evaluate_model(
    best_model_name,
    y_test,
    test_predictions
)

print("\n========== FINAL TEST RESULTS ==========")

for key, value in test_results.items():

    if key == "model":
        print(key, ":", value)
    else:
        print(key, ":", round(value, 4))


# Save the model and its required inputs for future predictions
joblib.dump(
    {
        "model": best_model,
        "model_name": best_model_name,
        "features": features
    },
    models_folder / "team_model.joblib"
)

# Store actual scores, predicted scores, and prediction errors
predictions_df = test_data[
    [
        "game_id",
        "game_date",
        "team_id",
        "team_abbreviation",
        "opponent",
        "is_home",
        "is_neutral",
        "pts"
    ]
].copy()

predictions_df["predicted_points"] = test_predictions

predictions_df["absolute_error"] = abs(
    predictions_df["pts"]
    - predictions_df["predicted_points"]
)

# Export test predictions and model comparisons for further analysis
predictions_df.to_csv(
    processed_folder / "team_test_predictions.csv",
    index=False
)

results_df.to_csv(
    processed_folder / "team_model_comparison.csv",
    index=False
)

print("\n========== SAMPLE PREDICTIONS ==========")

print(
    predictions_df.tail(10).to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

print("\nTeam model training complete!")
print("Model saved to:", models_folder)