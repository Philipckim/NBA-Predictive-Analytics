import streamlit as st
import pandas as pd
import plotly.express as px

from pathlib import Path

from src.predict_matchup import (
    predict_game,
    predict_player,
    team_data,
    player_data,
    latest_date,
    latest_season
)

project_folder = Path(__file__).resolve().parent

processed_folder = project_folder / "data" / "processed"

st.set_page_config(
    page_title="NBA Analytics & Forecasting",
    page_icon="🏀",
    layout="wide"
)

st.title("🏀 NBA Analytics & Forecasting")

st.caption(
    "Historical performance analysis and "
    "machine learning projections"
)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a page",
    [
        "Overview",
        "Team Projections",
        "Player Projections",
        "Model Performance"
    ]
)

st.sidebar.divider()

st.sidebar.write("Latest available data:")

st.sidebar.write(latest_date.date())

st.sidebar.caption(
    "Projections are statistical estimates "
    "and do not account for live injuries."
)

teams = sorted(
    team_data["team_abbreviation"].unique()
)

players = sorted(
    player_data[
        player_data["season"] == latest_season
    ]["player_name"].unique()
)

next_date = (
    latest_date + pd.Timedelta(days=1)
).date()

if page == "Overview":

    st.header("Project Overview")

    st.write(
        "This project analyzes historical NBA "
        "statistics and uses machine learning "
        "to generate team and player performance "
        "projections."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Historical Games",
        f"{team_data['game_id'].nunique():,}"
    )

    col2.metric(
        "NBA Teams",
        team_data["team_id"].nunique()
    )

    col3.metric(
        "Unique Players",
        player_data["player_id"].nunique()
    )

    col4.metric(
        "Statistical Records",
        f"{len(team_data) + len(player_data):,}"
    )

    st.divider()

    st.subheader("League Scoring Trends")

    season_stats = team_data.groupby(
        "season"
    )["pts"].mean().reset_index()

    season_stats["average_total"] = (
        season_stats["pts"] * 2
    )

    fig = px.line(
        season_stats,
        x="season",
        y="average_total",
        markers=True,
        labels={
            "season": "NBA Season",
            "average_total": "Average Game Total"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "The latest season contains partial-season data."
    )

    st.subheader("Highest Scoring Players")

    scoring = player_data.groupby(
        "player_name"
    ).agg(
        games=("game_id", "count"),
        average_points=("pts", "mean")
    ).reset_index()

    scoring = scoring[
        scoring["games"] >= 50
    ]

    scoring = scoring.sort_values(
        "average_points",
        ascending=False
    ).head(10)

    fig = px.bar(
        scoring,
        x="player_name",
        y="average_points",
        labels={
            "player_name": "Player",
            "average_points": "Points Per Game"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Project Methodology")

    st.markdown("""
    1. Collect historical statistics using NBA API.
    2. Clean and validate data using Pandas.
    3. Store statistics in a relational SQLite database.
    4. Conduct exploratory analysis using SQL.
    5. Generate historical rolling averages.
    6. Train and compare predictive models.
    7. Evaluate models using chronological testing.
    8. Generate future matchup projections.
    """)

    st.subheader("Technologies Used")

    st.write(
        "Python | SQL | SQLite | Pandas | NumPy | "
        "Scikit-learn | Plotly | Streamlit"
    )

elif page == "Team Projections":

    st.header("Team Matchup Projections")

    col1, col2 = st.columns(2)

    with col1:

        home_team = st.selectbox(
            "Home Team",
            teams,
            index=teams.index("BOS")
        )

    with col2:

        away_team = st.selectbox(
            "Away Team",
            teams,
            index=teams.index("DEN")
        )

    game_date = st.date_input(
        "Game Date",
        value=next_date,
        min_value=next_date
    )

    neutral = st.checkbox("Neutral Site")

    st.caption(
        "Matchups are hypothetical and are not "
        "validated against the official NBA schedule."
    )

    if st.button("Generate Team Prediction"):

        try:

            result = predict_game(
                home_team,
                away_team,
                game_date,
                neutral
            )

            st.subheader("Projected Final Score")

            col1, col2 = st.columns(2)

            col1.metric(
                home_team,
                result["home_score"]
            )

            col2.metric(
                away_team,
                result["away_score"]
            )

            st.divider()

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Projected Winner",
                result["projected_winner"]
            )

            col2.metric(
                f"{home_team} Projected Spread",
                f"{result['home_spread']:+.2f}"
            )

            col3.metric(
                "Projected Total",
                result["projected_total"]
            )

        except ValueError as error:

            st.error(str(error))

    st.divider()

    st.subheader("Recent Team Scoring Trends")

    recent_games = []

    for team in [home_team, away_team]:

        history = team_data[
            (team_data["team_abbreviation"] == team)
            & (team_data["season"] == latest_season)
        ].sort_values("game_date").tail(15)

        recent_games.append(history)

    comparison = pd.concat(recent_games)

    fig = px.line(
        comparison,
        x="game_date",
        y="pts",
        color="team_abbreviation",
        markers=True,
        labels={
            "game_date": "Game Date",
            "pts": "Points Scored",
            "team_abbreviation": "Team"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

elif page == "Player Projections":

    st.header("Player Performance Projections")

    player_name = st.selectbox(
        "Select Player",
        players,
        index=players.index("Stephen Curry")
    )

    history = player_data[
        player_data["player_name"] == player_name
    ].sort_values("game_date")

    current_team = history.iloc[-1][
        "team_abbreviation"
    ]

    st.write("Latest recorded team:", current_team)

    available_opponents = [
        team for team in teams
        if team != current_team
    ]

    opponent = st.selectbox(
        "Select Opponent",
        available_opponents
    )

    location = st.radio(
        "Game Location",
        ["Home", "Away", "Neutral"],
        horizontal=True
    )

    game_date = st.date_input(
        "Game Date",
        value=next_date,
        min_value=next_date
    )

    if st.button("Generate Player Prediction"):

        try:

            result = predict_player(
                player_name,
                opponent,
                game_date,
                is_home=int(location == "Home"),
                is_neutral=int(location == "Neutral")
            )

            st.subheader("Projected Performance")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Points",
                result["predicted_points"]
            )

            col2.metric(
                "Rebounds",
                result["predicted_rebounds"]
            )

            col3.metric(
                "Assists",
                result["predicted_assists"]
            )

            col4.metric(
                "PRA",
                result["predicted_pra"]
            )

            st.write(
                "Previous games against opponent:",
                result["previous_opponent_games"]
            )

            st.write(
                "Average minutes over last 10 games:",
                result["avg_minutes_last_10"]
            )

        except ValueError as error:

            st.error(str(error))

    st.divider()

    st.subheader("Recent Player Performance")

    statistic = st.selectbox(
        "Select Statistic",
        ["pts", "reb", "ast", "pra"],
        format_func=lambda x: {
            "pts": "Points",
            "reb": "Rebounds",
            "ast": "Assists",
            "pra": "PRA"
        }[x]
    )

    recent = history.tail(20).copy()

    recent["rolling_average"] = (
        recent[statistic]
        .rolling(5, min_periods=1)
        .mean()
    )

    fig = px.line(
        recent,
        x="game_date",
        y=[statistic, "rolling_average"],
        markers=True,
        labels={
            "game_date": "Game Date",
            "value": "Statistic",
            "variable": "Series"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Historical Performance vs. Opponent")

    opponent_history = history[
        history["opponent"] == opponent
    ]

    if len(opponent_history) > 0:

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Games",
            len(opponent_history)
        )

        col2.metric(
            "Average Points",
            round(opponent_history["pts"].mean(), 2)
        )

        col3.metric(
            "Average Rebounds",
            round(opponent_history["reb"].mean(), 2)
        )

        col4.metric(
            "Average Assists",
            round(opponent_history["ast"].mean(), 2)
        )

        st.dataframe(
            opponent_history[
                [
                    "game_date",
                    "team_abbreviation",
                    "pts",
                    "reb",
                    "ast",
                    "pra",
                    "min"
                ]
            ].sort_values(
                "game_date",
                ascending=False
            ),
            hide_index=True,
            use_container_width=True
        )

    else:

        st.info(
            "No historical appearances against "
            "this opponent."
        )

elif page == "Model Performance":

    st.header("Model Evaluation & Backtesting")

    games = pd.read_csv(
        processed_folder / "game_backtest_results.csv"
    )

    player_metrics = pd.read_csv(
        processed_folder / "player_backtest_metrics.csv"
    )

    groups = pd.read_csv(
        processed_folder / "player_group_metrics.csv"
    )

    team_test = pd.read_csv(
        processed_folder / "team_test_predictions.csv"
    )

    st.subheader("Team Model Performance")

    winner_accuracy = (
        games["correct_winner"].mean() * 100
    )

    team_mae = team_test["absolute_error"].mean()

    total_mae = abs(
        games["actual_total"]
        - games["predicted_total"]
    ).mean()

    margin_mae = abs(
        games["actual_margin"]
        - games["predicted_margin"]
    ).mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Winner Accuracy",
        f"{winner_accuracy:.2f}%"
    )

    col2.metric(
        "Team Points MAE",
        round(team_mae, 2)
    )

    col3.metric(
        "Game Total MAE",
        round(total_mae, 2)
    )

    col4.metric(
        "Score Margin MAE",
        round(margin_mae, 2)
    )

    st.caption(
        f"Game-level evaluation: {len(games)} complete games."
    )

    fig = px.scatter(
        games,
        x="actual_total",
        y="predicted_total",
        hover_data=["team1", "team2"],
        labels={
            "actual_total": "Actual Game Total",
            "predicted_total": "Predicted Game Total"
        },
        title="Actual vs. Predicted Game Totals"
    )

    lower = min(
        games["actual_total"].min(),
        games["predicted_total"].min()
    )

    upper = max(
        games["actual_total"].max(),
        games["predicted_total"].max()
    )

    fig.add_shape(
        type="line",
        x0=lower,
        y0=lower,
        x1=upper,
        y1=upper,
        line=dict(dash="dash")
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Player Model Performance")

    st.dataframe(
        player_metrics.round(4),
        hide_index=True,
        use_container_width=True
    )

    fig = px.bar(
        player_metrics,
        x="target",
        y=["model_mae", "baseline_mae"],
        barmode="group",
        labels={
            "target": "Statistic",
            "value": "Mean Absolute Error",
            "variable": "Model"
        },
        title="Machine Learning vs. Historical Baseline"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Prediction Error by Scoring Group")

    fig = px.bar(
        groups,
        x="scoring_group",
        y=["model_mae", "baseline_mae"],
        barmode="group",
        labels={
            "scoring_group": "Player Category",
            "value": "Mean Absolute Error",
            "variable": "Model"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Evaluation Methodology")

    st.markdown("""
    - Training: 2023-24 and 2024-25 seasons.
    - Model selection: 2025-26 season.
    - Final testing: available 2026-27 season data.
    - Models compared: historical averages,
      Linear Regression and Random Forest.
    - Evaluation metrics: MAE, RMSE and R-squared.
    - Historical features exclude current-game outcomes.
    """)

    st.subheader("Project Limitations")

    st.markdown("""
    - Improvements over historical baselines are modest.
    - Live injuries and lineup changes are not included.
    - Early-season games may lack sufficient history.
    - Player participation is assumed.
    - Future schedules are not automatically verified.
    - Predictions become stale without updated data.
    - Projections are not calibrated betting probabilities.
    """)