from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.prepare_form_features import build_match_features
from src.utils.poisson_utils import calculate_match_probabilities


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "poisson_goal_model"
    / "v4"
    / "model.joblib"
)


TOURNAMENT_COLUMNS = {
    "friendly": "tournament_friendly",
    "world_cup": "tournament_world_cup",
    "world_cup_qualifier": (
        "tournament_world_cup_qualifier"
    ),
    "other_qualifier": "tournament_other_qualifier",
    # All tournament columns remain zero for "other".
    "other": None,
}


def select_result(
    probabilities: dict[str, float],
    draw_threshold: float,
    win_gap_threshold: float,
) -> str:
    """Select the predicted match result."""

    away_probability = probabilities["away_win"]
    draw_probability = probabilities["draw"]
    home_probability = probabilities["home_win"]

    win_probability_gap = abs(
        home_probability - away_probability
    )

    if (
        draw_probability >= draw_threshold
        and win_probability_gap <= win_gap_threshold
    ):
        return "draw"

    if home_probability > away_probability:
        return "home_win"

    return "away_win"


def apply_match_context(
    match_features: dict[str, object],
    neutral: bool,
    tournament: str,
) -> dict[str, object]:
    """Add neutral-venue and tournament variables."""

    match_features["neutral"] = int(neutral)

    for column in [
        "tournament_friendly",
        "tournament_world_cup",
        "tournament_world_cup_qualifier",
        "tournament_other_qualifier",
    ]:
        match_features[column] = 0

    tournament_column = TOURNAMENT_COLUMNS[tournament]

    if tournament_column is not None:
        match_features[tournament_column] = 1

    return match_features


def validate_prediction_features(
    match_features: dict[str, object],
    feature_columns: list[str],
) -> pd.DataFrame:
    """Validate and arrange one model input row."""

    missing_features = [
        column
        for column in feature_columns
        if column not in match_features
    ]

    if missing_features:
        raise ValueError(
            "The feature builder did not create these "
            "required features:\n- "
            + "\n- ".join(missing_features)
        )

    # Include only the columns used during model training and preserve
    # their original order.
    X = pd.DataFrame(
        [match_features],
        columns=feature_columns,
    )

    # Every Poisson model input must be numeric.
    for column in feature_columns:
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce",
        )

    invalid_columns = [
        column
        for column in feature_columns
        if (
            X[column].isna().any()
            or not np.isfinite(
                X[column].to_numpy(dtype=float)
            ).all()
        )
    ]

    if invalid_columns:
        invalid_values = "\n".join(
            f"- {column}: {X.at[0, column]}"
            for column in invalid_columns
        )

        raise ValueError(
            "Prediction cannot continue because these "
            "features contain NaN or infinite values:\n"
            f"{invalid_values}\n\n"
            "These values must be generated using the same "
            "feature-engineering logic used by prepare_data.py."
        )

    return X


def predict_match(
    home_team: str,
    away_team: str,
    tournament: str,
    neutral: bool,
) -> None:
    """Predict goals, result probabilities and likely score."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    saved = joblib.load(MODEL_PATH)

    required_package_keys = {
        "home_model",
        "away_model",
        "features",
        "draw_threshold",
        "win_gap_threshold",
    }

    missing_package_keys = (
        required_package_keys.difference(saved)
    )

    if missing_package_keys:
        raise KeyError(
            "The saved model package is missing keys: "
            f"{sorted(missing_package_keys)}"
        )

    home_model = saved["home_model"]
    away_model = saved["away_model"]
    feature_columns = list(saved["features"])

    draw_threshold = float(
        saved["draw_threshold"]
    )

    win_gap_threshold = float(
        saved["win_gap_threshold"]
    )

    print(f"Model loaded from: {MODEL_PATH}")
    print(f"Predicting: {home_team} vs {away_team}")
    print(f"Tournament: {tournament}")
    print(f"Neutral venue: {neutral}")

    # This function must calculate Elo, recent form and matchup
    # variables from historical matches.
    match_features = build_match_features(
        home_team=home_team,
        away_team=away_team,
        feature_columns=feature_columns,
    )

    match_features = apply_match_context(
        match_features=match_features,
        neutral=neutral,
        tournament=tournament,
    )

    X = validate_prediction_features(
        match_features=match_features,
        feature_columns=feature_columns,
    )

    home_expected_goals = float(
        home_model.predict(X)[0]
    )

    away_expected_goals = float(
        away_model.predict(X)[0]
    )

    probability_data = calculate_match_probabilities(
        lambda_home=home_expected_goals,
        lambda_away=away_expected_goals,
        max_goals=10,
    )

    away_win = float(
        probability_data["away_win"]
    )

    draw = float(
        probability_data["draw"]
    )

    home_win = float(
        probability_data["home_win"]
    )

    probability_total = (
        away_win + draw + home_win
    )

    if probability_total <= 0:
        raise ValueError(
            "Calculated probabilities summed to zero."
        )

    # Normalize because the score grid ends at 10 goals.
    probabilities = {
        "away_win": away_win / probability_total,
        "draw": draw / probability_total,
        "home_win": home_win / probability_total,
    }

    predicted_result = select_result(
        probabilities=probabilities,
        draw_threshold=draw_threshold,
        win_gap_threshold=win_gap_threshold,
    )

    score_probabilities = probability_data[
        "score_probabilities"
    ]

    most_likely_score = max(
        score_probabilities,
        key=score_probabilities.get,
    )

    result_labels = {
        "home_win": f"{home_team} win",
        "away_win": f"{away_team} win",
        "draw": "Draw",
    }

    print("\nPrediction")
    print("-" * 45)

    print(
        f"Expected goals: "
        f"{home_team} {home_expected_goals:.2f} - "
        f"{away_expected_goals:.2f} {away_team}"
    )

    print(
        f"Most likely score: "
        f"{home_team} {most_likely_score[0]} - "
        f"{most_likely_score[1]} {away_team}"
    )

    print(
        f"{home_team} win: "
        f"{probabilities['home_win']:.2%}"
    )

    print(
        f"Draw: "
        f"{probabilities['draw']:.2%}"
    )

    print(
        f"{away_team} win: "
        f"{probabilities['away_win']:.2%}"
    )

    print(
        "Selected result:",
        result_labels[predicted_result],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Predict an international football match "
            "using the saved Poisson models."
        )
    )

    parser.add_argument(
        "--home",
        required=True,
        help="Home-team name exactly as stored in the dataset.",
    )

    parser.add_argument(
        "--away",
        required=True,
        help="Away-team name exactly as stored in the dataset.",
    )

    parser.add_argument(
        "--tournament",
        required=True,
        choices=list(TOURNAMENT_COLUMNS),
        help="Tournament category for the future match.",
    )

    parser.add_argument(
        "--neutral",
        action="store_true",
        help="Specify this flag when the match uses a neutral venue.",
    )

    args = parser.parse_args()

    predict_match(
        home_team=args.home,
        away_team=args.away,
        tournament=args.tournament,
        neutral=args.neutral,
    )


if __name__ == "__main__":
    main()