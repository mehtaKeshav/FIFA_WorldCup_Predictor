from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_poisson_deviance,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utils.poisson_utils import calculate_match_probabilities, categorize_tournament


DATA_PATH = Path(
    "data/processed/cleaned_results.csv"
)

MODEL_PATH = Path(
    "models/poisson_goal_model/v3/model.joblib"
)


def load_data() -> pd.DataFrame:
    """
    Load and prepare the processed football match dataset.
    """

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Processed data was not found. "
            "Run python3 src/prepare_data.py first."
        )

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["date"],
    )


    df = (
        df
        .sort_values("date")
        .reset_index(drop=True)
    )
    df["elo_diff"] = (
        df["home_elo_before"]
        - df["away_elo_before"]
    )

    df["points_form_diff_5"] = (
        df["home_points_avg_5"]
        - df["away_points_avg_5"]
    )

    df["goals_for_diff_5"] = (
        df["home_goals_for_avg_5"]
        - df["away_goals_for_avg_5"]
    )

    df["goals_against_diff_5"] = (
        df["home_goals_against_avg_5"]
        - df["away_goals_against_avg_5"]
    )
    df["home_attack_matchup_5"] = (
        df["home_goals_for_avg_5"]
        - df["away_goals_against_avg_5"]
    )

    df["away_attack_matchup_5"] = (
        df["away_goals_for_avg_5"]
        - df["home_goals_against_avg_5"]
    )

    df["neutral"] = (
        df["neutral"]
        .astype(str)
        .str.lower()
        .map(
            {
                "true": 1,
                "false": 0,
                "1": 1,
                "0": 0,
            }
        )
        .fillna(0)
        .astype(int)
    )
    
    
    df["tournament_type"] = (
        df["tournament"]
        .astype(str)
        .apply(categorize_tournament)
    )
    
    tournament_features = pd.get_dummies(
        df["tournament_type"],
        prefix="tournament",
        dtype=int,
    )

    df = pd.concat(
        [
            df,
            tournament_features,
        ],
        axis=1,
    )

    return df


def select_result(
    probabilities: dict[str, float],
    draw_threshold: float,
    win_gap_threshold: float,
) -> str:
    """
    Select home win, draw, or away win.

    A draw is selected when:
    1. Draw probability is high enough.
    2. Home and away win probabilities are close enough.
    """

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


def create_outcome_probabilities(
    home_lambdas: np.ndarray,
    away_lambdas: np.ndarray,
) -> list[dict[str, float]]:
    """
    Convert home and away goal lambdas into match-result
    probabilities.
    """

    results = []

    for lambda_home, lambda_away in zip(
        home_lambdas,
        away_lambdas,
    ):
        probabilities = calculate_match_probabilities(
            lambda_home=float(lambda_home),
            lambda_away=float(lambda_away),
            max_goals=10,
        )

        results.append(
            {
                "away_win": probabilities["away_win"],
                "draw": probabilities["draw"],
                "home_win": probabilities["home_win"],
                "score_probabilities": probabilities[
                    "score_probabilities"
                ],
            }
        )

    return results


def main() -> None:
    df = load_data()

    features = [
        "home_elo_before",
        "away_elo_before",
        "neutral",
        "home_draw_rate_5",
        "away_draw_rate_5",
        "tournament_friendly",
        "tournament_world_cup",
        "tournament_world_cup_qualifier",
        "tournament_other_qualifier",
        "elo_difference",
        "points_form_diff_5",
        "goals_for_diff_5",
        "goals_against_diff_5",
        "home_attack_matchup_5",
        "away_attack_matchup_5",
    ]

    required_columns = (
        features
        + [
            "date",
            "home_score",
            "away_score",
            "match_result",
        ]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "The following columns are missing from "
            "cleaned_results.csv:\n"
            + "\n".join(missing_columns)
        )

    # -------------------------------------------------
    # Chronological split
    # -------------------------------------------------

    train_df = df[
        (df["date"] >= "1930-01-01")
        & (df["date"] < "2010-01-01")
    ].copy()

    validation_df = df[
        (df["date"] >= "2010-01-01")
        & (df["date"] < "2016-01-01")
    ].copy()

    test_df = df[
        df["date"] >= "2016-01-01"
    ].copy()

    # -------------------------------------------------
    # Clean missing and infinite values
    # -------------------------------------------------

    train_df = train_df.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    validation_df = validation_df.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    test_df = test_df.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    columns_needed = (
        features
        + [
            "home_score",
            "away_score",
            "match_result",
        ]
    )

    train_df = train_df.dropna(
        subset=columns_needed
    )

    validation_df = validation_df.dropna(
        subset=columns_needed
    )

    test_df = test_df.dropna(
        subset=columns_needed
    )

    # -------------------------------------------------
    # Feature matrices and targets
    # -------------------------------------------------

    X_train = train_df[features]
    X_validation = validation_df[features]
    X_test = test_df[features]

    y_home_train = train_df["home_score"]
    y_away_train = train_df["away_score"]

    y_home_validation = validation_df["home_score"]
    y_away_validation = validation_df["away_score"]

    y_home_test = test_df["home_score"]
    y_away_test = test_df["away_score"]

    print(
        "Training matches:",
        len(train_df),
    )

    print(
        "Validation matches:",
        len(validation_df),
    )

    print(
        "Testing matches:",
        len(test_df),
    )

    print("\nTraining date range:")
    print(
        train_df["date"].min(),
        "to",
        train_df["date"].max(),
    )

    print("\nValidation date range:")
    print(
        validation_df["date"].min(),
        "to",
        validation_df["date"].max(),
    )

    print("\nTesting date range:")
    print(
        test_df["date"].min(),
        "to",
        test_df["date"].max(),
    )

    print("\nMissing training feature values:")
    print(
        X_train.isna().sum()
    )

    print("\nInfinite training feature values:")
    print(
        np.isinf(
            X_train.to_numpy()
        ).sum()
    )

    # -------------------------------------------------
    # Create Poisson regression pipelines
    # -------------------------------------------------

    home_model = Pipeline(
        steps=[
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "poisson",
                PoissonRegressor(
                    alpha=0.1,
                    max_iter=2000,
                ),
            ),
        ]
    )

    away_model = Pipeline(
        steps=[
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "poisson",
                PoissonRegressor(
                    alpha=0.1,
                    max_iter=2000,
                ),
            ),
        ]
    )

    # -------------------------------------------------
    # Train models
    # -------------------------------------------------

    print("\nTraining home-goal model...")

    home_model.fit(
        X_train,
        y_home_train,
    )

    print("Training away-goal model...")

    away_model.fit(
        X_train,
        y_away_train,
    )

    # -------------------------------------------------
    # Validation predictions
    # -------------------------------------------------

    validation_home_lambda = home_model.predict(
        X_validation
    )

    validation_away_lambda = away_model.predict(
        X_validation
    )

    # -------------------------------------------------
    # Validation goal-count evaluation
    # -------------------------------------------------

    validation_home_mae = mean_absolute_error(
        y_home_validation,
        validation_home_lambda,
    )

    validation_home_deviance = mean_poisson_deviance(
        y_home_validation,
        validation_home_lambda,
    )

    validation_away_mae = mean_absolute_error(
        y_away_validation,
        validation_away_lambda,
    )

    validation_away_deviance = mean_poisson_deviance(
        y_away_validation,
        validation_away_lambda,
    )

    print("\nValidation home-goal evaluation:")

    print(
        f"MAE: {validation_home_mae:.4f}"
    )

    print(
        f"Poisson deviance: "
        f"{validation_home_deviance:.4f}"
    )

    print("\nValidation away-goal evaluation:")

    print(
        f"MAE: {validation_away_mae:.4f}"
    )

    print(
        f"Poisson deviance: "
        f"{validation_away_deviance:.4f}"
    )

    # -------------------------------------------------
    # Convert validation lambdas into outcome probabilities
    # -------------------------------------------------

    validation_outcome_probabilities = (
        create_outcome_probabilities(
            home_lambdas=validation_home_lambda,
            away_lambdas=validation_away_lambda,
        )
    )

    actual_validation_results = (
        validation_df["match_result"]
        .to_numpy()
    )

    # -------------------------------------------------
    # Tune draw thresholds using validation data
    # -------------------------------------------------

    draw_thresholds = [
        0.20,
        0.22,
        0.24,
        0.25,
        0.26,
        0.28,
        0.30,
    ]

    win_gap_thresholds = [
        0.05,
        0.10,
        0.15,
        0.20,
        0.25,
    ]

    best_macro_f1 = -1.0
    best_validation_accuracy = -1.0
    best_draw_threshold = None
    best_win_gap_threshold = None

    print("\nValidation threshold results:")

    for draw_threshold in draw_thresholds:
        for win_gap_threshold in win_gap_thresholds:

            predicted_validation_results = [
                select_result(
                    probabilities=probabilities,
                    draw_threshold=draw_threshold,
                    win_gap_threshold=win_gap_threshold,
                )
                for probabilities
                in validation_outcome_probabilities
            ]

            validation_accuracy = accuracy_score(
                actual_validation_results,
                predicted_validation_results,
            )

            validation_macro_f1 = f1_score(
                actual_validation_results,
                predicted_validation_results,
                labels=[
                    "away_win",
                    "draw",
                    "home_win",
                ],
                average="macro",
                zero_division=0,
            )

            print(
                f"Draw threshold: {draw_threshold:.2f}, "
                f"win gap: {win_gap_threshold:.2f}, "
                f"accuracy: {validation_accuracy:.4f}, "
                f"macro F1: {validation_macro_f1:.4f}"
            )

            # Primary metric: macro F1.
            # Accuracy is used as a tie-breaker.
            is_better_macro_f1 = (
                validation_macro_f1
                > best_macro_f1
            )

            is_same_macro_f1 = np.isclose(
                validation_macro_f1,
                best_macro_f1,
            )

            is_better_accuracy = (
                validation_accuracy
                > best_validation_accuracy
            )

            if (
                is_better_macro_f1
                or (
                    is_same_macro_f1
                    and is_better_accuracy
                )
            ):
                best_macro_f1 = validation_macro_f1
                best_validation_accuracy = (
                    validation_accuracy
                )
                best_draw_threshold = draw_threshold
                best_win_gap_threshold = (
                    win_gap_threshold
                )
                
    

    print("\nBest validation settings:")

    print(
        f"Draw threshold: "
        f"{best_draw_threshold:.2f}"
    )

    print(
        f"Win gap threshold: "
        f"{best_win_gap_threshold:.2f}"
    )

    print(
        f"Validation macro F1: "
        f"{best_macro_f1:.4f}"
    )

    print(
        f"Validation accuracy: "
        f"{best_validation_accuracy:.4f}"
    )

    # -------------------------------------------------
    # Predict on final test data
    # -------------------------------------------------
    
    # Thresholds and hyperparameters have already been selected
    fit_df = (
        pd.concat([train_df, validation_df])
        .sort_values("date")
        .reset_index(drop=True)
    )
    
    X_fit = fit_df[features]
    y_home_fit = fit_df["home_score"]
    y_away_fit = fit_df["away_score"]

    latest_date = fit_df["date"].max()
    age_years = (
        latest_date - fit_df["date"]
    ).dt.days / 365.25
    
    half_life_years = 8

    sample_weights = 0.5 ** (
        age_years / half_life_years
    )
    print("\nRetraining final models on train + validation...")

    home_model.fit(
        X_fit,
        fit_df["home_score"],
        poisson__sample_weight=sample_weights,
    )

    away_model.fit(
        X_fit,
        fit_df["away_score"],
        poisson__sample_weight=sample_weights,
    )
    

    home_lambda = home_model.predict(
        X_test
    )

    away_lambda = away_model.predict(
        X_test
    )

    # -------------------------------------------------
    # Goal-count evaluation
    # -------------------------------------------------

    home_mae = mean_absolute_error(
        y_home_test,
        home_lambda,
    )

    home_deviance = mean_poisson_deviance(
        y_home_test,
        home_lambda,
    )

    away_mae = mean_absolute_error(
        y_away_test,
        away_lambda,
    )

    away_deviance = mean_poisson_deviance(
        y_away_test,
        away_lambda,
    )

    print("\nHome-goal evaluation:")

    print(
        f"MAE: {home_mae:.4f}"
    )

    print(
        f"Poisson deviance: "
        f"{home_deviance:.4f}"
    )

    print("\nAway-goal evaluation:")

    print(
        f"MAE: {away_mae:.4f}"
    )

    print(
        f"Poisson deviance: "
        f"{away_deviance:.4f}"
    )

    # -------------------------------------------------
    # Match-result evaluation
    # -------------------------------------------------

    test_outcome_probabilities = (
        create_outcome_probabilities(
            home_lambdas=home_lambda,
            away_lambdas=away_lambda,
        )
    )

    class_order = [
        "away_win",
        "draw",
        "home_win",
    ]

    probability_rows = []

    predicted_results = []

    for probabilities in test_outcome_probabilities:
        probability_rows.append(
            [
                probabilities["away_win"],
                probabilities["draw"],
                probabilities["home_win"],
            ]
        )

        predicted_class = select_result(
            probabilities=probabilities,
            draw_threshold=best_draw_threshold,
            win_gap_threshold=best_win_gap_threshold,
        )

        predicted_results.append(
            predicted_class
        )

    actual_results = (
        test_df["match_result"]
        .to_numpy()
    )

    match_accuracy = accuracy_score(
        actual_results,
        predicted_results,
    )

    match_log_loss = log_loss(
        actual_results,
        probability_rows,
        labels=class_order,
    )

    match_macro_f1 = f1_score(
        actual_results,
        predicted_results,
        labels=class_order,
        average="macro",
        zero_division=0,
    )

    print("\nMatch-result evaluation:")

    print(
        f"Accuracy: "
        f"{match_accuracy:.4f}"
    )

    print(
        f"Log loss: "
        f"{match_log_loss:.4f}"
    )

    print(
        f"Macro F1: "
        f"{match_macro_f1:.4f}"
    )

    print("\nClassification report:")

    print(
        classification_report(
            actual_results,
            predicted_results,
            labels=class_order,
            zero_division=0,
        )
    )

    # -------------------------------------------------
    # Compare with normal argmax selection
    # -------------------------------------------------

    argmax_predictions = []

    for probability_row in probability_rows:
        highest_index = int(
            np.argmax(probability_row)
        )

        argmax_predictions.append(
            class_order[highest_index]
        )

    argmax_accuracy = accuracy_score(
        actual_results,
        argmax_predictions,
    )

    argmax_macro_f1 = f1_score(
        actual_results,
        argmax_predictions,
        labels=class_order,
        average="macro",
        zero_division=0,
    )

    print("\nNormal argmax comparison:")

    print(
        f"Argmax accuracy: "
        f"{argmax_accuracy:.4f}"
    )

    print(
        f"Argmax macro F1: "
        f"{argmax_macro_f1:.4f}"
    )

    print("\nArgmax classification report:")

    print(
        classification_report(
            actual_results,
            argmax_predictions,
            labels=class_order,
            zero_division=0,
        )
    )

    # -------------------------------------------------
    # Show one test example
    # -------------------------------------------------

    sample_index = 0

    sample_home_lambda = home_lambda[
        sample_index
    ]

    sample_away_lambda = away_lambda[
        sample_index
    ]

    sample_probabilities = (
        test_outcome_probabilities[
            sample_index
        ]
    )

    sample_row = test_df.iloc[
        sample_index
    ]

    print("\nExample test match:")

    if (
        "home_team" in test_df.columns
        and "away_team" in test_df.columns
    ):
        print(
            sample_row["home_team"],
            "vs",
            sample_row["away_team"],
        )

    print(
        f"Expected home goals: "
        f"{sample_home_lambda:.3f}"
    )

    print(
        f"Expected away goals: "
        f"{sample_away_lambda:.3f}"
    )

    print("\nOutcome probabilities:")

    print(
        f"Away win: "
        f"{sample_probabilities['away_win'] * 100:.2f}%"
    )

    print(
        f"Draw: "
        f"{sample_probabilities['draw'] * 100:.2f}%"
    )

    print(
        f"Home win: "
        f"{sample_probabilities['home_win'] * 100:.2f}%"
    )

    selected_example_result = select_result(
        probabilities=sample_probabilities,
        draw_threshold=best_draw_threshold,
        win_gap_threshold=best_win_gap_threshold,
    )

    most_likely_score = max(
        sample_probabilities[
            "score_probabilities"
        ],
        key=sample_probabilities[
            "score_probabilities"
        ].get,
    )

    print(
        "Selected result:",
        selected_example_result,
    )

    print(
        "Most likely score:",
        f"{most_likely_score[0]}-"
        f"{most_likely_score[1]}",
    )

    # -------------------------------------------------
    # Save models and metadata
    # -------------------------------------------------

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_package = {
        "home_model": home_model,
        "away_model": away_model,
        "features": features,
        "class_order": class_order,
        "draw_threshold": (
            best_draw_threshold
        ),
        "win_gap_threshold": (
            best_win_gap_threshold
        ),
        "training_start": str(
            train_df["date"].min()
        ),
        "training_end": str(
            train_df["date"].max()
        ),
        "validation_start": str(
            validation_df["date"].min()
        ),
        "validation_end": str(
            validation_df["date"].max()
        ),
        "testing_start": str(
            test_df["date"].min()
        ),
        "testing_end": str(
            test_df["date"].max()
        ),
        "validation_macro_f1": float(
            best_macro_f1
        ),
        "validation_accuracy": float(
            best_validation_accuracy
        ),
        "home_goal_mae": float(
            home_mae
        ),
        "away_goal_mae": float(
            away_mae
        ),
        "home_poisson_deviance": float(
            home_deviance
        ),
        "away_poisson_deviance": float(
            away_deviance
        ),
        "match_accuracy": float(
            match_accuracy
        ),
        "match_log_loss": float(
            match_log_loss
        ),
        "match_macro_f1": float(
            match_macro_f1
        ),
        "argmax_accuracy": float(
            argmax_accuracy
        ),
        "argmax_macro_f1": float(
            argmax_macro_f1
        ),
    }

    joblib.dump(
        model_package,
        MODEL_PATH,
    )

    print(
        "\nModel saved to:",
        MODEL_PATH.resolve(),
    )


if __name__ == "__main__":
    main()