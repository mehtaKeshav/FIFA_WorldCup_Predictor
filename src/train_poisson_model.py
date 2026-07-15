from __future__ import annotations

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

from utils.poisson_utils import calculate_match_probabilities


DATA_PATH = Path("data/processed/cleaned_results.csv")
MODEL_PATH = Path("models/poisson_goal_model/v4/model.joblib")

DEVELOPMENT_END = pd.Timestamp("2024-01-01")
FINAL_TEST_START = pd.Timestamp("2024-01-01")

ALPHA = 0.1
HALF_LIFE_YEARS = 8.0

CLASS_ORDER = [
    "away_win",
    "draw",
    "home_win",
]

FEATURES = [
    "elo_difference",
    "neutral",
    "home_points_avg_5",
    "away_points_avg_5",
    "home_goals_for_avg_5",
    "away_goals_for_avg_5",
    "home_goals_against_avg_5",
    "away_goals_against_avg_5",
    "home_draw_rate_5",
    "away_draw_rate_5",
    "tournament_friendly",
    "tournament_world_cup",
    "tournament_world_cup_qualifier",
    "tournament_other_qualifier",
    "home_attack_matchup_5",
    "away_attack_matchup_5",
]

FOLD_DEFINITIONS = [
    {
        "name": "2004-2007",
        "validation_start": "2004-01-01",
        "validation_end": "2008-01-01",
    },
    {
        "name": "2008-2011",
        "validation_start": "2008-01-01",
        "validation_end": "2012-01-01",
    },
    {
        "name": "2012-2015",
        "validation_start": "2012-01-01",
        "validation_end": "2016-01-01",
    },
    {
        "name": "2016-2019",
        "validation_start": "2016-01-01",
        "validation_end": "2020-01-01",
    },
    {
        "name": "2020-2023",
        "validation_start": "2020-01-01",
        "validation_end": "2024-01-01",
    },
]


def load_data() -> pd.DataFrame:
    """Load the prepared match dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Prepared data was not found. Run "
            "`python3 src/prepare_data.py` first. "
            f"Expected path: {DATA_PATH.resolve()}"
        )

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["date"],
    )

    return (
        df
        .sort_values("date")
        .reset_index(drop=True)
    )


def validate_and_clean_model_data(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Validate the schema and remove unusable model rows."""

    required_columns = (
        FEATURES
        + [
            "date",
            "home_team",
            "away_team",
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
            "The prepared CSV is missing these columns:\n"
            + "\n".join(missing_columns)
            + "\n\nRun `python3 src/prepare_data.py` again "
            "after replacing the preparation script."
        )

    model_df = df.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    before_drop = len(model_df)

    model_df = model_df.dropna(
        subset=required_columns
    ).copy()

    removed_rows = before_drop - len(model_df)

    if removed_rows:
        print(
            "Rows removed because of missing or infinite "
            f"model values: {removed_rows}"
        )

    return (
        model_df
        .sort_values("date")
        .reset_index(drop=True)
    )


def create_poisson_model(alpha: float) -> Pipeline:
    """Create a scaled Poisson-regression pipeline."""

    return Pipeline(
        steps=[
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "poisson",
                PoissonRegressor(
                    alpha=alpha,
                    max_iter=2000,
                ),
            ),
        ]
    )


def create_recency_weights(
    dates: pd.Series,
    half_life_years: float,
) -> pd.Series:
    """Give newer matches more weight than older matches."""

    if half_life_years <= 0:
        raise ValueError(
            "half_life_years must be greater than zero."
        )

    latest_date = dates.max()

    age_years = (
        latest_date - dates
    ).dt.days / 365.25

    return 0.5 ** (
        age_years / half_life_years
    )


def fit_goal_models(
    train_df: pd.DataFrame,
    alpha: float,
    half_life_years: float,
) -> tuple[Pipeline, Pipeline]:
    """Fit separate home-goal and away-goal models."""

    X_train = train_df[FEATURES]

    weights = create_recency_weights(
        dates=train_df["date"],
        half_life_years=half_life_years,
    )

    home_model = create_poisson_model(alpha)
    away_model = create_poisson_model(alpha)

    home_model.fit(
        X_train,
        train_df["home_score"],
        scaler__sample_weight=weights,
        poisson__sample_weight=weights,
    )

    away_model.fit(
        X_train,
        train_df["away_score"],
        scaler__sample_weight=weights,
        poisson__sample_weight=weights,
    )

    return home_model, away_model


def select_result(
    probabilities: dict[str, float],
    draw_threshold: float,
    win_gap_threshold: float,
) -> str:
    """Select home win, draw, or away win."""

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
) -> list[dict[str, object]]:
    """Convert expected goals into score and result probabilities."""

    results: list[dict[str, object]] = []

    for lambda_home, lambda_away in zip(
        home_lambdas,
        away_lambdas,
    ):
        probabilities = calculate_match_probabilities(
            lambda_home=float(lambda_home),
            lambda_away=float(lambda_away),
            max_goals=10,
        )

        away_win = float(probabilities["away_win"])
        draw = float(probabilities["draw"])
        home_win = float(probabilities["home_win"])

        total = away_win + draw + home_win

        if total <= 0:
            raise ValueError(
                "Outcome probabilities summed to zero."
            )

        # Normalization protects log loss if a tiny Poisson tail
        # above 10 goals was omitted by the score grid.
        away_win /= total
        draw /= total
        home_win /= total

        results.append(
            {
                "away_win": away_win,
                "draw": draw,
                "home_win": home_win,
                "score_probabilities": probabilities[
                    "score_probabilities"
                ],
            }
        )

    return results


def probability_rows(
    probabilities: list[dict[str, object]],
) -> np.ndarray:
    """Convert probability dictionaries into a numeric matrix."""

    return np.asarray(
        [
            [
                float(item["away_win"]),
                float(item["draw"]),
                float(item["home_win"]),
            ]
            for item in probabilities
        ],
        dtype=float,
    )


def run_walk_forward_validation(
    development_df: pd.DataFrame,
    alpha: float,
    half_life_years: float,
) -> tuple[
    list[dict[str, object]],
    np.ndarray,
    pd.DataFrame,
]:
    """Generate out-of-fold predictions from chronological folds."""

    all_probabilities: list[
        dict[str, object]
    ] = []

    all_actual_results: list[str] = []

    fold_metrics: list[
        dict[str, object]
    ] = []

    for fold in FOLD_DEFINITIONS:
        validation_start = pd.Timestamp(
            fold["validation_start"]
        )

        validation_end = pd.Timestamp(
            fold["validation_end"]
        )

        fold_train_df = development_df[
            development_df["date"]
            < validation_start
        ].copy()

        fold_validation_df = development_df[
            (
                development_df["date"]
                >= validation_start
            )
            & (
                development_df["date"]
                < validation_end
            )
        ].copy()

        if fold_train_df.empty:
            raise ValueError(
                f"No training rows exist for fold "
                f"{fold['name']}."
            )

        if fold_validation_df.empty:
            raise ValueError(
                f"No validation rows exist for fold "
                f"{fold['name']}."
            )

        home_model, away_model = fit_goal_models(
            train_df=fold_train_df,
            alpha=alpha,
            half_life_years=half_life_years,
        )

        X_validation = fold_validation_df[
            FEATURES
        ]

        home_lambda = home_model.predict(
            X_validation
        )

        away_lambda = away_model.predict(
            X_validation
        )

        probabilities = create_outcome_probabilities(
            home_lambdas=home_lambda,
            away_lambdas=away_lambda,
        )

        rows = probability_rows(probabilities)

        actual_results = (
            fold_validation_df["match_result"]
            .to_numpy()
        )

        home_mae = mean_absolute_error(
            fold_validation_df["home_score"],
            home_lambda,
        )

        away_mae = mean_absolute_error(
            fold_validation_df["away_score"],
            away_lambda,
        )

        home_deviance = mean_poisson_deviance(
            fold_validation_df["home_score"],
            home_lambda,
        )

        away_deviance = mean_poisson_deviance(
            fold_validation_df["away_score"],
            away_lambda,
        )

        result_log_loss = log_loss(
            actual_results,
            rows,
            labels=CLASS_ORDER,
        )

        fold_metrics.append(
            {
                "fold": fold["name"],
                "training_matches": len(fold_train_df),
                "validation_matches": len(
                    fold_validation_df
                ),
                "training_end": str(
                    fold_train_df["date"]
                    .max()
                    .date()
                ),
                "home_mae": home_mae,
                "away_mae": away_mae,
                "home_deviance": home_deviance,
                "away_deviance": away_deviance,
                "log_loss": result_log_loss,
            }
        )

        all_probabilities.extend(probabilities)
        all_actual_results.extend(
            actual_results.tolist()
        )

        print(
            f"\nFold {fold['name']}: "
            f"train={len(fold_train_df)}, "
            f"validate={len(fold_validation_df)}"
        )
        print(
            f"Home deviance: {home_deviance:.4f}"
        )
        print(
            f"Away deviance: {away_deviance:.4f}"
        )
        print(
            f"Result log loss: {result_log_loss:.4f}"
        )

    return (
        all_probabilities,
        np.asarray(all_actual_results),
        pd.DataFrame(fold_metrics),
    )


def tune_result_thresholds(
    probabilities: list[dict[str, object]],
    actual_results: np.ndarray,
) -> tuple[float, float, float, float]:
    """Tune the draw rule using only out-of-fold predictions."""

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
    best_accuracy = -1.0
    best_draw_threshold = 0.25
    best_win_gap_threshold = 0.20

    print("\nThreshold search:")

    for draw_threshold in draw_thresholds:
        for win_gap_threshold in win_gap_thresholds:
            predictions = [
                select_result(
                    probabilities={
                        "away_win": float(
                            item["away_win"]
                        ),
                        "draw": float(item["draw"]),
                        "home_win": float(
                            item["home_win"]
                        ),
                    },
                    draw_threshold=draw_threshold,
                    win_gap_threshold=win_gap_threshold,
                )
                for item in probabilities
            ]

            accuracy = accuracy_score(
                actual_results,
                predictions,
            )

            macro_f1 = f1_score(
                actual_results,
                predictions,
                labels=CLASS_ORDER,
                average="macro",
                zero_division=0,
            )

            print(
                f"draw={draw_threshold:.2f}, "
                f"gap={win_gap_threshold:.2f}, "
                f"accuracy={accuracy:.4f}, "
                f"macro_f1={macro_f1:.4f}"
            )

            better_f1 = macro_f1 > best_macro_f1

            tied_f1_better_accuracy = (
                np.isclose(
                    macro_f1,
                    best_macro_f1,
                )
                and accuracy > best_accuracy
            )

            if better_f1 or tied_f1_better_accuracy:
                best_macro_f1 = macro_f1
                best_accuracy = accuracy
                best_draw_threshold = draw_threshold
                best_win_gap_threshold = (
                    win_gap_threshold
                )

    return (
        best_draw_threshold,
        best_win_gap_threshold,
        best_macro_f1,
        best_accuracy,
    )


def evaluate_final_test(
    final_test_df: pd.DataFrame,
    home_model: Pipeline,
    away_model: Pipeline,
    draw_threshold: float,
    win_gap_threshold: float,
) -> dict[str, float]:
    """Evaluate the final models on the locked test period."""

    X_test = final_test_df[FEATURES]

    home_lambda = home_model.predict(X_test)
    away_lambda = away_model.predict(X_test)

    home_mae = mean_absolute_error(
        final_test_df["home_score"],
        home_lambda,
    )

    away_mae = mean_absolute_error(
        final_test_df["away_score"],
        away_lambda,
    )

    home_deviance = mean_poisson_deviance(
        final_test_df["home_score"],
        home_lambda,
    )

    away_deviance = mean_poisson_deviance(
        final_test_df["away_score"],
        away_lambda,
    )

    probabilities = create_outcome_probabilities(
        home_lambdas=home_lambda,
        away_lambdas=away_lambda,
    )

    rows = probability_rows(probabilities)

    actual_results = (
        final_test_df["match_result"]
        .to_numpy()
    )

    predicted_results = [
        select_result(
            probabilities={
                "away_win": float(item["away_win"]),
                "draw": float(item["draw"]),
                "home_win": float(item["home_win"]),
            },
            draw_threshold=draw_threshold,
            win_gap_threshold=win_gap_threshold,
        )
        for item in probabilities
    ]

    accuracy = accuracy_score(
        actual_results,
        predicted_results,
    )

    macro_f1 = f1_score(
        actual_results,
        predicted_results,
        labels=CLASS_ORDER,
        average="macro",
        zero_division=0,
    )

    result_log_loss = log_loss(
        actual_results,
        rows,
        labels=CLASS_ORDER,
    )

    argmax_indices = np.argmax(
        rows,
        axis=1,
    )

    argmax_predictions = [
        CLASS_ORDER[index]
        for index in argmax_indices
    ]

    argmax_accuracy = accuracy_score(
        actual_results,
        argmax_predictions,
    )

    argmax_macro_f1 = f1_score(
        actual_results,
        argmax_predictions,
        labels=CLASS_ORDER,
        average="macro",
        zero_division=0,
    )

    print("\nLocked final-test goal evaluation:")
    print(f"Home MAE: {home_mae:.4f}")
    print(
        f"Home Poisson deviance: "
        f"{home_deviance:.4f}"
    )
    print(f"Away MAE: {away_mae:.4f}")
    print(
        f"Away Poisson deviance: "
        f"{away_deviance:.4f}"
    )

    print("\nLocked final-test result evaluation:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Log loss: {result_log_loss:.4f}")

    print("\nThreshold classification report:")
    print(
        classification_report(
            actual_results,
            predicted_results,
            labels=CLASS_ORDER,
            zero_division=0,
        )
    )

    print("\nArgmax comparison:")
    print(
        f"Argmax accuracy: {argmax_accuracy:.4f}"
    )
    print(
        f"Argmax macro F1: {argmax_macro_f1:.4f}"
    )

    print("\nArgmax classification report:")
    print(
        classification_report(
            actual_results,
            argmax_predictions,
            labels=CLASS_ORDER,
            zero_division=0,
        )
    )

    sample_index = 0
    sample_row = final_test_df.iloc[sample_index]
    sample_probabilities = probabilities[sample_index]
    selected_result = predicted_results[sample_index]

    score_probabilities = sample_probabilities[
        "score_probabilities"
    ]

    most_likely_score = max(
        score_probabilities,
        key=score_probabilities.get,
    )

    print("\nExample locked-test match:")
    print(
        sample_row["home_team"],
        "vs",
        sample_row["away_team"],
    )
    print(
        f"Expected home goals: "
        f"{home_lambda[sample_index]:.3f}"
    )
    print(
        f"Expected away goals: "
        f"{away_lambda[sample_index]:.3f}"
    )
    print(
        f"Away win: "
        f"{float(sample_probabilities['away_win']) * 100:.2f}%"
    )
    print(
        f"Draw: "
        f"{float(sample_probabilities['draw']) * 100:.2f}%"
    )
    print(
        f"Home win: "
        f"{float(sample_probabilities['home_win']) * 100:.2f}%"
    )
    print("Selected result:", selected_result)
    print(
        "Most likely score:",
        f"{most_likely_score[0]}-"
        f"{most_likely_score[1]}",
    )

    return {
        "home_mae": float(home_mae),
        "away_mae": float(away_mae),
        "home_deviance": float(home_deviance),
        "away_deviance": float(away_deviance),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "log_loss": float(result_log_loss),
        "argmax_accuracy": float(argmax_accuracy),
        "argmax_macro_f1": float(argmax_macro_f1),
    }


def main() -> None:
    df = load_data()
    model_df = validate_and_clean_model_data(df)

    development_df = model_df[
        model_df["date"] < DEVELOPMENT_END
    ].copy()

    final_test_df = model_df[
        model_df["date"] >= FINAL_TEST_START
    ].copy()

    if development_df.empty:
        raise ValueError(
            "The development dataset is empty."
        )

    if final_test_df.empty:
        raise ValueError(
            "The locked test dataset is empty. The "
            "prepared file must contain matches dated "
            "2024-01-01 or later."
        )

    print(
        "Development matches:",
        len(development_df),
    )
    print(
        "Locked final-test matches:",
        len(final_test_df),
    )

    print("\nDevelopment period:")
    print(
        development_df["date"].min(),
        "to",
        development_df["date"].max(),
    )

    print("\nLocked final-test period:")
    print(
        final_test_df["date"].min(),
        "to",
        final_test_df["date"].max(),
    )

    (
        out_of_fold_probabilities,
        out_of_fold_actual_results,
        fold_metrics,
    ) = run_walk_forward_validation(
        development_df=development_df,
        alpha=ALPHA,
        half_life_years=HALF_LIFE_YEARS,
    )

    print("\nWalk-forward fold metrics:")
    print(fold_metrics.to_string(index=False))

    print("\nAverage walk-forward metrics:")

    for metric in [
        "home_mae",
        "away_mae",
        "home_deviance",
        "away_deviance",
        "log_loss",
    ]:
        print(
            f"{metric}: "
            f"{fold_metrics[metric].mean():.4f}"
        )

    (
        best_draw_threshold,
        best_win_gap_threshold,
        best_macro_f1,
        best_validation_accuracy,
    ) = tune_result_thresholds(
        probabilities=out_of_fold_probabilities,
        actual_results=out_of_fold_actual_results,
    )

    print("\nBest walk-forward thresholds:")
    print(
        f"Draw threshold: "
        f"{best_draw_threshold:.2f}"
    )
    print(
        f"Win-gap threshold: "
        f"{best_win_gap_threshold:.2f}"
    )
    print(
        f"Out-of-fold macro F1: "
        f"{best_macro_f1:.4f}"
    )
    print(
        f"Out-of-fold accuracy: "
        f"{best_validation_accuracy:.4f}"
    )

    print(
        "\nTraining final models on every "
        "development match through 2023..."
    )

    home_model, away_model = fit_goal_models(
        train_df=development_df,
        alpha=ALPHA,
        half_life_years=HALF_LIFE_YEARS,
    )

    final_metrics = evaluate_final_test(
        final_test_df=final_test_df,
        home_model=home_model,
        away_model=away_model,
        draw_threshold=best_draw_threshold,
        win_gap_threshold=best_win_gap_threshold,
    )

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_package = {
        "home_model": home_model,
        "away_model": away_model,
        "features": FEATURES,
        "class_order": CLASS_ORDER,
        "alpha": ALPHA,
        "half_life_years": HALF_LIFE_YEARS,
        "draw_threshold": best_draw_threshold,
        "win_gap_threshold": best_win_gap_threshold,
        "development_start": str(
            development_df["date"].min()
        ),
        "development_end": str(
            development_df["date"].max()
        ),
        "final_test_start": str(
            final_test_df["date"].min()
        ),
        "final_test_end": str(
            final_test_df["date"].max()
        ),
        "walk_forward_macro_f1": float(
            best_macro_f1
        ),
        "walk_forward_accuracy": float(
            best_validation_accuracy
        ),
        "walk_forward_metrics": (
            fold_metrics.to_dict(orient="records")
        ),
        "final_test_metrics": final_metrics,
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
