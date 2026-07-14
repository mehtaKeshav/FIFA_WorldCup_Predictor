from pathlib import Path

import joblib
import pandas as pd

from src.utils.poisson_utils import calculate_match_probabilities


MODEL_PATH = Path(
    "models/poisson_goal_model/v1/model.joblib"
)


def main() -> None:
    package = joblib.load(MODEL_PATH)

    home_model = package["home_model"]
    away_model = package["away_model"]
    features = package["features"]

    sample_match = pd.DataFrame(
        {
            "elo_difference": [100.0],
            "neutral": [1],
            "points_form_difference": [0.5],
            "attack_form_difference": [0.3],
            "defense_form_difference": [0.2],
            "draw_form_average": [0.20],
        }
    )

    lambda_home = home_model.predict(
        sample_match[features]
    )[0]

    lambda_away = away_model.predict(
        sample_match[features]
    )[0]

    probabilities = calculate_match_probabilities(
        lambda_home=lambda_home,
        lambda_away=lambda_away,
    )

    print(
        f"Expected home goals: {lambda_home:.3f}"
    )
    print(
        f"Expected away goals: {lambda_away:.3f}"
    )

    print("\nMatch outcome probabilities:")

    print(
        f"Home win: "
        f"{probabilities['home_win'] * 100:.2f}%"
    )
    print(
        f"Draw: "
        f"{probabilities['draw'] * 100:.2f}%"
    )
    print(
        f"Away win: "
        f"{probabilities['away_win'] * 100:.2f}%"
    )

    score_probabilities = probabilities[
        "score_probabilities"
    ]

    most_likely_scores = sorted(
        score_probabilities.items(),
        key=lambda item: item[1],
        reverse=True,
    )[:5]

    print("\nMost likely scores:")

    for score, probability in most_likely_scores:
        print(
            f"{score[0]}-{score[1]}: "
            f"{probability * 100:.2f}%"
        )


if __name__ == "__main__":
    main()