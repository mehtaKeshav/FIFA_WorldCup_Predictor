from collections import defaultdict

import pandas as pd


INITIAL_RATING = 1500.0
K_FACTOR = 20.0


def expected_score(
    team_rating: float,
    opponent_rating: float,
) -> float:
    return 1 / (
        1 + 10 ** ((opponent_rating - team_rating) / 400)
    )


def actual_scores(
    home_score: int,
    away_score: int,
) -> tuple[float, float]:

    if home_score > away_score:
        return 1.0, 0.0

    if home_score < away_score:
        return 0.0, 1.0

    return 0.5, 0.5


def update_ratings(
    home_rating: float,
    away_rating: float,
    home_score: int,
    away_score: int,
    k_factor: float = K_FACTOR,
) -> tuple[float, float]:

    expected_home = expected_score(
        home_rating,
        away_rating,
    )

    expected_away = expected_score(
        away_rating,
        home_rating,
    )

    actual_home, actual_away = actual_scores(
        home_score,
        away_score,
    )

    new_home_rating = (
        home_rating
        + k_factor * (actual_home - expected_home)
    )

    new_away_rating = (
        away_rating
        + k_factor * (actual_away - expected_away)
    )

    return new_home_rating, new_away_rating


def add_elo_features(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float]]:

    matches = (
        df.copy()
        .sort_values("date")
        .reset_index(drop=True)
    )

    ratings = defaultdict(
        lambda: INITIAL_RATING
    )

    home_elo_before = []
    away_elo_before = []
    elo_difference = []

    for _, row in matches.iterrows():
        home_team = row["home_team"]
        away_team = row["away_team"]

        home_rating = ratings[home_team]
        away_rating = ratings[away_team]

        home_elo_before.append(home_rating)
        away_elo_before.append(away_rating)

        elo_difference.append(
            home_rating - away_rating
        )

        new_home_rating, new_away_rating = (
            update_ratings(
                home_rating=home_rating,
                away_rating=away_rating,
                home_score=row["home_score"],
                away_score=row["away_score"],
            )
        )

        ratings[home_team] = new_home_rating
        ratings[away_team] = new_away_rating

    matches["home_elo_before"] = home_elo_before
    matches["away_elo_before"] = away_elo_before
    matches["elo_difference"] = elo_difference

    return matches, dict(ratings)