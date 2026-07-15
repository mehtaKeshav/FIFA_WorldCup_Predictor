from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from elo import add_elo_features
from prepare_form_features import add_recent_form_features
from utils.poisson_utils import categorize_tournament


RAW_DATA_PATH = Path("data/raw/results.csv")
PROCESSED_DATA_PATH = Path("data/processed/cleaned_results.csv")
FORM_WINDOW = 5

TOURNAMENT_FEATURES = [
    "tournament_friendly",
    "tournament_world_cup",
    "tournament_world_cup_qualifier",
    "tournament_other_qualifier",
]


def load_data(path: Path) -> pd.DataFrame:
    """Load the raw international-match dataset."""

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset was not found at: {path.resolve()}"
        )

    df = pd.read_csv(path)

    required_columns = {
        "date",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "neutral",
        "tournament",
    }

    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            "The raw dataset is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean dates, scores, team names, neutral values, and duplicates."""

    cleaned = df.copy()

    cleaned["date"] = pd.to_datetime(
        cleaned["date"],
        errors="coerce",
    )

    cleaned["home_score"] = pd.to_numeric(
        cleaned["home_score"],
        errors="coerce",
    )

    cleaned["away_score"] = pd.to_numeric(
        cleaned["away_score"],
        errors="coerce",
    )

    cleaned = cleaned.dropna(
        subset=[
            "date",
            "home_team",
            "away_team",
            "home_score",
            "away_score",
            "tournament",
        ]
    )

    for column in ["home_team", "away_team", "tournament"]:
        cleaned[column] = (
            cleaned[column]
            .astype(str)
            .str.strip()
        )

    cleaned["home_score"] = cleaned["home_score"].astype(int)
    cleaned["away_score"] = cleaned["away_score"].astype(int)

    cleaned["neutral"] = (
        cleaned["neutral"]
        .astype(str)
        .str.strip()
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

    cleaned = cleaned.drop_duplicates()

    return (
        cleaned
        .sort_values(["date", "home_team", "away_team"])
        .reset_index(drop=True)
    )


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Create the match-result target."""

    result = df.copy()

    conditions = [
        result["home_score"] > result["away_score"],
        result["home_score"] == result["away_score"],
        result["home_score"] < result["away_score"],
    ]

    labels = [
        "home_win",
        "draw",
        "away_win",
    ]

    result["match_result"] = np.select(
        conditions,
        labels,
        default="unknown",
    )

    return result


def add_tournament_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create fixed tournament-category indicator columns."""

    result = df.copy()

    result["tournament_type"] = (
        result["tournament"]
        .astype(str)
        .apply(categorize_tournament)
    )

    dummies = pd.get_dummies(
        result["tournament_type"],
        prefix="tournament",
        dtype=int,
    )

    result = pd.concat(
        [result, dummies],
        axis=1,
    )

    for column in TOURNAMENT_FEATURES:
        if column not in result.columns:
            result[column] = 0

    return result


def add_derived_model_features(
    df: pd.DataFrame,
    window: int,
) -> pd.DataFrame:
    """Create Elo-difference and attack-matchup features."""

    result = df.copy()

    required_columns = {
        "home_elo_before",
        "away_elo_before",
        f"home_goals_for_avg_{window}",
        f"away_goals_for_avg_{window}",
        f"home_goals_against_avg_{window}",
        f"away_goals_against_avg_{window}",
    }

    missing_columns = required_columns.difference(result.columns)

    if missing_columns:
        raise ValueError(
            "Elo or recent-form generation did not create: "
            f"{sorted(missing_columns)}"
        )

    result["elo_difference"] = (
        result["home_elo_before"]
        - result["away_elo_before"]
    )

    result[f"home_attack_matchup_{window}"] = (
        result[f"home_goals_for_avg_{window}"]
        - result[f"away_goals_against_avg_{window}"]
    )

    result[f"away_attack_matchup_{window}"] = (
        result[f"away_goals_for_avg_{window}"]
        - result[f"home_goals_against_avg_{window}"]
    )

    return result


def save_data(df: pd.DataFrame, path: Path) -> None:
    """Save the prepared dataset."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        path,
        index=False,
    )


def main() -> None:
    raw_df = load_data(RAW_DATA_PATH)
    prepared_df = clean_data(raw_df)
    prepared_df = add_target(prepared_df)

    prepared_df, final_ratings = add_elo_features(
        prepared_df
    )

    prepared_df = add_recent_form_features(
        prepared_df,
        window=FORM_WINDOW,
    )

    prepared_df = add_tournament_features(
        prepared_df
    )

    prepared_df = add_derived_model_features(
        prepared_df,
        window=FORM_WINDOW,
    )

    save_data(
        prepared_df,
        PROCESSED_DATA_PATH,
    )

    teams = pd.concat(
        [
            prepared_df["home_team"],
            prepared_df["away_team"],
        ],
        ignore_index=True,
    )

    print("Raw rows:", len(raw_df))
    print("Prepared rows:", len(prepared_df))
    print("Unique teams:", teams.nunique())

    print("\nPrepared date range:")
    print(
        prepared_df["date"].min(),
        "to",
        prepared_df["date"].max(),
    )

    print("\nResult distribution:")
    print(prepared_df["match_result"].value_counts())

    print(
        "\nPrepared data saved to:",
        PROCESSED_DATA_PATH.resolve(),
    )

    top_teams = sorted(
        final_ratings.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    print("\nFinal Elo ratings:")

    for team, rating in top_teams[:10]:
        print(f"{team}: {rating:.2f}")


if __name__ == "__main__":
    main()
