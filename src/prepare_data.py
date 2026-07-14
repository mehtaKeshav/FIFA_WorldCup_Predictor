from pathlib import Path

import numpy as np
import pandas as pd
from elo import add_elo_features
from prepare_form_features import add_recent_form_features


RAW_DATA_PATH = Path("data/raw/results.csv")
PROCESSED_DATA_PATH = Path("data/processed/cleaned_results.csv")


def load_data(path: Path) -> pd.DataFrame:
    """Load historical match results."""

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
    }

    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean dates, scores, team names, and duplicate rows."""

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
        ]
    )

    cleaned["home_team"] = (
        cleaned["home_team"]
        .astype(str)
        .str.strip()
    )

    cleaned["away_team"] = (
        cleaned["away_team"]
        .astype(str)
        .str.strip()
    )

    cleaned["home_score"] = cleaned["home_score"].astype(int)
    cleaned["away_score"] = cleaned["away_score"].astype(int)

    cleaned = cleaned.drop_duplicates()

    cleaned = (
        cleaned
        .sort_values("date")
        .reset_index(drop=True)
    )
    print(cleaned)

    return cleaned


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Create the result that the machine-learning model will predict."""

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


def save_data(df: pd.DataFrame, path: Path) -> None:
    """Save the cleaned dataset."""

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
    cleaned_df = clean_data(raw_df)
    prepared_df = add_target(cleaned_df)
    prepared_df, final_ratings = add_elo_features(
        prepared_df
    )
    prepared_df = add_recent_form_features(
        prepared_df,
        window=5,
    )

    save_data(
        prepared_df,
        PROCESSED_DATA_PATH,
    )

    print("Raw rows:", len(raw_df))
    print("Cleaned rows:", len(prepared_df))

    teams = pd.concat(
        [
            prepared_df["home_team"],
            prepared_df["away_team"],
        ]
    )

    print("Unique teams:", teams.nunique())

    print("\nResult distribution:")
    print(prepared_df["match_result"].value_counts())

    print(
        f"\nCleaned data saved to: "
        f"{PROCESSED_DATA_PATH.resolve()}"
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