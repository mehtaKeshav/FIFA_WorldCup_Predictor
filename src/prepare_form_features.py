from __future__ import annotations

from collections import defaultdict, deque
from typing import Deque, TypedDict
from pathlib import Path
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLEANED_RESULTS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned_results.csv"
)


FORM_WINDOW = 5


class MatchHistoryEntry(TypedDict):
    points: int
    goals_for: int
    goals_against: int
    draw: int


def add_recent_form_features(
    df: pd.DataFrame,
    window: int = FORM_WINDOW,
) -> pd.DataFrame:
    """
    Add leakage-safe recent-form features.

    For every match, features are calculated from each team's previous
    ``window`` matches only. The current match is added to team history
    after its features have been recorded.
    """

    if window <= 0:
        raise ValueError("window must be greater than zero.")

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
            "Cannot create recent-form features. Missing columns: "
            f"{sorted(missing_columns)}"
        )

    matches = (
        df.copy()
        .sort_values(["date", "home_team", "away_team"])
        .reset_index(drop=True)
    )

    team_history: defaultdict[
        str,
        Deque[MatchHistoryEntry],
    ] = defaultdict(
        lambda: deque(maxlen=window)
    )

    home_points_avg: list[float] = []
    away_points_avg: list[float] = []

    home_goals_for_avg: list[float] = []
    away_goals_for_avg: list[float] = []

    home_goals_against_avg: list[float] = []
    away_goals_against_avg: list[float] = []

    home_draw_rate: list[float] = []
    away_draw_rate: list[float] = []

    home_matches_available: list[int] = []
    away_matches_available: list[int] = []

    def calculate_form(
        history: Deque[MatchHistoryEntry],
    ) -> dict[str, float | int]:
        """Summarize one team's available pre-match history."""

        if not history:
            return {
                "points_avg": 0.0,
                "goals_for_avg": 0.0,
                "goals_against_avg": 0.0,
                "draw_rate": 0.0,
                "matches_available": 0,
            }

        return {
            "points_avg": float(
                np.mean(
                    [
                        match["points"]
                        for match in history
                    ]
                )
            ),
            "goals_for_avg": float(
                np.mean(
                    [
                        match["goals_for"]
                        for match in history
                    ]
                )
            ),
            "goals_against_avg": float(
                np.mean(
                    [
                        match["goals_against"]
                        for match in history
                    ]
                )
            ),
            "draw_rate": float(
                np.mean(
                    [
                        match["draw"]
                        for match in history
                    ]
                )
            ),
            "matches_available": len(history),
        }

    for row in matches.itertuples(index=False):
        home_team = str(row.home_team)
        away_team = str(row.away_team)

        # Calculate features before adding the current result. This is
        # what prevents target leakage.
        home_form = calculate_form(
            team_history[home_team]
        )

        away_form = calculate_form(
            team_history[away_team]
        )

        home_points_avg.append(
            float(home_form["points_avg"])
        )
        away_points_avg.append(
            float(away_form["points_avg"])
        )

        home_goals_for_avg.append(
            float(home_form["goals_for_avg"])
        )
        away_goals_for_avg.append(
            float(away_form["goals_for_avg"])
        )

        home_goals_against_avg.append(
            float(home_form["goals_against_avg"])
        )
        away_goals_against_avg.append(
            float(away_form["goals_against_avg"])
        )

        home_draw_rate.append(
            float(home_form["draw_rate"])
        )
        away_draw_rate.append(
            float(away_form["draw_rate"])
        )

        home_matches_available.append(
            int(home_form["matches_available"])
        )
        away_matches_available.append(
            int(away_form["matches_available"])
        )

        home_score = int(row.home_score)
        away_score = int(row.away_score)

        if home_score > away_score:
            home_points = 3
            away_points = 0
            draw = 0
        elif home_score < away_score:
            home_points = 0
            away_points = 3
            draw = 0
        else:
            home_points = 1
            away_points = 1
            draw = 1

        team_history[home_team].append(
            {
                "points": home_points,
                "goals_for": home_score,
                "goals_against": away_score,
                "draw": draw,
            }
        )

        team_history[away_team].append(
            {
                "points": away_points,
                "goals_for": away_score,
                "goals_against": home_score,
                "draw": draw,
            }
        )

    suffix = str(window)

    matches[f"home_points_avg_{suffix}"] = (
        home_points_avg
    )
    matches[f"away_points_avg_{suffix}"] = (
        away_points_avg
    )

    matches[f"home_goals_for_avg_{suffix}"] = (
        home_goals_for_avg
    )
    matches[f"away_goals_for_avg_{suffix}"] = (
        away_goals_for_avg
    )

    matches[f"home_goals_against_avg_{suffix}"] = (
        home_goals_against_avg
    )
    matches[f"away_goals_against_avg_{suffix}"] = (
        away_goals_against_avg
    )

    matches[f"home_draw_rate_{suffix}"] = (
        home_draw_rate
    )
    matches[f"away_draw_rate_{suffix}"] = (
        away_draw_rate
    )

    matches[f"home_form_matches_{suffix}"] = (
        home_matches_available
    )
    matches[f"away_form_matches_{suffix}"] = (
        away_matches_available
    )

    # These extra summaries are not required by the current model,
    # but are retained for later feature experiments.
    matches[f"points_form_difference_{suffix}"] = (
        matches[f"home_points_avg_{suffix}"]
        - matches[f"away_points_avg_{suffix}"]
    )

    matches[f"attack_form_difference_{suffix}"] = (
        matches[f"home_goals_for_avg_{suffix}"]
        - matches[f"away_goals_for_avg_{suffix}"]
    )

    matches[f"defense_form_difference_{suffix}"] = (
        matches[f"away_goals_against_avg_{suffix}"]
        - matches[f"home_goals_against_avg_{suffix}"]
    )

    matches[f"draw_form_average_{suffix}"] = (
        matches[f"home_draw_rate_{suffix}"]
        + matches[f"away_draw_rate_{suffix}"]
    ) / 2.0

    return matches


def _get_latest_known_elo(
    history: pd.DataFrame,
    team: str,
) -> float:
    """
    Return the latest available pre-match Elo for a team.

    This is usable for inference, although recomputing the final Elo
    through src/elo.py would be more exact because this value is from
    immediately before the team's latest recorded match.
    """

    home_ratings = (
        history.loc[
            history["home_team"].eq(team),
            ["date", "home_elo_before"],
        ]
        .rename(
            columns={
                "home_elo_before": "elo",
            }
        )
    )

    away_ratings = (
        history.loc[
            history["away_team"].eq(team),
            ["date", "away_elo_before"],
        ]
        .rename(
            columns={
                "away_elo_before": "elo",
            }
        )
    )

    team_ratings = (
        pd.concat(
            [home_ratings, away_ratings],
            ignore_index=True,
        )
        .dropna(subset=["elo"])
        .sort_values("date")
    )

    if team_ratings.empty:
        raise ValueError(
            f"No Elo rating was found for team: {team}"
        )

    return float(team_ratings.iloc[-1]["elo"])


def build_match_features(
    home_team: str,
    away_team: str,
    feature_columns: list[str],
    window: int = FORM_WINDOW,
) -> dict[str, object]:
    """
    Build the numerical feature row for one future match.
    """

    if not CLEANED_RESULTS_PATH.exists():
        raise FileNotFoundError(
            "Historical match data was not found at: "
            f"{CLEANED_RESULTS_PATH}"
        )

    history = pd.read_csv(
        CLEANED_RESULTS_PATH,
        parse_dates=["date"],
    )

    required_columns = {
        "date",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "home_elo_before",
        "away_elo_before",
    }

    missing_columns = required_columns.difference(
        history.columns
    )

    if missing_columns:
        raise ValueError(
            "Historical dataset is missing columns: "
            f"{sorted(missing_columns)}"
        )

    known_teams = set(
        history["home_team"].astype(str)
    ).union(
        history["away_team"].astype(str)
    )

    unknown_teams = [
        team
        for team in [home_team, away_team]
        if team not in known_teams
    ]

    if unknown_teams:
        raise ValueError(
            "Teams not found in historical data: "
            f"{unknown_teams}"
        )

    future_date = (
        history["date"].max()
        + pd.Timedelta(days=1)
    )

    # Scores are placeholders only. Recent-form features are calculated
    # before this row is added to team history, preventing leakage.
    future_match = pd.DataFrame(
        [
            {
                "date": future_date,
                "home_team": home_team,
                "away_team": away_team,
                "home_score": 0,
                "away_score": 0,
            }
        ]
    )

    combined = pd.concat(
        [history, future_match],
        ignore_index=True,
        sort=False,
    )

    featured_matches = add_recent_form_features(
        combined,
        window=window,
    )

    prediction_rows = featured_matches.loc[
        featured_matches["date"].eq(future_date)
        & featured_matches["home_team"].eq(home_team)
        & featured_matches["away_team"].eq(away_team)
    ]

    if prediction_rows.empty:
        raise RuntimeError(
            "The future match row was not created."
        )

    prediction_row = prediction_rows.iloc[-1].copy()

    suffix = str(window)

    # Calculate the current Elo difference.
    home_elo = _get_latest_known_elo(
        history=history,
        team=home_team,
    )

    away_elo = _get_latest_known_elo(
        history=history,
        team=away_team,
    )

    prediction_row["elo_difference"] = (
        home_elo - away_elo
    )

    # These formulas match the values in cleaned_results.csv.
    prediction_row[
        f"home_attack_matchup_{suffix}"
    ] = (
        prediction_row[
            f"home_goals_for_avg_{suffix}"
        ]
        - prediction_row[
            f"away_goals_against_avg_{suffix}"
        ]
    )

    prediction_row[
        f"away_attack_matchup_{suffix}"
    ] = (
        prediction_row[
            f"away_goals_for_avg_{suffix}"
        ]
        - prediction_row[
            f"home_goals_against_avg_{suffix}"
        ]
    )

    return {
        column: prediction_row.get(
            column,
            np.nan,
        )
        for column in feature_columns
    }