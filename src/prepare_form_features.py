from __future__ import annotations

from collections import defaultdict, deque
from typing import Deque, TypedDict

import numpy as np
import pandas as pd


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
