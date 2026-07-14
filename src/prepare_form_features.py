from collections import defaultdict, deque

import numpy as np
import pandas as pd


FORM_WINDOW = 5


def add_recent_form_features(
    df: pd.DataFrame,
    window: int = FORM_WINDOW,
) -> pd.DataFrame:
    """
    Add features based only on matches played before each match.

    Features use each team's previous `window` matches.
    """

    matches = (
        df.copy()
        .sort_values("date")
        .reset_index(drop=True)
    )

    team_history = defaultdict(
        lambda: deque(maxlen=window)
    )

    home_points_avg = []
    away_points_avg = []

    home_goals_for_avg = []
    away_goals_for_avg = []

    home_goals_against_avg = []
    away_goals_against_avg = []

    home_draw_rate = []
    away_draw_rate = []

    home_matches_available = []
    away_matches_available = []

    def calculate_form(history: deque) -> dict:
        if not history:
            return {
                "points_avg": 0.0,
                "goals_for_avg": 0.0,
                "goals_against_avg": 0.0,
                "draw_rate": 0.0,
                "matches_available": 0,
            }

        return {
            "points_avg": np.mean(
                [match["points"] for match in history]
            ),
            "goals_for_avg": np.mean(
                [match["goals_for"] for match in history]
            ),
            "goals_against_avg": np.mean(
                [match["goals_against"] for match in history]
            ),
            "draw_rate": np.mean(
                [match["draw"] for match in history]
            ),
            "matches_available": len(history),
        }

    for _, row in matches.iterrows():
        home_team = row["home_team"]
        away_team = row["away_team"]

        # Read history before updating with the current match.
        home_form = calculate_form(
            team_history[home_team]
        )

        away_form = calculate_form(
            team_history[away_team]
        )

        home_points_avg.append(
            home_form["points_avg"]
        )
        away_points_avg.append(
            away_form["points_avg"]
        )

        home_goals_for_avg.append(
            home_form["goals_for_avg"]
        )
        away_goals_for_avg.append(
            away_form["goals_for_avg"]
        )

        home_goals_against_avg.append(
            home_form["goals_against_avg"]
        )
        away_goals_against_avg.append(
            away_form["goals_against_avg"]
        )

        home_draw_rate.append(
            home_form["draw_rate"]
        )
        away_draw_rate.append(
            away_form["draw_rate"]
        ) 

        home_matches_available.append(
            home_form["matches_available"]
        )
        away_matches_available.append(
            away_form["matches_available"]
        )

        home_score = int(row["home_score"])
        away_score = int(row["away_score"])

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

    matches["home_points_avg_5"] = home_points_avg
    matches["away_points_avg_5"] = away_points_avg

    matches["home_goals_for_avg_5"] = (
        home_goals_for_avg
    )
    matches["away_goals_for_avg_5"] = (
        away_goals_for_avg
    )

    matches["home_goals_against_avg_5"] = (
        home_goals_against_avg
    )
    matches["away_goals_against_avg_5"] = (
        away_goals_against_avg
    )

    matches["home_draw_rate_5"] = home_draw_rate
    matches["away_draw_rate_5"] = away_draw_rate

    matches["home_form_matches"] = (
        home_matches_available
    )
    matches["away_form_matches"] = (
        away_matches_available
    )

    # Difference features are easier for the model to interpret.
    matches["points_form_difference"] = (
        matches["home_points_avg_5"]
        - matches["away_points_avg_5"]
    )

    matches["attack_form_difference"] = (
        matches["home_goals_for_avg_5"]
        - matches["away_goals_for_avg_5"]
    )

    matches["defense_form_difference"] = (
        matches["away_goals_against_avg_5"]
        - matches["home_goals_against_avg_5"]
    )

    matches["draw_form_average"] = (
        matches["home_draw_rate_5"]
        + matches["away_draw_rate_5"]
    ) / 2

    return matches