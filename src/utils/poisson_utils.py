from math import exp, factorial


def poisson_probability(
    goals: int,
    expected_goals: float,
) -> float:
    """
    Calculate the probability that a team scores exactly
    `goals` goals when its expected goals are `expected_goals`.
    """

    return (
        exp(-expected_goals)
        * expected_goals**goals
        / factorial(goals)
    )


def calculate_match_probabilities(
    lambda_home: float,
    lambda_away: float,
    max_goals: int = 10,
) -> dict:
    """
    Convert expected home and away goals into:

    - home-win probability
    - draw probability
    - away-win probability
    - individual scoreline probabilities
    """

    home_win_probability = 0.0
    draw_probability = 0.0
    away_win_probability = 0.0

    score_probabilities = {}

    for home_goals in range(max_goals + 1):
        home_goal_probability = poisson_probability(
            goals=home_goals,
            expected_goals=lambda_home,
        )

        for away_goals in range(max_goals + 1):
            away_goal_probability = poisson_probability(
                goals=away_goals,
                expected_goals=lambda_away,
            )

            score_probability = (
                home_goal_probability
                * away_goal_probability
            )

            score_probabilities[
                (home_goals, away_goals)
            ] = score_probability

            if home_goals > away_goals:
                home_win_probability += score_probability

            elif home_goals == away_goals:
                draw_probability += score_probability

            else:
                away_win_probability += score_probability

    total_probability = (
        home_win_probability
        + draw_probability
        + away_win_probability
    )

    return {
        "home_win": (
            home_win_probability
            / total_probability
        ),
        "draw": (
            draw_probability
            / total_probability
        ),
        "away_win": (
            away_win_probability
            / total_probability
        ),
        "score_probabilities": score_probabilities,
    }


def categorize_tournament(
    tournament: str,
) -> str:
    tournament_lower = tournament.lower()

    if "friendly" in tournament_lower:
        return "friendly"

    if "world cup qualification" in tournament_lower:
        return "world_cup_qualifier"

    if tournament_lower == "fifa world cup":
        return "world_cup"

    if "qualification" in tournament_lower:
        return "other_qualifier"

    return "other_competitive"