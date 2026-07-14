from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path(
    "models/elo_baseline/v1/model.joblib"
)


def load_model_package() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run train_baseline.py first."
        )

    return joblib.load(MODEL_PATH)


def predict_match(
    home_elo: float,
    away_elo: float,
) -> dict[str, float]:

    package = load_model_package()

    model = package["model"]
    features = package["features"]

    match_data = pd.DataFrame(
        {
            "elo_difference": [
                home_elo - away_elo
            ]
        }
    )

    probabilities = model.predict_proba(
        match_data[features]
    )[0]

    return {
        result: float(probability)
        for result, probability in zip(
            model.classes_,
            probabilities,
        )
    }


if __name__ == "__main__":
    prediction = predict_match(
        home_elo=1700,
        away_elo=1600,
    )

    for result, probability in prediction.items():
        print(
            f"{result:10}: "
            f"{probability * 100:.2f}%"
        )