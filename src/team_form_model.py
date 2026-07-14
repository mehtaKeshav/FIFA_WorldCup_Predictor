from pathlib import Path

import joblib  

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    log_loss,
)


MODEL_PATH = Path("models/team_form_model/v1/model.joblib")
DATA_PATH = Path("data/processed/cleaned_results.csv")


def load_data() -> pd.DataFrame:
    """
    Load the cleaned dataset created by prepare_data.py.
    """

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Cleaned data was not found. "
            "Run: python3 src/prepare_data.py"
        )

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["date"],
    )

    df["neutral"] = (
        df["neutral"] 
            .astype(str)
            .str.lower()
            .map({"true": 1,"false": 0,}).fillna(0).astype(int)
        )

    return (
        df.sort_values("date")
        .reset_index(drop=True)
    )


def main() -> None:
    df = load_data()

    # For the first model, we only use Elo difference.
    features = [
        "elo_difference",
        "neutral",
        "points_form_difference",
        "attack_form_difference",
        "defense_form_difference",
        "draw_form_average",
    ]

    # This is what the model will predict.
    target = "match_result"

    train_df = df[(df["date"] >= "1930-01-01") & (df["date"] < "2016-01-01")]
    test_df = df[df["date"] >= "2016-01-01"]

    X_train = train_df[features]
    y_train = train_df[target]

    X_test = test_df[features]
    y_test = test_df[target]

    model = LogisticRegression(
        max_iter=1000,
    )

    model.fit(
        X_train,
        y_train,
    )

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    loss = log_loss(
        y_test,
        probabilities,
        labels=model.classes_,
    )

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_package = {
        "model": model,
        "features": features,
        "target": target,
        "classes": model.classes_.tolist(),
        "training_start": str(
            train_df["date"].min()
        ),
        "training_end": str(
            train_df["date"].max()
        ),
        "test_start": str(
            test_df["date"].min()
        ),
        "test_end": str(
            test_df["date"].max()
        ),
        "accuracy": float(accuracy),
        "log_loss": float(loss),
    }

    joblib.dump(
        model_package,
        MODEL_PATH,
    )

    print(f"\nModel saved to: {MODEL_PATH.resolve()}")

    

    print("Training matches:", len(train_df))
    print("Testing matches:", len(test_df))

    print("\nTraining date range:")
    print(
        train_df["date"].min(),
        "to",
        train_df["date"].max(),
    )

    print("\nTesting date range:")
    print(
        test_df["date"].min(),
        "to",
        test_df["date"].max(),
    )

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Log loss: {loss:.4f}")

    print("\nClasses:")
    print(model.classes_)

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0,
        )
    )

    # Example: home team has 100 more Elo points.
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

    sample_probabilities = model.predict_proba(
        sample_match[features]
    )[0]

    print("\nExample prediction:")

    for label, probability in zip(
        model.classes_,
        sample_probabilities,
    ):
        print(
            f"{label:10}: "
            f"{probability * 100:.2f}%"
        )

if __name__ == "__main__":
    main()