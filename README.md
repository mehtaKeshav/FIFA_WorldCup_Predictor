# FIFA World Cup Predictor

A machine-learning project for predicting international football match outcomes from historical international results.

The system combines **Elo ratings**, **recent team form**, **match context**, and **Poisson regression** to estimate:

- Expected goals for both teams
- Home-win, draw, and away-win probabilities
- The most likely scoreline
- A final match-result prediction

> **Project status:** Research and portfolio project. The model is designed for experimentation and should not be treated as betting or financial advice.

---

## Model Performance

The following results were reproduced using the current training pipeline and `cleaned_results.csv`.

### Locked Final-Test Results

The locked test set contains **2,623 matches** from **January 1, 2024 through June 30, 2026**. The models were trained only on matches dated before 2024.

| Metric | Result |
|---|---:|
| Threshold-based result accuracy | **55.85%** |
| Threshold-based macro F1 | **51.62%** |
| Argmax result accuracy | **59.97%** |
| Argmax macro F1 | **44.01%** |
| Result log loss | **0.8782** |
| Home-goal MAE | **1.0464** |
| Away-goal MAE | **0.8566** |
| Home Poisson deviance | **1.2345** |
| Away Poisson deviance | **1.1778** |

The threshold-based rule improves class balance—especially draw recognition—while plain probability argmax produces higher overall accuracy but a lower macro F1 score.

### Walk-Forward Validation

The best validation thresholds were:

```text
Draw-probability threshold: 0.25
Home/away win-probability gap threshold: 0.25
Walk-forward accuracy: 54.87%
Walk-forward macro F1: 50.45%
```

---

## Example Held-Out Prediction

The following is an example from the locked test period:

```text
Match: Spain vs Croatia
Date: June 15, 2024

Expected goals:
Spain       1.62
Croatia     1.16

Outcome probabilities:
Spain win   48.16%
Draw        24.63%
Croatia win 27.22%

Selected result: Spain win
Most likely score: 2–1
Actual result: Spain 3–0 Croatia
```

The model selected the correct match winner, although its most likely scoreline did not match the final score.

---

## How the Model Works

The project trains two independent regression pipelines:

1. A **home-goal model** predicts the home team's expected goals.
2. An **away-goal model** predicts the away team's expected goals.

Each pipeline contains:

```text
StandardScaler
    ↓
PoissonRegressor
```

The expected-goal predictions are treated as Poisson rates, commonly written as:

```text
λ_home
λ_away
```

A score-probability grid is then created for scorelines from 0–0 through 10–10. The grid is aggregated into:

```text
P(home win)
P(draw)
P(away win)
```

The final result is selected using tuned draw and probability-gap thresholds.

---

## Features

The current `v4` Poisson model uses 16 features:

| Category | Features |
|---|---|
| Team strength | `elo_difference` |
| Venue | `neutral` |
| Recent points | `home_points_avg_5`, `away_points_avg_5` |
| Recent attack | `home_goals_for_avg_5`, `away_goals_for_avg_5` |
| Recent defence | `home_goals_against_avg_5`, `away_goals_against_avg_5` |
| Draw tendency | `home_draw_rate_5`, `away_draw_rate_5` |
| Tournament context | `tournament_friendly`, `tournament_world_cup`, `tournament_world_cup_qualifier`, `tournament_other_qualifier` |
| Matchup strength | `home_attack_matchup_5`, `away_attack_matchup_5` |

Recent-form features use only each team's **previous five matches**. The current match result is added after its pre-match features are calculated, preventing target leakage.

The matchup features are calculated as:

```text
home_attack_matchup_5 =
    home_goals_for_avg_5 - away_goals_against_avg_5

away_attack_matchup_5 =
    away_goals_for_avg_5 - home_goals_against_avg_5
```

---

## Dataset

The current processed dataset contains:

| Property | Value |
|---|---:|
| Total matches | **49,484** |
| Earliest match | **November 30, 1872** |
| Latest match | **June 30, 2026** |
| Development matches through 2023 | **46,861** |
| Locked final-test matches from 2024 | **2,623** |

Expected locations:

```text
data/raw/results.csv
data/processed/cleaned_results.csv
```

---

## Project Structure

```text
fifa_worldcup_predictor/
├── data/
│   ├── raw/
│   │   └── results.csv
│   └── processed/
│       └── cleaned_results.csv
├── models/
│   ├── elo_baseline/
│   ├── poisson_goal_model/
│   │   └── v4/
│   │       └── model.joblib
│   └── team_form_model/
├── notebooks/
│   └── playerPerformance.ipynb
├── scripts/
│   ├── __init__.py
│   └── predict_poisson_match.py
├── src/
│   ├── __init__.py
│   ├── elo.py
│   ├── prepare_data.py
│   ├── prepare_form_features.py
│   ├── team_form_model.py
│   ├── train_baseline.py
│   ├── train_poisson_model.py
│   └── utils/
│       ├── __init__.py
│       └── poisson_utils.py
├── test/
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/fifa_worldcup_predictor.git
cd fifa_worldcup_predictor
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it in Git Bash on Windows:

```bash
source .venv/Scripts/activate
```

Activate it in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Main dependencies include:

```text
joblib
numpy
pandas
scipy
scikit-learn
```

---

## Prepare the Data

Place the source match data at:

```text
data/raw/results.csv
```

Run the preparation pipeline from the repository root:

```bash
python src/prepare_data.py
```

The generated model-ready dataset should be written to:

```text
data/processed/cleaned_results.csv
```

The processed file must include every feature required by the training script.

---

## Train the Model

Run:

```bash
python src/train_poisson_model.py
```

The training process:

1. Loads and validates the processed dataset.
2. Removes rows containing missing or infinite model values.
3. Performs chronological walk-forward validation.
4. Tunes the result-selection thresholds.
5. Evaluates the model on the locked 2024–2026 test period.
6. Saves the trained model package.

The current model is saved to:

```text
models/poisson_goal_model/v4/model.joblib
```

The package contains:

```text
home_model
away_model
features
class_order
alpha
half_life_years
draw_threshold
win_gap_threshold
walk_forward_metrics
final_test_metrics
```

---

## Run a Prediction

Always run prediction commands from the repository root.

### Neutral World Cup match

```bash
python -m scripts.predict_poisson_match \
  --home Spain \
  --away Argentina \
  --tournament world_cup \
  --neutral
```

### Non-neutral friendly

```bash
python -m scripts.predict_poisson_match \
  --home Spain \
  --away Argentina \
  --tournament friendly
```

### World Cup qualifier

```bash
python -m scripts.predict_poisson_match \
  --home Brazil \
  --away Uruguay \
  --tournament world_cup_qualifier
```

### Command-line arguments

| Argument | Required | Description |
|---|---|---|
| `--home` | Yes | Home-team name exactly as stored in the dataset |
| `--away` | Yes | Away-team name exactly as stored in the dataset |
| `--tournament` | Yes | Tournament category |
| `--neutral` | No | Marks the match as being played at a neutral venue |

Supported tournament values:

```text
friendly
world_cup
world_cup_qualifier
other_qualifier
other
```

Omit `--neutral` when the named home team has home-field status.

---

## Prediction Output

A successful prediction returns:

```text
Prediction
---------------------------------------------
Expected goals: Spain 1.42 - 1.18 Argentina
Most likely score: Spain 1 - 1 Argentina
Spain win: 42.10%
Draw: 28.40%
Argentina win: 29.50%
Selected result: Spain win
```

The numbers above demonstrate the output format. Actual values depend on the model version, historical dataset, venue, and tournament category.

---

## Using the Saved Model in Python

```python
from pathlib import Path

import joblib
import pandas as pd


model_path = Path(
    "models/poisson_goal_model/v4/model.joblib"
)

saved = joblib.load(model_path)

home_model = saved["home_model"]
away_model = saved["away_model"]
feature_columns = saved["features"]

# `match_features` must be generated using the same feature
# engineering logic used during training.
X = pd.DataFrame(
    [match_features],
    columns=feature_columns,
)

expected_home_goals = float(
    home_model.predict(X)[0]
)

expected_away_goals = float(
    away_model.predict(X)[0]
)
```

Do not pass only team names directly into the saved regressors. The model requires the full engineered feature row.

---

## Validation Design

This project avoids random train/test splitting because football results are time-dependent.

The evaluation process uses:

- Chronological walk-forward folds
- A locked future test period
- Recency-weighted training samples
- Goal-level regression metrics
- Result-level classification metrics
- Draw-threshold tuning using validation data only

Historical observations receive exponentially decreasing weights with an **8-year half-life**, allowing recent matches to influence the model more strongly.

---

## Common Errors

### `ModuleNotFoundError: No module named 'src'`

Run the prediction script as a module from the repository root:

```bash
python -m scripts.predict_poisson_match ...
```

Do not run:

```bash
python scripts/predict_poisson_match.py
```

### `Input X contains NaN`

One or more inference features were not generated correctly. Inspect:

```text
elo_difference
home_attack_matchup_5
away_attack_matchup_5
```

Do not hide this problem with `fillna(0)`. Training and inference must use equivalent feature logic.

### Feature names do not match those used during training

Construct the prediction DataFrame using the exact stored order:

```python
feature_columns = saved["features"]

X = pd.DataFrame(
    [match_features],
    columns=feature_columns,
)
```

### Team not found

The team name must exactly match a value in either:

```text
home_team
away_team
```

inside `cleaned_results.csv`.

---

## Limitations

- International football contains substantial randomness.
- Player injuries, lineups, tactical changes, travel, and weather are not currently modeled.
- Historical team names and country changes may require normalization.
- The current saved evaluation model is trained only through 2023.
- A likely scoreline is the single highest-probability score, not a guarantee.
- Good probability calibration matters more than accuracy alone.
- Predictions should not be interpreted as betting recommendations.

---

## Planned Improvements

- Retrain a deployment model on all available data after locked evaluation
- Save the final Elo state directly in the model package
- Use one shared feature pipeline for training and inference
- Add automated unit tests for feature parity
- Add team-name aliases and normalization
- Add calibration curves and Brier score
- Simulate complete World Cup groups and knockout brackets
- Add player availability and squad-strength features
- Expose predictions through a FastAPI service
- Build a web dashboard for interactive match prediction

---

## Reproducibility

To reproduce the reported evaluation:

```bash
python src/prepare_data.py
python src/train_poisson_model.py
```

Use the same:

- Dataset version
- Feature definitions
- Chronological split dates
- Poisson-regression alpha
- Recency half-life
- Draw and win-gap threshold search space

Model results may change when the dataset or preprocessing pipeline changes.

---

## Disclaimer

This project is intended for educational, research, and portfolio purposes. Predictions are probabilistic estimates and may be incorrect.