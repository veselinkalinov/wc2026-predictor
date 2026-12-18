"""Run a fixed chronological benchmark separate from the serving-model search."""
from hashlib import sha256
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LABELS = ["A", "D", "H"]
FEATURES = ["elo_diff", "form_diff", "home_goal_diff_avg", "away_goal_diff_avg", "is_neutral"]
SNAPSHOT = Path("data/features/feature_matrix.csv")
FIRST_TEST_YEAR = 2022
LAST_TEST_YEAR = 2025


def metrics(labels, probabilities):
    targets = np.column_stack([labels == label for label in LABELS])
    return log_loss(labels, probabilities, labels=LABELS), np.mean((targets - probabilities) ** 2)


def main():
    print(f"Snapshot SHA-256: {sha256(SNAPSHOT.read_bytes()).hexdigest()}")
    print(f"Python {platform.python_version()}, scikit-learn {sklearn.__version__}, pandas {pd.__version__}")
    frame = pd.read_csv(SNAPSHOT, usecols=["date", "result", *FEATURES])
    frame["date"] = pd.to_datetime(frame["date"], format="mixed")
    print("| Evaluation year | Training rows | Evaluation rows | Elo log loss | Linear log loss | Elo Brier | Linear Brier |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for year in range(FIRST_TEST_YEAR, LAST_TEST_YEAR + 1):
        start = pd.Timestamp(year, 1, 1)
        end = pd.Timestamp(year + 1, 1, 1)
        earlier = frame[frame.date < start]
        later = frame[(frame.date >= start) & (frame.date < end)]
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
        model.fit(earlier[FEATURES], earlier.result)

        draw_rate = earlier.result.eq("D").mean()
        home_elo_expectation = 1 / (1 + 10 ** (-later.elo_diff.to_numpy() / 400))
        elo = np.column_stack([
            (1 - draw_rate) * (1 - home_elo_expectation),
            np.full(len(later), draw_rate),
            (1 - draw_rate) * home_elo_expectation,
        ])
        elo_loss, elo_brier = metrics(later.result.to_numpy(), elo)
        linear_loss, linear_brier = metrics(later.result.to_numpy(), model.predict_proba(later[FEATURES]))
        print(f"| {year} | {len(earlier)} | {len(later)} | {elo_loss:.4f} | {linear_loss:.4f} | {elo_brier:.4f} | {linear_brier:.4f} |")


if __name__ == "__main__":
    main()
