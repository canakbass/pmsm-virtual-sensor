"""How much of the score comes from the random row split?

Run from the repo root (needs data/measures_v2.csv):

    python -m src.check_split

The headline numbers use a random row split of a 2 Hz time series, so almost
identical neighbouring rows end up on both sides. This script scores the same
decision-tree configuration (one single-output tree per target, exactly what is
exported to C) in three ways:

* random     - the split used by src/train.py (first SAMPLE_ROWS rows)
* random/all - the same random row split over the full file
* profile    - 5-fold over the full file, whole measurement sessions
               (`profile_id`) held out

It only prints; nothing in results/ or firmware/ is overwritten.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, train_test_split

from . import config
from .models import build_sklearn_models


def _fit_score(X, Y, train, test) -> list[tuple[float, float]]:
    """(R2, MAE) per target for one single-output tree per target."""
    scores = []
    for i in range(Y.shape[1]):
        tree = build_sklearn_models()["DecisionTree"].fit(X[train], Y[train, i])
        pred = tree.predict(X[test])
        scores.append((r2_score(Y[test, i], pred), mean_absolute_error(Y[test, i], pred)))
    return scores


def _show(label: str, scores) -> None:
    (r2s, maes), (r2t, maet) = scores
    print(f"{label:<12} speed R2={r2s:.5f} MAE={maes:8.2f} rpm   "
          f"torque R2={r2t:.5f} MAE={maet:6.3f} Nm")


def main() -> None:
    df = pd.read_csv(
        config.DATASET_PATH, usecols=config.FEATURES + config.TARGETS + ["profile_id"]
    )
    X = df[config.FEATURES].to_numpy(dtype=np.float64)
    Y = df[config.TARGETS].to_numpy(dtype=np.float64)
    groups = df["profile_id"].to_numpy()

    n = min(config.SAMPLE_ROWS or len(df), len(df))
    print(f"{len(df):,} rows, {len(np.unique(groups))} profiles "
          f"({len(np.unique(groups[:n]))} of them in the first {n:,} rows)\n")

    for label, rows in (("random", n), ("random/all", len(df))):
        train, test = train_test_split(
            np.arange(rows), test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
        )
        _show(label, _fit_score(X, Y, train, test))

    folds = []
    for k, (train, test) in enumerate(GroupKFold(n_splits=5).split(X, Y, groups), 1):
        folds.append(_fit_score(X, Y, train, test))
        _show(f"profile {k}/5", folds[-1])
    _show("profile mean", np.mean(folds, axis=0))


if __name__ == "__main__":
    main()
