"""Dataset loading and train/test splitting."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


@dataclass
class Dataset:
    """A ready-to-use train/test split with named arrays."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    target_names: list[str]

    @property
    def n_train(self) -> int:
        return len(self.X_train)

    @property
    def n_test(self) -> int:
        return len(self.X_test)


def load_dataset(
    path=config.DATASET_PATH,
    sample_rows: int | None = config.SAMPLE_ROWS,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> Dataset:
    """Load the PMSM CSV and return a deterministic train/test split.

    The split is a random split over *rows* of a 2 Hz time series, so
    neighbouring, nearly identical rows land on both sides and the scores are
    optimistic for unseen sessions. `python -m src.check_split` measures the
    difference against holding out whole `profile_id` sessions.

    Only the four electrical features and two mechanical targets are kept; the
    temperature channels are intentionally dropped because the inverter cannot
    measure them in the field.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'.\n"
            "Download 'measures_v2.csv' from Kaggle and place it in data/. "
            "See data/README.md for details."
        )

    usecols = config.FEATURES + config.TARGETS
    df = pd.read_csv(path, usecols=usecols, nrows=sample_rows)

    X = df[config.FEATURES].to_numpy(dtype=np.float64)
    y = df[config.TARGETS].to_numpy(dtype=np.float64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return Dataset(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=list(config.FEATURES),
        target_names=list(config.TARGETS),
    )


def load_time_segment(
    path=config.DATASET_PATH, start: int = 168_600, length: int = 600
) -> tuple:
    """Return a *contiguous, time-ordered* (X, y) slice for the tracking plot.

    train_test_split shuffles, which makes a time-series plot look like noise.
    For the visual demo we instead read an unshuffled window straight from the
    file so speed/torque vary smoothly like a real driving cycle.
    """
    usecols = config.FEATURES + config.TARGETS
    df = pd.read_csv(path, usecols=usecols, skiprows=range(1, start + 1), nrows=length)
    X = df[config.FEATURES].to_numpy(dtype=np.float64)
    y = df[config.TARGETS].to_numpy(dtype=np.float64)
    return X, y
