"""Model zoo for the virtual sensor.

Every model exposes the same minimal interface (`fit`, `predict`) so the
training loop can treat them uniformly:

* Five classical estimators from scikit-learn (linear baseline + four tree
  families). All are wrapped so they produce both targets at once.
* One small 1D-CNN implemented in PyTorch as a deep-learning reference point.

The tree models are the ones that can be transpiled to dependency-free C and
flashed onto the ESP32; the CNN is included to show what we trade away by
choosing a microcontroller-friendly model.
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.tree import DecisionTreeRegressor

from . import config

# Models that can be exported to pure C with m2cgen (no runtime libraries).
C_EXPORTABLE = {"Linear", "DecisionTree", "RandomForest", "ExtraTrees", "GradientBoosting"}


def _load_tuned() -> dict:
    """Load Optuna-tuned hyperparameters if `python -m src.tune` has run."""
    if config.TUNED_PARAMS_PATH.exists():
        try:
            return json.loads(config.TUNED_PARAMS_PATH.read_text(encoding="utf-8")).get("params", {})
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def build_sklearn_models() -> dict:
    """Return a fresh dict of name -> untrained multi-output estimator.

    Hyper-parameters are deliberately kept modest: the target is a 240 MHz
    microcontroller with a few hundred KB of RAM, not a server.
    """
    rs = config.RANDOM_STATE
    tuned = _load_tuned()

    # Sensible defaults; overridden by Optuna results when available.
    dt = {"max_depth": 10}
    rf = {"n_estimators": 30, "max_depth": 12}
    gb = {"n_estimators": 60, "max_depth": 4, "learning_rate": 0.15}
    dt.update(tuned.get("DecisionTree", {}))
    rf.update(tuned.get("RandomForest", {}))
    gb.update(tuned.get("GradientBoosting", {}))

    return {
        # Naive linear baseline — shows how far a trivial model gets us.
        "Linear": LinearRegression(),
        # Single tree — our production choice. Shallow/pruned enough that the
        # transpiled C stays compact while still reaching ~100% R².
        "DecisionTree": DecisionTreeRegressor(random_state=rs, **dt),
        # Bagged trees — strong accuracy, natively multi-output.
        "RandomForest": RandomForestRegressor(n_jobs=-1, random_state=rs, **rf),
        # Extremely randomised trees — often as good as RF, cheaper to fit.
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=30, max_depth=12, n_jobs=-1, random_state=rs
        ),
        # Boosted trees — best accuracy/size trade-off in our experiments.
        # GradientBoosting is single-output, so wrap it for the two targets.
        "GradientBoosting": MultiOutputRegressor(
            GradientBoostingRegressor(random_state=rs, **gb)
        ),
    }


# ---------------------------------------------------------------------------
# 1D-CNN deep-learning reference (PyTorch)
# ---------------------------------------------------------------------------
class PMSMCNN:
    """A compact 1D-CNN with a scikit-learn-style fit/predict interface.

    The four electrical features are treated as a length-1 sequence of 4
    channels. Inputs and targets are standardised internally because, unlike
    the tree models, gradient descent is sensitive to feature scale.
    """

    def __init__(self, epochs: int = 12, batch_size: int = 512, lr: float = 1e-2):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self._net = None
        self._x_mean = self._x_std = None
        self._y_mean = self._y_std = None

    def _build_net(self):
        import torch.nn as nn

        return nn.Sequential(
            nn.Conv1d(4, 16, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 2),
        )

    def fit(self, X, y):
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(config.RANDOM_STATE)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)

        # Standardise (store stats for inference).
        self._x_mean, self._x_std = X.mean(0), X.std(0) + 1e-8
        self._y_mean, self._y_std = y.mean(0), y.std(0) + 1e-8
        Xs = (X - self._x_mean) / self._x_std
        ys = (y - self._y_mean) / self._y_std

        xt = torch.tensor(Xs).unsqueeze(2)  # [N, 4, 1]
        yt = torch.tensor(ys)
        loader = DataLoader(
            TensorDataset(xt, yt), batch_size=self.batch_size, shuffle=True
        )

        self._net = self._build_net()
        opt = torch.optim.Adam(self._net.parameters(), lr=self.lr)
        loss_fn = torch.nn.MSELoss()

        self._net.train()
        for _ in range(self.epochs):
            for bx, by in loader:
                opt.zero_grad()
                loss = loss_fn(self._net(bx), by)
                loss.backward()
                opt.step()
        return self

    def predict(self, X):
        import torch

        X = np.asarray(X, dtype=np.float32)
        Xs = (X - self._x_mean) / self._x_std
        xt = torch.tensor(Xs).unsqueeze(2)
        self._net.eval()
        with torch.no_grad():
            out = self._net(xt).numpy()
        return out * self._y_std + self._y_mean  # de-standardise

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self._net.parameters())


def build_cnn() -> PMSMCNN:
    return PMSMCNN()
