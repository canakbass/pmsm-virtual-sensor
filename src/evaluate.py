"""Metrics, latency and footprint helpers."""
from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, target_names) -> dict:
    """Per-target R2, MAE and RMSE plus the macro-averaged R2."""
    metrics = {}
    r2s = []
    for i, name in enumerate(target_names):
        yt, yp = y_true[:, i], y_pred[:, i]
        r2 = r2_score(yt, yp)
        mae = mean_absolute_error(yt, yp)
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        metrics[name] = {"r2": r2, "mae": mae, "rmse": rmse}
        r2s.append(r2)
    metrics["r2_mean"] = float(np.mean(r2s))
    return metrics


def measure_latency(model, X_sample: np.ndarray, repeats: int = 5) -> float:
    """Median per-sample inference time in microseconds (host CPU).

    This is a *relative* indicator for comparing models; absolute numbers on
    the ESP32 differ, but the ranking between models is what matters here.
    """
    n = len(X_sample)
    timings = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict(X_sample)
        timings.append((time.perf_counter() - t0) / n)
    return float(np.median(timings) * 1e6)  # us / sample
