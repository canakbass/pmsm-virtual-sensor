"""Figure generation for the README and reports."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless, file-only backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

plt.rcParams.update({"figure.dpi": 120, "font.size": 11, "axes.grid": True})


def plot_tracking(y_true, y_pred, target_names, out_path: Path, window=config.PLOT_WINDOW):
    """Real-vs-predicted time-series for speed and torque (the money shot)."""
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    units = {"motor_speed": "Speed (rpm)", "torque": "Torque (Nm)"}
    colors = ["darkorange", "dodgerblue"]

    for ax, i, name, color in zip(axes, range(len(target_names)), target_names, colors):
        ax.plot(y_true[:window, i], color="black", lw=2, label="Test-bench sensor")
        ax.plot(
            y_pred[:window, i], color=color, lw=2, ls="--", label="Virtual sensor (ML)"
        )
        ax.set_ylabel(units.get(name, name))
        ax.set_title(f"{name} — real vs. predicted")
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("Sample (2 Hz, contiguous window)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_accuracy_comparison(df: pd.DataFrame, out_path: Path):
    """Grouped bar chart of speed/torque R2 across all models."""
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(df))
    w = 0.38
    ax.bar(x - w / 2, df["r2_speed"] * 100, w, label="Speed R²", color="darkorange")
    ax.bar(x + w / 2, df["r2_torque"] * 100, w, label="Torque R²", color="dodgerblue")
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"], rotation=20, ha="right")
    ax.set_ylabel("R²  (%)")
    ax.set_ylim(min(80, df[["r2_speed", "r2_torque"]].min().min() * 100 - 2), 100.5)
    ax.set_title("Model accuracy comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_accuracy_vs_size(df: pd.DataFrame, out_path: Path):
    """Scatter of mean R2 against (log) latency — the deployment trade-off."""
    fig, ax = plt.subplots(figsize=(10, 6))
    for _, row in df.iterrows():
        ax.scatter(row["latency_us"], row["r2_mean"] * 100, s=90)
        ax.annotate(
            row["model"],
            (row["latency_us"], row["r2_mean"] * 100),
            textcoords="offset points",
            xytext=(8, 4),
        )
    ax.set_xscale("log")
    ax.set_xlabel("Inference latency per sample (µs, host, log scale)")
    ax.set_ylabel("Mean R²  (%)")
    ax.set_title("Accuracy vs. inference cost")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_scatter_pred(y_true, y_pred, target_names, out_path: Path, sample=4000):
    """Predicted-vs-true scatter with the ideal y=x line."""
    fig, axes = plt.subplots(1, len(target_names), figsize=(12, 5.5))
    idx = np.random.default_rng(0).choice(len(y_true), size=min(sample, len(y_true)), replace=False)
    for ax, i, name in zip(axes, range(len(target_names)), target_names):
        yt, yp = y_true[idx, i], y_pred[idx, i]
        ax.scatter(yt, yp, s=5, alpha=0.3, color="teal")
        lo, hi = yt.min(), yt.max()
        ax.plot([lo, hi], [lo, hi], "r--", lw=1.5, label="ideal")
        ax.set_xlabel(f"True {name}")
        ax.set_ylabel(f"Predicted {name}")
        ax.set_title(name)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
