"""Central configuration for the PMSM virtual-sensor pipeline.

Everything that a user might reasonably want to tweak (paths, feature names,
sample size, split ratio) lives here so the rest of the code stays declarative.
"""
from __future__ import annotations

from pathlib import Path

# --- Repository layout -------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIRMWARE_DIR = ROOT / "firmware" / "esp32_virtual_sensor"

DATASET_PATH = DATA_DIR / "measures_v2.csv"

# --- Problem definition ------------------------------------------------------
# Inputs: the electrical signals an inverter already measures (d/q frame).
FEATURES = ["i_d", "i_q", "u_d", "u_q"]
# Outputs: the mechanical quantities we want to estimate without a sensor.
TARGETS = ["motor_speed", "torque"]

# --- Training settings -------------------------------------------------------
# The raw file has ~1.3M rows. A 200k sample is plenty to learn the mapping and
# keeps the whole pipeline runnable on a laptop in a couple of minutes.
SAMPLE_ROWS = 200_000
TEST_SIZE = 0.2
RANDOM_STATE = 42

# How many consecutive test samples to draw in the tracking plot.
PLOT_WINDOW = 150

# --- Deployment budget -------------------------------------------------------
# A classic ESP32 has 4 MB of flash, but the default app partition is ~1.3 MB
# and must also hold the firmware itself. We give the two transpiled model
# headers (speed + torque) a conservative combined budget. This is used to flag
# which models would even fit on the device in the comparison table.
FLASH_BUDGET_KB = 1024

# --- Hyperparameter tuning (Optuna) -----------------------------------------
# Tuning runs on a smaller slice for speed; the winning params are then used by
# the full pipeline. Tuned params are cached in results/tuned_params.json and
# auto-loaded by src/models.py when present.
TUNE_SAMPLE_ROWS = 60_000
TUNE_TRIALS = {"DecisionTree": 60, "RandomForest": 25, "GradientBoosting": 15}
TUNED_PARAMS_PATH = RESULTS_DIR / "tuned_params.json"
# Hard safety minimum on the *worst* target's R². The deploy tree is picked at
# the Pareto knee (best accuracy-per-KB); this floor only stops the knee from
# ever landing on a tree that is too coarse on torque.
TUNE_R2_FLOOR = 0.999

# --- Chosen production model -------------------------------------------------
# The model that is actually transpiled to C and flashed onto the ESP32.
# A single decision tree is the sweet spot here: ~100% R² on both targets, the
# smallest footprint of the tree models (48 KB of C source, ~10 KB compiled for
# the ESP32), and the lowest latency of them (pure if/else, no ensemble averaging at runtime).
DEPLOY_MODEL = "DecisionTree"


def ensure_dirs() -> None:
    """Create the output directories if they do not exist yet."""
    for d in (MODELS_DIR, RESULTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
