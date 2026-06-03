"""Optuna hyperparameter tuning for the virtual-sensor models.

Run from the repo root:

    python -m src.tune

What it does:

* **DecisionTree** (the model we deploy) is tuned with a *multi-objective*
  study: maximise mean R2 **and** minimise the transpiled C size. From the
  Pareto front we keep the smallest model that still clears `TUNE_R2_FLOOR` —
  i.e. the leanest tree that is still essentially perfect.
* **RandomForest** and **GradientBoosting** get single-objective R2 studies so
  the comparison table can show "default vs tuned".

The winning parameters are written to `results/tuned_params.json`, which
`src/models.py` loads automatically, so a subsequent `python -m src.train`
rebuilds every artefact (table, plots, C headers) with the tuned models.
"""
from __future__ import annotations

import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

import m2cgen as m2c

from . import config
from .data import load_dataset

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")


def _mean_r2(y_true, y_pred) -> float:
    return float(np.mean([r2_score(y_true[:, i], y_pred[:, i]) for i in range(y_true.shape[1])]))


def _min_r2(y_true, y_pred) -> float:
    """Worst-target R² — protects torque from being masked by an easy speed."""
    return float(min(r2_score(y_true[:, i], y_pred[:, i]) for i in range(y_true.shape[1])))


def _tree_c_kb(params, Xtr, ytr) -> float:
    """Transpile a per-target decision tree to C and return combined KB."""
    total = 0
    for i in range(ytr.shape[1]):
        t = DecisionTreeRegressor(random_state=config.RANDOM_STATE, **params)
        t.fit(Xtr, ytr[:, i])
        total += len(m2c.export_to_c(t).encode("utf-8"))
    return total / 1024


# ---------------------------------------------------------------------------
# Decision tree — multi-objective (accuracy vs footprint)
# ---------------------------------------------------------------------------
def tune_decision_tree(Xtr, ytr, Xva, yva):
    def objective(trial):
        params = {
            "max_depth": trial.suggest_int("max_depth", 4, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 50),
        }
        model = DecisionTreeRegressor(random_state=config.RANDOM_STATE, **params)
        model.fit(Xtr, ytr)
        r2 = _min_r2(yva, model.predict(Xva))  # worst-target R²
        c_kb = _tree_c_kb(params, Xtr, ytr)
        return r2, c_kb

    study = optuna.create_study(
        directions=["maximize", "minimize"],
        sampler=optuna.samplers.TPESampler(seed=config.RANDOM_STATE),
    )
    study.optimize(objective, n_trials=config.TUNE_TRIALS["DecisionTree"])
    return study, _pick_knee(study.best_trials)


def _pick_knee(pareto):
    """Choose the knee of the (C size, R²) Pareto front.

    Accuracy saturates, so a strict R² floor either over-shrinks or over-grows
    the tree. Instead we take the elbow — the front point furthest above the
    chord joining its extremes, i.e. the best accuracy-per-kilobyte trade-off.
    `TUNE_R2_FLOOR` acts only as a hard safety minimum on the worst target.
    """
    pts = sorted(pareto, key=lambda t: t.values[1])  # by C size
    if len(pts) <= 2:
        return max(pts, key=lambda t: t.values[0])

    c = np.array([t.values[1] for t in pts])
    r = np.array([t.values[0] for t in pts])
    c_n = (c - c.min()) / (np.ptp(c) + 1e-12)
    r_n = (r - r.min()) / (np.ptp(r) + 1e-12)
    # Perpendicular distance from the chord (first->last) to each point.
    x0, y0, x1, y1 = c_n[0], r_n[0], c_n[-1], r_n[-1]
    denom = np.hypot(x1 - x0, y1 - y0) + 1e-12
    dist = np.abs((y1 - y0) * c_n - (x1 - x0) * r_n + x1 * y0 - y1 * x0) / denom
    knee = pts[int(dist.argmax())]

    # Safety: never ship a tree below the hard worst-target minimum.
    if knee.values[0] < config.TUNE_R2_FLOOR:
        decent = [t for t in pts if t.values[0] >= config.TUNE_R2_FLOOR]
        if decent:
            knee = min(decent, key=lambda t: t.values[1])
    return knee


# ---------------------------------------------------------------------------
# Forest / boosting — single-objective R2
# ---------------------------------------------------------------------------
def tune_random_forest(Xtr, ytr, Xva, yva):
    def objective(trial):
        model = RandomForestRegressor(
            n_estimators=trial.suggest_int("n_estimators", 10, 60),
            max_depth=trial.suggest_int("max_depth", 4, 16),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
            max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 1.0]),
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        )
        model.fit(Xtr, ytr)
        return _mean_r2(yva, model.predict(Xva))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=config.RANDOM_STATE),
    )
    study.optimize(objective, n_trials=config.TUNE_TRIALS["RandomForest"])
    return study


def tune_gradient_boosting(Xtr, ytr, Xva, yva):
    def objective(trial):
        base = GradientBoostingRegressor(
            n_estimators=trial.suggest_int("n_estimators", 30, 150),
            max_depth=trial.suggest_int("max_depth", 2, 5),
            learning_rate=trial.suggest_float("learning_rate", 0.03, 0.3, log=True),
            subsample=trial.suggest_float("subsample", 0.7, 1.0),
            random_state=config.RANDOM_STATE,
        )
        # One estimator per target (GB is single-output).
        preds = np.column_stack([
            base.fit(Xtr, ytr[:, i]).predict(Xva) for i in range(ytr.shape[1])
        ])
        return _mean_r2(yva, preds)

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=config.RANDOM_STATE),
    )
    study.optimize(objective, n_trials=config.TUNE_TRIALS["GradientBoosting"])
    return study


def _plot_pareto(study, chosen, out_path):
    r2 = [t.values[0] * 100 for t in study.trials if t.values]
    kb = [t.values[1] for t in study.trials if t.values]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(kb, r2, c="lightgray", s=40, label="trials")
    pr = [(t.values[1], t.values[0] * 100) for t in study.best_trials]
    pr.sort()
    ax.plot([p[0] for p in pr], [p[1] for p in pr], "o-", color="teal", label="Pareto front")
    ax.scatter([chosen.values[1]], [chosen.values[0] * 100], color="red", s=160,
               marker="*", zorder=5, label="chosen")
    ax.set_xlabel("Transpiled C size (KB)")
    ax.set_ylabel("Validation worst-target R2  (%)")
    ax.set_title("DecisionTree tuning — accuracy vs footprint (Optuna)")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run():
    config.ensure_dirs()
    tuned = {}

    # The decision tree is the model we actually ship, so it is tuned on the
    # FULL dataset — a shallow tree can look perfect on a small slice yet
    # underfit (especially torque) on the complete data.
    print(f"-> DecisionTree on full {config.SAMPLE_ROWS:,} rows "
          f"(multi-objective: R2 vs C size)")
    ds_full = load_dataset(sample_rows=config.SAMPLE_ROWS)
    Xtr, Xva, ytr, yva = train_test_split(
        ds_full.X_train, ds_full.y_train, test_size=0.25, random_state=config.RANDOM_STATE
    )
    dt_study, dt_chosen = tune_decision_tree(Xtr, ytr, Xva, yva)
    tuned["DecisionTree"] = dt_chosen.params
    print(f"   chosen: R2={dt_chosen.values[0]*100:.4f}%  C={dt_chosen.values[1]:.0f}KB  "
          f"params={dt_chosen.params}")
    _plot_pareto(dt_study, dt_chosen, config.RESULTS_DIR / "tuning_decisiontree_pareto.png")

    # The ensembles are only here to enrich the comparison table; a smaller
    # slice is enough to tune them and keeps the run fast.
    print(f"\nTuning ensembles on a {config.TUNE_SAMPLE_ROWS:,}-row slice ...")
    ds = load_dataset(sample_rows=config.TUNE_SAMPLE_ROWS)
    Xtr, Xva, ytr, yva = train_test_split(
        ds.X_train, ds.y_train, test_size=0.25, random_state=config.RANDOM_STATE
    )

    print("-> RandomForest (R2)")
    rf_study = tune_random_forest(Xtr, ytr, Xva, yva)
    tuned["RandomForest"] = rf_study.best_params
    print(f"   best R2={rf_study.best_value*100:.4f}%  params={rf_study.best_params}")

    print("-> GradientBoosting (R2)")
    gb_study = tune_gradient_boosting(Xtr, ytr, Xva, yva)
    tuned["GradientBoosting"] = gb_study.best_params
    print(f"   best R2={gb_study.best_value*100:.4f}%  params={gb_study.best_params}")

    payload = {
        "tune_sample_rows": config.TUNE_SAMPLE_ROWS,
        "r2_floor": config.TUNE_R2_FLOOR,
        "params": tuned,
        "validation_r2": {
            "DecisionTree": dt_chosen.values[0],
            "RandomForest": rf_study.best_value,
            "GradientBoosting": gb_study.best_value,
        },
    }
    config.TUNED_PARAMS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved tuned params -> {config.TUNED_PARAMS_PATH.name}")
    print("Now run  python -m src.train  to rebuild the table/plots/headers with tuned models.")


if __name__ == "__main__":
    run()
