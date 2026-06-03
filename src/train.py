"""End-to-end training & benchmarking entry point.

Run from the repo root:

    python -m src.train

It trains every model, benchmarks them, writes the comparison table and all
figures to results/, then transpiles the best microcontroller-friendly model to
C in firmware/esp32_virtual_sensor/.
"""
from __future__ import annotations

import json
import time

import joblib
import pandas as pd

from . import config, plots
from .data import load_dataset, load_time_segment
from .evaluate import measure_latency, regression_metrics
from .export_c import c_size_kb, transpile_model, write_headers
from .export_cnn import export_cnn_to_c
from .models import C_EXPORTABLE, build_cnn, build_sklearn_models


def _model_size_bytes(name, model) -> int:
    """Rough on-disk footprint of a fitted model (proxy for flash/RAM cost)."""
    import io

    if name == "1D-CNN":
        return model.n_parameters() * 4  # float32 weights
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return buf.getbuffer().nbytes


def run() -> pd.DataFrame:
    config.ensure_dirs()

    print("Loading dataset ...")
    ds = load_dataset()
    print(f"  train={ds.n_train:,}  test={ds.n_test:,}  "
          f"features={ds.feature_names}  targets={ds.target_names}\n")

    models = build_sklearn_models()
    models["1D-CNN"] = build_cnn()

    rows = []
    fitted = {}
    headers_cache = {}
    for name, model in models.items():
        print(f"Training {name} ...", end=" ", flush=True)
        t0 = time.perf_counter()
        model.fit(ds.X_train, ds.y_train)
        fit_s = time.perf_counter() - t0

        y_pred = model.predict(ds.X_test)
        m = regression_metrics(ds.y_test, y_pred, ds.target_names)
        latency = measure_latency(model, ds.X_test[:2000])
        size = _model_size_bytes(name, model)
        fitted[name] = (model, y_pred)

        # Measure the real on-device flash footprint by actually transpiling
        # the model to C. Trees/linear go through m2cgen (pure if/else); the CNN
        # is exported as a baked-weight MLP header (no TFLite runtime needed).
        c_kb = float("nan")
        method = "-"
        if name == "1D-CNN":
            cnn_header = export_cnn_to_c(model, ds.target_names)
            headers_cache[name] = {"cnn": cnn_header}
            c_kb = len(cnn_header.encode("utf-8")) / 1024
            method = "baked weights"
        elif name in C_EXPORTABLE:
            try:
                headers = transpile_model(model, ds)
                headers_cache[name] = headers
                c_kb = c_size_kb(headers)
                method = "m2cgen if/else"
            except NotImplementedError:
                # m2cgen cannot transpile this estimator (e.g. GradientBoosting
                # in newer sklearn) — keep it in the table for accuracy, but it
                # is not directly deployable through this path.
                method = "m2cgen n/a"

        rows.append(
            {
                "model": name,
                "r2_speed": m["motor_speed"]["r2"],
                "r2_torque": m["torque"]["r2"],
                "r2_mean": m["r2_mean"],
                "mae_speed": m["motor_speed"]["mae"],
                "mae_torque": m["torque"]["mae"],
                "latency_us": latency,
                "size_kb": size / 1024,
                "c_size_kb": c_kb,
                "export_method": method,
                "fit_s": fit_s,
                "deployable": c_kb == c_kb,  # not NaN -> we can emit C for it
                "fits_flash": (c_kb == c_kb) and c_kb <= config.FLASH_BUDGET_KB,
            }
        )
        extra = f", C={c_kb:.0f}KB" if c_kb == c_kb else ""
        print(f"done  (R²={m['r2_mean']*100:.2f}%, {latency:.1f} µs/sample, {fit_s:.1f}s{extra})")

    df = pd.DataFrame(rows).sort_values("r2_mean", ascending=False).reset_index(drop=True)

    # --- The model we actually ship ------------------------------------------
    # Accuracy saturates near 100% for every tree model, so the deciding factor
    # is the on-device footprint. The decision is made once, explicitly, in
    # config.DEPLOY_MODEL: a single decision tree — ~100% R² on both targets at
    # the smallest footprint and lowest latency of every candidate. The table
    # below documents why that choice holds up against the alternatives.
    best_name = config.DEPLOY_MODEL
    if best_name not in fitted:
        raise RuntimeError(f"DEPLOY_MODEL '{best_name}' is not in the model zoo.")
    best_model, best_pred = fitted[best_name]
    best_row = df[df["model"] == best_name].iloc[0]
    print(
        f"\n>>> Deploying: {best_name}  "
        f"(mean R² = {best_row['r2_mean']*100:.2f}%, "
        f"flash = {best_row['c_size_kb']:.0f} KB of {config.FLASH_BUDGET_KB} KB budget)"
    )
    too_big = df[(df["deployable"]) & (~df["fits_flash"])]["model"].tolist()
    if too_big:
        print(f"    (for reference, too big for flash: {', '.join(too_big)})")

    # --- Persist artefacts ---------------------------------------------------
    df.to_csv(config.RESULTS_DIR / "model_comparison.csv", index=False)
    (config.RESULTS_DIR / "metrics.json").write_text(
        json.dumps(
            {
                "best_model": best_name,
                "n_train": ds.n_train,
                "n_test": ds.n_test,
                "models": df.to_dict(orient="records"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    joblib.dump(best_model, config.MODELS_DIR / "best_model.pkl")

    # --- Figures -------------------------------------------------------------
    print("Rendering figures ...")
    # Tracking plot uses a contiguous, time-ordered window so the curves read
    # like a real driving cycle instead of shuffled noise.
    Xt, yt = load_time_segment()
    yt_pred = best_model.predict(Xt)
    plots.plot_tracking(yt, yt_pred, ds.target_names,
                        config.RESULTS_DIR / "tracking.png", window=len(yt))
    plots.plot_scatter_pred(ds.y_test, best_pred, ds.target_names,
                           config.RESULTS_DIR / "scatter.png")
    plots.plot_accuracy_comparison(df, config.RESULTS_DIR / "accuracy_comparison.png")
    plots.plot_accuracy_vs_size(df, config.RESULTS_DIR / "accuracy_vs_cost.png")

    # --- C export ------------------------------------------------------------
    # Ship the chosen tree model AND the 1D-CNN so the firmware can run both
    # side by side for an honest on-device comparison.
    print("Exporting models to C for the ESP32 ...")
    sizes = write_headers(headers_cache[best_name])
    for tgt, sz in sizes.items():
        print(f"  [{best_name}] {tgt}: {sz/1024:.1f} KB of C source")
    if "1D-CNN" in headers_cache:
        cnn_path = config.FIRMWARE_DIR / "model_cnn.h"
        cnn_path.write_text(headers_cache["1D-CNN"]["cnn"], encoding="utf-8")
        print(f"  [1D-CNN] both targets: {cnn_path.stat().st_size/1024:.1f} KB of C source")

    print("\nAll artefacts written to results/ and firmware/.")
    _print_table(df)
    return df


def _print_table(df: pd.DataFrame) -> None:
    print("\n============================= MODEL COMPARISON =============================")
    header = (f"{'Model':<16}{'R²speed':>9}{'R²torque':>10}{'MAEspd':>9}"
              f"{'µs/smp':>9}{'flashKB':>9}{'export':>16}{'fits?':>7}")
    print(header)
    print("-" * len(header))
    for _, r in df.iterrows():
        c_kb = "-" if r["c_size_kb"] != r["c_size_kb"] else f"{r['c_size_kb']:.0f}"  # NaN check
        if not r["deployable"]:
            fits = "n/a"
        else:
            fits = "yes" if r["fits_flash"] else "NO"
        print(
            f"{r['model']:<16}{r['r2_speed']*100:>8.2f}%{r['r2_torque']*100:>9.2f}%"
            f"{r['mae_speed']:>9.1f}{r['latency_us']:>9.1f}{c_kb:>9}"
            f"{r['export_method']:>16}{fits:>7}"
        )
    print("=" * len(header))


if __name__ == "__main__":
    run()
