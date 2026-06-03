<h1 align="center">PMSM Virtual Sensor 🌀⚡</h1>

<p align="center">
  <b>Estimate a motor's speed &amp; torque from its electrical signals — no encoder, no torque transducer.</b><br>
  A TinyML pipeline that trains, benchmarks and ships a model to an ESP32.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.9%2B-blue" alt="python">
  <img src="https://img.shields.io/badge/scikit--learn-1.3%2B-orange" alt="sklearn">
  <img src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c" alt="pytorch">
  <img src="https://img.shields.io/badge/target-ESP32-000000" alt="esp32">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="license">
</p>

---

## What is this?

A permanent-magnet synchronous motor (**PMSM**) drive already measures four
electrical quantities every control cycle — the d/q-axis currents and voltages
`{i_d, i_q, u_d, u_q}`. The mechanical quantities you usually care about,
**rotor speed** and **shaft torque**, normally require a physical encoder and a
torque transducer.

This project trains a machine-learning model that maps the cheap electrical
signals to the expensive mechanical ones, then compiles it down to a few hundred
KB of dependency-free C so it runs on a **$5 ESP32**. The encoder and torque
sensor become *virtual*.

```
{i_d, i_q, u_d, u_q}  ──►  [ model on ESP32 ]  ──►  { speed (rpm), torque (Nm) }
```

## Headline results

A single **decision tree** reaches ~100% R² on both targets and fits the
microcontroller with room to spare:

| Target | R²        | Mean abs. error |
|--------|-----------|-----------------|
| Speed  | **99.997 %** | 0.29 rpm     |
| Torque | **99.990 %** | 0.10 Nm      |

<p align="center">
  <img src="results/tracking.png" width="850" alt="real vs predicted tracking"><br>
  <em>Virtual sensor (dashed) tracking the test-bench sensors (black) through a
  6000→100 rpm speed drop and a 0→103 Nm torque step.</em>
</p>

## Why a decision tree? (the model bake-off)

Six models were trained and benchmarked head to head. The interesting finding:
**accuracy saturates** — every tree model is essentially perfect — so the real
decision is about **on-device cost**, not R².

| Model | R² speed | R² torque | MAE speed | Latency¹ | Flash (C) | Export | Fits ESP32? |
|-------|:--------:|:---------:|:---------:|:--------:|:---------:|--------|:-----------:|
| **DecisionTree** ⭐ | 99.997 % | 99.990 % | 0.29 rpm | **0.08 µs** | 208 KB | m2cgen `if/else` | ✅ |
| 1D-CNN | 99.992 % | 99.989 % | 7.06 rpm | 0.43 µs | **19 KB** | baked weights | ✅ |
| GradientBoosting | 99.994 % | 99.997 % | 2.08 rpm | 1.86 µs | — | not supported² | — |
| RandomForest | 99.996 % | 99.997 % | 0.32 rpm | 9.92 µs | 16.9 MB | m2cgen `if/else` | ❌ too big |
| ExtraTrees | 99.999 % | 99.998 % | 0.68 rpm | 7.88 µs | 14.0 MB | m2cgen `if/else` | ❌ too big |
| Linear (baseline) | 96.20 % | 99.71 % | 274 rpm | 0.03 µs | 1 KB | m2cgen `if/else` | ✅ |

<sub>¹ Median host inference time per sample — a *relative* indicator, not the
ESP32 figure. ² m2cgen 0.10 cannot transpile `GradientBoostingRegressor`.</sub>

<p align="center">
  <img src="results/accuracy_vs_cost.png" width="720" alt="accuracy vs cost"><br>
  <em>Top-left is best. The decision tree gives near-perfect accuracy at the
  lowest cost; the random forests are just as accurate but produce 14–17 MB of C
  that will never fit the flash.</em>
</p>

**Verdict:** the random forests are accurate but too large to flash, gradient
boosting can't be transpiled by m2cgen, and the linear baseline is too coarse on
speed. The decision tree wins on every axis that matters for deployment, so it is
the production model. The 1D-CNN is exported too (as a baked-weight MLP, no
TensorFlow Lite Micro) and flashed alongside it for an honest on-device comparison.

## How it works end to end

```
data/measures_v2.csv ─► src/data.py ─► src/models.py ─► src/train.py
                                                            │
        ┌───────────────────────────────────────────────────┤
        ▼                         ▼                          ▼
 results/ (plots,         models/best_model.pkl     firmware/.../*.h
 metrics, comparison)                                (C for the ESP32)
                                                            │
                                                            ▼
                                          esp32_virtual_sensor.ino  ──► flash
```

## Quick start

```bash
# 1. install
pip install -r requirements.txt

# 2. get the dataset (see data/README.md) and drop it in data/measures_v2.csv

# 3. train every model, benchmark, render plots, export the winner to C
python -m src.train

# 4. (optional) prove the exported CNN C matches the trained network
python -m src.verify
```

`python -m src.train` writes:

- `results/` — `model_comparison.csv`, `metrics.json` and all figures
- `models/best_model.pkl` — the fitted decision tree
- `firmware/esp32_virtual_sensor/` — `model_speed.h`, `model_torque.h`, `model_cnn.h`

Then open [`firmware/esp32_virtual_sensor/`](firmware/esp32_virtual_sensor/) in
the Arduino IDE / PlatformIO and flash it. Expected serial output is in
[`example_serial_output.txt`](firmware/esp32_virtual_sensor/example_serial_output.txt).

## Repository layout

```
.
├── src/                     # ML pipeline (modular, importable)
│   ├── config.py            #   paths, features/targets, deploy choice
│   ├── data.py              #   dataset loading + time-ordered window
│   ├── models.py            #   model zoo (5 sklearn + 1D-CNN)
│   ├── evaluate.py          #   metrics + latency
│   ├── export_c.py          #   trees  -> C via m2cgen
│   ├── export_cnn.py        #   1D-CNN -> C with baked weights
│   ├── plots.py             #   figures
│   ├── train.py             #   end-to-end entry point
│   └── verify.py            #   checks exported C == trained model
├── firmware/
│   └── esp32_virtual_sensor/   # Arduino sketch + generated headers
├── notebooks/               # walkthrough notebook
├── results/                 # metrics, comparison table, plots
├── data/                    # dataset goes here (not committed)
└── models/                  # trained .pkl (not committed)
```

## Dataset

[Electric Motor Temperature](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature)
(PMSM test-bench recordings, LEA / Paderborn University). See
[`data/README.md`](data/README.md) for how to obtain it. We use the four
electrical channels as inputs and `motor_speed` / `torque` as targets; the
temperature channels are intentionally ignored because the inverter cannot
measure them in the field.

## Notes & honest caveats

- The dataset values are pre-normalised by its authors; the tree models need no
  scaling. The 1D-CNN standardises internally and bakes those statistics into
  its C header.
- Reported latencies are host CPU figures for *ranking* the models. The firmware
  measures real `micros()` on the ESP32.
- Speed/torque are near-deterministic functions of the d/q signals for this
  bench, which is why R² saturates so high — the engineering story here is about
  **footprint and deployability**, not squeezing the last 0.1% of accuracy.

## License

MIT — see [LICENSE](LICENSE).
