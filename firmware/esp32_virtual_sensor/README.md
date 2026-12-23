# ESP32 firmware — PMSM virtual sensor

This sketch runs the trained virtual sensor **on the microcontroller**: it turns
the motor's electrical d/q signals (`i_d, i_q, u_d, u_q`) into **speed (rpm)** and
**torque (Nm)** with no physical speed/torque sensor attached.

Two models are flashed together so you can compare them on the real device:

| File | Model | How it was generated | Runtime cost |
|------|-------|----------------------|--------------|
| `model_speed.h`, `model_torque.h` | Decision tree | `m2cgen` → pure `if/else` | a few comparisons, no multiplications |
| `model_cnn.h` | 1D-CNN | weights baked into C arrays (no TFLite) | ~1.1k float MACs |

All headers are **auto-generated** by `python -m src.train` — do not edit them by
hand. Re-running training regenerates them.

## Build & flash

**Arduino IDE**
1. Install the ESP32 board support (Boards Manager → "esp32").
2. Open `esp32_virtual_sensor.ino`. Keep the three `.h` files in the same folder.
3. Select your ESP32 board, hit **Upload**, open the Serial Monitor at **115200**.

**PlatformIO**
```ini
[env:esp32dev]
platform = espressif32
board = esp32dev
framework = arduino
monitor_speed = 115200
```

## What you'll see

The sketch feeds six real test-bench samples through both models and prints a
comparison with the ground-truth values. See
[`example_serial_output.txt`](example_serial_output.txt) for the expected
predictions (generated on a PC from the same headers; no device log is included).

To check the headers without a board, run from the repo root:

```bash
gcc -std=c99 -O2 -Ifirmware/esp32_virtual_sensor \
    firmware/host_check/host_check.c -o host_check -lm && ./host_check
```

## Using it on a live motor

Replace the hard-coded `samples[]` with the d/q values your field-oriented-control
(FOC) loop already computes every cycle:

```cpp
double in[4] = { i_d, i_q, u_d, u_q };   // from your Clarke/Park transform
double speed  = predict_speed(in);        // rpm
double torque = predict_torque(in);       // Nm
```

That's the whole point of the project: the inverter already measures these four
signals. Note that the Park transform itself needs the rotor angle, so a drive
without an encoder still needs a sensorless angle estimator upstream.
