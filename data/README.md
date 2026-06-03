# Dataset

This project uses the **Electric Motor Temperature** dataset (PMSM test-bench
recordings from the LEA department, Paderborn University).

- Kaggle: <https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature>
- File expected here: `data/measures_v2.csv` (~300 MB, **not** committed to git)

## How to get it

1. Download `measures_v2.csv` from the Kaggle link above.
2. Place it in this `data/` folder.

```
data/
└── measures_v2.csv
```

## Columns used by this project

The dataset contains synchronised measurements sampled at 2 Hz on a permanent
magnet synchronous motor (PMSM) mounted on a test bench.

| Role   | Column        | Unit | Description                              |
|--------|---------------|------|------------------------------------------|
| Input  | `i_d`         | A    | d-axis stator current                    |
| Input  | `i_q`         | A    | q-axis stator current                    |
| Input  | `u_d`         | V    | d-axis stator voltage                    |
| Input  | `u_q`         | V    | q-axis stator voltage                    |
| Target | `motor_speed` | rpm  | Rotor speed (test-bench encoder)         |
| Target | `torque`      | Nm   | Shaft torque (test-bench torque sensor)  |

The remaining columns (temperatures, `profile_id`, etc.) are ignored — the goal
is to **replace the physical speed/torque sensors** with a model that only sees
the electrical signals an inverter already measures.

> All values in the dataset are already normalised/standardised by the dataset
> authors, so no extra scaling is required for the tree models.
