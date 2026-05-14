# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

IMU dead-reckoning prototype for vehicle navigation in GNSS-denied environments (tunnels). Architecture follows the ai-imu-dr paper (Brossard et al., IEEE T-IV 2020): a lightweight 1D CNN (~6K params) learns IMU noise characteristics, and an EKF handles state integration with physical constraints.

## Pipeline

```
data/preprocess.py → train/train_model.py → eval/eval_model.py → export/export_onnx.py
```

All config lives in `config.py`. Each module imports from it directly via `from config import *`.

## Key commands

```bash
# Preprocess raw CSV into training samples
python data/preprocess.py

# Train the CNN model
python train/train_model.py

# Evaluate on GNSS-loss segments (generates eval/evaluation_plots.png)
python eval/eval_model.py

# Export trained model to ONNX for embedded deployment
python export/export_onnx.py
```

Data must exist at `dataset/260316_Data/260316_Data.csv` before running preprocessing.

## Architecture

**Data flow:** Raw CSV (55 cols, 10Hz IMU+GNSS) → sliding windows of 8-channel features (AccXYZ, GyroXYZ, HeadingRaw, VehSpdRaw) → CNN predicts 6-channel correction vector → EKF uses corrections as adaptive process noise.

**Model (`model/imu_cnn.py`):**
- `MesNet` — core 1D CNN: Conv1d(8→32→32) with dilation, global avg pool, tanh output. Input `(B, window_size, 8)`, output `(B, output_dim)`.
- `DRCorrectionNet` — wraps MesNet with learnable per-channel scale/bias parameters.

**EKF (`model/ineuf.py`):**
- `VehicleEKF` — 2D vehicle navigation EKF. State: `[east, north, ve, vn, yaw]`. Predicts via bicycle model (forward speed + yaw rate). Corrects via GNSS position observations.
- `run_ekf_on_segment()` — runs EKF over a data segment, optionally with CNN adaptive noise.

**Training target:** The CNN is trained to predict `[avg_yaw_rate, avg_speed, gyro_z_mean]` per window from GNSS+ data. At inference, the full 6-dim correction output feeds into EKF process noise.

**Dataset:** Single CSV (~70K rows, ~11.7 min, Chongqing area). Contains 3 natural GNSS-loss segments: 60s, 15s, and 346s (long tunnel — the primary evaluation target).

## Key details

- VehSpdRaw calibration: raw value ~19500 maps to ~54 km/h (15 m/s), conversion factor 0.000769.
- Coordinate system: lat/lon → local ENU via WGS84 flat-Earth approx, reference point near Chongqing (29.9894°N, 107.9008°E).
- Window size = 20 frames (~2s at 10Hz), stride = 5.
- Training uses first 70% of GNSS+ data; validation on remaining 30%.
- Early stopping with patience=10 on validation loss.
