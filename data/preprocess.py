"""Data preprocessing and sample construction for IMU dead reckoning."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from config import *


def load_raw_data(csv_path=DATA_PATH):
    """Load and parse the raw CSV, returning a DataFrame with BOM stripped."""
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    return df


def get_gnss_periods(df):
    """Identify continuous GNSS+ and GNSS- periods.
    Returns list of dicts: {start_idx, end_idx, has_gnss, duration_s}
    """
    sv = df.iloc[:, SV_COL].values.astype(int)
    time = df.iloc[:, TIME_COL].values.astype(float)

    periods = []
    start = 0
    for i in range(1, len(sv)):
        current_ok = sv[i] > 0
        prev_ok = sv[i - 1] > 0
        if current_ok != prev_ok or i == len(sv) - 1:
            end = i - 1 if current_ok != prev_ok else i
            duration = time[end] - time[start]
            periods.append(
                {
                    "start": start,
                    "end": end,
                    "has_gnss": sv[start] > 0,
                    "duration_s": duration,
                    "num_rows": end - start + 1,
                }
            )
            start = i

    return periods


def latlon_to_local(lat, lon, ref_lat=REF_LAT, ref_lon=REF_LON):
    """Convert lat/lon to local ENU coordinates (meters) using flat-Earth approx."""
    # WGS84 constants
    a = 6378137.0
    e2 = 0.00669437999014

    # Reference latitude
    ref_lat_rad = np.radians(ref_lat)
    sin_phi = np.sin(ref_lat_rad)
    cos_phi = np.cos(ref_lat_rad)

    # Meridian radius of curvature
    Rm = a * (1 - e2) / ((1 - e2 * sin_phi**2) ** 1.5)
    # Transverse radius of curvature
    Rn = a / np.sqrt(1 - e2 * sin_phi**2)

    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)
    ref_lon_rad = np.radians(ref_lon)
    ref_lat_rad_np = np.radians(ref_lat)

    dlat = (lat_rad - ref_lat_rad_np) * Rm
    dlon = (lon_rad - ref_lon_rad) * Rn * np.cos(ref_lat_rad_np)

    return dlat, dlon


def build_samples(
    df,
    window_size=WINDOW_SIZE,
    stride=STRIDE,
    train_split=TRAIN_SPLIT,
):
    """Build sliding-window training samples from GNSS+ periods only.

    Each sample:
        X: (window_size, 8) = [AccX, AccY, AccZ, GyroX, GyroY, GyroZ, HeadingRaw, VehSpdRaw]
        Y: (1, 6) = target IMU values at next timestep (for auto-encoding prediction)
           or (1, 2) = [heading_rate, veh_spd] for motion prediction

    For the CNN, we train it to predict the "corrected" IMU values from noisy ones.
    During GNSS+ periods, ground truth motion is derived from position changes.
    """
    time = df.iloc[:, TIME_COL].values.astype(float)
    sv = df.iloc[:, SV_COL].values.astype(int)

    # Extract feature columns
    acc_x = df.iloc[:, 18].values.astype(float)
    acc_y = df.iloc[:, 19].values.astype(float)
    acc_z = df.iloc[:, 20].values.astype(float)
    gyro_x = df.iloc[:, 21].values.astype(float)
    gyro_y = df.iloc[:, 22].values.astype(float)
    gyro_z = df.iloc[:, 23].values.astype(float)
    heading = df.iloc[:, 4].values.astype(float)
    veh_spd = df.iloc[:, 26].values.astype(float)

    # CMCC calibrated values (used as ground truth)
    cmcc_yaw = df.iloc[:, YAW_COL].values.astype(float)
    cmcc_pitch = df.iloc[:, PITCH_COL].values.astype(float)
    lat = df.iloc[:, LAT_COL].values.astype(float)
    lon = df.iloc[:, LON_COL].values.astype(float)

    # Stack features: (N, 8)
    features = np.stack(
        [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, heading, veh_spd], axis=1
    )

    # Compute ground truth from GNSS+ data:
    # dN, dE per timestep from lat/lon differences
    north, east = latlon_to_local(lat, lon)

    # Velocity from position differences (m/s)
    dt = np.diff(time)
    dn = np.diff(north)
    de = np.diff(east)
    # Avoid div by zero
    dt_safe = np.where(dt > 0, dt, np.inf)
    vn = np.divide(dn, dt_safe, where=dt_safe < np.inf)
    ve = np.divide(de, dt_safe, where=dt_safe < np.inf)
    speed = np.sqrt(vn**2 + ve**2)
    heading_from_pos = np.arctan2(vn, ve)  # heading from north

    # Only use samples where GNSS is valid AND lat/lon are non-zero
    valid_gnss = (sv > 0) & (lat > 0) & (lon > 0)

    X_list, Y_list = [], []
    # Use centroid / average yaw rate and speed as target
    # Target Y: (yaw_rate, veh_speed_change) per timestep
    yaw_rate_target = np.zeros(len(df))
    veh_spd_target = np.zeros(len(df))

    for i in range(len(df) - 1):
        if valid_gnss[i] and valid_gnss[i + 1]:
            yaw_rate_target[i] = heading_from_pos[i]
            veh_spd_target[i] = speed[i]

    # Build sliding windows
    for i in range(0, len(df) - window_size, stride):
        end = i + window_size
        # Window spans GNSS+ data (for training)
        if valid_gnss[i:end].sum() >= window_size * 0.8:
            X = features[i:end]  # (window_size, 8)
            # Target: average yaw rate and speed for the window
            avg_yaw_rate = np.mean(yaw_rate_target[i:end])
            avg_speed = np.mean(veh_spd_target[i:end])
            # Also the gyro bias (difference between mean gyro and yaw rate)
            gyro_z_mean = np.mean(gyro_z[i:end])

            X_list.append(X)
            Y_list.append(np.array([avg_yaw_rate, avg_speed, gyro_z_mean]))

    if len(X_list) == 0:
        raise RuntimeError(
            "No valid samples constructed! Check GNSS data availability."
        )

    X = np.stack(X_list, axis=0)  # (num_samples, window_size, 8)
    Y = np.stack(Y_list, axis=0)  # (num_samples, 3)

    # Split train/val by sample index
    split_idx = int(len(X) * train_split)
    X_train, X_val = X[:split_idx], X[split_idx:]
    Y_train, Y_val = Y[:split_idx], Y[split_idx:]

    return X_train, Y_train, X_val, Y_val, features, valid_gnss


def build_gnss_loss_samples(df, features=None, valid_gnss=None):
    """Extract GNSS- periods for evaluation.
    Returns ground truth trajectory segments (from before/after GNSS+) for reference.
    """
    sv = df.iloc[:, SV_COL].values.astype(int)
    time = df.iloc[:, TIME_COL].values.astype(float)
    lat = df.iloc[:, LAT_COL].values.astype(float)
    lon = df.iloc[:, LON_COL].values.astype(float)

    gnss_periods = get_gnss_periods(df)
    gnss_loss_periods = [p for p in gnss_periods if not p["has_gnss"] and p["num_rows"] > 100]

    result = []
    for p in gnss_loss_periods:
        s, e = p["start"], p["end"]
        # Include some GNSS+ data before and after for reference
        pre_start = max(0, s - 200)
        post_end = min(len(df) - 1, e + 200)

        segment = {
            "start": s,
            "end": e,
            "duration_s": p["duration_s"],
            "time": time[pre_start : post_end + 1],
            "features": None if features is None else features[pre_start : post_end + 1],
            "lat": lat[pre_start : post_end + 1],
            "lon": lon[pre_start : post_end + 1],
            "gnss_sv": sv[pre_start : post_end + 1],
            "gnss_loss_start_idx": s - pre_start,
            "gnss_loss_end_idx": e - pre_start,
        }
        result.append(segment)
    return result


def process_dataset(csv_path=DATA_PATH, save=True):
    """Full data processing pipeline. Load, build samples, and optionally save."""
    print("Loading raw data...")
    df = load_raw_data(csv_path)
    print(f"  Loaded {len(df)} rows, {len(df.columns)} columns")

    print("Building training samples...")
    X_train, Y_train, X_val, Y_val, features, valid_gnss = build_samples(df)
    print(f"  Training samples: {X_train.shape[0]}")
    print(f"  Validation samples: {X_val.shape[0]}")

    print("Extracting GNSS-loss evaluation segments...")
    gnss_loss_segments = build_gnss_loss_samples(df, features, valid_gnss)
    print(f"  Found {len(gnss_loss_segments)} GNSS-loss segments")
    for seg in gnss_loss_segments:
        print(f"    {seg['duration_s']:.1f}s segment")

    if save:
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        np.savez_compressed(
            os.path.join(PROCESSED_DIR, "train.npz"),
            X_train=X_train,
            Y_train=Y_train,
            X_val=X_val,
            Y_val=Y_val,
        )
        # Save eval segments separately (variable-length sequences)
        np.savez_compressed(
            os.path.join(PROCESSED_DIR, "eval_segments.npz"),
            **{
                f"seg_{i}_time": seg["time"]
                for i, seg in enumerate(gnss_loss_segments)
            },
            **{
                f"seg_{i}_features": seg["features"]
                for i, seg in enumerate(gnss_loss_segments)
            },
            **{
                f"seg_{i}_lat": seg["lat"]
                for i, seg in enumerate(gnss_loss_segments)
            },
            **{
                f"seg_{i}_lon": seg["lon"]
                for i, seg in enumerate(gnss_loss_segments)
            },
        )
        print(f"Saved processed data to {PROCESSED_DIR}/")

    return X_train, Y_train, X_val, Y_val, gnss_loss_segments


if __name__ == "__main__":
    process_dataset()
