"""Data preprocessing and sample construction for IMU dead reckoning."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from config import *

# VehSpd conversion: raw -> m/s = raw * 0.000769
VEHSPD_RAW_TO_MS = 0.000769


def load_raw_data(csv_path=DATA_PATH):
    """Load and parse the raw CSV, returning a DataFrame with BOM stripped."""
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    return df


def get_gnss_periods(df):
    """Identify continuous GNSS+ and GNSS- periods."""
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
    a = 6378137.0
    e2 = 0.00669437999014

    ref_lat_rad = np.radians(ref_lat)
    sin_phi = np.sin(ref_lat_rad)
    cos_phi = np.cos(ref_lat_rad)

    Rm = a * (1 - e2) / ((1 - e2 * sin_phi**2) ** 1.5)
    Rn = a / np.sqrt(1 - e2 * sin_phi**2)

    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)
    ref_lon_rad = np.radians(ref_lon)
    ref_lat_rad_np = np.radians(ref_lat)

    dlat = (lat_rad - ref_lat_rad_np) * Rm
    dlon = (lon_rad - ref_lon_rad) * Rn * np.cos(ref_lat_rad_np)

    return dlat, dlon


def build_samples_from_arrays(time, sv, features, lat, lon, gyro_z,
                               window_size=WINDOW_SIZE, stride=STRIDE,
                               train_split=TRAIN_SPLIT):
    """Build sliding-window training samples from pre-extracted arrays.

    Args:
        time: (N,) time array
        sv: (N,) satellite availability (0 = no GNSS)
        features: (N, 8) [AccX, AccY, AccZ, GyroX, GyroY, GyroZ, Heading, VehSpd]
        lat, lon: (N,) lat/lon in degrees
        gyro_z: (N,) gyro Z for bias target
        window_size, stride, train_split: as in config
    Returns:
        X_train, Y_train, X_val, Y_val, features, valid_gnss
    """
    N = len(features)
    north, east = latlon_to_local(lat, lon, ref_lat=lat[0], ref_lon=lon[0])

    dt = np.diff(time)
    dn = np.diff(north)
    de = np.diff(east)
    dt_safe = np.where(dt > 0, dt, np.inf)
    vn = np.divide(dn, dt_safe, where=dt_safe < np.inf)
    ve = np.divide(de, dt_safe, where=dt_safe < np.inf)
    speed = np.sqrt(vn**2 + ve**2)
    heading_from_pos = np.arctan2(vn, ve)

    valid_gnss = (sv > 0) & (lat > 0) & (lon > 0)

    X_list, Y_list = [], []
    yaw_rate_target = np.zeros(N)
    veh_spd_target = np.zeros(N)

    for i in range(N - 1):
        if valid_gnss[i] and valid_gnss[i + 1]:
            yaw_rate_target[i] = heading_from_pos[i]
            veh_spd_target[i] = speed[i]

    for i in range(0, N - window_size, stride):
        end = i + window_size
        if valid_gnss[i:end].sum() >= window_size * 0.8:
            X = features[i:end]
            avg_yaw_rate = np.mean(yaw_rate_target[i:end])
            avg_speed = np.mean(veh_spd_target[i:end])
            gyro_z_mean = np.mean(gyro_z[i:end])

            X_list.append(X)
            Y_list.append(np.array([avg_yaw_rate, avg_speed, gyro_z_mean]))

    if len(X_list) == 0:
        return None

    X = np.stack(X_list, axis=0)
    Y = np.stack(Y_list, axis=0)

    split_idx = int(len(X) * train_split)
    X_train, X_val = X[:split_idx], X[split_idx:]
    Y_train, Y_val = Y[:split_idx], Y[split_idx:]

    return X_train, Y_train, X_val, Y_val, features, valid_gnss


def build_samples(df, window_size=WINDOW_SIZE, stride=STRIDE, train_split=TRAIN_SPLIT):
    """Build sliding-window training samples from raw 260316 DataFrame."""
    time = df.iloc[:, TIME_COL].values.astype(float)
    sv = df.iloc[:, SV_COL].values.astype(int)

    acc_x = df.iloc[:, 18].values.astype(float)
    acc_y = df.iloc[:, 19].values.astype(float)
    acc_z = df.iloc[:, 20].values.astype(float)
    gyro_x = df.iloc[:, 21].values.astype(float)
    gyro_y = df.iloc[:, 22].values.astype(float)
    gyro_z = df.iloc[:, 23].values.astype(float)
    heading = df.iloc[:, 4].values.astype(float)
    veh_spd = df.iloc[:, 26].values.astype(float)

    lat = df.iloc[:, LAT_COL].values.astype(float)
    lon = df.iloc[:, LON_COL].values.astype(float)

    features = np.stack(
        [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, heading, veh_spd], axis=1
    )

    return build_samples_from_arrays(time, sv, features, lat, lon, gyro_z,
                                     window_size, stride, train_split)


def load_calibrated_session(name):
    """Load and merge GNSS + IMU + VehicleSpeed from a calibrated session.

    Files expected under dataset/标定实车数据/:
        {name}_GNSS.txt, {name}_IMU.txt, {name}_VehicleSpeed.txt
    Returns:
        features: (N, 8)  — same 8-channel format as raw data
        time:     (N,)    — IMU timestamps
        sv:       (N,)    — nearest GNSS satellite count
        lat, lon: (N,)    — GNSS position interpolated to IMU timestamps
        gyro_z:   (N,)    — Z-axis gyro (for bias target)
    """
    base = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                        'dataset', '标定实车数据')

    imu = pd.read_csv(os.path.join(base, f'{name}_IMU.txt'),
                       sep=r'\s+', encoding='utf-8-sig')
    vspd = pd.read_csv(os.path.join(base, f'{name}_VehicleSpeed.txt'),
                        sep=r'\s+', encoding='utf-8-sig')
    gnss = pd.read_csv(os.path.join(base, f'{name}_GNSS.txt'),
                        sep=r'\s+', encoding='utf-8-sig')

    # Resolve BOM-affected column names
    imu_time_col = [c for c in imu.columns if 'Time_s' in c][0]
    gnss_time_col = [c for c in gnss.columns if 'Time_s' in c][0]

    imu_time = imu[imu_time_col].values
    gnss_time = gnss[gnss_time_col].values

    N = len(imu)

    # Features 0-5: Acc + Gyro from IMU (same units as raw: g, deg/s)
    features = np.zeros((N, 8))
    features[:, 0] = imu['AccX_g'].values
    features[:, 1] = imu['AccY_g'].values
    features[:, 2] = imu['AccZ_g'].values
    features[:, 3] = imu['GyroX_degs'].values
    features[:, 4] = imu['GyroY_degs'].values
    features[:, 5] = imu['GyroZ_degs'].values

    gyro_z = imu['GyroZ_degs'].values.copy()

    # Feature 6: GNSS heading interpolated to IMU timestamps
    features[:, 6] = np.interp(imu_time, gnss_time,
                                gnss['GPS_Heading'].values)

    # Feature 7: Vehicle speed, convert km/h → raw-equivalent format
    # raw = m/s / VEHSPD_RAW_TO_MS = (km/h / 3.6) / 0.000769
    vspd_kmh = vspd['VehicleSpeed_kmh'].values
    features[:, 7] = (vspd_kmh / 3.6) / VEHSPD_RAW_TO_MS

    # GNSS position interpolated to IMU timestamps
    lat = np.interp(imu_time, gnss_time, gnss['Latitude_deg'].values)
    lon = np.interp(imu_time, gnss_time, gnss['Longitude_deg'].values)

    # Satellite count: nearest-neighbour (discrete)
    sv = np.zeros(N, dtype=int)
    gnss_sv = gnss['UsedNumSV'].values
    for i in range(N):
        idx = np.argmin(np.abs(gnss_time - imu_time[i]))
        sv[i] = gnss_sv[idx]

    return features, imu_time, sv, lat, lon, gyro_z


def build_gnss_loss_samples(df, features=None, valid_gnss=None):
    """Extract GNSS- periods for evaluation."""
    sv = df.iloc[:, SV_COL].values.astype(int)
    time = df.iloc[:, TIME_COL].values.astype(float)
    lat = df.iloc[:, LAT_COL].values.astype(float)
    lon = df.iloc[:, LON_COL].values.astype(float)

    gnss_periods = get_gnss_periods(df)
    gnss_loss_periods = [p for p in gnss_periods if not p["has_gnss"] and p["num_rows"] > 100]

    result = []
    for p in gnss_loss_periods:
        s, e = p["start"], p["end"]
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
    """Full data processing pipeline. Loads raw + calibrated data, builds
    training samples from both sources, and saves combined results."""
    print("=" * 60)
    print("Preprocessing pipeline")
    print("=" * 60)

    # ---- source 1: raw 260316 CSV ----
    print("\n[1/2] Raw 260316 data")
    df = load_raw_data(csv_path)
    print(f"  Loaded {len(df)} rows, {len(df.columns)} columns")

    raw_result = build_samples(df)
    if raw_result is None:
        raise RuntimeError("No samples from raw data!")
    X_train, Y_train, X_val, Y_val, features, valid_gnss = raw_result
    print(f"  Training samples: {X_train.shape[0]}")
    print(f"  Validation samples: {X_val.shape[0]}")

    # ---- source 2: calibrated sessions ----
    print("\n[2/2] Calibrated data (标定实车数据)")
    calib_sessions = ['Data01', 'Data02']
    calib_batches = []

    for name in calib_sessions:
        try:
            arrs = load_calibrated_session(name)
        except FileNotFoundError:
            print(f"  {name}: files missing, skipping")
            continue
        f, t, sv, lat, lon, gyro_z = arrs
        result = build_samples_from_arrays(t, sv, f, lat, lon, gyro_z)
        if result is None:
            print(f"  {name}: {len(t):.0f} rows, 0 valid samples")
            continue
        cX_tr, cY_tr, cX_val, cY_val, _, _ = result
        print(f"  {name}: {len(t):.0f} rows -> {cX_tr.shape[0]} train, "
              f"{cX_val.shape[0]} val samples")
        calib_batches.append((cX_tr, cY_tr, cX_val, cY_val))

    # ---- combine ----
    if calib_batches:
        print("\nCombining all datasets...")
        X_train_list = [X_train] + [b[0] for b in calib_batches]
        Y_train_list = [Y_train] + [b[1] for b in calib_batches]
        X_val_list   = [X_val]   + [b[2] for b in calib_batches]
        Y_val_list   = [Y_val]   + [b[3] for b in calib_batches]

        X_train = np.concatenate(X_train_list, axis=0)
        Y_train = np.concatenate(Y_train_list, axis=0)
        X_val   = np.concatenate(X_val_list, axis=0)
        Y_val   = np.concatenate(Y_val_list, axis=0)

        # Shuffle combined training set
        perm = np.random.permutation(len(X_train))
        X_train, Y_train = X_train[perm], Y_train[perm]

        print(f"  Combined: {X_train.shape[0]} train, {X_val.shape[0]} val")

    # ---- eval segments (only from raw data, which has GNSS-loss) ----
    print("\nExtracting GNSS-loss evaluation segments...")
    gnss_loss_segments = build_gnss_loss_samples(df, features, valid_gnss)
    print(f"  Found {len(gnss_loss_segments)} segments")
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
        print(f"\nSaved processed data to {PROCESSED_DIR}/")

    return X_train, Y_train, X_val, Y_val, gnss_loss_segments


if __name__ == "__main__":
    process_dataset()
