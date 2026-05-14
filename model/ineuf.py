"""InEKF (Invariant Extended Kalman Filter) for 2D vehicle navigation.

This is a simplified EKF for the vehicle dead reckoning problem:
- State: [x, y, vx, vy, yaw] in local ENU frame
- IMU prediction: gyro → yaw change, accel → velocity change
- GNSS observation correction (when available)

The CNN provides adaptive process noise estimates.
"""

import numpy as np


class VehicleEKF:
    """2D vehicle navigation EKF.

    State vector:
        x[0] = east position (m)
        x[1] = north position (m)
        x[2] = velocity east (m/s)
        x[3] = velocity north (m/s)
        x[4] = yaw angle (rad, 0=east, positive counter-clockwise from above)
    """

    STATE_DIM = 5

    def __init__(self, dt=0.1):
        self.dt = dt  # timestep (seconds)

        # Initial state
        self.x = np.zeros(self.STATE_DIM)

        # State covariance
        self.P = np.eye(self.STATE_DIM) * 100.0

        # Process noise (dynamic, will be updated by CNN)
        self.Q = np.diag([0.01, 0.01, 0.1, 0.1, 0.001])  # default small

        # Observation noise (GNSS)
        self.R = np.diag([5.0, 5.0])  # 5m position accuracy

    def set_initial(self, x, y, vx=0.0, vy=0.0, yaw=0.0):
        """Set initial state estimate."""
        self.x = np.array([x, y, vx, vy, yaw], dtype=np.float64)
        self.P = np.eye(self.STATE_DIM) * 1.0

    def predict(self, gyro_z, acc_x, forward_speed, dt=None):
        """EKF prediction step using IMU measurements.

        Args:
            gyro_z: z-axis gyro (deg/s) - yaw rate
            acc_x: x-axis acceleration (g)
            forward_speed: vehicle forward speed (m/s, converted from raw)
            dt: timestep override (defaults to self.dt)

        Motion model: constant velocity + yaw rate.
        """
        if dt is None:
            dt = self.dt

        x_prev = self.x.copy()
        yaw = x_prev[4]

        # ---- State transition ----
        # Simple bicycle model prediction
        # vx = forward_speed * cos(yaw)  (east component)
        # vy = forward_speed * sin(yaw)  (north component)
        vx_new = forward_speed * np.cos(yaw)
        vy_new = forward_speed * np.sin(yaw)

        self.x[0] = x_prev[0] + vx_new * dt  # east
        self.x[1] = x_prev[1] + vy_new * dt  # north
        self.x[2] = vx_new                    # velocity east
        self.x[3] = vy_new                    # velocity north
        self.x[4] = x_prev[4] + np.radians(gyro_z) * dt  # yaw update

        # Clip yaw to [-pi, pi]
        self.x[4] = np.arctan2(np.sin(self.x[4]), np.cos(self.x[4]))

        # ---- Jacobian of state transition ----
        sin_yaw = np.sin(yaw)
        cos_yaw = np.cos(yaw)

        # F = d(new_state) / d(old_state)
        F = np.eye(self.STATE_DIM)
        F[0, 4] = -forward_speed * sin_yaw * dt  # deast / dyaw
        F[1, 4] = forward_speed * cos_yaw * dt   # dnorth / dyaw
        F[2, 4] = -forward_speed * sin_yaw       # dve / dyaw
        F[3, 4] = forward_speed * cos_yaw        # dvn / dyaw

        # Process noise adapted by CNN
        self.P = F @ self.P @ F.T + self.Q

        return self.x.copy()

    def update_gnss(self, lat, lon, ref_lat, ref_lon):
        """EKF correction step using GNSS observation.

        Args:
            lat, lon: observed position in degrees
            ref_lat, ref_lon: reference origin for local coordinates
        """
        # Convert observation to local coordinates
        east_obs, north_obs = latlon_to_local(lat, lon, ref_lat, ref_lon)

        # Observation: [east, north]
        z = np.array([east_obs, north_obs])

        # Observation model: H maps state to observation
        H = np.zeros((2, self.STATE_DIM))
        H[0, 0] = 1.0  # observe east position
        H[1, 1] = 1.0  # observe north position

        # Innovation
        y = z - H @ self.x

        # Kalman gain
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)

        # Update
        self.x = self.x + K @ y
        self.P = (np.eye(self.STATE_DIM) - K @ H) @ self.P

        return self.x.copy()

    def update_process_noise(self, q_diag):
        """Update process noise covariance from CNN output.

        Args:
            q_diag: 5-element array for diagonal process noise
        """
        # Map CNN output to process noise
        q = np.abs(q_diag) * np.array(
            [0.1, 0.1, 0.5, 0.5, 0.01]
        ) + np.array([0.001, 0.001, 0.01, 0.01, 0.0001])
        self.Q = np.diag(q)


def latlon_to_local(lat, lon, ref_lat, ref_lon):
    """Convert lat/lon to local ENU (east, north) in meters."""
    a = 6378137.0
    e2 = 0.00669437999014
    ref_lat_rad = np.radians(ref_lat)
    sin_phi = np.sin(ref_lat_rad)
    cos_phi = np.cos(ref_lat_rad)
    Rm = a * (1 - e2) / ((1 - e2 * sin_phi**2) ** 1.5)
    Rn = a / np.sqrt(1 - e2 * sin_phi**2)
    dlat = (np.radians(lat) - ref_lat_rad) * Rm
    dlon = (np.radians(lon) - np.radians(ref_lon)) * Rn * cos_phi
    return dlon, dlat  # (east, north)


def run_ekf_on_segment(
    ekf,
    features,
    time,
    sv,
    lat,
    lon,
    cnn_model=None,
    device="cpu",
    ref_lat=29.9894,
    ref_lon=107.9008,
    window_size=20,
):
    """Run EKF over a data segment, optionally with CNN adaptive noise.

    Args:
        ekf: VehicleEKF instance
        features: (N, 8) array [accx, accy, accz, gyrox, gyroy, gyroz, heading, veh_spd]
        time: (N,) time array
        sv: (N,) satellite count array
        lat, lon: (N,) position arrays
        cnn_model: optional MesNet for adaptive process noise
        device: torch device
        window_size: CNN input window size

    Returns:
        dict with trajectory, error, metrics
    """
    import torch

    N = len(features)
    ekf_traj = np.zeros((N, 5))  # east, north, ve, vn, yaw
    gnss_traj = np.zeros((N, 2))  # east, north from GNSS

    # Convert all GNSS positions to local
    for i in range(N):
        if lat[i] > 0 and lon[i] > 0:
            e, n = latlon_to_local(lat[i], lon[i], ref_lat, ref_lon)
            gnss_traj[i] = [e, n]

    # Initialize EKF at first valid GNSS position
    init_idx = None
    for i in range(N):
        if sv[i] > 0 and lat[i] > 0:
            e, n = latlon_to_local(lat[i], lon[i], ref_lat, ref_lon)
            ekf.set_initial(e, n, yaw=np.radians(features[i, 6]))
            ekf_traj[i] = ekf.x
            init_idx = i
            break

    if init_idx is None:
        print("Warning: no valid GNSS for initialization")
        ekf.set_initial(0, 0, yaw=np.radians(features[0, 6]))
        init_idx = 0

    for i in range(init_idx + 1, N):
        # Extract IMU measurements
        gyro_z = features[i, 5]       # GyroZ deg/s
        acc_x = features[i, 0]        # AccX g

        # Convert VehSpdRaw to m/s (rough calibration)
        # VehSpdRaw ~14000-20700, approximate mapping: ~54 km/h at 19500
        # 54 km/h = 15 m/s => 15 / 19500 ≈ 0.000769 m/s per raw unit
        veh_spd_raw = features[i, 7]
        forward_speed = veh_spd_raw * 0.000769  # m/s

        # CNN adaptive noise
        if cnn_model is not None:
            start = max(0, i - window_size + 1)
            window = features[start : i + 1]
            if len(window) < window_size:
                window = np.pad(window, ((window_size - len(window), 0), (0, 0)))
            window_tensor = torch.tensor(
                window[-window_size:], dtype=torch.float32
            ).unsqueeze(0).to(device)
            with torch.no_grad():
                correction = cnn_model(window_tensor).cpu().numpy()[0]
            # Use correction to update process noise
            q = np.abs(correction[:5]) * 0.1 + 0.001
            ekf.update_process_noise(q)

        # Predict
        ekf.predict(gyro_z, acc_x, forward_speed, dt=time[i] - time[i - 1])

        # Update with GNSS if available
        if sv[i] > 0 and lat[i] > 0 and lon[i] > 0:
            ekf.update_gnss(lat[i], lon[i], ref_lat, ref_lon)

        ekf_traj[i] = ekf.x

    # Compute error metrics during GNSS-loss period
    gnss_loss_mask = (sv == 0) | (lat == 0) | (lon == 0)
    # Error only meaningful where we have GNSS ground truth
    gnss_ok_mask = ~gnss_loss_mask

    errors = {}
    if gnss_ok_mask.sum() > 0:
        pos_error = np.sqrt(
            (ekf_traj[gnss_ok_mask, 0] - gnss_traj[gnss_ok_mask, 0]) ** 2
            + (ekf_traj[gnss_ok_mask, 1] - gnss_traj[gnss_ok_mask, 1]) ** 2
        )
        errors["mean_position_error"] = float(np.mean(pos_error))
        errors["max_position_error"] = float(np.max(pos_error))

    return {
        "ekf_traj": ekf_traj,
        "gnss_traj": gnss_traj,
        "time": time,
        "sv": sv,
        "errors": errors,
        "gnss_loss_mask": gnss_loss_mask,
    }
