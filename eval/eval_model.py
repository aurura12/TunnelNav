"""Evaluate trained model on GNSS-loss segments."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import matplotlib.pyplot as plt
from config import *
from model.imu_cnn import DRCorrectionNet, MesNet
from model.ineuf import VehicleEKF, run_ekf_on_segment
from data.preprocess import load_raw_data, build_gnss_loss_samples, build_samples


def evaluate_segments():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    model_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "model", "best_model.pt"
    )
    model = DRCorrectionNet(in_channels=8).to(device)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded model from {model_path}")
    else:
        print("WARNING: No trained model found, running without CNN")
        model = None

    # Load and process data
    df = load_raw_data()
    _, _, _, _, features, valid_gnss = build_samples(df)
    gnss_segments = build_gnss_loss_samples(df, features, valid_gnss)
    time_all = df.iloc[:, TIME_COL].values.astype(float)
    sv_all = df.iloc[:, SV_COL].values.astype(int)
    lat_all = df.iloc[:, LAT_COL].values.astype(float)
    lon_all = df.iloc[:, LON_COL].values.astype(float)

    print(f"\nEvaluating {len(gnss_segments)} GNSS-loss segments\n")

    results = []

    for seg_idx, seg in enumerate(gnss_segments):
        print(f"{'='*60}")
        print(f"Segment {seg_idx + 1}: {seg['duration_s']:.1f}s GNSS outage")
        print(f"{'='*60}")

        seg_features = seg["features"]
        seg_time = seg["time"]
        seg_sv = seg["gnss_sv"]
        seg_lat = seg["lat"]
        seg_lon = seg["lon"]

        # ---- Baseline: pure IMU integration (no CNN) ----
        ekf_baseline = VehicleEKF(dt=0.1)
        result_baseline = run_ekf_on_segment(
            ekf_baseline,
            seg_features,
            seg_time,
            seg_sv,
            seg_lat,
            seg_lon,
            cnn_model=None,
            device=device,
            window_size=WINDOW_SIZE,
            ref_lat=REF_LAT,
            ref_lon=REF_LON,
        )

        # ---- CNN + EKF ----
        if model is not None:
            ekf_cnn = VehicleEKF(dt=0.1)
            result_cnn = run_ekf_on_segment(
                ekf_cnn,
                seg_features,
                seg_time,
                seg_sv,
                seg_lat,
                seg_lon,
                cnn_model=model,
                device=device,
                window_size=WINDOW_SIZE,
                ref_lat=REF_LAT,
                ref_lon=REF_LON,
            )

        # ---- Metrics ----
        print(f"\n  Baseline EKF errors:")
        for k, v in result_baseline.get("errors", {}).items():
            print(f"    {k}: {v:.2f}")

        if model is not None:
            print(f"  CNN+EKF errors:")
            for k, v in result_cnn.get("errors", {}).items():
                print(f"    {k}: {v:.2f}")

        seg_result = {
            "seg_idx": seg_idx,
            "duration_s": seg["duration_s"],
            "baseline": result_baseline,
        }
        if model is not None:
            seg_result["cnn"] = result_cnn
        results.append(seg_result)

    # ---- Plot all segments ----
    plot_results(results, model is not None)

    return results


def plot_results(results, has_cnn=True):
    """Generate trajectory comparison plots."""
    n_segs = len(results)
    fig, axes = plt.subplots(
        n_segs, 2 if has_cnn else 1, figsize=(12, 4 * n_segs), squeeze=False
    )

    for i, res in enumerate(results):
        b = res["baseline"]
        gnss_east = b["gnss_traj"][:, 0]
        gnss_north = b["gnss_traj"][:, 1]
        ekf_east = b["ekf_traj"][:, 0]
        ekf_north = b["ekf_traj"][:, 1]

        loss_start = int(b["gnss_loss_mask"].nonzero()[0][0])
        loss_end = loss_start + np.sum(b["gnss_loss_mask"])

        # Plot baseline
        ax = axes[i, 0]
        ax.plot(gnss_east, gnss_north, "b-", linewidth=1, alpha=0.5, label="GNSS")
        ax.plot(ekf_east, ekf_north, "r-", linewidth=1, label="EKF")
        ax.scatter(
            gnss_east[loss_start],
            gnss_north[loss_start],
            c="green",
            s=80,
            marker="o",
            label="GNSS loss start",
        )
        ax.set_title(f"Segment {i+1} ({res['duration_s']:.1f}s) - Baseline EKF")
        ax.set_xlabel("East (m)")
        ax.set_ylabel("North (m)")
        ax.legend()
        ax.set_aspect("equal")

        # Plot CNN
        if has_cnn and "cnn" in res:
            c = res["cnn"]
            cnn_east = c["ekf_traj"][:, 0]
            cnn_north = c["ekf_traj"][:, 1]

            ax = axes[i, 1]
            ax.plot(gnss_east, gnss_north, "b-", linewidth=1, alpha=0.5, label="GNSS")
            ax.plot(cnn_east, cnn_north, "g-", linewidth=1, label="CNN+EKF")
            ax.scatter(
                gnss_east[loss_start],
                gnss_north[loss_start],
                c="red",
                s=80,
                marker="x",
                label="GNSS loss start",
            )
            ax.set_title(f"Segment {i+1} ({res['duration_s']:.1f}s) - CNN+EKF")
            ax.set_xlabel("East (m)")
            ax.set_ylabel("North (m)")
            ax.legend()
            ax.set_aspect("equal")

    plt.tight_layout()
    eval_dir = os.path.dirname(__file__)
    output_path = os.path.join(eval_dir, "evaluation_plots.png")
    plt.savefig(output_path, dpi=150)
    print(f"\nSaved plots to {output_path}")
    plt.show()


if __name__ == "__main__":
    evaluate_segments()
