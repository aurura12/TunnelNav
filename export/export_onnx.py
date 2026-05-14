"""Export trained model to ONNX for embedded deployment."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from config import WINDOW_SIZE
from model.imu_cnn import DRCorrectionNet, MesNet


def export_model():
    device = torch.device("cpu")
    model_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "model", "best_model.pt"
    )
    if not os.path.exists(model_path):
        print(f"No model found at {model_path}")
        print("Training the model first and then try again.")
        return

    # Load model
    model = DRCorrectionNet(in_channels=8).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params}")

    # Create dummy input
    dummy_input = torch.randn(1, WINDOW_SIZE, 8).to(device)

    # Run inference to verify
    with torch.no_grad():
        output = model(dummy_input)
    print(f"Test output shape: {output.shape}")
    print(f"Test output: {output.numpy()}")

    # Export to ONNX
    export_dir = os.path.dirname(__file__)
    onnx_path = os.path.join(export_dir, "imu_dr_model.onnx")

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["imu_window"],
        output_names=["corrections"],
        dynamic_axes={
            "imu_window": {0: "batch_size"},
            "corrections": {0: "batch_size"},
        },
        opset_version=14,
    )
    print(f"Exported ONNX model to {onnx_path}")
    print(f"ONNX file size: {os.path.getsize(onnx_path):,} bytes")

    # Verify ONNX model
    try:
        import onnx

        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX model verification: PASSED")
    except ImportError:
        print("Skipping ONNX verification (onnx package not available)")
        print("Install with: pip install onnx")


if __name__ == "__main__":
    export_model()
