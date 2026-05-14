"""1D CNN model for adaptive IMU noise estimation.

Architecture inspired by ai-imu-dr MesNet (Brossard et al., IEEE T-IV 2020):
- Small 1D CNN (Conv1d + dilation) processes raw IMU window
- Outputs either:
  (a) Corrected yaw rate & speed (simpler, for this prototype)
  (b) Process noise covariance parameters (non-diagonal, for InEKF)

The CNN has ~6K parameters - extremely lightweight.
"""

import torch
import torch.nn as nn
from config import WINDOW_SIZE, CNN_CHANNELS, CNN_KERNEL, DROPOUT, OUTPUT_DIM


class MesNet(nn.Module):
    """Lightweight 1D CNN for IMU feature extraction.

    Input:  (batch, channels=8, window_size)
    Output: (batch, output_dim)
    """

    def __init__(
        self,
        in_channels=8,
        hidden_channels=CNN_CHANNELS,
        kernel_size=CNN_KERNEL,
        output_dim=OUTPUT_DIM,
        dropout=DROPOUT,
    ):
        super().__init__()

        c1, c2 = hidden_channels[0], hidden_channels[1]

        # First conv: basic feature extraction
        self.conv1 = nn.Conv1d(in_channels, c1, kernel_size=kernel_size, padding=2)
        self.relu1 = nn.ReLU(inplace=True)

        # Second conv: dilated conv for wider receptive field
        self.conv2 = nn.Conv1d(c1, c2, kernel_size=kernel_size, dilation=3, padding=6)
        self.relu2 = nn.ReLU(inplace=True)

        self.dropout = nn.Dropout(dropout)

        # Global average pooling over time dimension
        self.pool = nn.AdaptiveAvgPool1d(1)

        # Output head
        self.fc = nn.Linear(c2, output_dim)
        self.tanh = nn.Tanh()

    def forward(self, x):
        """Forward pass.

        Args:
            x: (batch, channels, window_size) or (batch, window_size, channels)

        Returns:
            (batch, output_dim)
        """
        if x.shape[-1] != 2:  # channels-last -> channels-first
            x = x.transpose(1, 2)

        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        x = self.dropout(x)
        x = self.pool(x).squeeze(-1)  # (batch, c2)
        x = self.fc(x)
        x = self.tanh(x)
        return x


class DRCorrectionNet(nn.Module):
    """Dead reckoning correction network.

    Input:  window of IMU + aux data
    Output: predicted corrections:
        - yaw rate (rad/s)
        - forward speed (m/s scaled)
        - gyro z bias (deg/s)
        - accel x bias (g)
        - accel y bias (g)
        - heading raw correction (deg)
    """

    def __init__(self, **kwargs):
        super().__init__()
        self.backbone = MesNet(output_dim=6, **kwargs)

        # Per-channel scale factors (learnable)
        self.output_scale = nn.Parameter(
            torch.tensor([0.1, 1.0, 0.01, 0.01, 0.01, 0.1])
        )
        self.output_bias = nn.Parameter(
            torch.zeros(6)
        )

    def forward(self, x):
        out = self.backbone(x)  # (batch, 6), range [-1, 1] from tanh
        return out * self.output_scale + self.output_bias
