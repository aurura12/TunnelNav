"""Train the 1D CNN model for IMU dead reckoning correction."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from config import *
from model.imu_cnn import DRCorrectionNet


def load_processed_data():
    """Load preprocessed training data."""
    path = os.path.join(PROCESSED_DIR, "train.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Run 'python data/preprocess.py' first to generate {path}")

    data = np.load(path)
    X_train = data["X_train"]  # (N, window_size, 8)
    Y_train = data["Y_train"]  # (N, 3)
    X_val = data["X_val"]
    Y_val = data["Y_val"]
    print(f"Loaded {X_train.shape[0]} train, {X_val.shape[0]} val samples")
    return X_train, Y_train, X_val, Y_val


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        optimizer.zero_grad()
        pred = model(batch_x)
        # pad to 6 channels if target is 3
        if pred.shape[1] > batch_y.shape[1]:
            pred = pred[:, : batch_y.shape[1]]
        loss = criterion(pred, batch_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * batch_x.size(0)
    return total_loss / len(loader.dataset)


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            pred = model(batch_x)
            if pred.shape[1] > batch_y.shape[1]:
                pred = pred[:, : batch_y.shape[1]]
            loss = criterion(pred, batch_y)
            total_loss += loss.item() * batch_x.size(0)
    return total_loss / len(loader.dataset)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    X_train, Y_train, X_val, Y_val = load_processed_data()

    # Convert to torch tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    Y_train_t = torch.tensor(Y_train, dtype=torch.float32)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    Y_val_t = torch.tensor(Y_val, dtype=torch.float32)

    train_dataset = TensorDataset(X_train_t, Y_train_t)
    val_dataset = TensorDataset(X_val_t, Y_val_t)
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    # Model
    model = DRCorrectionNet(in_channels=8).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params}")

    # Loss & optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    best_val_loss = float("inf")
    patience_counter = 0
    history = {"train_loss": [], "val_loss": []}

    model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "model")
    os.makedirs(model_dir, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = validate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(f"Epoch {epoch:3d}/{EPOCHS}  train_loss={train_loss:.6f}  val_loss={val_loss:.6f}")

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(model_dir, "best_model.pt"))
            print(f"  -> saved best model")
        else:
            patience_counter += 1

        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break

    print(f"\nBest val loss: {best_val_loss:.6f}")
    print(f"Model saved to model/best_model.pt")

    # Save training history
    np.savez(
        os.path.join(model_dir, "training_history.npz"),
        train_loss=np.array(history["train_loss"]),
        val_loss=np.array(history["val_loss"]),
    )


if __name__ == "__main__":
    main()
