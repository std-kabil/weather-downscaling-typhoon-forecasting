"""Task 1 proposed downscaling model: residual U-Net.

The model uses the same processed ERA5 split as the provided baselines. It first
bilinearly upsamples the low-resolution field, then predicts a high-resolution
residual with a compact U-Net.
"""

import json
import os
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from download_data import PROCESSED_DIR, build_dataloaders, processed_data_exists
from evaluation_utils import evaluate_image_model, print_metrics


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "task1_downscaling"


def env_int(name, default):
    value = os.getenv(name)
    return default if value is None else int(value)


def env_float(name, default):
    value = os.getenv(name)
    return default if value is None else float(value)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class ResidualUNet(nn.Module):
    def __init__(self, scale_factor=4, base_channels=32):
        super().__init__()
        self.upsample = nn.Upsample(
            scale_factor=scale_factor, mode="bilinear", align_corners=True
        )
        c = base_channels
        self.enc1 = ConvBlock(1, c)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), ConvBlock(c, c * 2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), ConvBlock(c * 2, c * 4))
        self.bridge = nn.Sequential(nn.MaxPool2d(2), ConvBlock(c * 4, c * 8))

        self.up2 = nn.ConvTranspose2d(c * 8, c * 4, 2, stride=2)
        self.dec2 = ConvBlock(c * 8, c * 4)
        self.up1 = nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2)
        self.dec1 = ConvBlock(c * 4, c * 2)
        self.up0 = nn.ConvTranspose2d(c * 2, c, 2, stride=2)
        self.dec0 = ConvBlock(c * 2, c)
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        x_up = self.upsample(x)
        e1 = self.enc1(x_up)
        e2 = self.down1(e1)
        e3 = self.down2(e2)
        b = self.bridge(e3)

        d2 = self.up2(b)
        d2 = self.dec2(torch.cat([d2, e3], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e2], dim=1))
        d0 = self.up0(d1)
        d0 = self.dec0(torch.cat([d0, e1], dim=1))
        return x_up + self.out(d0)


def gradient_l1(pred, target):
    pred_dx = pred[..., :, 1:] - pred[..., :, :-1]
    targ_dx = target[..., :, 1:] - target[..., :, :-1]
    pred_dy = pred[..., 1:, :] - pred[..., :-1, :]
    targ_dy = target[..., 1:, :] - target[..., :-1, :]
    return (pred_dx - targ_dx).abs().mean() + (pred_dy - targ_dy).abs().mean()


def train_model(model, train_loader, val_loader, output_dir, epochs, lr, grad_weight):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoints" / "best_downscaling_residual_unet.pth"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    history = {"train_loss": [], "val_loss": []}
    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        total_train = 0.0
        bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{epochs} train",
            leave=False,
            ncols=100,
        )
        for lr_b, hr_b in bar:
            lr_b = lr_b.to(device, non_blocking=True)
            hr_b = hr_b.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                pred = model(lr_b)
                mse = criterion(pred, hr_b)
                loss = mse + grad_weight * gradient_l1(pred, hr_b)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_train += float(loss.item())
            bar.set_postfix(loss=f"{loss.item():.4f}")

        model.eval()
        total_val = 0.0
        with torch.no_grad():
            for lr_b, hr_b in tqdm(
                val_loader,
                desc=f"Epoch {epoch + 1}/{epochs} val",
                leave=False,
                ncols=100,
            ):
                lr_b = lr_b.to(device, non_blocking=True)
                hr_b = hr_b.to(device, non_blocking=True)
                pred = model(lr_b)
                loss = criterion(pred, hr_b)
                total_val += float(loss.item())

        train_loss = total_train / len(train_loader)
        val_loss = total_val / len(val_loader)
        scheduler.step()
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(
            f"Epoch [{epoch + 1}/{epochs}] Train: {train_loss:.6f} | "
            f"Val: {val_loss:.6f}"
        )

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), checkpoint_path)

    history["training_time_sec"] = time.time() - start_time
    return history, checkpoint_path


def save_curve(history, output_dir):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["train_loss"], label="Train")
    ax.plot(history["val_loss"], label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Residual U-Net Training Curve")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "training_curve.png", dpi=180)
    plt.close(fig)


def save_prediction_plot(model, test_loader, metadata, output_dir):
    device = next(model.parameters()).device
    mean = float(metadata["normalization"]["mean"])
    std = float(metadata["normalization"]["std"])
    model.eval()
    lr_b, hr_b = next(iter(test_loader))
    lr_b = lr_b.to(device)
    with torch.no_grad():
        pred = model(lr_b[:1]).cpu().numpy()[0, 0] * std + mean
    hr = hr_b[:1].numpy()[0, 0] * std + mean
    lr_up = torch.nn.functional.interpolate(
        lr_b[:1].cpu(), size=hr.shape, mode="bilinear", align_corners=True
    ).numpy()[0, 0] * std + mean

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
    panels = [
        ("Bilinear input", lr_up),
        ("Prediction", pred),
        ("ERA5 target", hr),
        ("Absolute error", np.abs(pred - hr)),
    ]
    for ax, (title, arr) in zip(axes, panels):
        im = ax.imshow(arr, cmap="coolwarm" if "error" not in title.lower() else "magma")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / "prediction_example.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    seed = env_int("DOWNSCALING_SEED", 42)
    epochs = env_int("DOWNSCALING_EPOCHS", 50)
    batch_size = env_int("DOWNSCALING_BATCH_SIZE", 16)
    num_workers = env_int("DOWNSCALING_NUM_WORKERS", 8)
    lr = env_float("DOWNSCALING_LR", 1e-4)
    grad_weight = env_float("DOWNSCALING_GRAD_WEIGHT", 0.05)
    eval_max_batches = env_int("DOWNSCALING_EVAL_MAX_BATCHES", 0)
    data_dir = Path(os.getenv("DOWNSCALING_DATA_DIR", PROCESSED_DIR))
    output_dir = (
        Path(os.getenv("DOWNSCALING_OUTPUT_DIR", DEFAULT_OUTPUT_DIR))
        / "residual_unet_proposed"
    )

    set_seed(seed)
    if not processed_data_exists(data_dir):
        raise FileNotFoundError(f"Processed data not found: {data_dir}")

    print("=" * 60)
    print("Task 1 Downscaling - Residual U-Net (Proposed)")
    print("=" * 60)
    print(f"Data: {data_dir}")
    print(f"Output: {output_dir}")
    print(f"Seed: {seed} | Epochs: {epochs} | Batch size: {batch_size}")

    train_loader, val_loader, test_loader = build_dataloaders(
        data_dir=data_dir, batch_size=batch_size, num_workers=num_workers
    )
    metadata = train_loader.dataset.metadata
    scale_factor = int(metadata.get("scale_factor", 4))
    model = ResidualUNet(scale_factor=scale_factor, base_channels=32)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    history, checkpoint_path = train_model(
        model, train_loader, val_loader, output_dir, epochs, lr, grad_weight
    )

    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    metrics = evaluate_image_model(
        model,
        test_loader,
        metadata,
        device=device,
        desc="Residual U-Net test",
        max_batches=eval_max_batches,
    )
    print_metrics("Test metrics in Kelvin", metrics)

    save_curve(history, output_dir)
    save_prediction_plot(model, test_loader, metadata, output_dir)

    summary = {
        "model": "Residual U-Net (Proposed)",
        "checkpoint": str(checkpoint_path),
        "data_dir": str(data_dir),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "learning_rate": lr,
        "gradient_loss_weight": grad_weight,
        "training_time_sec": history["training_time_sec"],
        "metrics": metrics,
        "history": history,
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Training complete.")
