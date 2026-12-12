"""Shared metrics for Task 2 typhoon track prediction."""

from __future__ import annotations

import numpy as np
import torch


LAT_SCALE = 60.0
LON_OFFSET = 100.0
LON_SCALE = 80.0


def to_numpy(arr):
    if torch.is_tensor(arr):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def denormalize_positions(pos):
    arr = to_numpy(pos).astype(np.float64, copy=True)
    arr[..., 0] = arr[..., 0] * LAT_SCALE
    arr[..., 1] = arr[..., 1] * LON_SCALE + LON_OFFSET
    return arr


def haversine_errors_km(pred, target):
    pred = denormalize_positions(pred)
    target = denormalize_positions(target)
    pred_lat = np.deg2rad(pred[..., 0])
    pred_lon = np.deg2rad(pred[..., 1])
    true_lat = np.deg2rad(target[..., 0])
    true_lon = np.deg2rad(target[..., 1])
    dlat = true_lat - pred_lat
    dlon = true_lon - pred_lon
    a = np.sin(dlat / 2.0) ** 2 + np.cos(pred_lat) * np.cos(true_lat) * np.sin(dlon / 2.0) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def track_metrics(pred, target):
    pred_np = to_numpy(pred)
    target_np = to_numpy(target)
    errors = haversine_errors_km(pred_np, target_np)
    metrics = {
        "mse": float(np.mean((pred_np - target_np) ** 2)),
        "mean_haversine_km": float(np.mean(errors)),
    }
    for idx, hours in enumerate([6, 12, 18, 24]):
        if errors.shape[-1] > idx:
            metrics[f"error_{hours}h_km"] = float(np.mean(errors[:, idx]))
    return metrics
