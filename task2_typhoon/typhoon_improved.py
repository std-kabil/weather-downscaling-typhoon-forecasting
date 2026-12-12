"""Improved Task 2 typhoon predictor.

The model keeps the existing processed IBTrACS split and adds two conservative
improvements over the provided baselines:
- derived kinematic input features from the existing lat/lon/wind/pressure history
- residual prediction around a motion-persistence forecast from the last observed step
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

try:
    from .metrics import track_metrics
    from .smoke_utils import DEFAULT_DATA_DIR, ProcessedTyphoonDataset, build_processed_loaders
    from .typhoon_utils import plot_prediction
except ImportError:
    from metrics import track_metrics
    from smoke_utils import DEFAULT_DATA_DIR, ProcessedTyphoonDataset, build_processed_loaders
    from typhoon_utils import plot_prediction


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "task2_typhoon" / "improved_model"
BASELINE_DIR = REPO_ROOT / "outputs" / "task2_typhoon" / "baselines"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def augment_kinematics(x: torch.Tensor) -> torch.Tensor:
    deltas = torch.zeros_like(x)
    deltas[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
    return torch.cat([x, deltas], dim=-1)


def persistence_forecast(x: torch.Tensor, output_len: int) -> torch.Tensor:
    last_pos = x[:, -1:, :2]
    last_delta = x[:, -1:, :2] - x[:, -2:-1, :2]
    steps = torch.arange(1, output_len + 1, device=x.device, dtype=x.dtype).view(1, output_len, 1)
    return last_pos + steps * last_delta


class ResidualKinematicGRU(nn.Module):
    def __init__(self, input_size: int = 8, hidden_size: int = 128, num_layers: int = 2, output_len: int = 4, dropout: float = 0.15):
        super().__init__()
        self.output_len = output_len
        self.encoder = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_len * 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_aug = augment_kinematics(x)
        outputs, _ = self.encoder(x_aug)
        pooled = outputs[:, -1]
        residual = self.head(pooled).view(x.shape[0], self.output_len, 2)
        return persistence_forecast(x, self.output_len) + residual


def evaluate(model: nn.Module, loader, device: torch.device) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    preds, targets, histories = [], [], []
    with torch.no_grad():
        for x_b, y_b in loader:
            x_b = x_b.to(device)
            pred = model(x_b)
            preds.append(pred.detach().cpu())
            targets.append(y_b.detach().cpu())
            histories.append(x_b.detach().cpu())
    pred_t = torch.cat(preds)
    target_t = torch.cat(targets)
    history_t = torch.cat(histories)
    return track_metrics(pred_t, target_t), pred_t, target_t, history_t


def evaluate_persistence(loader, device: torch.device) -> dict:
    preds, targets = [], []
    with torch.no_grad():
        for x_b, y_b in loader:
            pred = persistence_forecast(x_b.to(device), y_b.shape[1])
            preds.append(pred.detach().cpu())
            targets.append(y_b.detach().cpu())
    return track_metrics(torch.cat(preds), torch.cat(targets))


def load_baseline_metrics(baseline_dir: Path) -> dict:
    metrics = {}
    for path in sorted(baseline_dir.glob("*/metrics.json")):
        metrics[path.parent.name] = json.loads(path.read_text(encoding="utf-8"))
    return metrics


def plot_training_curves(train_losses: list[float], val_errors: list[float], save_path: Path) -> None:
    import matplotlib.pyplot as plt

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    epochs = np.arange(1, len(train_losses) + 1)
    ax1.plot(epochs, train_losses, marker="o", color="#2563eb", label="Train MSE")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train MSE")
    ax1.grid(True, alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(epochs, val_errors, marker="s", color="#dc2626", label="Val km")
    ax2.set_ylabel("Val mean Haversine km")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="upper right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_comparison(metrics: dict, baseline_metrics: dict, save_path: Path) -> None:
    import matplotlib.pyplot as plt

    rows = {
        name: data["mean_haversine_km"]
        for name, data in baseline_metrics.items()
        if "mean_haversine_km" in data
    }
    rows["improved_model"] = metrics["mean_haversine_km"]
    names = list(rows)
    values = [rows[name] for name in names]
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4.5))
    colors = ["#64748b"] * len(names)
    colors[-1] = "#16a34a"
    plt.bar(names, values, color=colors)
    plt.ylabel("Mean Haversine track error (km)")
    plt.xticks(rotation=25, ha="right")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def train(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    loaders, split_counts = build_processed_loaders(args.data_dir, args.batch_size, args.max_samples, args.seed)

    model = ResidualKinematicGRU(hidden_size=args.hidden_size, num_layers=args.num_layers, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    best_val_error = float("inf")
    train_losses: list[float] = []
    val_errors: list[float] = []
    start = time.time()

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        total_count = 0
        for x_b, y_b in loaders["train"]:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            pred = model(x_b)
            loss = nn.functional.mse_loss(pred, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * x_b.shape[0]
            total_count += x_b.shape[0]
        scheduler.step()
        train_losses.append(total_loss / max(1, total_count))
        val_metrics, _, _, _ = evaluate(model, loaders["val"], device)
        val_errors.append(val_metrics["mean_haversine_km"])
        if val_metrics["mean_haversine_km"] < best_val_error:
            best_val_error = val_metrics["mean_haversine_km"]
            checkpoint_dir = output_dir / "checkpoints"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), checkpoint_dir / "improved_model_best.pt")

    test_metrics, preds, targets, histories = evaluate(model, loaders["test"], device)
    persistence_metrics = evaluate_persistence(loaders["test"], device)
    baseline_metrics = load_baseline_metrics(Path(args.baseline_dir))
    best_baseline_name = min(
        baseline_metrics,
        key=lambda name: baseline_metrics[name].get("mean_haversine_km", float("inf")),
    ) if baseline_metrics else None
    best_baseline = baseline_metrics.get(best_baseline_name, {}) if best_baseline_name else {}
    if best_baseline:
        test_metrics["best_baseline_model"] = best_baseline_name
        test_metrics["best_baseline_mean_haversine_km"] = best_baseline.get("mean_haversine_km")
        test_metrics["mean_haversine_improvement_vs_best_baseline_km"] = (
            best_baseline.get("mean_haversine_km") - test_metrics["mean_haversine_km"]
        )
        test_metrics["mean_haversine_improvement_vs_best_baseline_pct"] = (
            100.0 * (best_baseline.get("mean_haversine_km") - test_metrics["mean_haversine_km"]) / best_baseline.get("mean_haversine_km")
        )
    test_metrics.update(
        {
            "model": "improved_residual_kinematic_gru",
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "max_samples": args.max_samples,
            "seed": args.seed,
            "device": str(device),
            "split_counts": split_counts,
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "runtime_seconds": round(time.time() - start, 3),
            "persistence_reference": persistence_metrics,
        }
    )
    (output_dir / "metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    (output_dir / "baseline_metrics_used.json").write_text(json.dumps(baseline_metrics, indent=2), encoding="utf-8")
    (output_dir / "run_log.txt").write_text(
        "\n".join(
            [
                f"data_dir={args.data_dir}",
                f"baseline_dir={args.baseline_dir}",
                f"epochs={args.epochs}",
                f"batch_size={args.batch_size}",
                f"max_samples={args.max_samples}",
                f"seed={args.seed}",
                f"device={device}",
                f"train_losses={train_losses}",
                f"val_mean_haversine_km={val_errors}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    plot_training_curves(train_losses, val_errors, output_dir / "training_curve.png")
    plot_prediction(histories[:1], targets[:1], preds[:1], str(output_dir / "prediction_plot.png"), title="Improved residual GRU prediction")
    if baseline_metrics:
        plot_comparison(test_metrics, baseline_metrics, output_dir / "baseline_comparison.png")
    write_status_note(output_dir, test_metrics, baseline_metrics, args)
    return test_metrics


def write_status_note(output_dir: Path, metrics: dict, baseline_metrics: dict, args: argparse.Namespace) -> None:
    lines = [
        "# Task 2 Improved Model Status",
        "",
        "## Scope",
        "- Task 2 typhoon prediction only.",
        "- Uses the existing processed IBTrACS split in `data/processed/typhoon`.",
        "- This is an experiment status note, not the final report.",
        "",
        "## Model",
        "- Improved model: residual kinematic GRU.",
        "- Inputs: original normalized lat/lon/wind/pressure plus derived first differences.",
        "- Output: residual corrections added to a motion-persistence forecast.",
        "",
        "## Configuration",
        f"- Epochs: `{args.epochs}`",
        f"- Batch size: `{args.batch_size}`",
        f"- Seed: `{args.seed}`",
        f"- Device: `{metrics.get('device')}`",
        "",
        "## Improved Model Metrics",
        f"- MSE: `{metrics.get('mse')}`",
        f"- Mean Haversine km: `{metrics.get('mean_haversine_km')}`",
        f"- 6h error km: `{metrics.get('error_6h_km')}`",
        f"- 12h error km: `{metrics.get('error_12h_km')}`",
        f"- 18h error km: `{metrics.get('error_18h_km')}`",
        f"- 24h error km: `{metrics.get('error_24h_km')}`",
        "",
        "## Baseline Comparison",
    ]
    for name, data in baseline_metrics.items():
        lines.append(
            f"- {name}: mean `{data.get('mean_haversine_km')}` km, 24h `{data.get('error_24h_km')}` km"
        )
    if metrics.get("best_baseline_model"):
        lines.extend(
            [
                "",
                f"Best baseline: `{metrics['best_baseline_model']}`",
                f"Mean Haversine improvement: `{metrics['mean_haversine_improvement_vs_best_baseline_km']}` km",
                f"Mean Haversine improvement percent: `{metrics['mean_haversine_improvement_vs_best_baseline_pct']}`",
            ]
        )
    lines.extend(
        [
            "",
            "## Persistence Reference",
            "- This is the untrained motion-persistence forecast that the improved model predicts residual corrections around.",
            f"- Mean Haversine km: `{metrics.get('persistence_reference', {}).get('mean_haversine_km')}`",
            f"- 24h error km: `{metrics.get('persistence_reference', {}).get('error_24h_km')}`",
            "",
            "## Outputs",
            f"- Output directory: `{output_dir}`",
            "- Saved files include metrics, run log, training curve, prediction plot, comparison plot, and best checkpoint.",
            "",
            "## Next Recommended Step",
            "Inspect the improved model plots and metrics, then either run a longer controlled Task 2 experiment or start the Task 2 report outline after all experiment runs are finalized.",
        ]
    )
    (output_dir / "IMPROVED_MODEL_STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the improved Task 2 typhoon model.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--baseline-dir", type=Path, default=BASELINE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    return parser.parse_args()


def main() -> None:
    metrics = train(parse_args())
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
