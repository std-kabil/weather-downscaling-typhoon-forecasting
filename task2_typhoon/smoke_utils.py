"""Shared processed-data smoke-test runner for Task 2 typhoon models."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

try:
    from .metrics import track_metrics
except ImportError:
    from metrics import track_metrics


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "processed" / "typhoon"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "task2_typhoon"


class ProcessedTyphoonDataset(Dataset):
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.X = np.load(self.data_dir / "X.npy")
        self.y = np.load(self.data_dir / "y.npy")

    def __len__(self):
        return int(len(self.X))

    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx]).float(), torch.from_numpy(self.y[idx]).float()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split_indices(data_dir: Path) -> dict[str, list[int]]:
    payload = json.loads((Path(data_dir) / "split_indices.json").read_text(encoding="utf-8"))
    return payload["indices"]


def build_processed_loaders(data_dir: Path, batch_size: int, max_samples: int | None, seed: int):
    dataset = ProcessedTyphoonDataset(data_dir)
    split_indices = load_split_indices(data_dir)
    generator = torch.Generator().manual_seed(seed)
    loaders = {}
    counts = {}
    for name, indices in split_indices.items():
        chosen = list(indices)
        if max_samples is not None:
            chosen = chosen[:max_samples]
        counts[name] = len(chosen)
        loaders[name] = DataLoader(
            Subset(dataset, chosen),
            batch_size=batch_size,
            shuffle=(name == "train"),
            generator=generator if name == "train" else None,
            num_workers=0,
        )
    return loaders, counts


def parse_common_args(model_name: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"Smoke-test {model_name} on processed IBTrACS data.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT / model_name)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--model-profile", choices=["smoke", "baseline"], default="smoke")
    parser.add_argument("--save-checkpoint", action="store_true")
    return parser.parse_args()


def _predict(model_name: str, model, x):
    if model_name == "lstm":
        return model(x, teacher_forcing_ratio=0.0)
    if model_name == "transformer":
        return model(x)
    return model(x)


def _build_model(model_name: str, model_profile: str = "smoke"):
    if model_name == "cnn":
        module = importlib.import_module("task2_typhoon.typhoon_cnn")
        channels = [64, 128, 256] if model_profile == "baseline" else [16, 32]
        return module.TyphoonCNN(input_len=12, num_features=4, output_len=4, channels=channels)
    if model_name == "lstm":
        module = importlib.import_module("task2_typhoon.typhoon_lstm")
        hidden_size = 128 if model_profile == "baseline" else 32
        num_layers = 2 if model_profile == "baseline" else 1
        return module.TyphoonSeq2SeqLSTM(input_size=4, hidden_size=hidden_size, num_encoder_layers=num_layers, output_size=2, output_len=4)
    if model_name == "transformer":
        module = importlib.import_module("task2_typhoon.typhoon_transformer")
        d_model = 128 if model_profile == "baseline" else 32
        enc_layers = 4 if model_profile == "baseline" else 1
        dec_layers = 2 if model_profile == "baseline" else 1
        return module.TyphoonTransformer(
            input_size=4,
            d_model=d_model,
            nhead=4 if model_profile == "smoke" else 8,
            num_encoder_layers=enc_layers,
            num_decoder_layers=dec_layers,
            output_size=2,
            output_len=4,
        )
    if model_name == "diffusion":
        module = importlib.import_module("task2_typhoon.typhoon_diffusion")
        d_model = 64 if model_profile == "baseline" else 32
        num_layers = 3 if model_profile == "baseline" else 1
        timesteps = 50 if model_profile == "baseline" else 10
        denoiser = module.TrajectoryDenoiser(output_len=4, output_size=2, input_len=12, input_size=4, d_model=d_model, nhead=4, num_layers=num_layers)
        return module.TyphoonDDPM(denoiser, num_timesteps=timesteps)
    if model_name == "gan":
        module = importlib.import_module("task2_typhoon.typhoon_gan")
        hidden_size = 128 if model_profile == "baseline" else 32
        noise_dim = 32 if model_profile == "baseline" else 8
        return (
            module.TyphoonGenerator(input_len=12, input_size=4, noise_dim=noise_dim, output_len=4, hidden_size=hidden_size),
            module.TyphoonDiscriminator(input_len=12, input_size=4, output_len=4, hidden_size=hidden_size),
        )
    raise ValueError(f"Unknown model: {model_name}")


def _plot_curve(losses: list[float], save_path: Path) -> None:
    import matplotlib.pyplot as plt

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(losses) + 1), losses, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Training loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def _plot_prediction(history, target, pred, save_path: Path, title: str) -> None:
    try:
        from .typhoon_utils import plot_prediction
    except ImportError:
        from typhoon_utils import plot_prediction

    plot_prediction(history, target, pred, str(save_path), title=title)


def _evaluate_model(model_name: str, model, loader, device: torch.device):
    preds, targets = [], []
    with torch.no_grad():
        for x_b, y_b in loader:
            x_b = x_b.to(device)
            pred = _predict(model_name, model, x_b)
            preds.append(pred.detach().cpu())
            targets.append(y_b.detach().cpu())
    return torch.cat(preds), torch.cat(targets)


def _train_supervised(model_name: str, model, loaders, epochs: int, device: torch.device):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(epochs):
        model.train()
        total, count = 0.0, 0
        for x_b, y_b in loaders["train"]:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            pred = model(x_b, y_b) if model_name == "transformer" else (
                model(x_b, teacher_forcing_ratio=0.5, target=y_b) if model_name == "lstm" else model(x_b)
            )
            loss = torch.nn.functional.mse_loss(pred, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.item()) * x_b.shape[0]
            count += x_b.shape[0]
        losses.append(total / max(1, count))
    preds, targets = _evaluate_model(model_name, model, loaders["test"], device)
    return model, losses, track_metrics(preds, targets), preds


def _train_diffusion(ddpm, loaders, epochs: int, device: torch.device):
    ddpm.model = ddpm.model.to(device)
    optimizer = torch.optim.Adam(ddpm.model.parameters(), lr=1e-3)
    losses = []
    for _ in range(epochs):
        ddpm.model.train()
        total, count = 0.0, 0
        for x_b, y_b in loaders["train"]:
            x_b, y_b = x_b.to(device), y_b.to(device)
            t = torch.randint(0, ddpm.T, (y_b.shape[0],), device=device)
            optimizer.zero_grad()
            loss = ddpm.p_losses(y_b, x_b, t)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * x_b.shape[0]
            count += x_b.shape[0]
        losses.append(total / max(1, count))
    preds, targets = [], []
    ddpm.model.eval()
    with torch.no_grad():
        for x_b, y_b in loaders["test"]:
            samples = ddpm.sample(x_b.to(device), n_samples=2)
            preds.append(samples.mean(dim=0).detach().cpu())
            targets.append(y_b)
    preds_t = torch.cat(preds)
    return ddpm.model, losses, track_metrics(preds_t, torch.cat(targets)), preds_t


def _train_gan(nets, loaders, epochs: int, device: torch.device):
    from task2_typhoon.typhoon_gan import compute_gradient_penalty

    net_g, net_d = nets[0].to(device), nets[1].to(device)
    opt_g = torch.optim.Adam(net_g.parameters(), lr=1e-3, betas=(0.0, 0.9))
    opt_d = torch.optim.Adam(net_d.parameters(), lr=1e-3, betas=(0.0, 0.9))
    losses = []
    for _ in range(epochs):
        total, count = 0.0, 0
        for x_b, y_b in loaders["train"]:
            x_b, y_b = x_b.to(device), y_b.to(device)
            opt_d.zero_grad()
            fake = net_g(x_b).detach()
            gp = compute_gradient_penalty(net_d, x_b, y_b, fake, device)
            d_loss = -net_d(x_b, y_b).mean() + net_d(x_b, fake).mean() + gp
            d_loss.backward()
            opt_d.step()
            opt_g.zero_grad()
            fake = net_g(x_b)
            g_loss = -net_d(x_b, fake).mean() + torch.nn.functional.mse_loss(fake, y_b)
            g_loss.backward()
            opt_g.step()
            total += float(g_loss.item()) * x_b.shape[0]
            count += x_b.shape[0]
        losses.append(total / max(1, count))
    preds, targets = _evaluate_model("gan", net_g, loaders["test"], device)
    return net_g, losses, track_metrics(preds, targets), preds


def run_model(model_name: str, args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    loaders, split_counts = build_processed_loaders(args.data_dir, args.batch_size, args.max_samples, args.seed)
    start = time.time()
    model_profile = getattr(args, "model_profile", "smoke")
    model = _build_model(model_name, model_profile=model_profile)
    if model_name == "diffusion":
        trained_model, losses, metrics, preds = _train_diffusion(model, loaders, args.epochs, device)
    elif model_name == "gan":
        trained_model, losses, metrics, preds = _train_gan(model, loaders, args.epochs, device)
    else:
        trained_model, losses, metrics, preds = _train_supervised(model_name, model, loaders, args.epochs, device)
    metrics.update(
        {
            "model": model_name,
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "max_samples": args.max_samples,
            "device": str(device),
            "model_profile": model_profile,
            "split_counts": split_counts,
            "runtime_seconds": round(time.time() - start, 3),
        }
    )
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output_dir / "run_log.txt").write_text(
        "\n".join(
            [
                f"model={model_name}",
                f"data_dir={args.data_dir}",
                f"epochs={args.epochs}",
                f"batch_size={args.batch_size}",
                f"max_samples={args.max_samples}",
                f"device={device}",
                f"model_profile={model_profile}",
                f"train_losses={losses}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    _plot_curve(losses, output_dir / "training_curve.png")
    x_one, y_one = next(iter(loaders["test"]))
    _plot_prediction(x_one[:1], y_one[:1], preds[:1], output_dir / "prediction_plot.png", f"{model_name.upper()} {model_profile} prediction")
    if getattr(args, "save_checkpoint", False):
        checkpoint_dir = output_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        if model_name == "gan":
            torch.save({"generator": trained_model.state_dict()}, checkpoint_dir / f"{model_name}_baseline.pt")
        else:
            torch.save(trained_model.state_dict(), checkpoint_dir / f"{model_name}_baseline.pt")
    return metrics


def main_for_model(model_name: str) -> None:
    args = parse_common_args(model_name)
    with contextlib.redirect_stdout(sys.stdout):
        metrics = run_model(model_name, args)
    print(json.dumps(metrics, indent=2))
