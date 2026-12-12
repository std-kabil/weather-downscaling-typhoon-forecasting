"""Run short controlled Task 2 baseline experiments for provided models."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "processed" / "typhoon"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "task2_typhoon" / "baselines"
MODELS = {
    "cnn": "task2_typhoon.typhoon_cnn",
    "lstm": "task2_typhoon.typhoon_lstm",
    "transformer": "task2_typhoon.typhoon_transformer",
    "diffusion": "task2_typhoon.typhoon_diffusion",
    "gan": "task2_typhoon.typhoon_gan",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run controlled short baselines for Task 2 typhoon models.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    dataset_summary = load_json(args.data_dir / "dataset_summary.json")
    commands = []
    results = {}

    for model_name, module_name in MODELS.items():
        output_dir = args.output_root / model_name
        cmd = [
            sys.executable,
            "-m",
            module_name,
            "--data-dir",
            str(args.data_dir),
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--output-dir",
            str(output_dir),
            "--seed",
            str(args.seed),
            "--device",
            args.device,
            "--model-profile",
            "baseline",
            "--save-checkpoint",
        ]
        if args.max_samples is not None:
            cmd.extend(["--max-samples", str(args.max_samples)])
        commands.append(" ".join(cmd))
        output_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(cmd, cwd=REPO_ROOT, text=True, capture_output=True, check=False)
        (output_dir / "subprocess_stdout.txt").write_text(proc.stdout, encoding="utf-8")
        (output_dir / "subprocess_stderr.txt").write_text(proc.stderr, encoding="utf-8")
        metrics = load_json(output_dir / "metrics.json")
        results[model_name] = {
            "passed": proc.returncode == 0,
            "returncode": proc.returncode,
            "metrics": metrics,
            "error": proc.stderr.strip()[-2000:] if proc.returncode != 0 else "",
        }

    lines = [
        "# Task 2 Baseline Experiment Status",
        "",
        "## Scope",
        "- Task: TC / typhoon prediction only.",
        "- Dataset: existing processed IBTrACS WP arrays in `data/processed/typhoon`.",
        "- Split: saved storm-ID split from preprocessing; no random window leakage across train/val/test.",
        "- Run type: short controlled baseline, not final full training.",
        "",
        "## Dataset",
        f"- X shape: `{dataset_summary.get('X_shape')}`",
        f"- y shape: `{dataset_summary.get('y_shape')}`",
        f"- Split counts: `{dataset_summary.get('split_counts')}`",
        "",
        "## Configuration",
        f"- Epochs per model: `{args.epochs}`",
        f"- Batch size: `{args.batch_size}`",
        f"- Max samples per split: `{args.max_samples}`",
        f"- Seed: `{args.seed}`",
        f"- Requested device: `{args.device}`",
        "",
        "## Results",
    ]
    for model_name, result in results.items():
        status = "passed" if result["passed"] else "failed"
        metrics = result["metrics"]
        lines.append(f"- {model_name}: {status}")
        if metrics:
            lines.append(
                "  "
                + ", ".join(
                    [
                        f"MSE={metrics.get('mse')}",
                        f"mean_haversine_km={metrics.get('mean_haversine_km')}",
                        f"24h_error_km={metrics.get('error_24h_km')}",
                        f"runtime_seconds={metrics.get('runtime_seconds')}",
                    ]
                )
            )
        if result["error"]:
            lines.append(f"  Error: `{result['error']}`")
    lines.extend(
        [
            "",
            "## Outputs",
            f"- Metrics, plots, logs, and checkpoints are under `{args.output_root}`.",
            "",
            "## Exact Commands Used",
            "```bash",
            *commands,
            "```",
            "",
            "## Next Recommended Step",
            "Inspect baseline metrics and plots, then decide whether to run longer baselines or move to the improved Task 2 model design.",
        ]
    )
    (args.output_root / "BASELINE_STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0 if all(result["passed"] for result in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
