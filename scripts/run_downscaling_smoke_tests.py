#!/usr/bin/env python3
"""Run short smoke tests for Task 1 downscaling models.

This script intentionally refuses to run if the processed ERA5 arrays are not
already present. It should be used only after preprocessing has created the
shared train/val/test split.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "processed" / "downscaling"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "task1_downscaling"

MODELS = {
    "cnn": "task1_downscaling/downscaling_cnn.py",
    "lstm": "task1_downscaling/downscaling_lstm.py",
    "transformer": "task1_downscaling/downscaling_transformer.py",
    "diffusion": "task1_downscaling/downscaling_diffusion.py",
    "gan": "task1_downscaling/downscaling_gan.py",
}

REQUIRED_PROCESSED = [
    "metadata.json",
    "train_lr.npy",
    "train_hr.npy",
    "train_time.npy",
    "val_lr.npy",
    "val_hr.npy",
    "val_time.npy",
    "test_lr.npy",
    "test_hr.npy",
    "test_time.npy",
]


def processed_data_ready(data_dir: Path) -> bool:
    return all((data_dir / name).exists() for name in REQUIRED_PROCESSED)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Task 1 downscaling smoke tests.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--eval-max-batches", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODELS),
        default=["cnn", "lstm", "transformer", "diffusion", "gan"],
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not processed_data_ready(data_dir):
        missing = [name for name in REQUIRED_PROCESSED if not (data_dir / name).exists()]
        print(f"Processed Task 1 data is not ready: {data_dir}", file=sys.stderr)
        print("Missing files:", file=sys.stderr)
        for name in missing:
            print(f"  - {name}", file=sys.stderr)
        print(
            "\nCreate the shared split first with:\n"
            "  python task1_downscaling/download_data.py "
            "--raw-dir data/raw/era5 --output-dir data/processed/downscaling",
            file=sys.stderr,
        )
        return 2

    output_dir.mkdir(parents=True, exist_ok=True)
    base_env = os.environ.copy()
    base_env.update(
        {
            "DOWNSCALING_DATA_DIR": str(data_dir),
            "DOWNSCALING_OUTPUT_DIR": str(output_dir),
            "DOWNSCALING_EPOCHS": str(args.epochs),
            "DOWNSCALING_BATCH_SIZE": str(args.batch_size),
            "DOWNSCALING_MAX_SAMPLES": str(args.max_samples),
            "DOWNSCALING_EVAL_MAX_BATCHES": str(args.eval_max_batches),
            "DOWNSCALING_NUM_WORKERS": str(args.num_workers),
        }
    )

    failures: list[str] = []
    for model_name in args.models:
        script = REPO_ROOT / MODELS[model_name]
        print(f"\n=== Running {model_name} smoke test ===")
        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=REPO_ROOT,
            env=base_env,
            check=False,
        )
        if result.returncode != 0:
            failures.append(model_name)

    if failures:
        print(f"\nSmoke tests failed for: {', '.join(failures)}", file=sys.stderr)
        return 1

    print("\nAll requested Task 1 smoke tests completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
