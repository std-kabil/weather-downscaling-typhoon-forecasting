"""Run Task 2 typhoon smoke tests for all provided models."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "processed" / "typhoon"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "task2_typhoon"
MODELS = {
    "cnn": "task2_typhoon.typhoon_cnn",
    "lstm": "task2_typhoon.typhoon_lstm",
    "transformer": "task2_typhoon.typhoon_transformer",
    "diffusion": "task2_typhoon.typhoon_diffusion",
    "gan": "task2_typhoon.typhoon_gan",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run smoke tests for Task 2 typhoon models.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_dataset_summary(data_dir: Path) -> dict:
    summary_path = data_dir / "dataset_summary.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))
    return {"error": f"Missing {summary_path}"}


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    commands = []
    results = {}

    for model_name, module_name in MODELS.items():
        output_dir = args.output_root / model_name
        cmd = [
            sys.executable,
            "-m",
            module_name,
            "--smoke-test",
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
            "--max-samples",
            str(args.max_samples),
        ]
        commands.append(" ".join(cmd))
        proc = subprocess.run(cmd, cwd=REPO_ROOT, text=True, capture_output=True, check=False)
        (output_dir / "subprocess_stdout.txt").parent.mkdir(parents=True, exist_ok=True)
        (output_dir / "subprocess_stdout.txt").write_text(proc.stdout, encoding="utf-8")
        (output_dir / "subprocess_stderr.txt").write_text(proc.stderr, encoding="utf-8")
        results[model_name] = {
            "passed": proc.returncode == 0,
            "returncode": proc.returncode,
            "error": proc.stderr.strip()[-2000:] if proc.returncode != 0 else "",
        }

    summary = load_dataset_summary(args.data_dir)
    status_lines = [
        "# Task 2 Typhoon Smoke Test Status",
        "",
        "## Preprocessing Status",
        f"- Data directory: `{args.data_dir}`",
        f"- X shape: `{summary.get('X_shape')}`",
        f"- y shape: `{summary.get('y_shape')}`",
        f"- Split counts: `{summary.get('split_counts')}`",
        f"- Split method: `{summary.get('split_method')}`",
        "",
        "## Model Smoke Tests",
    ]
    for model_name, result in results.items():
        state = "passed" if result["passed"] else "failed"
        status_lines.append(f"- {model_name}: {state}")
        if result["error"]:
            status_lines.append(f"  Error: `{result['error']}`")
    status_lines.extend(
        [
            "",
            "## Exact Commands Used",
            "```bash",
            f"{sys.executable} task2_typhoon/preprocess_ibtracs.py --input data/raw/ibtracs/ibtracs_wp.csv --output-dir data/processed/typhoon_quick --input-len 12 --output-len 4 --split-method storm_id --seed {args.seed} --max-storms 20",
            f"{sys.executable} task2_typhoon/preprocess_ibtracs.py --input data/raw/ibtracs/ibtracs_wp.csv --output-dir data/processed/typhoon --input-len 12 --output-len 4 --split-method storm_id --seed {args.seed}",
            *commands,
            "```",
            "",
            "## Next Recommended Step",
            "Review the smoke-test outputs, then run short controlled baseline experiments for the provided Task 2 models using the same processed split.",
        ]
    )
    (args.output_root / "SMOKE_TEST_STATUS.md").write_text("\n".join(status_lines) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0 if all(result["passed"] for result in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
