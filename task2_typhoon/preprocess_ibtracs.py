"""Preprocess IBTrACS West Pacific tracks for Task 2 smoke tests.

This follows task2_typhoon/DATA_GUIDE.md:
- skip the IBTrACS units row
- use SID, ISO_TIME, LAT, LON, WMO_WIND, WMO_PRES, NATURE
- keep TS rows with complete numeric position/intensity values
- build 12-step history -> 4-step future lat/lon windows by storm
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REPO_ROOT / "data" / "raw" / "ibtracs" / "ibtracs_wp.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "typhoon"
COLUMNS = ["SID", "ISO_TIME", "LAT", "LON", "WMO_WIND", "WMO_PRES", "NATURE"]
FEATURE_COLUMNS = ["LAT", "LON", "WMO_WIND", "WMO_PRES"]


NORMALIZATION = {
    "lat": {"formula": "lat / 60.0", "scale": 60.0},
    "lon": {"formula": "(lon - 100.0) / 80.0", "offset": 100.0, "scale": 80.0},
    "wind": {"formula": "wind / 100.0", "scale": 100.0},
    "pressure": {"formula": "(pressure - 900.0) / 120.0", "offset": 900.0, "scale": 120.0},
}


def normalize_track(track: np.ndarray) -> np.ndarray:
    out = track.astype(np.float32, copy=True)
    out[:, 0] = track[:, 0] / 60.0
    out[:, 1] = (track[:, 1] - 100.0) / 80.0
    out[:, 2] = track[:, 2] / 100.0
    out[:, 3] = (track[:, 3] - 900.0) / 120.0
    return out


def split_storm_ids(storm_ids: list[str], seed: int) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    shuffled = np.array(sorted(storm_ids), dtype=object)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)
    return {
        "train": shuffled[:n_train].tolist(),
        "val": shuffled[n_train : n_train + n_val].tolist(),
        "test": shuffled[n_train + n_val :].tolist(),
    }


def build_dataset(
    input_path: Path,
    output_dir: Path,
    input_len: int,
    output_len: int,
    split_method: str,
    seed: int,
    max_storms: int | None,
) -> dict:
    if split_method != "storm_id":
        raise ValueError("Only split_method='storm_id' is currently supported.")
    if not input_path.exists():
        raise FileNotFoundError(f"IBTrACS CSV not found: {input_path}")

    df = pd.read_csv(input_path, skiprows=[1], low_memory=False)
    raw_rows = len(df)
    df = df[COLUMNS].copy()
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"], errors="coerce")
    df = df[df["NATURE"] == "TS"].copy()
    df = df.dropna(subset=["ISO_TIME", *FEATURE_COLUMNS])
    df = df.sort_values(["SID", "ISO_TIME"]).reset_index(drop=True)

    grouped = []
    min_track_len = input_len + output_len
    for sid, group in df.groupby("SID", sort=True):
        if len(group) >= min_track_len:
            grouped.append((sid, group.reset_index(drop=True)))
    if max_storms is not None:
        grouped = grouped[:max_storms]

    selected_storm_ids = [sid for sid, _ in grouped]
    storm_split = split_storm_ids(selected_storm_ids, seed)
    storm_to_split = {
        sid: split_name
        for split_name, ids in storm_split.items()
        for sid in ids
    }

    samples_x: list[np.ndarray] = []
    samples_y: list[np.ndarray] = []
    sample_storm_ids: list[str] = []
    sample_times: list[str] = []
    split_indices = {"train": [], "val": [], "test": []}
    track_lengths: dict[str, int] = {}

    for sid, group in grouped:
        split_name = storm_to_split[sid]
        track_lengths[sid] = int(len(group))
        track = group[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        times = group["ISO_TIME"].dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy()
        track_norm = normalize_track(track)
        for i in range(len(track_norm) - input_len - output_len + 1):
            sample_idx = len(samples_x)
            samples_x.append(track_norm[i : i + input_len])
            samples_y.append(track_norm[i + input_len : i + input_len + output_len, :2])
            sample_storm_ids.append(sid)
            sample_times.append(str(times[i + input_len]))
            split_indices[split_name].append(sample_idx)

    output_dir.mkdir(parents=True, exist_ok=True)
    X = np.asarray(samples_x, dtype=np.float32)
    y = np.asarray(samples_y, dtype=np.float32)
    np.save(output_dir / "X.npy", X)
    np.save(output_dir / "y.npy", y)
    np.save(output_dir / "storm_ids.npy", np.asarray(sample_storm_ids, dtype=object))
    np.save(output_dir / "times.npy", np.asarray(sample_times, dtype=object))

    summary = {
        "input_csv": str(input_path),
        "raw_rows": int(raw_rows),
        "clean_rows": int(len(df)),
        "selected_storms": int(len(grouped)),
        "min_track_len": int(min_track_len),
        "input_len": int(input_len),
        "output_len": int(output_len),
        "feature_columns": FEATURE_COLUMNS,
        "target_columns": ["future_LAT", "future_LON"],
        "X_shape": list(X.shape),
        "y_shape": list(y.shape),
        "split_method": split_method,
        "split_counts": {k: len(v) for k, v in split_indices.items()},
        "storm_split_counts": {k: len(v) for k, v in storm_split.items()},
        "max_storms": max_storms,
    }
    (output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "normalization_stats.json").write_text(json.dumps(NORMALIZATION, indent=2), encoding="utf-8")
    (output_dir / "split_indices.json").write_text(
        json.dumps({"indices": split_indices, "storm_ids": storm_split}, indent=2),
        encoding="utf-8",
    )
    (output_dir / "track_lengths.json").write_text(json.dumps(track_lengths, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess IBTrACS WP data for typhoon prediction.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--input-len", type=int, default=12)
    parser.add_argument("--output-len", type=int, default=4)
    parser.add_argument("--split-method", choices=["storm_id"], default="storm_id")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-storms", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_dataset(
        input_path=args.input,
        output_dir=args.output_dir,
        input_len=args.input_len,
        output_len=args.output_len,
        split_method=args.split_method,
        seed=args.seed,
        max_storms=args.max_storms,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
