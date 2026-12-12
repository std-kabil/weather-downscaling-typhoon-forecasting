#!/usr/bin/env python3
"""Controlled ERA5 download helper for Task 1 downscaling.

By default this script performs a dry run and prints the annual files that would
be requested. Pass --execute to submit CDS API requests.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "task1_era5_download.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Task 1 ERA5 yearly files.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--years", nargs="*", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually submit CDS requests. Without this flag, only print the plan.",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_request(config: dict, year: int) -> dict:
    return {
        "product_type": "reanalysis",
        "variable": config["variable"],
        "year": str(year),
        "month": config["months"],
        "day": config["days"],
        "time": config["times"],
        "area": config["area"],
        "grid": config["grid"],
        "format": config["format"],
    }


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    output_dir = (args.output_dir or REPO_ROOT / config["output_dir"]).resolve()
    years = args.years if args.years else [int(year) for year in config["years"]]
    output_dir.mkdir(parents=True, exist_ok=True)

    planned = []
    for year in years:
        target = output_dir / config["file_template"].format(year=year)
        if target.exists() and target.stat().st_size > 0 and not args.overwrite:
            print(f"skip existing: {target}")
            continue
        planned.append((year, target, build_request(config, year)))

    if not planned:
        print("No ERA5 files need to be requested.")
        return 0

    print("Task 1 ERA5 annual download plan:")
    for year, target, _request in planned:
        print(f"  {year}: {target}")

    if not args.execute:
        print("\nDry run only. Add --execute to submit these CDS requests.")
        return 0

    import cdsapi

    client = cdsapi.Client()
    for year, target, request in planned:
        print(f"requesting {year}: {target}")
        client.retrieve(config["dataset"], request, str(target))
        print(f"finished {year}: {target} ({target.stat().st_size} bytes)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
