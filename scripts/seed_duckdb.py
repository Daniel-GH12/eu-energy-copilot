"""CLI script to generate the reproducible Spot vs. PVPC DuckDB warehouse."""

from __future__ import annotations

import argparse
from pathlib import Path

from eu_energy_copilot.analytics.seed import seed_energy_duckdb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seed reproducible Spanish OMIE Spot vs. REE PVPC DuckDB marts (2024-2025)."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/warehouse/eu_energy.duckdb"),
        help="Target DuckDB file path.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed.",
    )
    parser.add_argument(
        "--export-parquet-dir",
        type=Path,
        default=None,
        help="Optional directory to export marts as Parquet for eu-energy-lakehouse interoperability.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = seed_energy_duckdb(
        args.output,
        seed=args.seed,
        export_parquet_dir=args.export_parquet_dir,
    )
    print(f"Seeded DuckDB warehouse at: {summary.db_path}")
    print(
        f"Rows -> hourly: {summary.hourly_rows:,} | daily: {summary.daily_rows:,} | "
        f"monthly_period: {summary.monthly_period_rows:,}"
    )
    print(f"Coverage: {summary.date_min} to {summary.date_max}")
    print(
        f"2024 avg Spot/PVPC: {summary.avg_spot_2024:.2f} / {summary.avg_pvpc_2024:.2f} EUR/MWh"
    )
    print(
        f"2025 avg Spot/PVPC: {summary.avg_spot_2025:.2f} / {summary.avg_pvpc_2025:.2f} EUR/MWh"
    )
    print(f"Zero or negative Spot hours: {summary.zero_or_neg_spot_hours}")


if __name__ == "__main__":
    main()
