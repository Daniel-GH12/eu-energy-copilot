"""Deterministic generator for reproducible Spanish Spot vs. PVPC DuckDB marts (2024-2025)."""

from __future__ import annotations

import csv
import math
import tempfile
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np

# Spanish national fixed holidays (P3 Valle all day per CNMC Circular 3/2020)
SPANISH_NATIONAL_HOLIDAYS: frozenset[date] = frozenset(
    {
        date(2024, 1, 1),
        date(2024, 1, 6),
        date(2024, 3, 29),
        date(2024, 5, 1),
        date(2024, 8, 15),
        date(2024, 10, 12),
        date(2024, 11, 1),
        date(2024, 12, 6),
        date(2024, 12, 25),
        date(2025, 1, 1),
        date(2025, 1, 6),
        date(2025, 4, 18),
        date(2025, 5, 1),
        date(2025, 8, 15),
        date(2025, 10, 12),
        date(2025, 11, 1),
        date(2025, 12, 6),
        date(2025, 12, 25),
    }
)

# Regulated CNMC 2.0TD access tolls + charges (approximate EUR/MWh by period)
REGULATED_TOLLS_EUR_MWH: dict[str, float] = {
    "P1_PUNTA": 74.20,
    "P2_LLANO": 27.60,
    "P3_VALLE": 4.90,
}

# Monthly baseline OMIP futures basket reference (EUR/MWh) reflecting 2024-2025 Iberian forward curve
MONTHLY_FUTURES_REF: dict[int, float] = {
    1: 78.0,
    2: 66.0,
    3: 48.0,
    4: 41.0,
    5: 44.0,
    6: 58.0,
    7: 72.0,
    8: 79.0,
    9: 71.0,
    10: 68.0,
    11: 84.0,
    12: 92.0,
}


@dataclass(frozen=True, slots=True)
class SeedSummary:
    """Summary metrics produced after seeding the DuckDB analytics warehouse."""

    db_path: Path
    hourly_rows: int
    daily_rows: int
    monthly_period_rows: int
    date_min: str
    date_max: str
    avg_spot_2024: float
    avg_spot_2025: float
    avg_pvpc_2024: float
    avg_pvpc_2025: float
    zero_or_neg_spot_hours: int


def classify_20td_period(dt_cet: datetime) -> tuple[str, bool]:
    """Classify a CET local hour into CNMC 2.0TD tariff period (P1_PUNTA, P2_LLANO, P3_VALLE)."""
    is_weekend = dt_cet.weekday() >= 5
    if is_weekend or dt_cet.date() in SPANISH_NATIONAL_HOLIDAYS:
        return "P3_VALLE", is_weekend
    hour = dt_cet.hour
    if hour < 8:
        return "P3_VALLE", False
    if (10 <= hour < 14) or (18 <= hour < 22):
        return "P1_PUNTA", False
    return "P2_LLANO", False


def seed_energy_duckdb(
    db_path: Path | str,
    *,
    start_year: int = 2024,
    end_year: int = 2025,
    seed: int = 42,
    export_parquet_dir: Path | None = None,
) -> SeedSummary:
    """Create a reproducible DuckDB warehouse with Spot vs. PVPC marts compatible with eu-energy-lakehouse."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()

    rng = np.random.default_rng(seed)

    start_cet = datetime(start_year, 1, 1, 0, 0)
    end_cet = datetime(end_year, 12, 31, 23, 0)
    total_hours = int((end_cet - start_cet).total_seconds() // 3600) + 1

    hourly_records: list[tuple[object, ...]] = []
    # Smooth AR(1) weather / gas shock process for realistic multi-day market regimes
    spot_regime = 0.0
    wind_regime = 0.0

    for idx in range(total_hours):
        ts_cet = start_cet + timedelta(hours=idx)
        # Approximate CET/CEST offset (+1 winter, +2 April-October)
        cet_offset = 2 if 4 <= ts_cet.month <= 10 else 1
        ts_utc = (ts_cet - timedelta(hours=cet_offset)).replace(tzinfo=UTC)
        date_cet = ts_cet.date()
        hour_cet = ts_cet.hour
        month = date_cet.month
        day_of_year = date_cet.timetuple().tm_yday

        tariff_period, is_weekend = classify_20td_period(ts_cet)

        # Update persistent market shocks
        spot_regime = 0.96 * spot_regime + float(rng.normal(0.0, 3.2))
        wind_regime = 0.94 * wind_regime + float(rng.normal(0.0, 0.25))
        wind_factor = float(np.clip(0.55 + 0.22 * math.cos(2 * math.pi * (day_of_year - 20) / 365.0) + wind_regime, 0.12, 1.0))

        # Solar PV bell curve (higher in spring/summer, peak 12:00-15:00 CET)
        solar_season = 0.65 + 0.35 * math.sin(2 * math.pi * (day_of_year - 80) / 365.0)
        solar_hour = max(0.0, math.sin(math.pi * (hour_cet - 6) / 14.0)) if 6 <= hour_cet <= 20 else 0.0
        solar_pv_mw = round(max(0.0, 18500.0 * solar_season * (solar_hour**1.4) * float(rng.uniform(0.86, 1.08))), 1)
        wind_mw = round(max(600.0, 14500.0 * wind_factor * float(rng.uniform(0.90, 1.10))), 1)

        # System demand (MW): weekday double peak (11:00 and 20:00), lower weekends & night
        demand_season = 29500.0 + 3600.0 * math.cos(2 * math.pi * (day_of_year - 15) / 365.0) + (
            2800.0 if month in (7, 8) else 0.0
        )
        hourly_demand_shape = (
            -0.22
            if hour_cet < 7
            else 0.12
            if 10 <= hour_cet <= 13
            else 0.04
            if 14 <= hour_cet <= 17
            else 0.16
            if 18 <= hour_cet <= 21
            else -0.05
        )
        weekend_mult = 0.87 if is_weekend else 1.0
        system_demand_mw = round(
            max(17500.0, demand_season * (1.0 + hourly_demand_shape) * weekend_mult + float(rng.normal(0.0, 450.0))),
            1,
        )

        # Hydro + other renewables add baseline renewable output
        hydro_other_mw = max(1200.0, 4200.0 * (1.15 if month in (3, 4, 5) else 0.78))
        renewable_mw = solar_pv_mw + wind_mw + hydro_other_mw
        renewable_share_pct = round(float(np.clip((renewable_mw / system_demand_mw) * 100.0, 14.0, 96.0)), 2)

        # OMIE Spot price (EUR/MWh): merit-order depression during high solar/wind hours
        seasonal_base = MONTHLY_FUTURES_REF[month] * (1.0 if ts_cet.year == 2024 else 1.04)
        evening_ramp = 28.0 if 19 <= hour_cet <= 21 else (12.0 if 9 <= hour_cet <= 11 else 0.0)
        solar_cannibalization = -42.0 * solar_hour * (1.35 if month in (3, 4, 5) else 0.90)
        wind_depression = -22.0 * (wind_factor - 0.5)
        weekend_discount = -10.5 if is_weekend else 0.0
        hourly_noise = float(rng.normal(0.0, 6.5))

        raw_spot = seasonal_base + evening_ramp + solar_cannibalization + wind_depression + weekend_discount + spot_regime + hourly_noise
        # Preserve authentic Spanish spring negative/zero spot hours (~-2 to 0 EUR/MWh)
        spot_price = round(float(np.clip(raw_spot, -2.5, 215.0)), 2)

        # RD 446/2023 PVPC transition: 25% futures basket in 2024, 40% in 2025
        futures_weight = 0.25 if ts_cet.year == 2024 else 0.40
        futures_price = MONTHLY_FUTURES_REF[month] * (1.02 if ts_cet.year == 2024 else 1.05)
        indexed_energy_term = (1.0 - futures_weight) * spot_price + futures_weight * futures_price

        # Adjustment services + capacity payments + marketing margin (~11-16 EUR/MWh) + 2.0TD tolls
        adjustment_services = 11.8 + (3.4 if renewable_share_pct > 70.0 else 0.0) + float(rng.uniform(-0.8, 0.8))
        tolls = REGULATED_TOLLS_EUR_MWH[tariff_period]
        # Grid losses multiplier (~1.11 for low-voltage 2.0TD)
        pvpc_price = round(max(12.0, (indexed_energy_term + adjustment_services) * 1.11 + tolls), 2)
        pvpc_spread = round(pvpc_price - spot_price, 2)

        hourly_records.append(
            (
                ts_utc.replace(tzinfo=None),
                date_cet,
                hour_cet,
                tariff_period,
                is_weekend,
                spot_price,
                pvpc_price,
                pvpc_spread,
                futures_weight,
                tolls,
                system_demand_mw,
                renewable_share_pct,
                solar_pv_mw,
                wind_mw,
            )
        )

    conn = duckdb.connect(str(target))
    try:
        conn.execute(
            """
            CREATE TABLE mart_spot_vs_pvpc_hourly (
                timestamp_utc TIMESTAMP NOT NULL,
                date_cet DATE NOT NULL,
                hour_cet INTEGER NOT NULL,
                tariff_period VARCHAR NOT NULL,
                is_weekend BOOLEAN NOT NULL,
                spot_price_eur_mwh DOUBLE NOT NULL,
                pvpc_price_eur_mwh DOUBLE NOT NULL,
                pvpc_spread_eur_mwh DOUBLE NOT NULL,
                futures_basket_weight DOUBLE NOT NULL,
                regulated_tolls_charges_eur_mwh DOUBLE NOT NULL,
                system_demand_mw DOUBLE NOT NULL,
                renewable_share_pct DOUBLE NOT NULL,
                solar_pv_mw DOUBLE NOT NULL,
                wind_mw DOUBLE NOT NULL
            )
            """
        )

        # Bulk-load via DuckDB native C++ CSV reader (~30ms for 17,544 rows, zero extra deps)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            suffix=".csv",
            dir=target.parent,
            delete=False,
        ) as tmp_csv:
            tmp_csv_path = Path(tmp_csv.name)
            writer = csv.writer(tmp_csv)
            writer.writerow(
                [
                    "timestamp_utc",
                    "date_cet",
                    "hour_cet",
                    "tariff_period",
                    "is_weekend",
                    "spot_price_eur_mwh",
                    "pvpc_price_eur_mwh",
                    "pvpc_spread_eur_mwh",
                    "futures_basket_weight",
                    "regulated_tolls_charges_eur_mwh",
                    "system_demand_mw",
                    "renewable_share_pct",
                    "solar_pv_mw",
                    "wind_mw",
                ]
            )
            writer.writerows(hourly_records)

        try:
            csv_posix = tmp_csv_path.as_posix().replace("'", "''")
            conn.execute(
                f"COPY mart_spot_vs_pvpc_hourly FROM '{csv_posix}' (HEADER TRUE, DELIMITER ',')"  # noqa: S608
            )
        finally:
            tmp_csv_path.unlink(missing_ok=True)

        conn.execute(
            """
            CREATE TABLE mart_daily_energy_summary AS
            SELECT
                date_cet,
                strftime(date_cet, '%Y-%m') AS year_month,
                ROUND(AVG(spot_price_eur_mwh), 2) AS avg_spot_eur_mwh,
                ROUND(MIN(spot_price_eur_mwh), 2) AS min_spot_eur_mwh,
                ROUND(MAX(spot_price_eur_mwh), 2) AS max_spot_eur_mwh,
                ROUND(AVG(pvpc_price_eur_mwh), 2) AS avg_pvpc_eur_mwh,
                ROUND(AVG(pvpc_spread_eur_mwh), 2) AS avg_spread_eur_mwh,
                ROUND(COALESCE(STDDEV_POP(spot_price_eur_mwh), 0.0), 2) AS spot_volatility_std,
                ROUND(COALESCE(STDDEV_POP(pvpc_price_eur_mwh), 0.0), 2) AS pvpc_volatility_std,
                CAST(SUM(CASE WHEN spot_price_eur_mwh <= 0.0 THEN 1 ELSE 0 END) AS INTEGER) AS zero_or_negative_spot_hours,
                ROUND(AVG(renewable_share_pct), 2) AS avg_renewable_share_pct
            FROM mart_spot_vs_pvpc_hourly
            GROUP BY date_cet
            ORDER BY date_cet
            """
        )

        conn.execute(
            """
            CREATE TABLE mart_tariff_period_monthly AS
            SELECT
                strftime(date_cet, '%Y-%m') AS year_month,
                tariff_period,
                CAST(COUNT(*) AS INTEGER) AS hours_count,
                ROUND(AVG(spot_price_eur_mwh), 2) AS avg_spot_eur_mwh,
                ROUND(AVG(pvpc_price_eur_mwh), 2) AS avg_pvpc_eur_mwh,
                ROUND(AVG(pvpc_spread_eur_mwh), 2) AS avg_spread_eur_mwh
            FROM mart_spot_vs_pvpc_hourly
            GROUP BY year_month, tariff_period
            ORDER BY year_month, tariff_period
            """
        )

        conn.execute(
            """
            CREATE TABLE lakehouse_metadata (
                dataset_version VARCHAR NOT NULL,
                schema_compat VARCHAR NOT NULL,
                date_min DATE NOT NULL,
                date_max DATE NOT NULL,
                row_count INTEGER NOT NULL,
                seed INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO lakehouse_metadata
            SELECT
                'es-spot-pvpc-2024-2025-v1',
                'eu-energy-lakehouse-marts-v1',
                MIN(date_cet),
                MAX(date_cet),
                CAST(COUNT(*) AS INTEGER),
                ?
            FROM mart_spot_vs_pvpc_hourly
            """,
            [seed],
        )

        if export_parquet_dir is not None:
            export_parquet_dir.mkdir(parents=True, exist_ok=True)
            for table in (
                "mart_spot_vs_pvpc_hourly",
                "mart_daily_energy_summary",
                "mart_tariff_period_monthly",
            ):
                out_file = (export_parquet_dir / f"{table}.parquet").as_posix()
                conn.execute(f"COPY {table} TO '{out_file}' (FORMAT PARQUET)")  # noqa: S608

        stats = conn.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM mart_spot_vs_pvpc_hourly),
                (SELECT COUNT(*) FROM mart_daily_energy_summary),
                (SELECT COUNT(*) FROM mart_tariff_period_monthly),
                (SELECT CAST(MIN(date_cet) AS VARCHAR) FROM mart_spot_vs_pvpc_hourly),
                (SELECT CAST(MAX(date_cet) AS VARCHAR) FROM mart_spot_vs_pvpc_hourly),
                (SELECT ROUND(AVG(spot_price_eur_mwh), 2) FROM mart_spot_vs_pvpc_hourly WHERE EXTRACT(YEAR FROM date_cet) = 2024),
                (SELECT ROUND(AVG(spot_price_eur_mwh), 2) FROM mart_spot_vs_pvpc_hourly WHERE EXTRACT(YEAR FROM date_cet) = 2025),
                (SELECT ROUND(AVG(pvpc_price_eur_mwh), 2) FROM mart_spot_vs_pvpc_hourly WHERE EXTRACT(YEAR FROM date_cet) = 2024),
                (SELECT ROUND(AVG(pvpc_price_eur_mwh), 2) FROM mart_spot_vs_pvpc_hourly WHERE EXTRACT(YEAR FROM date_cet) = 2025),
                (SELECT COUNT(*) FROM mart_spot_vs_pvpc_hourly WHERE spot_price_eur_mwh <= 0.0)
            """
        ).fetchone()
        assert stats is not None
    finally:
        conn.close()

    return SeedSummary(
        db_path=target,
        hourly_rows=int(stats[0]),
        daily_rows=int(stats[1]),
        monthly_period_rows=int(stats[2]),
        date_min=str(stats[3]),
        date_max=str(stats[4]),
        avg_spot_2024=float(stats[5]),
        avg_spot_2025=float(stats[6]),
        avg_pvpc_2024=float(stats[7]),
        avg_pvpc_2025=float(stats[8]),
        zero_or_neg_spot_hours=int(stats[9]),
    )
