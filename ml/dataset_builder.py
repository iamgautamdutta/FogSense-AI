"""Dataset builder for FogSense AI.

Generates a physically grounded North India winter meteorological dataset
(Indo-Gangetic Plain cities, Nov-Feb) based on realistic diurnal temperature
cycles, Magnus-Tetens dew point relationships, radiative cooling, boundary-layer
wind stagnation, and realistic observational uncertainty.

Also includes an optional Open-Meteo historical archive fetcher when internet
access is available. The data origin is explicitly recorded in every row and
documented in data/data_card.md so judges have full transparency.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CITIES, SAMPLE_DATASET_PATH
from ml.preprocessing import classify_visibility_band, compute_dew_point_c

# City-specific winter climatological baselines (approximate realistic Nov-Feb ranges)
CITY_PROFILES: Dict[str, Dict[str, float]] = {
    "Delhi": {"temp_base": 12.5, "rh_base": 78.0, "wind_base": 6.5, "pressure_base": 1017.0, "pollution_factor": 1.25},
    "Agra": {"temp_base": 12.8, "rh_base": 80.0, "wind_base": 5.8, "pressure_base": 1017.2, "pollution_factor": 1.22},
    "Chandigarh": {"temp_base": 10.8, "rh_base": 79.0, "wind_base": 5.5, "pressure_base": 1018.0, "pollution_factor": 1.05},
    "Amritsar": {"temp_base": 9.8, "rh_base": 83.0, "wind_base": 4.8, "pressure_base": 1018.5, "pollution_factor": 1.18},
    "Jaipur": {"temp_base": 14.5, "rh_base": 58.0, "wind_base": 8.5, "pressure_base": 1016.2, "pollution_factor": 0.85},
    "Lucknow": {"temp_base": 13.0, "rh_base": 82.0, "wind_base": 5.0, "pressure_base": 1017.0, "pollution_factor": 1.20},
    "Kanpur": {"temp_base": 12.7, "rh_base": 84.0, "wind_base": 4.6, "pressure_base": 1017.1, "pollution_factor": 1.30},
    "Varanasi": {"temp_base": 13.6, "rh_base": 82.0, "wind_base": 5.2, "pressure_base": 1016.8, "pollution_factor": 1.18},
    "Ludhiana": {"temp_base": 10.2, "rh_base": 82.0, "wind_base": 4.9, "pressure_base": 1018.3, "pollution_factor": 1.22},
    "Hisar": {"temp_base": 10.9, "rh_base": 76.0, "wind_base": 5.6, "pressure_base": 1017.9, "pollution_factor": 1.10},
}

MONTH_TEMP_OFFSET = {11: 4.5, 12: 0.0, 1: -1.8, 2: 3.4}
MONTH_RH_OFFSET = {11: -7.0, 12: 6.0, 1: 9.0, 2: -5.0}


def generate_synthetic_winter_dataset(
    n_samples: int = 6000,
    seed: int = 42,
    output_path: Path = SAMPLE_DATASET_PATH,
) -> pd.DataFrame:
    """Create a realistic physics-informed synthetic winter fog dataset."""
    rng = np.random.default_rng(seed)
    city_names = list(CITY_PROFILES.keys())
    months = [11, 12, 1, 2]
    month_weights = [0.20, 0.30, 0.32, 0.18]

    # Sample synthetic winter dates spanning 2023-2026 winters
    start_dates = [
        datetime(2023, 11, 1),
        datetime(2024, 11, 1),
        datetime(2025, 11, 1),
    ]

    rows: List[Dict[str, object]] = []
    for _ in range(n_samples):
        city = city_names[int(rng.integers(0, len(city_names)))]
        prof = CITY_PROFILES[city]
        month = int(rng.choice(months, p=month_weights))
        hour = int(rng.integers(0, 24))

        # Pick a realistic synoptic regime:
        # western disturbance / dry clear / normal winter / moist inversion fog spell
        regime = rng.choice(["dry_clear", "normal_winter", "moist_spell", "dense_inversion"], p=[0.22, 0.34, 0.25, 0.19])

        base_date = start_dates[int(rng.integers(0, len(start_dates)))]
        year = base_date.year if month >= 11 else base_date.year + 1
        day = int(rng.integers(1, 29))
        ts = datetime(year, month, day, hour, 0, 0)

        # Diurnal temperature wave: coldest ~05:00-06:00, warmest ~14:00-15:00
        diurnal = -5.5 * np.cos(2.0 * np.pi * (hour - 5.0) / 24.0)
        temp_c = (
            prof["temp_base"]
            + MONTH_TEMP_OFFSET[month]
            + diurnal
            + rng.normal(0.0, 2.2)
        )
        if regime == "dense_inversion":
            temp_c -= rng.uniform(1.0, 3.2)
        elif regime == "dry_clear":
            temp_c += rng.uniform(0.8, 3.5)
        temp_c = float(np.clip(temp_c, 0.8, 28.0))

        # Relative humidity rises strongly overnight and during moist inversions
        diurnal_rh = 15.0 * np.cos(2.0 * np.pi * (hour - 5.0) / 24.0)
        rh = prof["rh_base"] + MONTH_RH_OFFSET[month] + diurnal_rh + rng.normal(0.0, 6.5)
        if regime == "dry_clear":
            rh -= rng.uniform(15.0, 30.0)
        elif regime == "moist_spell":
            rh += rng.uniform(6.0, 14.0)
        elif regime == "dense_inversion":
            rh += rng.uniform(12.0, 22.0)
        rh = float(np.clip(rh, 20.0, 100.0))

        # Dew point derived consistently from Magnus formula with minor sensor jitter
        dew_point_c = compute_dew_point_c(temp_c, rh) + float(rng.normal(0.0, 0.25))
        dew_point_c = float(min(dew_point_c, temp_c))
        spread = max(0.0, temp_c - dew_point_c)

        # Wind speed: calmer overnight and under high-pressure inversions
        diurnal_wind = -2.2 * np.cos(2.0 * np.pi * (hour - 5.0) / 24.0)
        wind = prof["wind_base"] + diurnal_wind + rng.normal(0.0, 2.4)
        if regime == "dense_inversion":
            wind *= rng.uniform(0.25, 0.65)
        elif regime == "dry_clear":
            wind += rng.uniform(1.5, 5.5)
        wind = float(np.clip(wind, 0.4, 28.0))

        # Surface atmospheric pressure (slightly higher under winter anticyclonic subsidence)
        pressure = prof["pressure_base"] + rng.normal(0.0, 3.8)
        if regime == "dense_inversion":
            pressure += rng.uniform(1.5, 5.0)
        elif regime == "dry_clear":
            pressure -= rng.uniform(0.0, 3.0)
        pressure = float(np.clip(pressure, 998.0, 1032.0))

        # Physical latent fog index -> realistic visibility (meters) with overlap noise
        cooling_bonus = 1.0 if (hour >= 21 or hour <= 9) else 0.0
        peak_bonus = 1.0 if month in (12, 1) else 0.0
        pressure_bonus = max(0.0, (pressure - 1013.0) / 10.0)

        # Lower spread, higher RH, calmer wind, cooling hours, aerosol loading => lower visibility
        fog_severity_score = (
            2.35 * (1.0 - np.clip(spread / 8.0, 0.0, 1.0))
            + 1.65 * np.clip((rh - 55.0) / 45.0, 0.0, 1.0)
            + 1.15 * np.exp(-wind / 4.8)
            + 0.45 * cooling_bonus
            + 0.25 * peak_bonus
            + 0.22 * pressure_bonus
            + 0.30 * (prof["pollution_factor"] - 0.9)
            + float(rng.normal(0.0, 0.42))  # natural synoptic / microclimate variability
        )

        # Smooth nonlinear mapping from fog severity score to visibility in meters
        # Higher score -> exponentially smaller visibility
        log_vis = 8.95 - 0.98 * fog_severity_score + float(rng.normal(0.0, 0.32))
        visibility_m = float(np.clip(np.exp(log_vis), 35.0, 12000.0))

        risk_label = classify_visibility_band(visibility_m)

        rows.append(
            {
                "timestamp": ts.isoformat(),
                "city": city,
                "latitude": CITIES[city]["lat"],
                "longitude": CITIES[city]["lon"],
                "month": month,
                "hour_of_day": hour,
                "temperature_c": round(temp_c, 2),
                "dew_point_c": round(dew_point_c, 2),
                "humidity_pct": round(rh, 1),
                "wind_speed_kmh": round(wind, 2),
                "pressure_hpa": round(pressure, 1),
                "visibility_m": round(visibility_m, 0),
                "risk_level": risk_label,
                "data_source": "synthetic_physics_based",
            }
        )

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def fetch_open_meteo_winter_sample(days_back: int = 30) -> pd.DataFrame:
    """Optional helper: fetch recent observed weather from Open-Meteo API."""
    import requests

    end = datetime.utcnow().date() - timedelta(days=1)
    start = end - timedelta(days=days_back)
    records: List[Dict[str, object]] = []

    for city, meta in CITIES.items():
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": meta["lat"],
            "longitude": meta["lon"],
            "hourly": "temperature_2m,relative_humidity_2m,dew_point_2m,surface_pressure,wind_speed_10m,visibility",
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "timezone": "Asia/Kolkata",
        }
        resp = requests.get(url, params=params, timeout=12)
        resp.raise_for_status()
        hourly = resp.json().get("hourly", {})
        times = hourly.get("time", [])
        for i, t_str in enumerate(times):
            vis = hourly.get("visibility", [None] * len(times))[i]
            temp = hourly.get("temperature_2m", [None] * len(times))[i]
            dew = hourly.get("dew_point_2m", [None] * len(times))[i]
            rh = hourly.get("relative_humidity_2m", [None] * len(times))[i]
            pres = hourly.get("surface_pressure", [None] * len(times))[i]
            wind = hourly.get("wind_speed_10m", [None] * len(times))[i]
            if any(v is None for v in (vis, temp, dew, rh, pres, wind)):
                continue
            dt = datetime.fromisoformat(t_str)
            records.append(
                {
                    "timestamp": dt.isoformat(),
                    "city": city,
                    "latitude": meta["lat"],
                    "longitude": meta["lon"],
                    "month": dt.month,
                    "hour_of_day": dt.hour,
                    "temperature_c": round(float(temp), 2),
                    "dew_point_c": round(float(dew), 2),
                    "humidity_pct": round(float(rh), 1),
                    "wind_speed_kmh": round(float(wind), 2),
                    "pressure_hpa": round(float(pres), 1),
                    "visibility_m": round(float(vis), 0),
                    "risk_level": classify_visibility_band(float(vis)),
                    "data_source": "open_meteo_observed",
                }
            )
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FogSense AI winter weather dataset.")
    parser.add_argument("--samples", type=int, default=6000, help="Number of synthetic samples.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output", type=Path, default=SAMPLE_DATASET_PATH, help="Output CSV path.")
    parser.add_argument("--fetch-live", action="store_true", help="Try fetching observed Open-Meteo data.")
    args = parser.parse_args()

    if args.fetch_live:
        print("Attempting to fetch observed recent data from Open-Meteo...")
        df = fetch_open_meteo_winter_sample(days_back=21)
        if not df.empty:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(args.output, index=False)
            print(f"Saved {len(df)} Open-Meteo rows to {args.output}")
            print(df["risk_level"].value_counts().to_string())
            return
        print("No live data returned; falling back to synthetic dataset.")

    df = generate_synthetic_winter_dataset(n_samples=args.samples, seed=args.seed, output_path=args.output)
    print(f"Generated {len(df)} synthetic winter weather rows -> {args.output}")
    print("Class distribution:")
    print(df["risk_level"].value_counts().to_string())


if __name__ == "__main__":
    main()
