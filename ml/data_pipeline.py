"""Dataset engineering, quality validation, versioning & separate ingestion pipelines.

Separates four distinct meteorological data streams so forecast or synthetic
values are NEVER conflated with verified observed measurements:
  1. Historical observations (`load_historical_observations`)
  2. Current observation snapshot (`ingest_current_observation`)
  3. Hourly forecast records (`ingest_hourly_forecast`)
  4. Verified visibility observations (`extract_verified_visibility_observations`)

Operational fog thresholds (<200m / 200-500m / 500-1000m / >=1000m) are
project-specific operational bands informed by IMD/WMO references, NOT universal
meteorological standards.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import CITIES, DATA_DIR, SAMPLE_DATASET_PATH
from ml.preprocessing import classify_visibility_band, compute_dew_point_c

logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
QUALITY_REPORT_PATH = DATA_DIR / "dataset_quality_report.json"

# Extended canonical schema (superset of original 14 columns — backward compatible)
CANONICAL_SCHEMA: List[str] = [
    "timestamp",
    "city",
    "latitude",
    "longitude",
    "station_id",
    "month",
    "hour_of_day",
    "temperature_c",
    "dew_point_c",
    "humidity_pct",
    "wind_speed_kmh",
    "wind_direction_deg",
    "pressure_hpa",
    "cloud_cover_pct",
    "precipitation_mm",
    "visibility_m",
    "risk_level",
    "data_source",
    "observation_quality",
]

CORE_REQUIRED_COLUMNS: List[str] = [
    "temperature_c",
    "humidity_pct",
    "wind_speed_kmh",
    "pressure_hpa",
    "hour_of_day",
]

FEATURE_UNITS: Dict[str, str] = {
    "temperature_c": "degC",
    "dew_point_c": "degC",
    "humidity_pct": "%",
    "wind_speed_kmh": "km/h",
    "wind_direction_deg": "deg",
    "pressure_hpa": "hPa",
    "cloud_cover_pct": "%",
    "precipitation_mm": "mm",
    "visibility_m": "m",
}

# Physical plausibility bounds for North India winter weather sanity checks
PHYSICAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "temperature_c": (-15.0, 52.0),
    "dew_point_c": (-25.0, 40.0),
    "humidity_pct": (1.0, 100.0),
    "wind_speed_kmh": (0.0, 120.0),
    "wind_direction_deg": (0.0, 360.0),
    "pressure_hpa": (900.0, 1060.0),
    "cloud_cover_pct": (0.0, 100.0),
    "precipitation_mm": (0.0, 500.0),
    "visibility_m": (0.0, 50000.0),
}

# Sources considered verified real observations (never synthetic, never forecast)
VERIFIED_OBSERVED_SOURCES = {
    "open_meteo_observed",
    "imd_observed",
    "noaa_isd_observed",
    "station_verified",
}

OPERATIONAL_VISIBILITY_THRESHOLDS_M: Dict[str, Tuple[float, float]] = {
    "SEVERE RISK": (0.0, 200.0),
    "HIGH RISK": (200.0, 500.0),
    "MODERATE RISK": (500.0, 1000.0),
    "LOW RISK": (1000.0, 50000.0),
}

# City station identifier prefixes (explicitly marked SYNTHETIC-* when row is synthetic)
_CITY_CODES: Dict[str, str] = {
    "Delhi": "DEL",
    "Agra": "AGR",
    "Chandigarh": "IXC",
    "Amritsar": "ATQ",
    "Jaipur": "JAI",
    "Lucknow": "LKO",
    "Kanpur": "KNU",
    "Varanasi": "VNS",
    "Ludhiana": "LUH",
    "Hisar": "HSS",
}


def compute_dataset_version(df: pd.DataFrame, prefix: str = "ds") -> str:
    """Compute a deterministic content-based dataset version identifier."""
    sample_cols = [c for c in ["timestamp", "city", "temperature_c", "humidity_pct", "visibility_m", "data_source"] if c in df.columns]
    if df.empty or not sample_cols:
        return f"{prefix}-empty-00000000"
    payload = df[sample_cols].astype(str).head(500).to_csv(index=False)
    tail_payload = df[sample_cols].astype(str).tail(100).to_csv(index=False)
    digest = hashlib.sha256(f"{len(df)}|{list(df.columns)}|{payload}|{tail_payload}".encode("utf-8")).hexdigest()[:8]
    date_tag = datetime.now(timezone.utc).strftime("%Y%m%d")
    return f"{prefix}-{date_tag}-{len(df)}r-{digest}"


def _normalize_timestamp_ist(series: pd.Series) -> Tuple[pd.Series, int]:
    """Parse timestamps and normalize to Asia/Kolkata ISO strings (default IST for naive timestamps)."""
    parsed = pd.to_datetime(series, errors="coerce")
    invalid_count = int(parsed.isna().sum())
    normalized: List[Optional[str]] = []
    for ts in parsed:
        if pd.isna(ts):
            normalized.append(None)
            continue
        if ts.tzinfo is None:
            ts_ist = ts.tz_localize(IST)
        else:
            ts_ist = ts.tz_convert(IST)
        normalized.append(ts_ist.isoformat())
    return pd.Series(normalized, index=series.index, dtype="object"), invalid_count


def _derive_station_id(city: Any, data_source: Any) -> str:
    code = _CITY_CODES.get(str(city), str(city)[:3].upper() or "UNK")
    src = str(data_source).lower()
    if "synthetic" in src:
        return f"SYN-{code}-01"
    if "open_meteo" in src:
        return f"OM-{code}-01"
    if "imd" in src:
        return f"IMD-{code}-01"
    if "noaa" in src:
        return f"NOAA-{code}-01"
    return f"OBS-{code}-01"


def _derive_quality_flag(row_source: str, has_vis: bool, is_outlier: bool, geo_ok: bool) -> str:
    src = str(row_source).lower()
    if "synthetic" in src:
        return "synthetic_reference"
    if "forecast" in src:
        return "forecast_not_observed"
    if "demo" in src:
        return "demo_fallback"
    if is_outlier or not geo_ok:
        return "observed_flagged_anomaly"
    if src in VERIFIED_OBSERVED_SOURCES and has_vis:
        return "observed_verified"
    if src in VERIFIED_OBSERVED_SOURCES:
        return "observed_no_visibility"
    return "unspecified_unverified"


def enrich_dataset_with_extended_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Attach canonical extended columns WITHOUT fabricating unmeasured weather readings."""
    out = df.copy()
    if "data_source" not in out.columns:
        out["data_source"] = "unspecified"
    if "station_id" not in out.columns:
        cities = out["city"] if "city" in out.columns else ["UNK"] * len(out)
        out["station_id"] = [
            _derive_station_id(c, s) for c, s in zip(cities, out["data_source"])
        ]
    # Keep unmeasured meteorological variables honestly NaN (never fabricate!)
    for opt_col in ["wind_direction_deg", "cloud_cover_pct", "precipitation_mm"]:
        if opt_col not in out.columns:
            out[opt_col] = np.nan
    if "observation_quality" not in out.columns:
        out["observation_quality"] = [
            _derive_quality_flag(
                str(src),
                pd.notna(vis) if vis is not None else False,
                False,
                True,
            )
            for src, vis in zip(
                out["data_source"],
                out["visibility_m"] if "visibility_m" in out.columns else [None] * len(out),
            )
        ]
    ordered = [c for c in CANONICAL_SCHEMA if c in out.columns]
    extras = [c for c in out.columns if c not in ordered]
    return out[ordered + extras]


def clean_and_validate_dataset(
    df: pd.DataFrame,
    drop_outliers: bool = False,
    tolerance_deg: float = 1.5,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run full cleaning, unit/bound checks, dedup, TZ normalization & geo audit.

    Returns (cleaned_df, quality_report).
    """
    initial_rows = int(len(df))
    if initial_rows == 0:
        return enrich_dataset_with_extended_schema(df), {
            "dataset_version": compute_dataset_version(df),
            "initial_rows": 0,
            "clean_rows": 0,
            "duplicates_removed": 0,
            "missing_values_before": {},
            "outliers_flagged": {},
            "invalid_timestamps": 0,
            "geo_mismatches": 0,
            "data_sources": [],
            "units": FEATURE_UNITS,
            "operational_thresholds_note": (
                "Visibility bands (<200m / 200-500m / 500-1000m / >=1000m) are "
                "project-specific operational thresholds, not universal meteorological standards."
            ),
        }

    work = df.copy()
    missing_before = {
        col: int(work[col].isna().sum())
        for col in work.columns
        if int(work[col].isna().sum()) > 0
    }

    # 1. Timestamp normalization (IST default for naive ISO timestamps)
    invalid_ts = 0
    if "timestamp" in work.columns:
        work["timestamp"], invalid_ts = _normalize_timestamp_ist(work["timestamp"])

    # 2. Numeric coercion & unit plausibility checks
    for col in PHYSICAL_BOUNDS:
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")

    # 3. Safe dew point derivation ONLY when temperature & humidity exist
    if "temperature_c" in work.columns and "humidity_pct" in work.columns:
        if "dew_point_c" not in work.columns:
            work["dew_point_c"] = np.nan
        missing_dew = work["dew_point_c"].isna() & work["temperature_c"].notna() & work["humidity_pct"].notna()
        if missing_dew.any():
            work.loc[missing_dew, "dew_point_c"] = [
                compute_dew_point_c(float(t), float(rh))
                for t, rh in zip(work.loc[missing_dew, "temperature_c"], work.loc[missing_dew, "humidity_pct"])
            ]
        # Physical consistency: dew point <= air temperature
        both_ok = work["dew_point_c"].notna() & work["temperature_c"].notna()
        work.loc[both_ok, "dew_point_c"] = np.minimum(
            work.loc[both_ok, "dew_point_c"], work.loc[both_ok, "temperature_c"]
        )

    # 4. Duplicate detection & removal
    before_dedup = len(work)
    dedup_subset = [c for c in ["timestamp", "city"] if c in work.columns]
    if len(dedup_subset) == 2:
        work = work.drop_duplicates(subset=dedup_subset, keep="first")
    else:
        work = work.drop_duplicates(keep="first")
    duplicates_removed = int(before_dedup - len(work))

    # 5. Outlier detection (flagged per column; optionally dropped)
    outliers_flagged: Dict[str, int] = {}
    outlier_row_mask = pd.Series(False, index=work.index)
    for col, (lo, hi) in PHYSICAL_BOUNDS.items():
        if col not in work.columns:
            continue
        bad = work[col].notna() & ((work[col] < lo) | (work[col] > hi))
        cnt = int(bad.sum())
        if cnt > 0:
            outliers_flagged[col] = cnt
            outlier_row_mask = outlier_row_mask | bad

    # 6. Geographic consistency checks against known corridor cities
    geo_mismatch_mask = pd.Series(False, index=work.index)
    if {"city", "latitude", "longitude"}.issubset(work.columns):
        lats = pd.to_numeric(work["latitude"], errors="coerce")
        lons = pd.to_numeric(work["longitude"], errors="coerce")
        out_of_range = lats.notna() & lons.notna() & ((lats < -90) | (lats > 90) | (lons < -180) | (lons > 180))
        geo_mismatch_mask = geo_mismatch_mask | out_of_range
        for city_name, meta in CITIES.items():
            city_rows = work["city"] == city_name
            if not city_rows.any():
                continue
            lat_diff = (lats[city_rows] - float(meta["lat"])).abs()
            lon_diff = (lons[city_rows] - float(meta["lon"])).abs()
            bad_city = (lat_diff > tolerance_deg) | (lon_diff > tolerance_deg)
            geo_mismatch_mask.loc[bad_city.index] = geo_mismatch_mask.loc[bad_city.index] | bad_city
    geo_mismatches = int(geo_mismatch_mask.sum())

    # 7. Enrich schema & attach honest quality flags
    work = enrich_dataset_with_extended_schema(work)
    if "visibility_m" in work.columns:
        has_vis_series = work["visibility_m"].notna()
    else:
        has_vis_series = pd.Series(False, index=work.index)

    work["observation_quality"] = [
        _derive_quality_flag(str(src), bool(hv), bool(is_out), not bool(is_geo_bad))
        for src, hv, is_out, is_geo_bad in zip(
            work["data_source"],
            has_vis_series,
            outlier_row_mask,
            geo_mismatch_mask,
        )
    ]

    if drop_outliers:
        work = work.loc[~outlier_row_mask].copy()

    # 8. Drop rows missing core modeling inputs
    req_present = [c for c in CORE_REQUIRED_COLUMNS if c in work.columns]
    before_dropna = len(work)
    work = work.dropna(subset=req_present).copy()
    rows_dropped_missing_core = int(before_dropna - len(work))

    # Derive target band if visibility exists & risk_level absent (never overwriting provided labels)
    if "risk_level" not in work.columns and "visibility_m" in work.columns:
        vis_ok = work["visibility_m"].notna()
        work["risk_level"] = None
        work.loc[vis_ok, "risk_level"] = work.loc[vis_ok, "visibility_m"].apply(classify_visibility_band)

    if "timestamp" in work.columns:
        work = work.sort_values("timestamp").reset_index(drop=True)
    else:
        work = work.reset_index(drop=True)

    sources = sorted(work["data_source"].dropna().astype(str).unique().tolist())
    dataset_version = compute_dataset_version(work, prefix="winter")
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset_version,
        "initial_rows": initial_rows,
        "clean_rows": int(len(work)),
        "duplicates_removed": duplicates_removed,
        "rows_dropped_missing_core": rows_dropped_missing_core,
        "invalid_timestamps": invalid_ts,
        "outliers_flagged": outliers_flagged,
        "outliers_dropped": bool(drop_outliers),
        "geo_mismatches": geo_mismatches,
        "missing_values_before": missing_before,
        "missing_values_after": {
            col: int(work[col].isna().sum())
            for col in work.columns
            if int(work[col].isna().sum()) > 0
        },
        "data_sources": sources,
        "contains_synthetic_data": any("synthetic" in s.lower() for s in sources),
        "verified_observed_rows": int(work["data_source"].isin(VERIFIED_OBSERVED_SOURCES).sum()),
        "units": FEATURE_UNITS,
        "schema_columns": list(work.columns),
        "operational_thresholds_note": (
            "Visibility bands (<200m / 200-500m / 500-1000m / >=1000m) are "
            "project-specific operational thresholds informed by IMD/WMO references, "
            "not universal meteorological standards."
        ),
    }
    return work, report


def save_dataset_quality_report(report: Dict[str, Any], path: Path = QUALITY_REPORT_PATH) -> Path:
    """Persist dataset quality & versioning report to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return path


def load_historical_observations(
    path: Path = SAMPLE_DATASET_PATH,
    drop_outliers: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Pipeline 1: Load, clean, normalize, and version a historical weather CSV."""
    if not path.exists():
        raise FileNotFoundError(f"Historical dataset not found: {path}")
    raw_df = pd.read_csv(path)
    return clean_and_validate_dataset(raw_df, drop_outliers=drop_outliers)


def ingest_current_observation(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Pipeline 2: Normalize a single current observation dict (live or labeled demo)."""
    city = str(snapshot.get("city", "Unknown"))
    is_live = bool(snapshot.get("is_live", False))
    source = "open_meteo_observed" if is_live else "demo_sample"
    temp_c = float(snapshot.get("temperature_c", 10.0))
    rh = float(snapshot.get("humidity_pct", 80.0))
    dew = snapshot.get("dew_point_c")
    dew_c = float(dew) if dew is not None else compute_dew_point_c(temp_c, rh)
    ts_raw = snapshot.get("observed_at") or datetime.now(IST).isoformat()
    vis = snapshot.get("visibility_m")
    city_meta = CITIES.get(city, {})
    return {
        "timestamp": str(ts_raw),
        "city": city,
        "latitude": snapshot.get("latitude", city_meta.get("lat")),
        "longitude": snapshot.get("longitude", city_meta.get("lon")),
        "station_id": _derive_station_id(city, source),
        "month": int(snapshot.get("month", datetime.now(IST).month)),
        "hour_of_day": int(snapshot.get("hour_of_day", datetime.now(IST).hour)),
        "temperature_c": round(temp_c, 2),
        "dew_point_c": round(min(dew_c, temp_c), 2),
        "humidity_pct": round(max(1.0, min(100.0, rh)), 1),
        "wind_speed_kmh": round(max(0.0, float(snapshot.get("wind_speed_kmh", 0.0))), 2),
        "wind_direction_deg": snapshot.get("wind_direction_deg"),
        "pressure_hpa": round(float(snapshot.get("pressure_hpa", 1015.0)), 1),
        "cloud_cover_pct": snapshot.get("cloud_cover_pct"),
        "precipitation_mm": snapshot.get("precipitation_mm"),
        "visibility_m": float(vis) if vis is not None else None,
        "risk_level": classify_visibility_band(float(vis)) if vis is not None else None,
        "data_source": source,
        "observation_quality": _derive_quality_flag(source, vis is not None, False, True),
        "stream_type": "current_observation",
    }


def ingest_hourly_forecast(weather_snapshot: Dict[str, Any]) -> pd.DataFrame:
    """Pipeline 3: Extract hourly forecast series strictly tagged as forecast data."""
    city = str(weather_snapshot.get("city", "Unknown"))
    is_live = bool(weather_snapshot.get("is_live", False))
    source = "open_meteo_forecast" if is_live else "demo_forecast"
    hourly = weather_snapshot.get("hourly") or []
    city_meta = CITIES.get(city, {})
    rows: List[Dict[str, Any]] = []
    for item in hourly:
        t_str = str(item.get("time", ""))
        try:
            dt = datetime.fromisoformat(t_str)
            month, hour = dt.month, dt.hour
        except Exception:
            month, hour = int(weather_snapshot.get("month", 1)), 0
        temp = item.get("temperature_c")
        rh = item.get("humidity_pct")
        if temp is None or rh is None:
            continue
        dew = item.get("dew_point_c")
        dew_val = float(dew) if dew is not None else compute_dew_point_c(float(temp), float(rh))
        vis = item.get("visibility_m")
        rows.append(
            {
                "timestamp": t_str,
                "city": city,
                "latitude": weather_snapshot.get("latitude", city_meta.get("lat")),
                "longitude": weather_snapshot.get("longitude", city_meta.get("lon")),
                "station_id": _derive_station_id(city, source),
                "month": month,
                "hour_of_day": hour,
                "temperature_c": round(float(temp), 2),
                "dew_point_c": round(min(dew_val, float(temp)), 2),
                "humidity_pct": round(float(rh), 1),
                "wind_speed_kmh": item.get("wind_speed_kmh"),
                "wind_direction_deg": item.get("wind_direction_deg"),
                "pressure_hpa": item.get("pressure_hpa"),
                "cloud_cover_pct": item.get("cloud_cover_pct"),
                "precipitation_mm": item.get("precipitation_mm"),
                "visibility_m": float(vis) if vis is not None else None,
                "risk_level": None,  # Never store forecast visibility as observed ground-truth labels
                "data_source": source,
                "observation_quality": "forecast_not_observed",
            }
        )
    return enrich_dataset_with_extended_schema(pd.DataFrame(rows))


def extract_verified_visibility_observations(df: pd.DataFrame) -> pd.DataFrame:
    """Pipeline 4: Return ONLY real observed rows with verified measured visibility.

    Strictly excludes synthetic, demo, and forecast rows so downstream
    retraining / evaluation never learns from unverified or fabricated labels.
    """
    if df.empty or "visibility_m" not in df.columns or "data_source" not in df.columns:
        return df.iloc[0:0].copy()
    mask = (
        df["data_source"].isin(VERIFIED_OBSERVED_SOURCES)
        & df["visibility_m"].notna()
        & (pd.to_numeric(df["visibility_m"], errors="coerce") >= 0)
    )
    if "observation_quality" in df.columns:
        mask = mask & (df["observation_quality"] == "observed_verified")
    return df.loc[mask].copy()
