"""Prediction history persistence (Amazon DynamoDB with local JSON Demo fallback)."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from aws.dynamodb_service import DynamoDBService
from aws.session import has_aws_credentials
from config import CITIES, LOCAL_HISTORY_PATH, get_settings
from ml.predict import predict_fog_risk

logger = logging.getLogger(__name__)


def _read_json_list(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _write_json_list(path: Path, records: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2, default=str), encoding="utf-8")


def _seed_demo_history(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Generate a compact, honest Demo Mode history using our REAL trained ML model.

    All seeded records are explicitly tagged with `data_source="demo_seed"`.
    """
    from services.weather_service import DEMO_WEATHER_PROFILES
    target = path if path is not None else LOCAL_HISTORY_PATH

    now = datetime.now(timezone.utc)
    records: List[Dict[str, Any]] = []
    city_keys = list(CITIES.keys())

    # Create 7 days of illustrative snapshots run through the actual RF model
    for day_offset in range(6, -1, -1):
        for idx, city in enumerate(city_keys[:8]):
            prof = DEMO_WEATHER_PROFILES.get(city, DEMO_WEATHER_PROFILES["Delhi"])
            # Mild deterministic diurnal/synoptic variations
            hour = 6 if (day_offset + idx) % 3 != 0 else 14
            temp_shift = (-1.2 if hour == 6 else 5.4) + ((day_offset % 3) - 1) * 0.9
            rh_shift = (3.0 if hour == 6 else -22.0) + ((idx % 2) * 2.0 - 1.0) * 3.0
            wind_shift = (-0.6 if hour == 6 else 4.2) + (day_offset % 2) * 0.8
            temp_c = round(float(prof["temp"]) + temp_shift, 1)
            rh = round(max(30.0, min(99.0, float(prof["rh"]) + rh_shift)), 1)
            wind = round(max(0.8, float(prof["wind"]) + wind_shift), 1)
            pressure = round(float(prof["pressure"]) + ((day_offset % 4) - 1.5) * 1.1, 1)
            ts = (now - timedelta(days=day_offset)).replace(hour=hour, minute=15, second=0, microsecond=0)

            try:
                pred = predict_fog_risk(
                    {
                        "temperature_c": temp_c,
                        "humidity_pct": rh,
                        "wind_speed_kmh": wind,
                        "pressure_hpa": pressure,
                        "hour_of_day": hour,
                        "month": 1,
                    },
                    city=city,
                    measured_visibility_m=None,
                    use_sagemaker_if_available=False,
                )
            except Exception as exc:
                logger.debug("Skipping demo history seed row: %s", exc)
                continue

            records.append(
                {
                    "prediction_id": f"seed-{city.lower()}-{day_offset}-{idx}",
                    "city": city,
                    "timestamp": ts.isoformat(),
                    "risk_level": pred["risk_level"],
                    "effective_safety_risk": pred["effective_safety_risk"],
                    "confidence": pred["confidence"],
                    "probabilities": pred["probabilities"],
                    "inputs": pred["inputs"],
                    "measured_visibility_m": None,
                    "inference_backend": pred["inference_backend"],
                    "model_version": pred["model_version"],
                    "storage_backend": "local_demo_json",
                    "data_source": "demo_seed",
                }
            )

    records.sort(key=lambda r: str(r.get("timestamp", "")), reverse=True)
    _write_json_list(target, records)
    return records


def save_prediction(prediction: Dict[str, Any]) -> Dict[str, Any]:
    """Persist a prediction to DynamoDB when active, otherwise local Demo JSON."""
    settings = get_settings()
    record = {
        **prediction,
        "prediction_id": prediction.get("prediction_id")
        or f"{str(prediction.get('city', 'city')).lower().replace(' ', '-')}-{uuid.uuid4().hex[:10]}",
        "timestamp": prediction.get("timestamp") or datetime.now(timezone.utc).isoformat(),
    }

    if has_aws_credentials() and settings.dynamodb_predictions_table:
        try:
            ddb = DynamoDBService(
                predictions_table=settings.dynamodb_predictions_table,
                alerts_table=settings.dynamodb_alerts_table,
                weather_table=settings.dynamodb_weather_table,
                region=settings.aws_region,
            )
            stored = ddb.put_prediction(record)
            return {**stored, "storage_backend": "amazon_dynamodb"}
        except Exception as exc:
            logger.warning("DynamoDB write failed; falling back to local JSON store: %s", exc)
            record["storage_warning"] = str(exc)

    records = _read_json_list(LOCAL_HISTORY_PATH)
    record["storage_backend"] = "local_demo_json"
    records.insert(0, record)
    _write_json_list(LOCAL_HISTORY_PATH, records[:500])
    return record


def list_predictions(
    city: Optional[str] = None,
    limit: int = 200,
    seed_if_empty: bool = True,
) -> List[Dict[str, Any]]:
    """List prediction history from DynamoDB (live) or local JSON store (demo)."""
    settings = get_settings()

    if has_aws_credentials() and settings.dynamodb_predictions_table:
        try:
            ddb = DynamoDBService(
                predictions_table=settings.dynamodb_predictions_table,
                alerts_table=settings.dynamodb_alerts_table,
                weather_table=settings.dynamodb_weather_table,
                region=settings.aws_region,
            )
            items = ddb.list_predictions(city=city, limit=limit)
            for item in items:
                item["storage_backend"] = "amazon_dynamodb"
            return items
        except Exception as exc:
            logger.warning("DynamoDB read failed; falling back to local JSON store: %s", exc)

    records = _read_json_list(LOCAL_HISTORY_PATH)
    if not records and seed_if_empty:
        records = _seed_demo_history(LOCAL_HISTORY_PATH)

    if city and city != "All Cities":
        records = [r for r in records if str(r.get("city", "")).lower() == city.lower()]

    records.sort(key=lambda r: str(r.get("timestamp", "")), reverse=True)
    return records[:limit]


def get_history_storage_label() -> str:
    """Return human-readable label for current history backend."""
    settings = get_settings()
    if has_aws_credentials() and settings.dynamodb_predictions_table:
        return f"Amazon DynamoDB ({settings.dynamodb_predictions_table})"
    return "Local Demo Store (data/local_history.json)"
