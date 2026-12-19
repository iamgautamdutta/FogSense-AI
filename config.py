"""Centralized configuration for FogSense AI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
SAMPLE_DATASET_PATH = DATA_DIR / "sample_weather.csv"
DEFAULT_MODEL_PATH = MODELS_DIR / "fog_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
LOCAL_HISTORY_PATH = DATA_DIR / "local_history.json"
LOCAL_ALERTS_PATH = DATA_DIR / "local_alerts.json"

RISK_LEVELS: List[str] = ["LOW RISK", "MODERATE RISK", "HIGH RISK", "SEVERE RISK"]

RISK_COLORS: Dict[str, str] = {
    "LOW RISK": "#22C55E",
    "MODERATE RISK": "#EAB308",
    "HIGH RISK": "#F97316",
    "SEVERE RISK": "#EF4444",
}

RISK_BG_COLORS: Dict[str, str] = {
    "LOW RISK": "rgba(34, 197, 94, 0.16)",
    "MODERATE RISK": "rgba(234, 179, 8, 0.16)",
    "HIGH RISK": "rgba(249, 115, 22, 0.18)",
    "SEVERE RISK": "rgba(239, 68, 68, 0.20)",
}

RISK_RANK: Dict[str, int] = {level: idx for idx, level in enumerate(RISK_LEVELS)}

# Visibility thresholds aligned with standard meteorological fog bands (meters)
# IMD / WMO reference: dense/very dense fog <= 200 m, moderate fog 200-500 m, shallow/mist 500-1000 m.
VISIBILITY_BANDS = {
    "SEVERE RISK": (0, 200),
    "HIGH RISK": (200, 500),
    "MODERATE RISK": (500, 1000),
    "LOW RISK": (1000, 50000),
}

# Monitored North India winter fog corridor cities
CITIES: Dict[str, Dict[str, object]] = {
    "Delhi": {
        "state": "Delhi NCR",
        "lat": 28.6139,
        "lon": 77.2090,
        "corridor": "NH-44 / Yamuna Expressway",
        "fog_prone": True,
    },
    "Agra": {
        "state": "Uttar Pradesh",
        "lat": 27.1767,
        "lon": 78.0081,
        "corridor": "Yamuna Expressway / Agra-Lucknow",
        "fog_prone": True,
    },
    "Chandigarh": {
        "state": "Chandigarh UT",
        "lat": 30.7333,
        "lon": 76.7794,
        "corridor": "NH-44 Northern Corridor",
        "fog_prone": True,
    },
    "Amritsar": {
        "state": "Punjab",
        "lat": 31.6340,
        "lon": 74.8723,
        "corridor": "NH-3 / Grand Trunk Road",
        "fog_prone": True,
    },
    "Jaipur": {
        "state": "Rajasthan",
        "lat": 26.9124,
        "lon": 75.7873,
        "corridor": "NH-48 Delhi-Jaipur Highway",
        "fog_prone": False,
    },
    "Lucknow": {
        "state": "Uttar Pradesh",
        "lat": 26.8467,
        "lon": 80.9462,
        "corridor": "Agra-Lucknow Expressway",
        "fog_prone": True,
    },
    "Kanpur": {
        "state": "Uttar Pradesh",
        "lat": 26.4499,
        "lon": 80.3319,
        "corridor": "NH-19 Golden Quadrilateral",
        "fog_prone": True,
    },
    "Varanasi": {
        "state": "Uttar Pradesh",
        "lat": 25.3176,
        "lon": 82.9739,
        "corridor": "NH-19 Purvanchal Belt",
        "fog_prone": True,
    },
    "Ludhiana": {
        "state": "Punjab",
        "lat": 30.9010,
        "lon": 75.8573,
        "corridor": "NH-44 Punjab Industrial Belt",
        "fog_prone": True,
    },
    "Hisar": {
        "state": "Haryana",
        "lat": 29.1492,
        "lon": 75.7217,
        "corridor": "NH-9 Western Haryana",
        "fog_prone": True,
    },
}

DEFAULT_ROUTES: List[Dict[str, str]] = [
    {"origin": "Delhi", "destination": "Agra", "highway": "Yamuna Expressway (165 km)"},
    {"origin": "Delhi", "destination": "Chandigarh", "highway": "NH-44 (245 km)"},
    {"origin": "Delhi", "destination": "Jaipur", "highway": "NH-48 (275 km)"},
    {"origin": "Agra", "destination": "Lucknow", "highway": "Agra-Lucknow Expressway (302 km)"},
    {"origin": "Chandigarh", "destination": "Amritsar", "highway": "NH-3 / NH-44 (230 km)"},
]


def _get_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name, str(default)).strip().lower()
    return val in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)).strip())
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class AppSettings:
    mode: str = field(default_factory=lambda: os.getenv("FOGSENSE_MODE", "auto").strip().lower())
    aws_region: str = field(
        default_factory=lambda: os.getenv("AWS_REGION")
        or os.getenv("AWS_DEFAULT_REGION")
        or "ap-south-1"
    )
    api_gateway_url: str = field(
        default_factory=lambda: os.getenv("FOGSENSE_API_GATEWAY_URL", "").strip().rstrip("/")
    )
    api_key: str = field(default_factory=lambda: os.getenv("FOGSENSE_API_KEY", "").strip())

    s3_bucket: str = field(default_factory=lambda: os.getenv("S3_BUCKET_NAME", "").strip())
    s3_model_key: str = field(
        default_factory=lambda: os.getenv("S3_MODEL_KEY", "models/fog_model.joblib").strip()
    )
    s3_dataset_key: str = field(
        default_factory=lambda: os.getenv("S3_DATASET_KEY", "data/sample_weather.csv").strip()
    )

    dynamodb_predictions_table: str = field(
        default_factory=lambda: os.getenv("DYNAMODB_PREDICTIONS_TABLE", "fogsense-predictions").strip()
    )
    dynamodb_alerts_table: str = field(
        default_factory=lambda: os.getenv("DYNAMODB_ALERTS_TABLE", "fogsense-alerts").strip()
    )
    dynamodb_weather_table: str = field(
        default_factory=lambda: os.getenv("DYNAMODB_WEATHER_TABLE", "fogsense-weather").strip()
    )

    bedrock_region: str = field(
        default_factory=lambda: os.getenv("BEDROCK_REGION")
        or os.getenv("AWS_REGION")
        or "ap-south-1"
    )
    bedrock_model_id: str = field(
        default_factory=lambda: os.getenv(
            "BEDROCK_MODEL_ID", "anthropic.claude-3-5-sonnet-20240620-v2:0"
        ).strip()
    )
    bedrock_max_tokens: int = field(default_factory=lambda: _get_int("BEDROCK_MAX_TOKENS", 500))

    sns_topic_arn: str = field(default_factory=lambda: os.getenv("SNS_TOPIC_ARN", "").strip())
    alert_visibility_threshold_m: int = field(
        default_factory=lambda: _get_int("ALERT_VISIBILITY_THRESHOLD_M", 500)
    )
    alert_cooldown_minutes: int = field(
        default_factory=lambda: _get_int("ALERT_COOLDOWN_MINUTES", 60)
    )

    sagemaker_endpoint_name: str = field(
        default_factory=lambda: os.getenv("SAGEMAKER_ENDPOINT_NAME", "").strip()
    )

    cloudwatch_namespace: str = field(
        default_factory=lambda: os.getenv("CLOUDWATCH_NAMESPACE", "FogSenseAI").strip()
    )
    cloudwatch_log_group: str = field(
        default_factory=lambda: os.getenv("CLOUDWATCH_LOG_GROUP", "/fogsense/application").strip()
    )
    enable_cloudwatch_metrics: bool = field(
        default_factory=lambda: _get_bool("ENABLE_CLOUDWATCH_METRICS", False)
    )

    openweather_api_key: str = field(
        default_factory=lambda: os.getenv("OPENWEATHER_API_KEY", "").strip()
    )
    weather_timeout_seconds: int = field(
        default_factory=lambda: _get_int("WEATHER_TIMEOUT_SECONDS", 8)
    )


def get_settings() -> AppSettings:
    """Return current environment-backed settings."""
    return AppSettings()
