"""Live weather monitoring service with Open-Meteo (no key needed) and Demo fallback.

Honesty rule: If live API data is unavailable, returns clearly labelled DEMO MODE
sample data (`is_live=False`, `source="demo_sample"`) — never disguised as live.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests

from config import CITIES, get_settings
from ml.preprocessing import compute_dew_point_c

logger = logging.getLogger(__name__)

# Short in-memory offline circuit breaker so multi-city dashboards stay snappy
# when outbound internet/API is unreachable (avoids 10 x 8s sequential waits).
_LAST_NETWORK_FAILURE_TS: float = 0.0
_OFFLINE_BACKOFF_SECONDS: float = 45.0

# WMO weather interpretation codes (subset relevant to winter weather)
WMO_CODES: Dict[int, str] = {
    0: "Clear Sky",
    1: "Mainly Clear",
    2: "Partly Cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing Rime Fog",
    51: "Light Drizzle",
    53: "Moderate Drizzle",
    55: "Dense Drizzle",
    61: "Slight Rain",
    63: "Moderate Rain",
    65: "Heavy Rain",
    71: "Light Snow",
    80: "Light Rain Showers",
    95: "Thunderstorm",
}

# Illustrative Demo Mode baseline observations (ONLY used when API cannot be reached)
DEMO_WEATHER_PROFILES: Dict[str, Dict[str, Any]] = {
    "Delhi": {"temp": 9.4, "rh": 91.0, "wind": 3.6, "pressure": 1018.8, "vis": 320, "condition": "Dense Fog (Sample)"},
    "Agra": {"temp": 8.8, "rh": 95.0, "wind": 2.4, "pressure": 1019.1, "vis": 160, "condition": "Very Dense Fog (Sample)"},
    "Chandigarh": {"temp": 8.2, "rh": 87.0, "wind": 4.2, "pressure": 1019.6, "vis": 580, "condition": "Moderate Fog (Sample)"},
    "Amritsar": {"temp": 6.9, "rh": 94.0, "wind": 2.1, "pressure": 1020.2, "vis": 180, "condition": "Dense Fog (Sample)"},
    "Jaipur": {"temp": 13.8, "rh": 56.0, "wind": 9.4, "pressure": 1016.4, "vis": 4500, "condition": "Mainly Clear (Sample)"},
    "Lucknow": {"temp": 10.1, "rh": 90.0, "wind": 3.2, "pressure": 1018.4, "vis": 390, "condition": "Fog (Sample)"},
    "Kanpur": {"temp": 9.6, "rh": 93.0, "wind": 2.8, "pressure": 1018.6, "vis": 240, "condition": "Dense Fog (Sample)"},
    "Varanasi": {"temp": 11.2, "rh": 88.0, "wind": 4.5, "pressure": 1017.8, "vis": 680, "condition": "Shallow Fog / Mist (Sample)"},
    "Ludhiana": {"temp": 7.6, "rh": 92.0, "wind": 3.1, "pressure": 1019.8, "vis": 290, "condition": "Dense Fog (Sample)"},
    "Hisar": {"temp": 8.4, "rh": 84.0, "wind": 5.8, "pressure": 1018.9, "vis": 920, "condition": "Mist / Haze (Sample)"},
}


def resolve_city_coordinates(location_name: str) -> Optional[Dict[str, Any]]:
    """Resolve coordinates from built-in cities or Open-Meteo Geocoding API."""
    query = location_name.strip()
    if not query:
        return None

    for name, meta in CITIES.items():
        if name.lower() == query.lower():
            return {
                "city": name,
                "state": meta["state"],
                "lat": float(meta["lat"]),
                "lon": float(meta["lon"]),
                "corridor": meta.get("corridor", ""),
            }

    # Try live geocoding via Open-Meteo (free, no API key)
    settings = get_settings()
    try:
        resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": query, "count": 1, "language": "en", "format": "json"},
            timeout=settings.weather_timeout_seconds,
        )
        resp.raise_for_status()
        results = resp.json().get("results") or []
        if results:
            top = results[0]
            return {
                "city": top.get("name", query),
                "state": top.get("admin1") or top.get("country") or "",
                "lat": float(top["latitude"]),
                "lon": float(top["longitude"]),
                "corridor": top.get("country", ""),
            }
    except Exception as exc:
        logger.debug("Geocoding failed for %s: %s", query, exc)
    return None


def _fetch_open_meteo(lat: float, lon: float, city: str, state: str = "") -> Dict[str, Any]:
    """Fetch current + 24-hour forecast weather from Open-Meteo."""
    settings = get_settings()
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": (
            "temperature_2m,relative_humidity_2m,dew_point_2m,"
            "surface_pressure,wind_speed_10m,weather_code,visibility"
        ),
        "hourly": (
            "temperature_2m,relative_humidity_2m,dew_point_2m,"
            "surface_pressure,wind_speed_10m,visibility"
        ),
        "forecast_days": 2,
        "timezone": "Asia/Kolkata",
    }
    resp = requests.get(url, params=params, timeout=settings.weather_timeout_seconds)
    resp.raise_for_status()
    payload = resp.json()
    curr = payload.get("current", {})

    temp_c = float(curr["temperature_2m"])
    rh = float(curr["relative_humidity_2m"])
    dew_c = float(curr.get("dew_point_2m", compute_dew_point_c(temp_c, rh)))
    pressure = float(curr.get("surface_pressure", 1016.0))
    wind_kmh = float(curr.get("wind_speed_10m", 5.0))
    wmo_code = int(curr.get("weather_code", 0))
    vis_raw = curr.get("visibility")
    vis_m = round(float(vis_raw), 0) if vis_raw is not None else None

    obs_time = curr.get("time") or datetime.now(timezone.utc).isoformat()
    try:
        dt = datetime.fromisoformat(obs_time)
        hour_of_day = dt.hour
        month = dt.month
    except Exception:
        now = datetime.now()
        hour_of_day = now.hour
        month = now.month

    hourly_raw = payload.get("hourly", {})
    times = hourly_raw.get("time", [])[:24]
    hourly_rows: List[Dict[str, Any]] = []
    for idx, t in enumerate(times):
        hourly_rows.append(
            {
                "time": t,
                "temperature_c": hourly_raw.get("temperature_2m", [None] * len(times))[idx],
                "humidity_pct": hourly_raw.get("relative_humidity_2m", [None] * len(times))[idx],
                "dew_point_c": hourly_raw.get("dew_point_2m", [None] * len(times))[idx],
                "pressure_hpa": hourly_raw.get("surface_pressure", [None] * len(times))[idx],
                "wind_speed_kmh": hourly_raw.get("wind_speed_10m", [None] * len(times))[idx],
                "visibility_m": hourly_raw.get("visibility", [None] * len(times))[idx],
            }
        )

    return {
        "city": city,
        "state": state,
        "latitude": lat,
        "longitude": lon,
        "temperature_c": round(temp_c, 1),
        "humidity_pct": round(rh, 1),
        "dew_point_c": round(dew_c, 1),
        "wind_speed_kmh": round(wind_kmh, 1),
        "pressure_hpa": round(pressure, 1),
        "visibility_m": vis_m,
        "condition": WMO_CODES.get(wmo_code, f"Weather Code {wmo_code}"),
        "hour_of_day": hour_of_day,
        "month": month,
        "observed_at": obs_time,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "is_live": True,
        "source": "open_meteo_live",
        "source_label": "LIVE — Open-Meteo API",
        "hourly": hourly_rows,
        "warning": None,
    }


def _fetch_openweather(city: str, lat: float, lon: float, state: str = "") -> Dict[str, Any]:
    """Optional fallback provider using OpenWeatherMap when API key is configured."""
    settings = get_settings()
    if not settings.openweather_api_key:
        raise RuntimeError("OPENWEATHER_API_KEY not configured")
    resp = requests.get(
        "https://api.openweathermap.org/data/2.5/weather",
        params={"lat": lat, "lon": lon, "appid": settings.openweather_api_key, "units": "metric"},
        timeout=settings.weather_timeout_seconds,
    )
    resp.raise_for_status()
    data = resp.json()
    main = data["main"]
    wind_ms = float(data.get("wind", {}).get("speed", 1.5))
    temp_c = float(main["temp"])
    rh = float(main["humidity"])
    vis = data.get("visibility")
    now = datetime.now()
    return {
        "city": city,
        "state": state,
        "latitude": lat,
        "longitude": lon,
        "temperature_c": round(temp_c, 1),
        "humidity_pct": round(rh, 1),
        "dew_point_c": round(compute_dew_point_c(temp_c, rh), 1),
        "wind_speed_kmh": round(wind_ms * 3.6, 1),
        "pressure_hpa": round(float(main["pressure"]), 1),
        "visibility_m": round(float(vis), 0) if vis is not None else None,
        "condition": data.get("weather", [{}])[0].get("description", "Unknown").title(),
        "hour_of_day": now.hour,
        "month": now.month,
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "is_live": True,
        "source": "openweathermap_live",
        "source_label": "LIVE — OpenWeatherMap API",
        "hourly": [],
        "warning": None,
    }


def _build_demo_weather(city: str, lat: float, lon: float, state: str = "", reason: str = "") -> Dict[str, Any]:
    """Build clearly marked DEMO MODE weather snapshot when live API fails."""
    prof = DEMO_WEATHER_PROFILES.get(
        city,
        {"temp": 10.5, "rh": 86.0, "wind": 4.0, "pressure": 1018.0, "vis": 620, "condition": "Mist / Sample"},
    )
    temp_c = float(prof["temp"])
    rh = float(prof["rh"])
    dew_c = compute_dew_point_c(temp_c, rh)
    now_local = datetime.now()

    # Build illustrative 24-hour curve around the city's demo baseline
    import math

    hourly_rows = []
    for h_offset in range(24):
        hr = (6 + h_offset) % 24
        diurnal = -4.2 * math.cos(2.0 * math.pi * (hr - 5) / 24.0)
        t_h = round(temp_c + diurnal, 1)
        rh_h = round(max(35.0, min(99.0, rh + 8.0 * math.cos(2.0 * math.pi * (hr - 5) / 24.0))), 1)
        w_h = round(max(1.2, float(prof["wind"]) - 1.5 * math.cos(2.0 * math.pi * (hr - 5) / 24.0)), 1)
        vis_factor = max(0.35, 1.0 + 1.8 * max(0.0, math.sin(math.pi * (hr - 8) / 12.0)) if 8 <= hr <= 19 else 0.75)
        hourly_rows.append(
            {
                "time": f"{now_local.strftime('%Y-%m-%d')}T{hr:02d}:00",
                "temperature_c": t_h,
                "humidity_pct": rh_h,
                "dew_point_c": round(compute_dew_point_c(t_h, rh_h), 1),
                "pressure_hpa": prof["pressure"],
                "wind_speed_kmh": w_h,
                "visibility_m": round(float(prof["vis"]) * vis_factor, 0),
            }
        )

    return {
        "city": city,
        "state": state,
        "latitude": lat,
        "longitude": lon,
        "temperature_c": temp_c,
        "humidity_pct": rh,
        "dew_point_c": round(dew_c, 1),
        "wind_speed_kmh": float(prof["wind"]),
        "pressure_hpa": float(prof["pressure"]),
        "visibility_m": float(prof["vis"]),
        "condition": prof["condition"],
        "hour_of_day": 6,  # typical early-morning winter fog monitoring hour
        "month": 1,
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "is_live": False,
        "source": "demo_sample",
        "source_label": "DEMO MODE — Sample Data (Live API unavailable)",
        "hourly": hourly_rows,
        "warning": reason or "Live weather API could not be reached. Displaying clearly labelled sample data.",
    }


def get_city_weather(city_name: str, allow_demo_fallback: bool = True) -> Dict[str, Any]:
    """Fetch weather for a city (built-in or custom search via geocoding)."""
    global _LAST_NETWORK_FAILURE_TS

    resolved = resolve_city_coordinates(city_name)
    if resolved is None:
        if allow_demo_fallback and city_name in DEMO_WEATHER_PROFILES:
            meta = CITIES.get(city_name, {"lat": 28.6139, "lon": 77.2090, "state": ""})
            return _build_demo_weather(city_name, float(meta["lat"]), float(meta["lon"]), str(meta.get("state", "")))
        return {
            "city": city_name,
            "error": f"Could not resolve coordinates for '{city_name}'. Try a known city like Delhi, Agra, or Chandigarh.",
            "is_live": False,
            "source": "error",
            "source_label": "Location not found",
        }

    city = resolved["city"]
    lat, lon = resolved["lat"], resolved["lon"]
    state = resolved.get("state", "")

    # Fast circuit-breaker fallback when a recent live call already failed
    if allow_demo_fallback and _LAST_NETWORK_FAILURE_TS and (time.monotonic() - _LAST_NETWORK_FAILURE_TS) < _OFFLINE_BACKOFF_SECONDS:
        return _build_demo_weather(
            city,
            lat,
            lon,
            state,
            reason="Live weather API temporarily unreachable (fast Demo Mode fallback active).",
        )

    errors = []
    # Primary: Open-Meteo (free, reliable, no API key)
    try:
        result = _fetch_open_meteo(lat, lon, city, state)
        _LAST_NETWORK_FAILURE_TS = 0.0
        return result
    except Exception as exc:
        errors.append(f"Open-Meteo: {exc}")

    # Secondary: OpenWeatherMap (if key configured)
    settings = get_settings()
    if settings.openweather_api_key:
        try:
            result = _fetch_openweather(city, lat, lon, state)
            _LAST_NETWORK_FAILURE_TS = 0.0
            return result
        except Exception as exc:
            errors.append(f"OpenWeatherMap: {exc}")

    _LAST_NETWORK_FAILURE_TS = time.monotonic()

    if allow_demo_fallback:
        return _build_demo_weather(
            city,
            lat,
            lon,
            state,
            reason=f"Live API unavailable ({'; '.join(errors)[:160]}). Showing DEMO MODE sample data.",
        )

    return {
        "city": city,
        "error": f"All live weather providers failed: {'; '.join(errors)}",
        "is_live": False,
        "source": "error",
    }


def get_all_monitored_cities_weather(allow_demo_fallback: bool = True) -> List[Dict[str, Any]]:
    """Fetch weather snapshots for all configured North India corridor cities."""
    return [get_city_weather(city, allow_demo_fallback=allow_demo_fallback) for city in CITIES.keys()]
