"""Feature engineering and meteorological preprocessing for FogSense AI.

IMPORTANT (Anti-Leakage Design):
Measured visibility (`visibility_m`) is NEVER included in the ML model input
features. In standard meteorology (IMD/WMO), fog severity labels are defined
directly from visibility bands. Including visibility as a model input causes
target leakage and unrealistically inflated accuracy. Visibility is only used
for labeling the training dataset and for separate safety threshold alerts.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Raw meteorological features accepted by the ML model (NO visibility_m!)
RAW_MODEL_FEATURES: List[str] = [
    "temperature_c",
    "dew_point_c",
    "humidity_pct",
    "wind_speed_kmh",
    "pressure_hpa",
    "hour_of_day",
    "month",
]

# Full engineered feature vector used for training and inference
ENGINEERED_FEATURES: List[str] = [
    "temperature_c",
    "dew_point_c",
    "humidity_pct",
    "wind_speed_kmh",
    "pressure_hpa",
    "dew_point_depression_c",
    "stagnation_index",
    "vapour_pressure_deficit_hpa",
    "pressure_anomaly_hpa",
    "cooling_window",
    "hour_sin",
    "hour_cos",
    "winter_peak",
]

# Human-readable labels for UI factor explanations
FEATURE_LABELS: Dict[str, str] = {
    "temperature_c": "Temperature (°C)",
    "dew_point_c": "Dew Point (°C)",
    "humidity_pct": "Relative Humidity (%)",
    "wind_speed_kmh": "Wind Speed (km/h)",
    "pressure_hpa": "Atmospheric Pressure (hPa)",
    "dew_point_depression_c": "Dew Point Spread (T − Td)",
    "stagnation_index": "Air Stagnation Index",
    "vapour_pressure_deficit_hpa": "Vapour Pressure Deficit (hPa)",
    "pressure_anomaly_hpa": "Pressure Anomaly (hPa)",
    "cooling_window": "Radiative Cooling Window",
    "hour_sin": "Time of Day (Cyclical sin)",
    "hour_cos": "Time of Day (Cyclical cos)",
    "winter_peak": "Peak Winter Season (Dec–Jan)",
}

FORBIDDEN_LEAKAGE_COLUMNS = {"visibility_m", "visibility", "visibility_km", "fog_label", "risk_level"}

RISK_LABELS: List[str] = ["LOW RISK", "MODERATE RISK", "HIGH RISK", "SEVERE RISK"]


def saturation_vapour_pressure_hpa(temp_c: np.ndarray) -> np.ndarray:
    """Compute saturation vapour pressure (hPa) using the Magnus-Tetens formula."""
    return 6.112 * np.exp((17.67 * temp_c) / (temp_c + 243.5))


def compute_dew_point_c(temp_c: float, humidity_pct: float) -> float:
    """Estimate dew point (°C) from air temperature and relative humidity."""
    rh = max(min(float(humidity_pct), 100.0), 1.0) / 100.0
    a, b = 17.67, 243.5
    gamma = math.log(rh) + (a * temp_c) / (b + temp_c)
    return round((b * gamma) / (a - gamma), 2)


def classify_visibility_band(visibility_m: float) -> str:
    """Map measured visibility (meters) to IMD/WMO-aligned fog risk band.

    Note: Used ONLY for target label creation during dataset construction
    and for independent safety-threshold monitoring in alerts/UI.
    """
    vis = float(visibility_m)
    if vis < 200.0:
        return "SEVERE RISK"
    if vis < 500.0:
        return "HIGH RISK"
    if vis < 1000.0:
        return "MODERATE RISK"
    return "LOW RISK"


def assert_no_leakage(columns: List[str]) -> None:
    """Raise ValueError if any target-leakage column is present in feature set."""
    bad = [c for c in columns if c.lower() in FORBIDDEN_LEAKAGE_COLUMNS]
    if bad:
        raise ValueError(
            f"Target leakage detected! Forbidden column(s) in model features: {bad}"
        )


def validate_weather_input(data: Dict[str, object]) -> Dict[str, float]:
    """Validate and coerce a single weather input dict with sensible defaults."""
    temp_c = float(data.get("temperature_c", 10.0))
    humidity_pct = float(data.get("humidity_pct", 80.0))
    humidity_pct = max(1.0, min(100.0, humidity_pct))

    raw_dew = data.get("dew_point_c")
    if raw_dew is None or (isinstance(raw_dew, float) and math.isnan(raw_dew)):
        dew_point_c = compute_dew_point_c(temp_c, humidity_pct)
    else:
        dew_point_c = float(raw_dew)
        # Physical constraint: dew point cannot exceed air temperature in standard observations
        dew_point_c = min(dew_point_c, temp_c)

    wind_speed_kmh = max(0.0, float(data.get("wind_speed_kmh", 6.0)))
    pressure_hpa = float(data.get("pressure_hpa", 1016.0))
    pressure_hpa = max(900.0, min(1060.0, pressure_hpa))
    hour_of_day = float(data.get("hour_of_day", 6)) % 24.0
    month = float(data.get("month", 12))
    month = max(1.0, min(12.0, month))

    return {
        "temperature_c": round(temp_c, 2),
        "dew_point_c": round(dew_point_c, 2),
        "humidity_pct": round(humidity_pct, 2),
        "wind_speed_kmh": round(wind_speed_kmh, 2),
        "pressure_hpa": round(pressure_hpa, 2),
        "hour_of_day": round(hour_of_day, 2),
        "month": round(month, 0),
    }


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transform raw meteorological dataframe into engineered ML feature matrix.

    Enforces strict exclusion of visibility columns to avoid data leakage.
    """
    required = ["temperature_c", "dew_point_c", "humidity_pct", "wind_speed_kmh", "pressure_hpa", "hour_of_day"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required meteorological feature column(s): {missing}")

    work = df.copy()
    temp = pd.to_numeric(work["temperature_c"], errors="coerce")
    dew = pd.to_numeric(work["dew_point_c"], errors="coerce")
    rh = pd.to_numeric(work["humidity_pct"], errors="coerce").clip(1.0, 100.0)
    wind = pd.to_numeric(work["wind_speed_kmh"], errors="coerce").clip(lower=0.0)
    pressure = pd.to_numeric(work["pressure_hpa"], errors="coerce")
    hour = pd.to_numeric(work["hour_of_day"], errors="coerce") % 24.0

    if "month" in work.columns:
        month = pd.to_numeric(work["month"], errors="coerce").fillna(12).clip(1, 12)
    else:
        month = pd.Series(12.0, index=work.index)

    # Physical consistency: dew point <= temperature
    dew = np.minimum(dew, temp)
    spread = (temp - dew).clip(lower=0.0)

    # Saturation vapour pressure deficit (lower VPD => air near saturation => fog-prone)
    es = saturation_vapour_pressure_hpa(temp.to_numpy(dtype=float))
    ea = saturation_vapour_pressure_hpa(dew.to_numpy(dtype=float))
    vpd = np.maximum(0.0, es - ea)

    # Calm + humid boundary-layer stagnation index
    stagnation = (rh / 100.0) / (1.0 + wind / 5.0)

    # Radiative cooling hours (typically 9 PM to 9 AM in North India winters)
    cooling = ((hour >= 21.0) | (hour <= 9.0)).astype(float)

    # Cyclical hour encoding
    angle = 2.0 * np.pi * (hour / 24.0)
    hour_sin = np.sin(angle)
    hour_cos = np.cos(angle)

    # Peak Indo-Gangetic fog season (December & January)
    winter_peak = month.isin([12, 1]).astype(float)

    out = pd.DataFrame(
        {
            "temperature_c": temp,
            "dew_point_c": dew,
            "humidity_pct": rh,
            "wind_speed_kmh": wind,
            "pressure_hpa": pressure,
            "dew_point_depression_c": spread,
            "stagnation_index": stagnation,
            "vapour_pressure_deficit_hpa": vpd,
            "pressure_anomaly_hpa": pressure - 1015.0,
            "cooling_window": cooling,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "winter_peak": winter_peak,
        },
        index=work.index,
    )

    assert_no_leakage(list(out.columns))
    return out[ENGINEERED_FEATURES]


def explain_single_prediction(
    model,
    feature_row: pd.DataFrame,
    baseline_medians: Dict[str, float],
    predicted_class_idx: int,
    top_k: int = 5,
) -> List[Dict[str, object]]:
    """Compute local sensitivity-based factor explanations for one prediction.

    For each feature, replaces its value with the training median and measures
    the change in predicted probability for the chosen risk class. Uses the
    predicted tier name so wording is accurate for both LOW and HIGH/SEVERE risk.
    """
    base_probs = model.predict_proba(feature_row)[0]
    base_prob = float(base_probs[predicted_class_idx])
    pred_label = RISK_LABELS[predicted_class_idx] if 0 <= predicted_class_idx < len(RISK_LABELS) else "this tier"
    is_low_risk = predicted_class_idx == 0

    explanations: List[Tuple[float, Dict[str, object]]] = []
    for col in feature_row.columns:
        if col not in baseline_medians:
            continue
        perturbed = feature_row.copy()
        actual_val = float(perturbed.iloc[0][col])
        median_val = float(baseline_medians[col])
        perturbed.iloc[0, perturbed.columns.get_loc(col)] = median_val
        new_prob = float(model.predict_proba(perturbed)[0][predicted_class_idx])
        delta = base_prob - new_prob  # positive => supports the predicted class

        if col in {"hour_sin", "hour_cos"}:
            continue

        # Map semantic direction relative to FOG DANGER (not just raw class index!)
        if abs(delta) < 0.005:
            direction = "neutral"
        elif is_low_risk:
            direction = "decreases" if delta > 0 else "increases"
        else:
            direction = "increases" if delta > 0 else "decreases"

        explanations.append(
            (
                abs(delta),
                {
                    "feature": col,
                    "label": FEATURE_LABELS.get(col, col),
                    "value": round(actual_val, 2),
                    "baseline_median": round(median_val, 2),
                    "probability_delta": round(delta, 4),
                    "direction": direction,
                    "predicted_class": pred_label,
                    "impact_pct": round(delta * 100.0, 1),
                    "summary": _humanize_factor(col, actual_val, median_val, delta, pred_label, is_low_risk),
                },
            )
        )

    explanations.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in explanations[:top_k]]


def _humanize_factor(
    feature: str,
    value: float,
    baseline: float,
    delta: float,
    pred_label: str = "this tier",
    is_low_risk: bool = False,
) -> str:
    """Create a concise, scientifically accurate plain-English explanation."""
    if abs(delta) < 0.01:
        return f"Close to typical winter baseline ({baseline:.1f}); minor impact on this prediction."

    supports_pred = delta > 0
    if is_low_risk:
        phrase = "helps keep fog risk low" if supports_pred else "works against a low-risk outlook"
    else:
        phrase = f"pushes prediction toward {pred_label}" if supports_pred else f"pulls prediction away from {pred_label}"

    if feature == "dew_point_depression_c":
        if value <= 1.5:
            return f"Air is nearly saturated (spread {value:.1f}°C vs {baseline:.1f}°C baseline), favoring condensation."
        if value >= 6.0:
            return f"Wide dew point spread ({value:.1f}°C vs {baseline:.1f}°C baseline) keeps air dry and {phrase}."
        return f"Dew point spread of {value:.1f}°C (baseline {baseline:.1f}°C) {phrase}."
    if feature == "humidity_pct":
        return f"Humidity at {value:.0f}% (baseline {baseline:.0f}%) {phrase}."
    if feature == "wind_speed_kmh":
        if value <= 4.0:
            return f"Calm wind ({value:.1f} km/h) limits air mixing and can trap moisture near the road."
        return f"Wind of {value:.1f} km/h (baseline {baseline:.1f} km/h) {phrase}."
    if feature == "stagnation_index":
        return f"Humidity-wind stagnation index ({value:.2f} vs {baseline:.2f} baseline) {phrase}."
    if feature == "temperature_c":
        return f"Temperature of {value:.1f}°C (baseline {baseline:.1f}°C) {phrase}."
    if feature == "vapour_pressure_deficit_hpa":
        if value >= 4.0:
            return f"Higher vapour pressure deficit ({value:.2f} hPa) indicates drier air and {phrase}."
        return f"Vapour pressure deficit of {value:.2f} hPa (baseline {baseline:.2f}) {phrase}."
    if feature == "cooling_window":
        return (
            "Overnight/early-morning radiative cooling window favors fog buildup."
            if value >= 0.5
            else "Daytime solar warming generally aids fog dissipation."
        )
    if feature == "winter_peak":
        return (
            "Peak Dec–Jan season carries higher Indo-Gangetic fog probability."
            if value >= 0.5
            else "Shoulder winter month (Nov/Feb) shows lower typical fog severity."
        )
    if feature == "pressure_anomaly_hpa":
        return f"Surface pressure anomaly ({value:+.1f} hPa) {phrase}."
    return f"Value {value:.2f} vs baseline {baseline:.2f} {phrase}."


def compute_safe_speed_guideline(risk_level: str, measured_visibility_m: Optional[float] = None) -> str:
    """Return conservative road-safety guidance based on risk and measured visibility.

    Never guarantees that a road is completely safe.
    """
    if measured_visibility_m is not None:
        if measured_visibility_m < 100:
            return "Avoid non-essential travel; visibility under 100 m is hazardous."
        if measured_visibility_m < 200:
            return "Delay travel if possible; if unavoidable, keep speed very low (<= 20-30 km/h) with fog lamps."
        if measured_visibility_m < 500:
            return "Reduce speed cautiously (30-40 km/h), increase following distance, use low beams."
    mapping = {
        "SEVERE RISK": "High danger of very dense fog. Postpone highway travel if possible and monitor official traffic advisories.",
        "HIGH RISK": "Elevated fog hazard expected. Reduce speed significantly, use low-beam/fog lights, avoid overtaking.",
        "MODERATE RISK": "Patchy fog/mist possible. Drive defensively, keep extra braking distance, check live advisories.",
        "LOW RISK": "Lower fog risk from model inputs, though localized patches can occur near rivers/fields. Remain alert.",
    }
    return mapping.get(risk_level, "Check official traffic advisories before departing.")
