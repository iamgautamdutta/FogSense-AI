"""Intelligent fog alerting with deduplication and Amazon SNS integration."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from aws.dynamodb_service import DynamoDBService
from aws.session import has_aws_credentials
from aws.sns_service import SNSService
from config import DATA_DIR, LOCAL_ALERTS_PATH, get_settings

logger = logging.getLogger(__name__)
LOCAL_PREFERENCES_PATH = DATA_DIR / "local_preferences.json"

DEFAULT_NOTIFICATION_PREFS: Dict[str, Any] = {
    "language": "English",
    "monitored_cities": ["Delhi", "Agra", "Chandigarh", "Amritsar", "Lucknow"],
    "visibility_threshold_m": 500,
    "alert_cooldown_minutes": 60,
    "email_alerts_enabled": False,
    "emergency_contact_enabled": False,
    "emergency_contact_name": "",
    "emergency_contact_channel": "",
    "emergency_contact_consent_given": False,
    "emergency_contact_consent_timestamp": None,
}


def load_notification_preferences(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load user alert/language preferences with safe defaults (consent defaults False)."""
    target = path if path is not None else LOCAL_PREFERENCES_PATH
    prefs = dict(DEFAULT_NOTIFICATION_PREFS)
    if target.exists():
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                prefs.update(raw)
        except Exception:
            pass
    # Ensure explicit boolean consent flag
    prefs["emergency_contact_consent_given"] = bool(prefs.get("emergency_contact_consent_given", False))
    return prefs


def save_notification_preferences(prefs: Dict[str, Any], path: Optional[Path] = None) -> Dict[str, Any]:
    """Persist user alert/language preferences and record explicit consent timestamp."""
    target = path if path is not None else LOCAL_PREFERENCES_PATH
    merged = {**DEFAULT_NOTIFICATION_PREFS, **prefs}
    if merged.get("emergency_contact_consent_given"):
        if not merged.get("emergency_contact_consent_timestamp"):
            merged["emergency_contact_consent_timestamp"] = datetime.now(timezone.utc).isoformat()
    else:
        merged["emergency_contact_consent_timestamp"] = None
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(merged, indent=2, default=str), encoding="utf-8")
    return merged


def _read_alerts_file(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    target = path if path is not None else LOCAL_ALERTS_PATH
    if not target.exists():
        return []
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _write_alerts_file(records: List[Dict[str, Any]], path: Optional[Path] = None) -> None:
    target = path if path is not None else LOCAL_ALERTS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(records, indent=2, default=str), encoding="utf-8")


def list_alerts(limit: int = 100) -> List[Dict[str, Any]]:
    """Retrieve alert history from DynamoDB when active, else local JSON store."""
    settings = get_settings()
    if has_aws_credentials() and settings.dynamodb_alerts_table:
        try:
            ddb = DynamoDBService(
                predictions_table=settings.dynamodb_predictions_table,
                alerts_table=settings.dynamodb_alerts_table,
                weather_table=settings.dynamodb_weather_table,
                region=settings.aws_region,
            )
            items = ddb.list_alerts(limit=limit)
            for i in items:
                i.setdefault("storage_backend", "amazon_dynamodb")
            return items
        except Exception as exc:
            logger.warning("DynamoDB alert read failed; falling back to local file: %s", exc)

    records = _read_alerts_file()
    records.sort(key=lambda r: str(r.get("timestamp", "")), reverse=True)
    return records[:limit]


def _save_alert_record(alert: Dict[str, Any]) -> Dict[str, Any]:
    settings = get_settings()
    if has_aws_credentials() and settings.dynamodb_alerts_table:
        try:
            ddb = DynamoDBService(
                predictions_table=settings.dynamodb_predictions_table,
                alerts_table=settings.dynamodb_alerts_table,
                weather_table=settings.dynamodb_weather_table,
                region=settings.aws_region,
            )
            stored = ddb.put_alert(alert)
            return {**stored, "storage_backend": "amazon_dynamodb"}
        except Exception as exc:
            logger.warning("DynamoDB alert write failed; falling back to local file: %s", exc)

    records = _read_alerts_file()
    alert_copy = {**alert, "storage_backend": "local_demo_json"}
    records.insert(0, alert_copy)
    _write_alerts_file(records[:250])
    return alert_copy


def _should_trigger(
    prediction: Dict[str, Any],
    visibility_threshold_m: int,
) -> tuple[bool, str, str]:
    """Determine if an alert condition is met and return (trigger, severity, reason)."""
    risk = str(prediction.get("risk_level", "LOW RISK"))
    vis_m = prediction.get("measured_visibility_m")

    if risk == "SEVERE RISK":
        return True, "CRITICAL", "Model predicted SEVERE fog risk."
    if vis_m is not None and float(vis_m) < 200:
        return True, "CRITICAL", f"Measured visibility ({float(vis_m):.0f} m) fell below 200 m dense fog mark."
    if risk == "HIGH RISK":
        return True, "HIGH", "Model predicted HIGH fog risk."
    if vis_m is not None and float(vis_m) < visibility_threshold_m:
        return (
            True,
            "HIGH",
            f"Measured visibility ({float(vis_m):.0f} m) fell below configured threshold ({visibility_threshold_m} m).",
        )
    return False, "INFO", "Conditions below alert threshold."


def _is_duplicate(
    dedup_key: str,
    cooldown_minutes: int,
    existing_alerts: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Return matching recent alert if within deduplication cooldown window."""
    if cooldown_minutes <= 0:
        return None
    alerts = existing_alerts if existing_alerts is not None else list_alerts(limit=100)
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=cooldown_minutes)
    for alert in alerts:
        if alert.get("dedup_key") != dedup_key:
            continue
        ts_raw = alert.get("timestamp")
        if not ts_raw:
            continue
        try:
            ts = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            if ts >= cutoff:
                return alert
        except Exception:
            continue
    return None


def evaluate_and_dispatch_alert(
    prediction: Dict[str, Any],
    visibility_threshold_m: Optional[int] = None,
    cooldown_minutes: Optional[int] = None,
    force_send: bool = False,
) -> Dict[str, Any]:
    """Evaluate fog prediction against thresholds, deduplicate, and dispatch via SNS."""
    settings = get_settings()
    threshold = int(
        visibility_threshold_m
        if visibility_threshold_m is not None
        else settings.alert_visibility_threshold_m
    )
    cooldown = int(
        cooldown_minutes if cooldown_minutes is not None else settings.alert_cooldown_minutes
    )

    city = str(prediction.get("city", "Unknown"))
    risk_level = str(prediction.get("risk_level", "LOW RISK"))
    vis_m = prediction.get("measured_visibility_m")

    trigger, severity, reason = _should_trigger(prediction, threshold)
    if force_send and not trigger:
        trigger = True
        severity = "TEST"
        reason = "Manual test alert triggered from FogSense AI Alert Centre."

    if not trigger:
        return {
            "triggered": False,
            "deduplicated": False,
            "delivered": False,
            "reason": reason,
        }

    # Event fingerprint prevents repeated notifications for the same city + severity state
    dedup_key = f"{city.lower().replace(' ', '_')}::{severity}::{risk_level}"
    if not force_send:
        dup = _is_duplicate(dedup_key, cooldown_minutes=cooldown)
        if dup is not None:
            return {
                "triggered": True,
                "deduplicated": True,
                "delivered": False,
                "reason": (
                    f"Suppressed duplicate {severity} alert for {city} "
                    f"(cooldown {cooldown} min active since {dup.get('timestamp', '')[:19]} UTC)."
                ),
                "existing_alert_id": dup.get("alert_id"),
            }

    now_iso = datetime.now(timezone.utc).isoformat()
    subject = f"[FogSense AI] {severity} Fog Alert — {city}"
    vis_line = f"{float(vis_m):.0f} m (observed)" if vis_m is not None else "Not available"
    message = (
        f"FogSense AI Winter Road Safety Alert\n"
        f"------------------------------------\n"
        f"Location:            {city}\n"
        f"Alert Severity:      {severity}\n"
        f"Predicted Fog Risk:  {risk_level} ({float(prediction.get('confidence', 0.0)) * 100:.1f}% confidence)\n"
        f"Measured Visibility: {vis_line}\n"
        f"Trigger Reason:      {reason}\n"
        f"Safety Guidance:     {prediction.get('safety_guideline', 'Check official traffic advisories before traveling.')}\n"
        f"Timestamp (UTC):     {now_iso}\n\n"
        f"Disclaimer: Check official IMD and local expressway traffic advisories before departing."
    )

    delivery_channel = "local_demo_log"
    sns_message_id = None
    delivery_error = None
    delivered = False
    delivery_attempts = 0
    delivery_status = "demo_logged_only"

    if has_aws_credentials() and settings.sns_topic_arn:
        max_retries = 2
        for attempt in range(1, max_retries + 2):
            delivery_attempts = attempt
            try:
                sns = SNSService(topic_arn=settings.sns_topic_arn, region=settings.aws_region)
                res = sns.publish_alert(
                    subject=subject,
                    message=message,
                    city=city,
                    severity=severity,
                    risk_level=risk_level,
                )
                sns_message_id = res.get("message_id")
                delivery_channel = "amazon_sns"
                delivered = True
                delivery_status = "sent_sns"
                delivery_error = None
                break
            except Exception as exc:
                delivery_error = str(exc)
                delivery_status = "failed_sns"
                logger.warning("SNS publish attempt %d failed: %s", attempt, exc)
    else:
        delivery_channel = "local_demo_log"
        delivered = False
        delivery_status = "demo_logged_only"

    alert_record = {
        "alert_id": f"alert-{uuid.uuid4().hex[:10]}",
        "timestamp": now_iso,
        "city": city,
        "severity": severity,
        "risk_level": risk_level,
        "measured_visibility_m": vis_m,
        "confidence": prediction.get("confidence"),
        "reason": reason,
        "message": message,
        "dedup_key": dedup_key,
        "delivery_channel": delivery_channel,
        "delivery_status": delivery_status,
        "delivery_attempts": delivery_attempts,
        "sns_message_id": sns_message_id,
        "delivery_error": delivery_error,
        "delivered_via_sns": delivered,
    }
    stored = _save_alert_record(alert_record)

    return {
        "triggered": True,
        "deduplicated": False,
        "delivered": delivered,
        "delivery_channel": delivery_channel,
        "delivery_status": delivery_status,
        "delivery_attempts": delivery_attempts,
        "reason": reason,
        "alert": stored,
    }


def dispatch_emergency_contact_alert(
    prediction: Dict[str, Any],
    preferences: Optional[Dict[str, Any]] = None,
    prefs_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Send an emergency-contact notification ONLY when explicit user consent is recorded.

    Refuses to dispatch without `emergency_contact_consent_given == True`.
    Never reports delivery unless Amazon SNS confirms the publish call.
    """
    prefs = preferences if preferences is not None else load_notification_preferences(prefs_path)
    if not prefs.get("emergency_contact_enabled"):
        return {
            "dispatched": False,
            "delivered": False,
            "delivery_status": "disabled",
            "reason": "Emergency contact notifications are disabled in Settings.",
        }
    if not prefs.get("emergency_contact_consent_given"):
        return {
            "dispatched": False,
            "delivered": False,
            "delivery_status": "blocked_no_consent",
            "reason": "Blocked: explicit user consent is required before notifying an emergency contact.",
        }
    result = evaluate_and_dispatch_alert(prediction=prediction, force_send=True)
    return {
        "dispatched": True,
        "delivered": bool(result.get("delivered")),
        "delivery_status": result.get("delivery_status", "demo_logged_only"),
        "contact_name": prefs.get("emergency_contact_name", ""),
        "consent_timestamp": prefs.get("emergency_contact_consent_timestamp"),
        "reason": result.get("reason"),
    }
