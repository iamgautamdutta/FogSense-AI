"""AWS Lambda handler for FogSense Sentinel (scheduled via Amazon EventBridge)."""

from __future__ import annotations

import json
import time
from typing import Any, Dict

from aws.cloudwatch_service import log_structured_event, put_cloudwatch_metric
from services.sentinel_service import run_sentinel_scan


def lambda_handler(event: Dict[str, Any], context: Any = None) -> Dict[str, Any]:
    """Scheduled EventBridge entrypoint scanning all monitored cities proactively."""
    start = time.perf_counter()
    cities = event.get("cities") if isinstance(event, dict) else None
    vis_thr = event.get("visibility_threshold_m") if isinstance(event, dict) else None
    cooldown = event.get("cooldown_minutes") if isinstance(event, dict) else None

    summary = run_sentinel_scan(
        cities=cities,
        visibility_threshold_m=vis_thr,
        cooldown_minutes=cooldown,
        persist_predictions=True,
    )
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    summary["latency_ms"] = latency_ms

    log_structured_event(
        "sentinel_scan_completed",
        {
            "cities_scanned": summary["cities_scanned"],
            "rising_danger_count": summary["rising_danger_count"],
            "alerts_triggered": summary["alerts_triggered"],
            "alerts_deduplicated": summary["alerts_deduplicated"],
            "sns_confirmed_sent": summary["sns_confirmed_sent"],
            "latency_ms": latency_ms,
        },
    )
    put_cloudwatch_metric("SentinelCitiesScanned", summary["cities_scanned"])
    put_cloudwatch_metric("SentinelAlertsTriggered", summary["alerts_triggered"])
    put_cloudwatch_metric("SentinelRisingRiskCities", summary["rising_danger_count"])
    put_cloudwatch_metric("SentinelScanLatencyMs", latency_ms, unit="Milliseconds")

    return {
        "statusCode": 200,
        "body": json.dumps(summary, default=str),
    }
