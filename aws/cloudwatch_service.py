"""Amazon CloudWatch structured logging and custom metric emission helpers."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from aws.session import get_boto3_session, has_aws_credentials
from config import get_settings

logger = logging.getLogger("fogsense")


def log_structured_event(event_type: str, details: Dict[str, Any], level: str = "INFO") -> None:
    """Emit a single-line JSON log record ideal for CloudWatch Logs Insights."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "level": level,
        **details,
    }
    line = json.dumps(record, default=str)
    log_fn = getattr(logger, level.lower(), logger.info)
    log_fn(line)


def put_cloudwatch_metric(
    metric_name: str,
    value: float,
    unit: str = "Count",
    dimensions: Optional[Dict[str, str]] = None,
    namespace: Optional[str] = None,
    client=None,
) -> bool:
    """Publish a custom metric datum to Amazon CloudWatch when enabled."""
    settings = get_settings()
    if client is None and (not settings.enable_cloudwatch_metrics or not has_aws_credentials()):
        return False
    try:
        cw = client or get_boto3_session(settings.aws_region).client("cloudwatch")
        metric_datum: Dict[str, Any] = {
            "MetricName": metric_name,
            "Value": float(value),
            "Unit": unit,
        }
        if dimensions:
            metric_datum["Dimensions"] = [
                {"Name": str(k), "Value": str(v)} for k, v in dimensions.items()
            ]
        cw.put_metric_data(
            Namespace=namespace or settings.cloudwatch_namespace,
            MetricData=[metric_datum],
        )
        return True
    except Exception as exc:
        logger.debug("CloudWatch put_metric_data skipped: %s", exc)
        return False
