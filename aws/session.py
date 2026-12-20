"""AWS session helper and live connectivity/configuration status inspector.

Never hardcodes AWS keys or secrets. Uses boto3's standard credential chain
(IAM roles on Lambda/ECS/App Runner/EC2, AWS_PROFILE, or environment vars).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from config import get_settings

logger = logging.getLogger(__name__)


def get_boto3_session(region_name: Optional[str] = None):
    """Return a boto3 Session using the standard AWS credential chain."""
    import boto3

    settings = get_settings()
    return boto3.Session(region_name=region_name or settings.aws_region)


def has_aws_credentials() -> bool:
    """Return True if boto3 can resolve non-empty credentials in the environment."""
    settings = get_settings()
    if settings.mode == "demo":
        return False
    try:
        session = get_boto3_session()
        creds = session.get_credentials()
        if creds is None:
            return False
        frozen = creds.get_frozen_credentials()
        return bool(frozen and frozen.access_key and frozen.secret_key)
    except Exception:
        return False


def get_aws_status() -> Dict[str, Any]:
    """Inspect AWS configuration status across all FogSense AI services.

    This checks local configuration & credential presence without making
    slow/failing network calls on every Streamlit rerun.
    """
    settings = get_settings()
    creds_present = has_aws_credentials()
    force_demo = settings.mode == "demo"
    live_enabled = creds_present and not force_demo

    services = {
        "s3": {
            "label": "Amazon S3",
            "role": "Dataset & ML model storage",
            "configured": bool(settings.s3_bucket),
            "active": live_enabled and bool(settings.s3_bucket),
            "target": settings.s3_bucket or "Not configured (S3_BUCKET_NAME)",
        },
        "api_gateway_lambda": {
            "label": "API Gateway + Lambda",
            "role": "Serverless backend orchestration",
            "configured": bool(settings.api_gateway_url),
            "active": (not force_demo) and bool(settings.api_gateway_url),
            "target": settings.api_gateway_url or "Local in-process backend",
        },
        "dynamodb": {
            "label": "Amazon DynamoDB",
            "role": "Prediction history, alerts & weather logs",
            "configured": bool(settings.dynamodb_predictions_table),
            "active": live_enabled and bool(settings.dynamodb_predictions_table),
            "target": settings.dynamodb_predictions_table,
        },
        "bedrock": {
            "label": "Amazon Bedrock",
            "role": "Contextual AI winter safety assistant",
            "configured": bool(settings.bedrock_model_id),
            "active": live_enabled and bool(settings.bedrock_model_id),
            "target": f"{settings.bedrock_model_id} ({settings.bedrock_region})",
        },
        "sns": {
            "label": "Amazon SNS",
            "role": "High/Severe fog email notifications",
            "configured": bool(settings.sns_topic_arn),
            "active": live_enabled and bool(settings.sns_topic_arn),
            "target": settings.sns_topic_arn or "Not configured (SNS_TOPIC_ARN)",
        },
        "sagemaker": {
            "label": "Amazon SageMaker",
            "role": "Optional remote ML endpoint",
            "configured": bool(settings.sagemaker_endpoint_name),
            "active": live_enabled and bool(settings.sagemaker_endpoint_name),
            "target": settings.sagemaker_endpoint_name or "Using local Random Forest model",
        },
        "cloudwatch": {
            "label": "Amazon CloudWatch",
            "role": "Logs & backend latency/risk metrics",
            "configured": bool(settings.enable_cloudwatch_metrics),
            "active": live_enabled and bool(settings.enable_cloudwatch_metrics),
            "target": settings.cloudwatch_namespace,
        },
        "eventbridge_sentinel": {
            "label": "Amazon EventBridge (Sentinel)",
            "role": "Scheduled proactive fog scans (every 30m)",
            "configured": bool(settings.sns_topic_arn),
            "active": live_enabled and bool(settings.sns_topic_arn),
            "target": "aws.sentinel_lambda.lambda_handler",
        },
    }

    active_count = sum(1 for info in services.values() if info["active"])
    mode_label = "AWS CONNECTED" if active_count > 0 else "DEMO MODE"

    return {
        "mode_label": mode_label,
        "requested_mode": settings.mode,
        "credentials_detected": creds_present,
        "region": settings.aws_region,
        "active_service_count": active_count,
        "total_services": len(services),
        "services": services,
    }


def verify_sts_identity() -> Dict[str, Any]:
    """Optional active verification call to AWS STS GetCallerIdentity."""
    try:
        session = get_boto3_session()
        sts = session.client("sts")
        ident = sts.get_caller_identity()
        return {
            "ok": True,
            "account": ident.get("Account"),
            "arn": ident.get("Arn"),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
