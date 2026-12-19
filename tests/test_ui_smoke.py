"""Smoke tests validating syntax, AWS wrapper imports, and chart constructors."""

from __future__ import annotations

import py_compile
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

from aws.bedrock_service import BedrockService
from aws.dynamodb_service import _from_dynamodb, _to_dynamodb
from aws.s3_service import S3Service
from aws.sns_service import SNSService
from ui.charts import (
    make_city_risk_chart,
    make_confusion_matrix_figure,
    make_feature_importance_figure,
    make_history_trend_chart,
    make_hourly_trend_chart,
    make_probability_bar_chart,
    make_risk_gauge,
    make_risk_map_figure,
    make_visibility_hourly_chart,
)

ROOT = Path(__file__).resolve().parent.parent


def test_all_python_files_compile():
    py_files = [
        p
        for p in ROOT.rglob("*.py")
        if ".venv" not in p.parts and "__pycache__" not in p.parts
    ]
    assert len(py_files) >= 20
    for py_file in py_files:
        py_compile.compile(str(py_file), doraise=True)


def test_aws_wrappers_with_mock_clients():
    # S3 mock
    s3_client = MagicMock()
    s3_client.list_objects_v2.return_value = {"Contents": []}
    s3 = S3Service(bucket="test-bucket", client=s3_client)
    assert s3.list_objects() == []

    # DynamoDB Decimal roundtrip
    raw = {"confidence": 0.875, "city": "Delhi", "inputs": {"temp": 9.2}}
    converted = _to_dynamodb(raw)
    assert _from_dynamodb(converted) == raw

    # SNS mock
    sns_client = MagicMock()
    sns_client.publish.return_value = {"MessageId": "msg-123"}
    sns = SNSService(topic_arn="arn:aws:sns:ap-south-1:123456789012:test", client=sns_client)
    res = sns.publish_alert("Subject", "Body", "Delhi", "HIGH", "HIGH RISK")
    assert res["message_id"] == "msg-123"

    # Bedrock mock
    br_client = MagicMock()
    br_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Check official advisories."}]}},
        "usage": {"inputTokens": 100, "outputTokens": 20},
    }
    br = BedrockService(model_id="test-model", client=br_client)
    out = br.generate_safety_advice("Is it safe?", "Delhi foggy")
    assert out["provider"] == "amazon_bedrock"
    assert "advisories" in out["reply"]


def test_all_chart_builders_return_figures():
    assert make_probability_bar_chart({"LOW RISK": 0.1, "MODERATE RISK": 0.2, "HIGH RISK": 0.5, "SEVERE RISK": 0.2})
    assert make_risk_gauge("HIGH RISK", 0.78)
    hourly = [{"time": "2026-01-10T06:00", "temperature_c": 8.0, "dew_point_c": 7.5, "humidity_pct": 95, "visibility_m": 240}]
    assert make_hourly_trend_chart(hourly)
    assert make_visibility_hourly_chart(hourly, threshold_m=500)
    assert make_confusion_matrix_figure([[10, 1, 0, 0], [1, 8, 1, 0], [0, 1, 9, 1], [0, 0, 1, 11]], ["LOW RISK", "MODERATE RISK", "HIGH RISK", "SEVERE RISK"])
    assert make_feature_importance_figure([{"label": "Dew Point Spread", "importance": 0.35}])
    hist = pd.DataFrame([{"timestamp": "2026-01-10T06:00:00+00:00", "city": "Delhi", "risk_level": "HIGH RISK"}])
    assert make_history_trend_chart(hist)
    assert make_city_risk_chart(hist)
    mdf = pd.DataFrame(
        [
            {
                "latitude": 28.6,
                "longitude": 77.2,
                "city": "Delhi",
                "state": "Delhi NCR",
                "model_risk": "HIGH RISK",
                "observed_band": "HIGH RISK",
                "display_risk": "HIGH RISK",
                "marker_size": 22,
                "confidence_pct": 78.0,
                "vis_text": "320 m",
                "temp_c": 9.4,
                "humidity_pct": 91.0,
                "source_label": "DEMO SAMPLE",
            }
        ]
    )
    assert make_risk_map_figure(mdf)
