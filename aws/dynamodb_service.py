"""Amazon DynamoDB integration for prediction history, alerts, and weather snapshots."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Dict, List, Optional

from aws.session import get_boto3_session

logger = logging.getLogger(__name__)


def _to_dynamodb(obj: Any) -> Any:
    """Recursively convert floats to Decimal for DynamoDB compatibility."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        if obj != obj:  # NaN check
            return None
        return Decimal(str(round(obj, 6)))
    if isinstance(obj, dict):
        return {str(k): _to_dynamodb(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_to_dynamodb(v) for v in obj]
    return obj


def _from_dynamodb(obj: Any) -> Any:
    """Recursively convert Decimal back to int/float for JSON and Python callers."""
    if isinstance(obj, Decimal):
        return int(obj) if obj % 1 == 0 else float(obj)
    if isinstance(obj, dict):
        return {k: _from_dynamodb(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_from_dynamodb(v) for v in obj]
    return obj


class DynamoDBService:
    """Manages FogSense AI DynamoDB tables using clean typed item helpers."""

    def __init__(
        self,
        predictions_table: str = "fogsense-predictions",
        alerts_table: str = "fogsense-alerts",
        weather_table: str = "fogsense-weather",
        region: Optional[str] = None,
        resource=None,
    ):
        self.predictions_table_name = predictions_table
        self.alerts_table_name = alerts_table
        self.weather_table_name = weather_table
        self.region = region
        self._resource = resource

    @property
    def resource(self):
        if self._resource is None:
            self._resource = get_boto3_session(self.region).resource("dynamodb")
        return self._resource

    def put_prediction(self, prediction: Dict[str, Any]) -> Dict[str, Any]:
        """Store a fog prediction record in DynamoDB."""
        now_iso = prediction.get("timestamp") or datetime.now(timezone.utc).isoformat()
        city = str(prediction.get("city", "Unknown"))
        record_id = prediction.get("prediction_id") or f"{city.lower().replace(' ', '-')}-{uuid.uuid4().hex[:10]}"

        item = {
            "prediction_id": record_id,
            "city": city,
            "timestamp": now_iso,
            "risk_level": prediction.get("risk_level"),
            "effective_safety_risk": prediction.get("effective_safety_risk", prediction.get("risk_level")),
            "confidence": prediction.get("confidence", 0.0),
            "probabilities": prediction.get("probabilities", {}),
            "inputs": prediction.get("inputs", {}),
            "measured_visibility_m": prediction.get("measured_visibility_m"),
            "measured_visibility_band": prediction.get("measured_visibility_band"),
            "inference_backend": prediction.get("inference_backend", "local_random_forest"),
            "model_version": prediction.get("model_version", "rf-v1.0"),
            "data_source": prediction.get("data_source", "user_input"),
        }
        table = self.resource.Table(self.predictions_table_name)
        table.put_item(Item=_to_dynamodb(item))
        logger.info("Stored prediction %s for %s in DynamoDB", record_id, city)
        return item

    def list_predictions(
        self,
        city: Optional[str] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        """Retrieve recent predictions from DynamoDB (sorted newest first)."""
        table = self.resource.Table(self.predictions_table_name)
        if city:
            from boto3.dynamodb.conditions import Attr

            resp = table.scan(FilterExpression=Attr("city").eq(city), Limit=max(limit * 2, 100))
        else:
            resp = table.scan(Limit=max(limit * 2, 100))

        items = [_from_dynamodb(i) for i in resp.get("Items", [])]
        items.sort(key=lambda x: str(x.get("timestamp", "")), reverse=True)
        return items[:limit]

    def put_alert(self, alert: Dict[str, Any]) -> Dict[str, Any]:
        """Store an alert event in DynamoDB."""
        now_iso = alert.get("timestamp") or datetime.now(timezone.utc).isoformat()
        alert_id = alert.get("alert_id") or f"alert-{uuid.uuid4().hex[:12]}"
        item = {
            **alert,
            "alert_id": alert_id,
            "timestamp": now_iso,
        }
        table = self.resource.Table(self.alerts_table_name)
        table.put_item(Item=_to_dynamodb(item))
        return item

    def list_alerts(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Retrieve recent alert events (newest first)."""
        table = self.resource.Table(self.alerts_table_name)
        resp = table.scan(Limit=max(limit * 2, 100))
        items = [_from_dynamodb(i) for i in resp.get("Items", [])]
        items.sort(key=lambda x: str(x.get("timestamp", "")), reverse=True)
        return items[:limit]

    def put_weather_snapshot(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        """Store a live weather snapshot for historical reference."""
        now_iso = snapshot.get("fetched_at") or datetime.now(timezone.utc).isoformat()
        city = str(snapshot.get("city", "Unknown"))
        snapshot_id = f"{city.lower().replace(' ', '-')}-{uuid.uuid4().hex[:10]}"
        item = {
            "snapshot_id": snapshot_id,
            "city": city,
            "timestamp": now_iso,
            "temperature_c": snapshot.get("temperature_c"),
            "humidity_pct": snapshot.get("humidity_pct"),
            "dew_point_c": snapshot.get("dew_point_c"),
            "wind_speed_kmh": snapshot.get("wind_speed_kmh"),
            "pressure_hpa": snapshot.get("pressure_hpa"),
            "visibility_m": snapshot.get("visibility_m"),
            "condition": snapshot.get("condition"),
            "source": snapshot.get("source"),
        }
        table = self.resource.Table(self.weather_table_name)
        table.put_item(Item=_to_dynamodb(item))
        return item
