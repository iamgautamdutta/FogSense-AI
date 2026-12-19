"""Amazon SageMaker Runtime integration for optional remote ML inference."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

from aws.session import get_boto3_session

logger = logging.getLogger(__name__)


class SageMakerService:
    """Invokes a deployed SageMaker real-time endpoint returning class probabilities."""

    def __init__(self, endpoint_name: str, region: Optional[str] = None, client=None):
        self.endpoint_name = endpoint_name
        self.region = region
        self._client = client

    @property
    def client(self):
        if self._client is None:
            self._client = get_boto3_session(self.region).client("sagemaker-runtime")
        return self._client

    def predict(self, feature_dict: Dict[str, float]) -> Dict[str, Any]:
        """Send engineered feature vector as JSON to SageMaker endpoint."""
        payload = json.dumps({"features": feature_dict}).encode("utf-8")
        response = self.client.invoke_endpoint(
            EndpointName=self.endpoint_name,
            ContentType="application/json",
            Accept="application/json",
            Body=payload,
        )
        raw_body = response["Body"].read().decode("utf-8")
        result = json.loads(raw_body)
        logger.info("SageMaker endpoint %s returned prediction", self.endpoint_name)
        return result
