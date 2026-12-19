"""Amazon SNS integration for intelligent winter fog safety notifications."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from aws.session import get_boto3_session

logger = logging.getLogger(__name__)


class SNSService:
    """Publishes deduplicated fog alerts and manages email subscriptions via Amazon SNS."""

    def __init__(self, topic_arn: str, region: Optional[str] = None, client=None):
        self.topic_arn = topic_arn
        self.region = region
        self._client = client

    @property
    def client(self):
        if self._client is None:
            self._client = get_boto3_session(self.region).client("sns")
        return self._client

    def publish_alert(
        self,
        subject: str,
        message: str,
        city: str,
        severity: str,
        risk_level: str,
    ) -> Dict[str, Any]:
        """Publish a fog alert message to the configured SNS topic."""
        # SNS subjects must be <= 100 ASCII characters
        safe_subject = subject[:99]
        resp = self.client.publish(
            TopicArn=self.topic_arn,
            Subject=safe_subject,
            Message=message,
            MessageAttributes={
                "city": {"DataType": "String", "StringValue": str(city)},
                "severity": {"DataType": "String", "StringValue": str(severity)},
                "risk_level": {"DataType": "String", "StringValue": str(risk_level)},
            },
        )
        message_id = resp.get("MessageId")
        logger.info("Published SNS fog alert %s for %s (%s)", message_id, city, severity)
        return {
            "ok": True,
            "message_id": message_id,
            "topic_arn": self.topic_arn,
        }

    def subscribe_email(self, email_address: str) -> Dict[str, Any]:
        """Create an email subscription on the SNS topic (requires inbox confirmation)."""
        resp = self.client.subscribe(
            TopicArn=self.topic_arn,
            Protocol="email",
            Endpoint=email_address.strip(),
            ReturnSubscriptionArn=True,
        )
        return {
            "ok": True,
            "subscription_arn": resp.get("SubscriptionArn"),
            "note": "AWS SNS sent a confirmation link to the email address. Confirm it to receive alerts.",
        }

    def list_subscriptions(self) -> Dict[str, Any]:
        """List active/pending subscriptions for the configured SNS topic."""
        resp = self.client.list_subscriptions_by_topic(TopicArn=self.topic_arn)
        subs = [
            {
                "protocol": s.get("Protocol"),
                "endpoint": s.get("Endpoint"),
                "status": (
                    "PendingConfirmation"
                    if s.get("SubscriptionArn") == "PendingConfirmation"
                    else "Confirmed"
                ),
            }
            for s in resp.get("Subscriptions", [])
        ]
        return {"ok": True, "subscriptions": subs}
