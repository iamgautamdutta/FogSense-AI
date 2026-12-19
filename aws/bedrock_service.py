"""Amazon Bedrock integration for the FogSense AI Winter Safety Assistant."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from aws.session import get_boto3_session

logger = logging.getLogger(__name__)

SAFETY_SYSTEM_PROMPT = """You are FogSense AI, an intelligent winter fog and road safety advisor focused on North India highways and urban corridors.

Strict safety and honesty rules:
1. Ground every recommendation strictly in the weather observations, ML fog-risk predictions, and measured visibility supplied in the context.
2. Clearly distinguish MEASURED VISIBILITY (if available) from MODEL-PREDICTED FOG RISK.
3. NEVER guarantee or claim that a road or journey is completely "safe". Always advise checking official traffic/IMD/expressway advisories before departing.
4. Provide practical, actionable winter driving precautions (speed moderation, safe following distance, low-beam/fog lamps, avoiding hazard lights while moving, avoiding overtaking, delaying non-essential travel in dense fog).
5. If live data is unavailable or in Demo Mode, explicitly state that caveat.
6. Keep responses clear, calm, well-structured, and concise with bullet points."""


class BedrockService:
    """Wrapper around Amazon Bedrock Runtime Converse API."""

    def __init__(
        self,
        model_id: str = "anthropic.claude-3-5-sonnet-20240620-v2:0",
        region: Optional[str] = None,
        max_tokens: int = 500,
        client=None,
    ):
        self.model_id = model_id
        self.region = region
        self.max_tokens = max_tokens
        self._client = client

    @property
    def client(self):
        if self._client is None:
            self._client = get_boto3_session(self.region).client("bedrock-runtime")
        return self._client

    def generate_safety_advice(
        self,
        user_question: str,
        context_summary: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Generate contextual winter road safety advice via Amazon Bedrock Converse API."""
        messages: List[Dict[str, Any]] = []

        if conversation_history:
            for turn in conversation_history[-6:]:
                role = turn.get("role")
                text = str(turn.get("content", "")).strip()
                if role in {"user", "assistant"} and text:
                    messages.append({"role": role, "content": [{"text": text}]})

        enriched_prompt = (
            f"=== CURRENT WEATHER & FOG MODEL CONTEXT ===\n"
            f"{context_summary}\n"
            f"===========================================\n\n"
            f"User Question: {user_question}"
        )
        messages.append({"role": "user", "content": [{"text": enriched_prompt}]})

        response = self.client.converse(
            modelId=self.model_id,
            system=[{"text": SAFETY_SYSTEM_PROMPT}],
            messages=messages,
            inferenceConfig={"maxTokens": self.max_tokens, "temperature": 0.3},
        )

        output_blocks = response.get("output", {}).get("message", {}).get("content", [])
        text_parts = [block.get("text", "") for block in output_blocks if "text" in block]
        reply = "\n".join(text_parts).strip()

        usage = response.get("usage", {})
        return {
            "reply": reply,
            "provider": "amazon_bedrock",
            "model_id": self.model_id,
            "region": self.region,
            "input_tokens": usage.get("inputTokens"),
            "output_tokens": usage.get("outputTokens"),
        }
