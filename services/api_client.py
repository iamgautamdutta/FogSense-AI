"""Optional HTTP client routing Streamlit requests via Amazon API Gateway -> Lambda."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import requests

from config import get_settings

logger = logging.getLogger(__name__)


class APIGatewayClient:
    """Calls FogSense AI's API Gateway endpoints when FOGSENSE_API_GATEWAY_URL is set."""

    def __init__(self, base_url: Optional[str] = None, api_key: Optional[str] = None, timeout: int = 12):
        settings = get_settings()
        self.base_url = (base_url if base_url is not None else settings.api_gateway_url).rstrip("/")
        self.api_key = api_key if api_key is not None else settings.api_key
        self.timeout = timeout

    @property
    def enabled(self) -> bool:
        settings = get_settings()
        return bool(self.base_url) and settings.mode != "demo"

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-Api-Key"] = self.api_key
        return headers

    def health(self) -> Dict[str, Any]:
        resp = requests.get(f"{self.base_url}/health", headers=self._headers(), timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def predict(
        self,
        weather_input: Dict[str, Any],
        city: str = "Delhi",
        measured_visibility_m: Optional[float] = None,
        persist: bool = True,
        evaluate_alert: bool = True,
    ) -> Dict[str, Any]:
        payload = {
            "city": city,
            "inputs": weather_input,
            "measured_visibility_m": measured_visibility_m,
            "persist": persist,
            "evaluate_alert": evaluate_alert,
        }
        resp = requests.post(
            f"{self.base_url}/predict",
            json=payload,
            headers=self._headers(),
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def weather(self, city: str) -> Dict[str, Any]:
        resp = requests.get(
            f"{self.base_url}/weather",
            params={"city": city},
            headers=self._headers(),
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def assistant(
        self,
        question: str,
        city: str,
        destination: Optional[str] = None,
        history: Optional[list] = None,
    ) -> Dict[str, Any]:
        resp = requests.post(
            f"{self.base_url}/assistant",
            json={"question": question, "city": city, "destination": destination, "history": history or []},
            headers=self._headers(),
            timeout=max(self.timeout, 25),
        )
        resp.raise_for_status()
        return resp.json()
