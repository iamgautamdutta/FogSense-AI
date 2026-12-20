"""Phase 5 tests: Copilot tool alias, consent-gated emergency alerts, SNS retry & statistical drift."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from services.alert_service import (
    dispatch_emergency_contact_alert,
    load_notification_preferences,
    save_notification_preferences,
)
from services.copilot_tools import TOOL_ALIASES, TOOL_REGISTRY, get_historical_weather
from services.monitoring_service import (
    check_retraining_eligibility,
    compute_ks_statistic,
    compute_psi,
)


def test_copilot_historical_weather_alias_registered():
    assert "get_historical_weather" in TOOL_ALIASES
    assert "get_historical_data" in TOOL_REGISTRY
    out = get_historical_weather(city="Delhi")
    assert isinstance(out, dict)
    assert "count" in out or "records" in out or "total_records" in out or len(out) > 0


def test_emergency_contact_alert_strictly_requires_explicit_consent(tmp_path: Path):
    prefs_path = tmp_path / "prefs.json"
    # Default: disabled & no consent
    prefs = load_notification_preferences(prefs_path)
    assert prefs["emergency_contact_consent_given"] is False

    # Enabled WITHOUT consent => MUST BE BLOCKED
    save_notification_preferences(
        {
            "emergency_contact_enabled": True,
            "emergency_contact_name": "Family Contact",
            "emergency_contact_consent_given": False,
        },
        path=prefs_path,
    )
    blocked = dispatch_emergency_contact_alert(
        {"city": "Delhi", "risk_level": "SEVERE RISK", "confidence": 0.9},
        prefs_path=prefs_path,
    )
    assert blocked["dispatched"] is False
    assert blocked["delivery_status"] == "blocked_no_consent"

    # Enabled WITH explicit consent => records timestamp & runs (demo mode never fakes SNS sent!)
    saved = save_notification_preferences(
        {
            "emergency_contact_enabled": True,
            "emergency_contact_name": "Family Contact",
            "emergency_contact_consent_given": True,
        },
        path=prefs_path,
    )
    assert saved["emergency_contact_consent_timestamp"] is not None
    sent = dispatch_emergency_contact_alert(
        {"city": "Delhi", "risk_level": "SEVERE RISK", "confidence": 0.9},
        prefs_path=prefs_path,
    )
    assert sent["dispatched"] is True
    assert sent["delivered"] is False  # No AWS SNS credentials locally => honest demo_logged_only


def test_psi_and_ks_drift_statistics_and_retraining_gate():
    rng = np.random.default_rng(7)
    ref = rng.normal(12.0, 2.0, size=200)
    same = rng.normal(12.1, 2.0, size=100)
    shifted = rng.normal(20.0, 2.0, size=100)

    assert compute_psi(ref, same) < 0.15
    assert compute_psi(ref, shifted) > 0.25
    assert compute_ks_statistic(ref, same) < 0.20
    assert compute_ks_statistic(ref, shifted) > 0.70

    # Retraining gate MUST reject synthetic & forecast rows
    synthetic_df = pd.DataFrame(
        {
            "data_source": ["synthetic_physics_based"] * 300,
            "observation_quality": ["synthetic_reference"] * 300,
            "visibility_m": [250.0] * 300,
        }
    )
    gate_syn = check_retraining_eligibility(synthetic_df, min_verified_rows=200)
    assert gate_syn["eligible_for_retraining"] is False
    assert gate_syn["verified_observed_rows"] == 0

    real_df = pd.DataFrame(
        {
            "data_source": ["open_meteo_observed"] * 220,
            "observation_quality": ["observed_verified"] * 220,
            "visibility_m": [400.0] * 220,
        }
    )
    gate_real = check_retraining_eligibility(real_df, min_verified_rows=200)
    assert gate_real["eligible_for_retraining"] is True
    assert gate_real["verified_observed_rows"] == 220
