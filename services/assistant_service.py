"""AI FogSense Copilot — Tool-using assistant backed by Amazon Bedrock (+ Demo fallback).

Executes real domain tools via `services/copilot_tools.py`, grounds every reply in
actual tool outputs (never fabricated weather or predictions), exposes `tools_used`
to the UI, and supports both English and Hindi (Devanagari).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from aws.bedrock_service import BedrockService
from aws.session import has_aws_credentials
from config import get_settings
from services.copilot_tools import dispatch_copilot_tools, format_tool_context

logger = logging.getLogger(__name__)


def _summarize_tool_outputs_english(
    question: str,
    tools_used: List[str],
    outputs: Dict[str, Any],
) -> str:
    """Build a crisp, strictly grounded English answer from executed tool outputs."""
    parts: List[str] = []

    if "predict_fog" in outputs and isinstance(outputs["predict_fog"], dict):
        pf = outputs["predict_fog"]
        if "top_city" in pf and pf["top_city"]:
            tc = pf["top_city"]
            parts.append(f"**Highest Current Fog Risk:** **{tc['city']}** — `{tc['risk_level']}` ({tc['confidence']*100:.1f}% confidence, model: `{tc.get('selected_model_name')}`).")
            ranking = ", ".join(f"{r['city']} ({r['risk_level'].replace(' RISK','')})" for r in pf.get("ranked", [])[:4])
            parts.append(f"- Top monitored cities: {ranking}.")
        elif not pf.get("error"):
            vis_txt = f"{pf['measured_visibility_m']:.0f} m" if pf.get("measured_visibility_m") is not None else "Not reported"
            parts.append(
                f"**{pf['city']} Fog Assessment:** `{pf['risk_level']}` ({pf['confidence']*100:.1f}% confidence) · "
                f"Observed visibility: **{vis_txt}** · Model: `{pf.get('selected_model_name')}`."
            )
            if pf.get("explanation_narrative"):
                parts.append(f"- {pf['explanation_narrative']}")

    if "compare_city_risks" in outputs:
        cmp = outputs["compare_city_risks"]
        c1, c2 = cmp.get("city1", {}), cmp.get("city2", {})
        if not c1.get("error") and not c2.get("error"):
            parts.append(
                f"**City Comparison — {c1['city']} vs. {c2['city']}:**\n"
                f"- **{c1['city']}:** `{c1['risk_level']}` ({c1['confidence']*100:.1f}% conf, vis: {c1.get('measured_visibility_m')} m)\n"
                f"- **{c2['city']}:** `{c2['risk_level']}` ({c2['confidence']*100:.1f}% conf, vis: {c2.get('measured_visibility_m')} m)\n"
                f"- Higher modeled risk: **{cmp.get('higher_risk_city')}**."
            )

    if "get_recommended_departure_window" in outputs:
        rt = outputs["get_recommended_departure_window"]
        if not rt.get("error"):
            parts.append(
                f"**Route Intelligence — {rt['origin']} → {rt['destination']} (~{rt['distance_km']} km):**\n"
                f"- Current corridor risk: `{rt['current_corridor_risk']}` · Data: `{rt['source_label']}`\n"
                f"- Best lower-risk 3-hour window: **{rt['best_window']}** (`{rt['best_window_risk']}`)\n"
                f"- Fog-adjusted caution time: **~{rt['estimated_caution_hours']} hrs** (clear-weather ~{rt['base_hours']} hrs)\n"
                f"- Elevated (High/Severe) hours in next 24h: **{rt['high_risk_hours_24h']}**"
            )

    if "get_hourly_forecast" in outputs:
        fc = outputs["get_hourly_forecast"]
        if not fc.get("error") and fc.get("points"):
            lines = [f"**Multi-Horizon Forecast for {fc['city']}** *(Trend: `{fc.get('trend')}`, Peak: `{fc.get('peak_future_risk')}` at `{fc.get('peak_future_horizon')}`)*:"]
            for pt in fc["points"]:
                lines.append(f"- **{pt['horizon']}**: `{pt['risk']}` ({pt['confidence_pct']}% conf) · {pt['temp_c']}°C, RH {pt['rh_pct']}% *(source: {pt['kind']})*")
            parts.append("\n".join(lines))

    if "explain_prediction" in outputs:
        ex = outputs["explain_prediction"]
        if not ex.get("error"):
            lines = [f"**Explainability ({ex.get('method')}) — {ex['city']} (`{ex['risk_level']}`):**", f"- {ex.get('narrative')}"]
            for f in ex.get("top_factors", [])[:3]:
                lines.append(f"- **{f['label']}** (`{f['value']}`): {f['summary']}")
            parts.append("\n".join(lines))

    if "get_active_alerts" in outputs:
        al = outputs["get_active_alerts"]
        if al.get("count", 0) == 0:
            parts.append("**Active Alerts:** No alerts logged matching this query.")
        else:
            lines = [f"**Recent Fog Alerts ({al['count']} found):**"]
            for a in al.get("latest_alerts", [])[:3]:
                sns_txt = "SNS confirmed" if a.get("delivered_via_sns") else "Local demo log"
                lines.append(f"- **{a['city']}** (`{a['severity']}` · `{a['risk_level']}`) — {a['reason']} *({sns_txt})*")
            parts.append("\n".join(lines))

    if "get_historical_data" in outputs:
        hd = outputs["get_historical_data"]
        if hd.get("count", 0) > 0:
            parts.append(
                f"**Historical Trend ({hd['city']}):** {hd['high_severe_count']}/{hd['count']} stored predictions "
                f"(**{hd['high_severe_pct']}%**) rated High or Severe. Backend: `{hd.get('storage_backend')}`."
            )
        else:
            parts.append(f"**Historical Trend ({hd['city']}):** No stored prediction records found yet.")

    if "get_model_performance" in outputs:
        mp = outputs["get_model_performance"]
        parts.append(
            f"**Selected Model Performance:** `{mp.get('selected_model')}` (`{mp.get('model_version')}`)\n"
            f"- Accuracy: **{mp.get('accuracy')}** | Macro F1: **{mp.get('macro_f1')}** | Within-1-Tier: **{mp.get('within_one_tier_accuracy')}**\n"
            f"- HIGH recall: **{mp.get('high_recall')}** | SEVERE recall: **{mp.get('severe_recall')}** | Dangerous FNR: **{mp.get('dangerous_fnr')}**\n"
            f"- Models benchmarked: {', '.join(mp.get('models_compared', [])) or 'N/A'}\n"
            f"- *{mp.get('data_note')}*"
        )

    if "get_current_weather" in outputs:
        cw = outputs["get_current_weather"]
        if not cw.get("error"):
            vis_txt = f"{cw['visibility_m']:.0f} m" if cw.get("visibility_m") is not None else "Not reported"
            parts.append(
                f"**Current Weather ({cw['city']} — {cw.get('source_label')}):** "
                f"{cw['temperature_c']}°C, dew pt {cw['dew_point_c']}°C, RH {cw['humidity_pct']}%, "
                f"wind {cw['wind_speed_kmh']} km/h, observed visibility **{vis_txt}** (`{cw.get('observed_at')}`)."
            )

    parts.append(
        "**Safety Precautions:**\n"
        "- Use low-beam headlights and fog lamps (never high beams), keep 3–4× following distance, and avoid overtaking.\n"
        "- *Safety Notice:* FogSense AI cannot confirm that any road is safe for travel. Always verify official IMD warnings and local expressway advisories before departing."
    )
    return "\n\n".join(parts)


def _summarize_tool_outputs_hindi(outputs: Dict[str, Any]) -> str:
    """Build a crisp, strictly grounded Hindi (Devanagari) answer from tool outputs."""
    parts: List[str] = []

    if "predict_fog" in outputs and isinstance(outputs["predict_fog"], dict):
        pf = outputs["predict_fog"]
        if "top_city" in pf and pf["top_city"]:
            tc = pf["top_city"]
            parts.append(f"**सबसे अधिक कोहरा जोखिम:** **{tc['city']}** — `{tc['risk_level']}` ({tc['confidence']*100:.1f}% विश्वास)।")
        elif not pf.get("error"):
            vis_txt = f"{pf['measured_visibility_m']:.0f} मीटर" if pf.get("measured_visibility_m") is not None else "उपलब्ध नहीं"
            parts.append(f"**{pf['city']} कोहरा आकलन:** `{pf['risk_level']}` ({pf['confidence']*100:.1f}% विश्वास) | दृश्यता: **{vis_txt}**।")

    if "get_recommended_departure_window" in outputs:
        rt = outputs["get_recommended_departure_window"]
        if not rt.get("error"):
            parts.append(
                f"**मार्ग सलाह — {rt['origin']} → {rt['destination']}:**\n"
                f"- वर्तमान जोखिम: `{rt['current_corridor_risk']}`\n"
                f"- बेहतर 3-घंटे प्रस्थान विंडो: **{rt['best_window']}** (`{rt['best_window_risk']}`)\n"
                f"- अनुमानित सावधानी समय: **~{rt['estimated_caution_hours']} घंटे**"
            )

    if "get_hourly_forecast" in outputs:
        fc = outputs["get_hourly_forecast"]
        if not fc.get("error") and fc.get("points"):
            lines = [f"**{fc['city']} का आगामी पूर्वानुमान** *(रुझान: `{fc.get('trend')}`)*:"]
            for pt in fc["points"][:5]:
                lines.append(f"- **{pt['horizon']}**: `{pt['risk']}` ({pt['confidence_pct']}%) · {pt['temp_c']}°C, नमी {pt['rh_pct']}%")
            parts.append("\n".join(lines))

    if "get_model_performance" in outputs:
        mp = outputs["get_model_performance"]
        parts.append(
            f"**चयनित ML मॉडल:** `{mp.get('selected_model')}` | Accuracy: `{mp.get('accuracy')}` | Macro F1: `{mp.get('macro_f1')}`।"
        )

    parts.append(
        "**सुरक्षा सावधानियाँ:**\n"
        "- केवल लो-बीम और फॉग लैंप का उपयोग करें, आगे की गाड़ी से 3–4 गुना दूरी रखें, और ओवरटेक न करें।\n"
        "- *सुरक्षा सूचना:* FogSense AI किसी भी मार्ग को पूरी तरह सुरक्षित घोषित नहीं करता। यात्रा से पहले आधिकारिक **IMD मौसम चेतावनी** व ट्रैफ़िक एडवाइजरी अवश्य जाँचें।"
    )
    return "\n\n".join(parts)


def generate_assistant_reply(
    question: str,
    city: str = "Delhi",
    destination: Optional[str] = None,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    language: str = "English",
) -> Dict[str, Any]:
    """Dispatch real Copilot tools, then synthesize via Amazon Bedrock or grounded fallback."""
    settings = get_settings()
    tools_used, tool_outputs = dispatch_copilot_tools(
        question=question,
        default_city=city,
        default_destination=destination,
    )
    tool_context = format_tool_context(tool_outputs)
    if language == "Hindi":
        tool_context += "\n\nINSTRUCTION: Respond clearly in natural Hindi (Devanagari script), keeping risk tiers readable."

    if has_aws_credentials() and settings.bedrock_model_id:
        try:
            bedrock = BedrockService(
                model_id=settings.bedrock_model_id,
                region=settings.bedrock_region,
                max_tokens=settings.bedrock_max_tokens,
            )
            res = bedrock.generate_safety_advice(
                user_question=question,
                context_summary=f"Executed Tools: {tools_used}\nTool Outputs:\n{tool_context}",
                conversation_history=conversation_history,
            )
            return {
                **res,
                "is_bedrock": True,
                "language": language,
                "tools_used": tools_used,
                "tool_outputs": tool_outputs,
            }
        except Exception as exc:
            logger.warning("Bedrock failed; falling back to grounded Demo Copilot: %s", exc)
            fallback_note = f"Amazon Bedrock unavailable ({str(exc)[:120]}). Using tool-grounded Demo Mode Copilot."
    else:
        fallback_note = "DEMO MODE: Amazon Bedrock not connected. Grounding response directly in executed local tools."

    reply_text = (
        _summarize_tool_outputs_hindi(tool_outputs)
        if language == "Hindi"
        else _summarize_tool_outputs_english(question, tools_used, tool_outputs)
    )
    return {
        "reply": reply_text,
        "provider": "demo_tool_copilot",
        "model_id": "local-tool-copilot-v2",
        "is_bedrock": False,
        "language": language,
        "notice": fallback_note,
        "tools_used": tools_used,
        "tool_outputs": tool_outputs,
    }
