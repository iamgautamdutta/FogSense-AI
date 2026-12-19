"""AI Winter Safety Assistant service backed by Amazon Bedrock with English/Hindi support."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from aws.bedrock_service import BedrockService
from aws.session import has_aws_credentials
from config import get_settings
from ml.predict import predict_fog_risk
from services.weather_service import get_city_weather

logger = logging.getLogger(__name__)


def _build_location_context(city: str) -> tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Fetch weather + ML fog prediction for a city and format context text."""
    weather = get_city_weather(city)
    if weather.get("error"):
        return f"{city}: Weather unavailable ({weather['error']}).", weather, {}

    prediction = predict_fog_risk(
        {
            "temperature_c": weather["temperature_c"],
            "dew_point_c": weather["dew_point_c"],
            "humidity_pct": weather["humidity_pct"],
            "wind_speed_kmh": weather["wind_speed_kmh"],
            "pressure_hpa": weather["pressure_hpa"],
            "hour_of_day": weather.get("hour_of_day", 6),
            "month": weather.get("month", 1),
        },
        city=weather["city"],
        measured_visibility_m=weather.get("visibility_m"),
    )

    vis_str = (
        f"{weather['visibility_m']:.0f} m (Observed — {prediction['measured_visibility_band']})"
        if weather.get("visibility_m") is not None
        else "Not reported"
    )
    factors = ", ".join(
        f"{f['label']}={f['value']} ({f['direction']})"
        for f in prediction.get("factor_explanations", [])[:3]
    )

    summary = (
        f"Location: {weather['city']} ({weather.get('source_label', 'unknown source')})\n"
        f"- Temperature: {weather['temperature_c']}°C | Dew Point: {weather['dew_point_c']}°C | "
        f"Spread: {weather['temperature_c'] - weather['dew_point_c']:.1f}°C\n"
        f"- Humidity: {weather['humidity_pct']}% | Wind: {weather['wind_speed_kmh']} km/h | "
        f"Pressure: {weather['pressure_hpa']} hPa\n"
        f"- Condition: {weather.get('condition', 'N/A')}\n"
        f"- Measured Visibility (NOT fed to ML model): {vis_str}\n"
        f"- ML Predicted Fog Risk: {prediction['risk_level']} ({prediction['confidence']*100:.1f}% confidence)\n"
        f"- Effective Combined Risk: {prediction['effective_safety_risk']}\n"
        f"- Top Model Drivers: {factors}\n"
        f"- Data is live: {weather.get('is_live', False)}"
    )
    return summary, weather, prediction


def _generate_demo_reply_hindi(
    origin_weather: Dict[str, Any],
    origin_pred: Dict[str, Any],
    dest_weather: Optional[Dict[str, Any]] = None,
    dest_pred: Optional[Dict[str, Any]] = None,
) -> str:
    """Grounded Hindi winter road-safety guidance for North India commuters."""
    o_city = origin_weather.get("city", "चयनित शहर")
    o_risk = origin_pred.get("effective_safety_risk", origin_pred.get("risk_level", "UNKNOWN"))
    o_model = origin_pred.get("risk_level", "UNKNOWN")
    o_conf = float(origin_pred.get("confidence", 0.0)) * 100.0
    o_vis = origin_weather.get("visibility_m")
    o_vis_txt = f"**{o_vis:.0f} मीटर**" if o_vis is not None else "उपलब्ध नहीं"

    lines: List[str] = []
    if dest_weather and dest_pred and not dest_weather.get("error"):
        d_city = dest_weather.get("city", "गंतव्य")
        d_risk = dest_pred.get("effective_safety_risk", dest_pred.get("risk_level", "UNKNOWN"))
        d_vis = dest_weather.get("visibility_m")
        d_vis_txt = f"**{d_vis:.0f} मीटर**" if d_vis is not None else "उपलब्ध नहीं"
        rank = {"LOW RISK": 0, "MODERATE RISK": 1, "HIGH RISK": 2, "SEVERE RISK": 3}
        corridor_risk = max([o_risk, d_risk], key=lambda r: rank.get(r, 1))
        lines.append(f"**मार्ग कोहरा आकलन: {o_city} → {d_city} — कुल स्तर: {corridor_risk}**\n")
        lines.append(f"- **{o_city}:** मॉडल जोखिम **{o_model}** ({o_conf:.0f}% विश्वास) | दृश्यता: {o_vis_txt} | तापमान {origin_weather['temperature_c']}°C, नमी {origin_weather['humidity_pct']}%.")
        lines.append(f"- **{d_city}:** मॉडल जोखिम **{dest_pred.get('risk_level')}** ({float(dest_pred.get('confidence', 0))*100:.0f}% विश्वास) | दृश्यता: {d_vis_txt} | तापमान {dest_weather['temperature_c']}°C, नमी {dest_weather['humidity_pct']}%.")
        active_risk = corridor_risk
    else:
        lines.append(f"**{o_city} के लिए कोहरा सुरक्षा आकलन: {o_risk}**\n")
        lines.append(f"- **मॉडल अनुमानित जोखिम:** {o_model} ({o_conf:.0f}% विश्वास) — इसमें मापी गई दृश्यता शामिल नहीं है।")
        lines.append(f"- **मापी गई दृश्यता (Observed):** {o_vis_txt}।")
        active_risk = o_risk

    lines.append("\n**सर्दियों में सुरक्षित ड्राइविंग के ज़रूरी सुझाव:**")
    if active_risk in {"SEVERE RISK", "HIGH RISK"}:
        lines.extend(
            [
                "- गैर-ज़रूरी हाईवे यात्रा टाल दें, खासकर **रात 10 बजे से सुबह 9 बजे** के बीच जब घना कोहरा रहता है।",
                "- गति बहुत कम रखें और आगे की गाड़ी से सामान्य से **3–4 गुना अधिक दूरी** बनाए रखें।",
                "- केवल **लो-बीम हेडलाइट और फॉग लैंप** का प्रयोग करें (हाई-बीम की रोशनी कोहरे से टकराकर आँखों पर लौटती है)।",
                "- ओवरटेक करने या सड़क पर अचानक रुकने से बचें और लेन रिफ्लेक्टर स्टड्स का सहारा लें।",
            ]
        )
    else:
        lines.extend(
            [
                "- अभी कोहरे का जोखिम अपेक्षाकृत कम है, लेकिन खेतों, नहरों और सूर्यास्त के बाद अचानक धुंध बढ़ सकती है।",
                "- लो-बीम और डिफॉगर तैयार रखें तथा अतिरिक्त ब्रेकिंग दूरी बनाकर ड्राइव करें।",
            ]
        )

    lines.append(
        "\n*महत्वपूर्ण सुरक्षा सूचना:* FogSense AI किसी भी सड़क को पूरी तरह सुरक्षित घोषित नहीं करता। "
        "यात्रा शुरू करने से पहले आधिकारिक **IMD मौसम चेतावनी** और **ट्रैफ़िक/एक्सप्रेसवे एडवाइजरी** अवश्य जाँचें।"
    )
    if not origin_weather.get("is_live", False):
        lines.append("\n*डेटा नोट:* लाइव मौसम उपलब्ध नहीं था, इसलिए ऊपर दिए गए आँकड़े **Demo Mode नमूना डेटा** पर आधारित हैं।")
    return "\n".join(lines)


def _generate_demo_reply(
    question: str,
    origin_weather: Dict[str, Any],
    origin_pred: Dict[str, Any],
    dest_weather: Optional[Dict[str, Any]] = None,
    dest_pred: Optional[Dict[str, Any]] = None,
    language: str = "English",
) -> str:
    """Produce a transparent, safety-first rule-grounded reply when Bedrock isn't configured."""
    if language == "Hindi":
        return _generate_demo_reply_hindi(origin_weather, origin_pred, dest_weather, dest_pred)

    origin_city = origin_weather.get("city", "selected location")
    o_risk = origin_pred.get("effective_safety_risk", origin_pred.get("risk_level", "UNKNOWN"))
    o_model_risk = origin_pred.get("risk_level", "UNKNOWN")
    o_conf = float(origin_pred.get("confidence", 0.0)) * 100.0
    o_vis = origin_weather.get("visibility_m")
    o_vis_text = f"**{o_vis:.0f} m**" if o_vis is not None else "not currently reported"

    is_demo_weather = not origin_weather.get("is_live", False)

    lines = []
    if dest_weather and dest_pred and not dest_weather.get("error"):
        d_city = dest_weather.get("city", "destination")
        d_risk = dest_pred.get("effective_safety_risk", dest_pred.get("risk_level", "UNKNOWN"))
        d_vis = dest_weather.get("visibility_m")
        d_vis_text = f"**{d_vis:.0f} m**" if d_vis is not None else "not reported"
        rank = {"LOW RISK": 0, "MODERATE RISK": 1, "HIGH RISK": 2, "SEVERE RISK": 3}
        corridor_risk = max([o_risk, d_risk], key=lambda r: rank.get(r, 1))
        lines.append(f"**Route Fog Assessment: {origin_city} → {d_city} — Overall {corridor_risk}**\n")
        lines.append(
            f"- **{origin_city}:** Model risk **{o_model_risk}** ({o_conf:.0f}% confidence) | "
            f"Measured visibility: {o_vis_text} | Temp {origin_weather['temperature_c']}°C, "
            f"RH {origin_weather['humidity_pct']}%, Wind {origin_weather['wind_speed_kmh']} km/h."
        )
        lines.append(
            f"- **{d_city}:** Model risk **{dest_pred.get('risk_level')}** "
            f"({float(dest_pred.get('confidence', 0))*100:.0f}% confidence) | "
            f"Measured visibility: {d_vis_text} | Temp {dest_weather['temperature_c']}°C, "
            f"RH {dest_weather['humidity_pct']}%, Wind {dest_weather['wind_speed_kmh']} km/h."
        )
        active_risk = corridor_risk
    else:
        lines.append(f"**Fog Safety Assessment for {origin_city}: {o_risk}**\n")
        lines.append(
            f"- **Model-Predicted Fog Risk:** {o_model_risk} ({o_conf:.0f}% confidence) — computed strictly without measured visibility."
        )
        lines.append(f"- **Measured Visibility (Observed):** {o_vis_text}.")
        lines.append(
            f"- **Conditions:** {origin_weather.get('temperature_c')}°C, dew point {origin_weather.get('dew_point_c')}°C, "
            f"humidity {origin_weather.get('humidity_pct')}%, wind {origin_weather.get('wind_speed_kmh')} km/h."
        )
        active_risk = o_risk

    factors = origin_pred.get("factor_explanations", [])[:3]
    if factors:
        lines.append("\n**Key Driving Factors (ML Local Sensitivity):**")
        for f in factors:
            lines.append(f"- **{f['label']}** (`{f['value']}`): {f['summary']}")

    lines.append("\n**Recommended Winter Travel Precautions:**")
    if active_risk in {"SEVERE RISK", "HIGH RISK"}:
        lines.extend(
            [
                "- Delay non-essential highway travel, especially between **10:00 PM and 9:00 AM** when radiative cooling peaks.",
                "- If travel is unavoidable, reduce speed well below normal limits and maintain a generous following distance (3–4× normal).",
                "- Use **low-beam headlights and fog lamps** (never high beams, which reflect back off fog droplets).",
                "- Avoid overtaking, sudden braking, or stopping on the carriageway; do not drive continuously with hazard lights on.",
                "- Stay focused on road-edge markings/reflective studs and check live expressway/police advisories.",
            ]
        )
    elif active_risk == "MODERATE RISK":
        lines.extend(
            [
                "- Expect localized mist or patchy fog near agricultural fields, canals, and highway underpasses.",
                "- Moderate your speed, keep extra braking distance, and switch to low-beam headlights as visibility drops.",
                "- Confirm official traffic and IMD advisories before starting an intercity trip.",
            ]
        )
    else:
        lines.extend(
            [
                "- Model inputs indicate lower fog risk right now, but winter visibility can deteriorate rapidly after sunset.",
                "- Keep headlights/defogger ready and monitor official traffic and IMD updates before departing.",
            ]
        )

    lines.append(
        "\n*Important Safety Notice:* FogSense AI cannot confirm that any road is safe for travel. "
        "Always verify official IMD weather warnings and local traffic/expressway advisories before departing."
    )
    if is_demo_weather:
        lines.append(
            "\n*Data Source Note:* Live weather was unavailable, so the metrics above come from clearly labelled **Demo Mode sample observations**."
        )

    return "\n".join(lines)


def generate_assistant_reply(
    question: str,
    city: str = "Delhi",
    destination: Optional[str] = None,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    language: str = "English",
) -> Dict[str, Any]:
    """Answer user winter safety questions using Amazon Bedrock when available."""
    settings = get_settings()
    origin_ctx, origin_weather, origin_pred = _build_location_context(city)

    dest_weather = None
    dest_pred = None
    context_parts = [origin_ctx]
    if destination and destination.strip() and destination.strip().lower() != city.strip().lower():
        dest_ctx, dest_weather, dest_pred = _build_location_context(destination.strip())
        context_parts.append(dest_ctx)
        context_parts.append(f"Travel Route Queried: {city} -> {destination.strip()}")

    if language == "Hindi":
        context_parts.append("Respond clearly in natural Hindi (Devanagari script) keeping risk labels readable.")

    full_context = "\n\n".join(context_parts)

    if has_aws_credentials() and settings.bedrock_model_id:
        try:
            bedrock = BedrockService(
                model_id=settings.bedrock_model_id,
                region=settings.bedrock_region,
                max_tokens=settings.bedrock_max_tokens,
            )
            res = bedrock.generate_safety_advice(
                user_question=question,
                context_summary=full_context,
                conversation_history=conversation_history,
            )
            return {
                **res,
                "is_bedrock": True,
                "language": language,
                "origin_city": origin_weather.get("city", city),
                "origin_risk": origin_pred.get("effective_safety_risk"),
                "destination_city": dest_weather.get("city") if dest_weather else None,
                "destination_risk": dest_pred.get("effective_safety_risk") if dest_pred else None,
            }
        except Exception as exc:
            logger.warning("Bedrock invocation failed; using Demo rule advisor: %s", exc)
            fallback_note = f"Amazon Bedrock unavailable ({str(exc)[:140]}). Using local rule-based Demo Mode advisor."
    else:
        fallback_note = "DEMO MODE: Amazon Bedrock not connected. Generating grounded safety guidance locally."

    reply_text = _generate_demo_reply(
        question=question,
        origin_weather=origin_weather,
        origin_pred=origin_pred,
        dest_weather=dest_weather,
        dest_pred=dest_pred,
        language=language,
    )
    return {
        "reply": reply_text,
        "provider": "demo_rule_advisor",
        "model_id": "local-safety-rules-v1",
        "is_bedrock": False,
        "language": language,
        "notice": fallback_note,
        "origin_city": origin_weather.get("city", city),
        "origin_risk": origin_pred.get("effective_safety_risk"),
        "destination_city": dest_weather.get("city") if dest_weather else None,
        "destination_risk": dest_pred.get("effective_safety_risk") if dest_pred else None,
    }
