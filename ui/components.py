"""Reusable humanized dual-theme glassmorphism UI components for FogSense AI."""

from __future__ import annotations

import html
from typing import Dict, List, Optional

import streamlit as st

from aws.session import get_aws_status
from config import RISK_BG_COLORS, RISK_COLORS
from ui.assets import get_asset_data_uri
from ui.theme import is_light_mode


def render_sidebar_brand() -> Dict:
    """Render sidebar logo, Light/Dark mode toggle, AWS status badge, and health drawer."""
    aws_status = get_aws_status()
    mode_label = aws_status["mode_label"]
    dot_color = "#22C55E" if mode_label in {"AWS LIVE", "AWS CONNECTED"} else "#EAB308"
    logo_uri = get_asset_data_uri("fogsense_logo_clean.png")
    light = is_light_mode()

    title_col = "#0B2036" if light else "#FFFFFF"
    accent_col = "#0284C7" if light else "#38BDF8"
    sub_col = "#526D87" if light else "#9AB5D1"
    pill_bg = "rgba(255,255,255,0.92)" if light else "rgba(12,26,46,0.92)"
    pill_border = "rgba(15,41,66,0.16)" if light else "rgba(125,211,252,0.22)"
    pill_text = "#0F2942" if light else "#E2E8F0"

    logo_html = (
        f'<img src="{logo_uri}" alt="FogSense AI" class="fs-logo-img" />'
        if logo_uri
        else '<span style="font-size:1.5rem;">◆</span>'
    )

    with st.sidebar:
        brand_html = (
            f'<div style="padding:0.25rem 0.15rem 0.78rem 0.15rem; border-bottom:1px solid {pill_border}; margin-bottom:0.72rem;">'
            '<div style="display:flex; align-items:center; gap:0.65rem;">'
            f'{logo_html}'
            '<div>'
            f'<div style="font-size:1.22rem; font-weight:800; color:{title_col}; letter-spacing:-0.02em; line-height:1.1;">'
            f'FogSense <span style="color:{accent_col};">AI</span></div>'
            f'<div style="font-size:0.71rem; color:{sub_col}; margin-top:2px;">Smarter Winter Journeys</div>'
            '</div>'
            '</div>'
            f'<div style="margin-top:0.68rem; display:inline-flex; align-items:center; gap:6px; padding:4px 10px; border-radius:999px; font-size:0.69rem; font-weight:700; background:{pill_bg}; border:1px solid {pill_border}; color:{pill_text};">'
            f'<span class="fs-dot" style="background:{dot_color}; color:{dot_color}; width:7px; height:7px;"></span>'
            f'{html.escape(mode_label)} · {aws_status["active_service_count"]}/{aws_status["total_services"]} AWS'
            '</div>'
            '</div>'
        )
        st.markdown(brand_html, unsafe_allow_html=True)

        # Dual Theme Toggle (persists cleanly across st.navigation page switches)
        if "theme_light" not in st.session_state:
            st.session_state["theme_light"] = False

        def _sync_theme_toggle() -> None:
            st.session_state["theme_light"] = bool(st.session_state.get("fs_light_mode_widget", False))

        st.toggle(
            "Light Mode (Daylight)",
            value=bool(st.session_state["theme_light"]),
            key="fs_light_mode_widget",
            on_change=_sync_theme_toggle,
            help="Switch between Midnight Fog (Dark) and Arctic Daylight (Light) across all pages & charts.",
        )

        with st.expander("AWS Service Status", expanded=False):
            for info in aws_status["services"].values():
                dot = "#22C55E" if info["active"] else "#64748B"
                state = "Connected" if info["active"] else "Demo / Off"
                st.markdown(
                    f'<div style="display:flex; align-items:center; gap:7px; font-size:0.76rem; margin-bottom:5px;">'
                    f'<span style="width:7px; height:7px; border-radius:50%; background:{dot}; display:inline-block;"></span>'
                    f'<b style="color:{title_col};">{html.escape(info["label"])}</b>: '
                    f'<span style="color:{sub_col};">{state}</span></div>',
                    unsafe_allow_html=True,
                )

        st.markdown(
            f'<div style="font-size:0.70rem; color:{sub_col}; margin-top:0.75rem; line-height:1.45;">'
            'Safety First: Always verify official IMD weather alerts and expressway advisories before travel.'
            '</div>',
            unsafe_allow_html=True,
        )
    return aws_status


def render_mode_banner(weather_is_live: Optional[bool] = None) -> None:
    """Render honest status strip indicating AWS CONNECTED vs DEMO MODE and weather origin."""
    aws_status = get_aws_status()
    is_aws = aws_status["mode_label"] in {"AWS LIVE", "AWS CONNECTED"}
    light = is_light_mode()

    if is_aws:
        left_txt = (
            f'<b>AWS CONNECTED</b> — {aws_status["active_service_count"]} AWS service(s) active in '
            f'<code>{html.escape(aws_status["region"])}</code>'
        )
        cls = "fs-banner fs-banner-live"
    else:
        left_txt = (
            "<b>DEMO MODE</b> — AWS credentials not configured; running local selected ML model &amp; local history store"
        )
        cls = "fs-banner fs-banner-demo"

    if weather_is_live is True:
        col = "#15803D" if light else "#86EFAC"
        right_txt = f'<span style="color:{col}; font-weight:700;">● Weather: LIVE (Open-Meteo)</span>'
    elif weather_is_live is False:
        col = "#B45309" if light else "#FDE68A"
        right_txt = f'<span style="color:{col}; font-weight:700;">● Weather: Sample Fallback</span>'
    else:
        col = "#0369A1" if light else "#BAE6FD"
        right_txt = f'<span style="color:{col}; font-weight:700;">● Anti-Leakage ML Active</span>'

    st.markdown(
        f'<div class="{cls}"><span>{left_txt}</span><span>{right_txt}</span></div>',
        unsafe_allow_html=True,
    )


def render_hero(
    eyebrow: str,
    title: str,
    subtitle: str,
    bg_image: Optional[str] = None,
    pills: Optional[List[str]] = None,
    avatar_image: Optional[str] = None,
) -> None:
    """Render glassmorphism hero banner with optional photo background, avatar, and chips."""
    extra_style = ""
    cls = "fs-hero"
    if bg_image:
        uri = get_asset_data_uri(bg_image)
        if uri:
            cls = "fs-hero fs-hero-photo"
            extra_style = (
                f'background-image: linear-gradient(95deg, rgba(5,12,23,0.88) 0%, '
                f'rgba(7,18,34,0.62) 52%, rgba(7,18,34,0.16) 100%), url("{uri}");'
            )

    avatar_html = ""
    if avatar_image:
        av_uri = get_asset_data_uri(avatar_image)
        if av_uri:
            avatar_html = f'<img src="{av_uri}" alt="Copilot" class="fs-avatar-img" />'

    pills_html = ""
    if pills:
        items = "".join(f'<span class="fs-hero-pill">{html.escape(p)}</span>' for p in pills)
        pills_html = f'<div class="fs-hero-pills">{items}</div>'

    if avatar_html:
        body = (
            '<div class="fs-avatar-wrap">'
            f'{avatar_html}'
            '<div>'
            f'<div class="fs-hero-eyebrow">{html.escape(eyebrow)}</div>'
            f'<h1 class="fs-hero-title">{html.escape(title)}</h1>'
            f'<p class="fs-hero-subtitle">{html.escape(subtitle)}</p>'
            '</div>'
            '</div>'
            f'{pills_html}'
        )
    else:
        body = (
            f'<div class="fs-hero-eyebrow">{html.escape(eyebrow)}</div>'
            f'<h1 class="fs-hero-title">{html.escape(title)}</h1>'
            f'<p class="fs-hero-subtitle">{html.escape(subtitle)}</p>'
            f'{pills_html}'
        )

    st.markdown(f'<div class="{cls}" style="{extra_style}">{body}</div>', unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, subtext: str = "", accent_color: Optional[str] = None) -> None:
    """Render a theme-aware frosted glassmorphism KPI metric card."""
    sub_style = f' style="color:{accent_color};"' if accent_color else ""
    card = (
        '<div class="fs-card">'
        f'<div class="fs-kpi-label">{html.escape(label)}</div>'
        f'<div class="fs-kpi-value">{html.escape(str(value))}</div>'
        f'<div class="fs-kpi-sub"{sub_style}>{html.escape(subtext)}</div>'
        '</div>'
    )
    st.markdown(card, unsafe_allow_html=True)


def risk_badge_html(risk_level: str, prefix: str = "") -> str:
    """Return HTML snippet for a color-coded fog risk pill badge with pulsing dot."""
    light = is_light_mode()
    color = RISK_COLORS.get(risk_level, "#94A3B8")
    if light:
        color_text = {
            "LOW RISK": "#15803D",
            "MODERATE RISK": "#A16207",
            "HIGH RISK": "#C2410C",
            "SEVERE RISK": "#B91C1C",
        }.get(risk_level, "#334155")
    else:
        color_text = color
    bg = RISK_BG_COLORS.get(risk_level, "rgba(148,163,184,0.16)")
    text = f"{prefix}{risk_level}"
    return (
        f'<span class="fs-badge" style="background:{bg}; color:{color_text}; border:1px solid {color}66;">'
        f'<span class="fs-dot" style="background:{color}; color:{color};"></span>{html.escape(text)}</span>'
    )


def render_risk_panel(prediction: Dict) -> None:
    """Render prominent fog risk card cleanly distinguishing predicted vs observed."""
    light = is_light_mode()
    risk = prediction["risk_level"]
    eff_risk = prediction.get("effective_safety_risk", risk)
    color = RISK_COLORS.get(risk, "#38BDF8")
    conf_pct = float(prediction.get("confidence", 0.0)) * 100.0
    vis = prediction.get("measured_visibility_m")
    vis_band = prediction.get("measured_visibility_band")

    muted = "#526D87" if light else "#9AB5D1"
    strong = "#0B2036" if light else "#FFFFFF"
    code_col = "#0369A1" if light else "#7DD3FC"
    body_col = "#1E3A54" if light else "#E2E8F0"
    warn_col = "#B45309" if light else "#FDE68A"

    vis_html = (
        f'<b style="color:{strong};">{vis:.0f} m</b> <span style="color:{muted};">({html.escape(str(vis_band))})</span>'
        if vis is not None
        else f'<span style="color:{muted};">Not reported / excluded</span>'
    )

    override_note = ""
    if eff_risk != risk:
        override_note = (
            f'<div style="margin-top:0.55rem; font-size:0.79rem; color:{warn_col};">'
            f'Safety override elevated effective risk to <b>{html.escape(eff_risk)}</b> based on observed visibility.'
            '</div>'
        )

    card_html = (
        f'<div class="fs-card" style="border-color:{color}66; box-shadow:0 12px 30px {color}1A;">'
        '<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">'
        '<div>'
        f'<div class="fs-kpi-label">ML Model Predicted Fog Risk · {html.escape(str(prediction.get("city", "")))}</div>'
        f'<div style="margin-top:0.25rem;">{risk_badge_html(risk)}</div>'
        '</div>'
        '<div style="text-align:right;">'
        '<div class="fs-kpi-label">Confidence</div>'
        f'<div style="font-size:1.85rem; font-weight:800; color:{strong}; font-variant-numeric:tabular-nums;">{conf_pct:.1f}%</div>'
        '</div>'
        '</div>'
        '<div class="fs-divider" style="margin:0.85rem 0;"></div>'
        '<div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:0.8rem; font-size:0.83rem;">'
        f'<div><span style="color:{muted};">Measured Visibility (Observed, NOT in ML):</span> {vis_html}</div>'
        f'<div><span style="color:{muted};">Backend:</span> <code style="color:{code_col};">{html.escape(str(prediction.get("inference_backend", "local")))}</code></div>'
        '</div>'
        f'{override_note}'
        f'<div style="margin-top:0.72rem; font-size:0.85rem; color:{body_col}; line-height:1.48;">'
        f'🛡️ {html.escape(str(prediction.get("safety_guideline", "")))}'
        '</div>'
        '</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_factor_explanations(factors: List[Dict]) -> None:
    """Render scientifically accurate local sensitivity-based factor cards."""
    if not factors:
        st.info("No local factor explanation available for this prediction.")
        return
    light = is_light_mode()
    strong = "#0B2036" if light else "#F0F7FF"
    val_col = "#0284C7" if light else "#7DD3FC"
    muted = "#526D87" if light else "#9AB5D1"

    for item in factors:
        direction = item.get("direction", "neutral")
        delta_pct = float(item.get("impact_pct", 0.0))
        pred_cls = str(item.get("predicted_class", ""))
        if direction == "decreases":
            badge_color = "#15803D" if light else "#22C55E"
            badge_txt = f"↓ Lower risk ({delta_pct:+.1f}%)" if "LOW" in pred_cls else f"▼ {delta_pct:+.1f}%"
        elif direction == "increases":
            badge_color = "#C2410C" if light else "#F97316"
            badge_txt = f"▲ Higher risk ({delta_pct:+.1f}%)"
        else:
            badge_color = "#64748B"
            badge_txt = "• Neutral"

        row_html = (
            '<div class="fs-factor-row">'
            '<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.4rem;">'
            f'<span style="font-weight:600; color:{strong}; font-size:0.86rem;">{html.escape(str(item.get("label", item.get("feature"))))} '
            f'<span style="color:{val_col}; font-weight:500;">({html.escape(str(item.get("value")))})</span></span>'
            f'<span style="color:{badge_color}; font-size:0.76rem; font-weight:700;">{html.escape(badge_txt)}</span>'
            '</div>'
            f'<div style="font-size:0.78rem; color:{muted}; margin-top:0.22rem; line-height:1.42;">{html.escape(str(item.get("summary", "")))}</div>'
            '</div>'
        )
        st.markdown(row_html, unsafe_allow_html=True)


def render_story_image(filename: str, caption: str = "", max_height_px: int = 270) -> None:
    """Render a local illustrated banner image with glass framing and hover zoom."""
    uri = get_asset_data_uri(filename)
    if not uri:
        return
    cap_col = "#526D87" if is_light_mode() else "#9AB5D1"
    cap_html = (
        f'<div style="font-size:0.76rem; color:{cap_col}; text-align:center; margin-top:0.45rem;">{html.escape(caption)}</div>'
        if caption
        else ""
    )
    st.markdown(
        f'<div style="margin:0.4rem 0 0.9rem 0;">'
        f'<img src="{uri}" alt="{html.escape(caption)}" class="fs-story-img" style="max-height:{max_height_px}px;" />'
        f'{cap_html}</div>',
        unsafe_allow_html=True,
    )


def render_winter_driving_guide() -> None:
    """Humanized visual safe-driving checklist card paired with our custom illustration."""
    light = is_light_mode()
    title_col = "#0B2036" if light else "#FFFFFF"
    desc_col = "#476582" if light else "#9AB5D1"
    render_story_image(
        "winter_driving_guide_web.jpg",
        "Safe winter highway habits: amber low-beam fog lamps, generous following distance, and reflective lane markers.",
        max_height_px=265,
    )
    tips = [
        ("Low-Beam & Fog Lamps", "Never switch to high beams — bright glare bounces straight off dense water droplets back into your eyes.", "#F59E0B"),
        ("Double Your Spacing", "Keep at least 3–4× normal braking distance so sudden slowdowns ahead give you calm reaction time.", "#0284C7" if light else "#38BDF8"),
        ("Track Lane Reflectors", "Follow glowing edge studs and painted lines instead of chasing the taillights of the car directly ahead.", "#16A34A" if light else "#22C55E"),
        ("Delay Non-Essential Trips", "North India radiation fog peaks between 10 PM and 9 AM. Check live advisories and travel once visibility lifts.", "#7C3AED" if light else "#A78BFA"),
    ]
    cards = "".join(
        f'<div class="fs-tip-card" style="border-top:2.5px solid {accent};">'
        f'<div style="font-size:0.86rem; font-weight:700; color:{title_col}; margin-bottom:0.25rem;">{html.escape(title)}</div>'
        f'<div style="font-size:0.77rem; color:{desc_col}; line-height:1.42;">{html.escape(desc)}</div>'
        '</div>'
        for title, desc, accent in tips
    )
    st.markdown(f'<div class="fs-tips-grid">{cards}</div>', unsafe_allow_html=True)
