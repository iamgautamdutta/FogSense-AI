"""AI Winter Safety Assistant — Amazon Bedrock copilot with English / Hindi support."""

from __future__ import annotations

import streamlit as st

from config import CITIES, DEFAULT_ROUTES
from services.api_client import APIGatewayClient
from services.assistant_service import generate_assistant_reply
from ui.assets import get_asset_path
from ui.components import render_hero, render_mode_banner, render_sidebar_brand
from ui.theme import inject_theme

try:
    st.set_page_config(page_title="AI Safety Assistant — FogSense AI", page_icon="F", layout="wide")
except Exception:
    pass

inject_theme()
aws_status = render_sidebar_brand()

render_hero(
    eyebrow="Generative AI · Amazon Bedrock Converse API",
    title="Meet Your AI Safety Copilot",
    subtitle=(
        "Friendly, bilingual (English / हिंदी) winter travel guidance grounded in live weather observations "
        "and our anti-leakage fog model. Always reminds drivers to check official advisories."
    ),
    avatar_image="safety_advisor_avatar_web.jpg",
    pills=["English & हिंदी", "Route-Aware Advice", "Never Guarantees Road Safety"],
)
render_mode_banner()

bedrock_active = aws_status["services"]["bedrock"]["active"]
if not bedrock_active:
    st.info(
        "**DEMO MODE:** Amazon Bedrock is not currently connected. Replies come from our transparent, "
        "context-grounded local safety advisor using live/sample weather and the trained Random Forest model."
    )

# Route, Corridor & Language selectors
r1, r2, r3 = st.columns([1.2, 1.2, 1.1])
with r1:
    origin_city = st.selectbox("Origin City", options=list(CITIES.keys()), index=0, key="asst_origin")
with r2:
    dest_options = ["None (Single City)"] + list(CITIES.keys())
    dest_choice = st.selectbox("Destination", options=dest_options, index=2, key="asst_dest")
    destination = None if dest_choice.startswith("None") else dest_choice
with r3:
    language = st.radio("Reply Language", options=["English", "Hindi"], format_func=lambda l: "English" if l == "English" else "हिंदी (Hindi)", horizontal=True)

quick_route = st.selectbox(
    "Popular Winter Corridors (optional shortcut)",
    options=["Custom"] + [f"{r['origin']} → {r['destination']} ({r['highway']})" for r in DEFAULT_ROUTES],
)
if quick_route != "Custom":
    origin_city = quick_route.split(" → ")[0].strip()
    destination = quick_route.split(" → ")[1].split(" (")[0].strip()

st.markdown('<div class="fs-divider" style="margin:0.8rem 0;"></div>', unsafe_allow_html=True)

# Crisp 2x2 quick prompt buttons (never truncate even in narrow side panels!)
pending_prompt = None
b1, b2 = st.columns(2)
with b1:
    if st.button("Check Selected Route", width="stretch"):
        pending_prompt = (
            f"Is it safe to travel from {origin_city} to {destination} right now?"
            if destination
            else f"What are the current fog-related road risks in {origin_city}?"
        )
    if st.button("Winter Driving Tips", width="stretch"):
        pending_prompt = "Give me practical winter fog driving precautions for North India expressways."
with b2:
    if st.button("Explain ML Prediction", width="stretch"):
        pending_prompt = f"Explain why our fog model predicts the current risk level for {origin_city}."
    if st.button("Clear Conversation", width="stretch"):
        st.session_state.assistant_messages = []
        st.rerun()

copilot_avatar_path = get_asset_path("safety_advisor_avatar_web.jpg")
assistant_avatar = str(copilot_avatar_path) if copilot_avatar_path.exists() else None

if "assistant_messages" not in st.session_state:
    st.session_state.assistant_messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! I'm your **FogSense AI Safety Copilot**. Pick an origin, optional destination, and language "
                "(**English** or **हिंदी**) above, then ask something like *\"Is it safe to travel from Delhi to Agra right now?\"*.\n\n"
                "I'll combine live weather readings with our fog model, explain the key drivers, and share practical precautions — "
                "while always reminding you to check official IMD & highway advisories first."
            ),
            "meta": "Ready to help",
        }
    ]

for msg in st.session_state.assistant_messages:
    av = assistant_avatar if msg["role"] == "assistant" else None
    with st.chat_message(msg["role"], avatar=av):
        st.markdown(msg["content"])
        if msg.get("meta"):
            st.caption(msg["meta"])

user_input = st.chat_input("Ask about fog risks, route conditions, visibility, or driving tips...")
active_prompt = pending_prompt or user_input

if active_prompt:
    st.session_state.assistant_messages.append({"role": "user", "content": active_prompt})
    with st.chat_message("user"):
        st.markdown(active_prompt)

    with st.chat_message("assistant", avatar=assistant_avatar):
        with st.spinner("Checking corridor weather and preparing calm safety guidance..."):
            api = APIGatewayClient()
            reply_data = None
            if api.enabled and language == "English":
                try:
                    reply_data = api.assistant(
                        question=active_prompt,
                        city=origin_city,
                        destination=destination,
                        history=[
                            {"role": m["role"], "content": m["content"]}
                            for m in st.session_state.assistant_messages[:-1]
                        ],
                    )
                except Exception:
                    reply_data = None
            if reply_data is None:
                reply_data = generate_assistant_reply(
                    question=active_prompt,
                    city=origin_city,
                    destination=destination,
                    conversation_history=[
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.assistant_messages[:-1]
                    ],
                    language=language,
                )

            st.markdown(reply_data["reply"])
            provider_tag = (
                f"Amazon Bedrock ({reply_data.get('model_id')}) · {language}"
                if reply_data.get("is_bedrock")
                else f"Local Demo Rule Advisor · {language} ({reply_data.get('notice', 'Bedrock not connected')})"
            )
            st.caption(f"Provider: {provider_tag}")

    st.session_state.assistant_messages.append(
        {"role": "assistant", "content": reply_data["reply"], "meta": f"Provider: {provider_tag}"}
    )
