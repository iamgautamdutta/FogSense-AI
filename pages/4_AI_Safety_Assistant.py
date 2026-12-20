"""AI FogSense Copilot — Tool-using assistant backed by Amazon Bedrock (+ English / Hindi)."""

from __future__ import annotations

import streamlit as st

from config import CITIES, DEFAULT_ROUTES
from services.api_client import APIGatewayClient
from services.assistant_service import generate_assistant_reply
from services.copilot_tools import TOOL_REGISTRY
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
    eyebrow="Tool-Using AI Copilot · Amazon Bedrock Converse API",
    title="FogSense AI Copilot",
    subtitle=(
        "Ask about live fog risk, 12-hour forecasts, city comparisons, departure windows, SHAP explanations, "
        "model benchmarks, or recent alerts — grounded strictly in executed tool outputs."
    ),
    avatar_image="safety_advisor_avatar_web.jpg",
    pills=[f"{len(TOOL_REGISTRY)} Grounded Tools", "English & हिंदी", "Shows Tools Used"],
)
render_mode_banner()

bedrock_active = aws_status["services"]["bedrock"]["active"]
if not bedrock_active:
    st.info(
        "**DEMO MODE:** Amazon Bedrock is not connected. The Copilot still executes **all real local tools** "
        "and synthesizes grounded answers in English or हिंदी without fabricating any data."
    )

r1, r2, r3 = st.columns([1.2, 1.2, 1.1])
with r1:
    origin_city = st.selectbox("Origin City", options=list(CITIES.keys()), index=0, key="asst_origin")
with r2:
    dest_options = ["None (Single City)"] + list(CITIES.keys())
    dest_choice = st.selectbox("Destination", options=dest_options, index=2, key="asst_dest")
    destination = None if dest_choice.startswith("None") else dest_choice
with r3:
    language = st.radio(
        "Reply Language",
        options=["English", "Hindi"],
        format_func=lambda l: "English" if l == "English" else "हिंदी (Hindi)",
        horizontal=True,
    )

quick_route = st.selectbox(
    "Popular Winter Corridors (optional shortcut)",
    options=["Custom"] + [f"{r['origin']} → {r['destination']} ({r['highway']})" for r in DEFAULT_ROUTES],
)
if quick_route != "Custom":
    origin_city = quick_route.split(" → ")[0].strip()
    destination = quick_route.split(" → ")[1].split(" (")[0].strip()

st.markdown('<div class="fs-divider" style="margin:0.8rem 0;"></div>', unsafe_allow_html=True)

pending_prompt = None
b1, b2, b3 = st.columns(3)
with b1:
    if st.button("Highest Risk City?", width="stretch"):
        pending_prompt = "Which city currently has the highest fog risk?"
    if st.button("Explain Prediction", width="stretch"):
        pending_prompt = f"Why is {origin_city} predicted at its current fog risk level?"
with b2:
    if st.button("Next 6h Forecast", width="stretch"):
        pending_prompt = f"Will {origin_city} experience fog in the next 6 hours?"
    if st.button("Model Performance", width="stretch"):
        pending_prompt = "Show the benchmarked ML model performance and which model was selected."
with b3:
    if st.button("Compare Route", width="stretch"):
        pending_prompt = (
            f"What is the best departure window to travel from {origin_city} to {destination}?"
            if destination
            else f"Compare {origin_city} and Chandigarh fog conditions."
        )
    if st.button("Clear Conversation", width="stretch"):
        st.session_state.assistant_messages = []
        st.rerun()

with st.expander(f"Inspect {len(TOOL_REGISTRY)} Available Copilot Tools"):
    for tname, tfn in TOOL_REGISTRY.items():
        st.markdown(f"- **`{tname}`** — {(tfn.__doc__ or '').strip()}")

copilot_avatar_path = get_asset_path("safety_advisor_avatar_web.jpg")
assistant_avatar = str(copilot_avatar_path) if copilot_avatar_path.exists() else None

if "assistant_messages" not in st.session_state:
    st.session_state.assistant_messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! I'm the **FogSense AI Copilot** — now powered by **10 real backend tools**.\n\n"
                "Ask me things like:\n"
                "- *Which city currently has the highest fog risk?*\n"
                "- *Will Delhi experience fog in the next 6 hours?*\n"
                "- *Compare Delhi and Chandigarh fog conditions*\n"
                "- *Show the selected model performance*"
            ),
            "meta": "10 Tools Ready",
            "tools": [],
        }
    ]

for msg in st.session_state.assistant_messages:
    av = assistant_avatar if msg["role"] == "assistant" else None
    with st.chat_message(msg["role"], avatar=av):
        st.markdown(msg["content"])
        if msg.get("tools"):
            st.caption("Tools executed: " + " · ".join(f"`{t}`" for t in msg["tools"]))
        if msg.get("meta"):
            st.caption(msg["meta"])

user_input = st.chat_input("Ask the tool-using Copilot about fog, forecasts, routes, alerts, or models...")
active_prompt = pending_prompt or user_input

if active_prompt:
    st.session_state.assistant_messages.append({"role": "user", "content": active_prompt})
    with st.chat_message("user"):
        st.markdown(active_prompt)

    with st.chat_message("assistant", avatar=assistant_avatar):
        with st.spinner("Selecting and executing FogSense tools..."):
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

            tools_used = reply_data.get("tools_used", [])
            st.markdown(reply_data["reply"])
            if tools_used:
                st.caption("Tools executed: " + " · ".join(f"`{t}`" for t in tools_used))
            provider_tag = (
                f"Amazon Bedrock ({reply_data.get('model_id')}) · {language}"
                if reply_data.get("is_bedrock")
                else f"Local Tool Copilot · {language} ({reply_data.get('notice', 'Bedrock not connected')})"
            )
            st.caption(f"Provider: {provider_tag}")

    st.session_state.assistant_messages.append(
        {
            "role": "assistant",
            "content": reply_data["reply"],
            "meta": f"Provider: {provider_tag}",
            "tools": tools_used,
        }
    )
