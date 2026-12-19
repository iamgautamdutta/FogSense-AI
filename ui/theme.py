"""Dual-palette Dark / Light Mode theme engine for FogSense AI."""

from __future__ import annotations

import streamlit as st


def is_light_mode() -> bool:
    """Return True when Light Mode is active (persists across st.navigation switches)."""
    return bool(st.session_state.get("theme_light", False))


_SHARED_ANIMATIONS_AND_LAYOUT = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

h1, h2, h3, .fs-hero-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
}

@keyframes fsMistDrift {
    0% { transform: translate3d(-2%, 0%, 0) scale(1); opacity: 0.72; }
    50% { transform: translate3d(2.5%, -1.5%, 0) scale(1.04); opacity: 1; }
    100% { transform: translate3d(-1%, 2%, 0) scale(1.02); opacity: 0.8; }
}

@keyframes fsFadeUp {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes fsPulse {
    0%, 100% { opacity: 1; transform: scale(1); box-shadow: 0 0 0 0 currentColor; }
    50% { opacity: 0.72; transform: scale(1.22); box-shadow: 0 0 8px 1px currentColor; }
}

@keyframes fsFloatSoft {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-4px); }
}

[data-testid="stAppViewContainer"] {
    background: var(--app-bg);
    color: var(--text-primary);
    position: relative;
}

[data-testid="stAppViewContainer"]::before {
    content: "";
    position: fixed;
    inset: -20%;
    pointer-events: none;
    z-index: 0;
    background: var(--mist-layer);
    animation: fsMistDrift 26s ease-in-out infinite alternate;
}

[data-testid="stHeader"] {
    background: var(--header-bg);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border-ice);
}

[data-testid="stSidebar"] {
    background: var(--sidebar-bg);
    border-right: 1px solid var(--border-ice);
}

[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] {
    border-radius: 10px;
    margin: 2px 6px;
    transition: all 0.2s cubic-bezier(0.2, 0.8, 0.2, 1);
}

[data-testid="stSidebar"] [data-testid="stSidebarNavLink"]:hover {
    background: var(--nav-hover);
    transform: translateX(3px);
}

[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] span,
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] p {
    color: var(--sidebar-text) !important;
}

[data-testid="stSidebar"] [data-testid="stSidebarNavSeparator"],
[data-testid="stSidebar"] [data-testid="stNavSectionHeader"] {
    color: var(--text-muted) !important;
}

.block-container {
    padding-top: 1.7rem;
    padding-bottom: 3rem;
    max-width: 1380px;
    position: relative;
    z-index: 1;
}

.fs-hero {
    background: var(--hero-bg);
    border: 1px solid var(--border-ice-strong);
    border-radius: 22px;
    padding: 1.95rem 2.2rem;
    margin-bottom: 1.25rem;
    backdrop-filter: blur(16px);
    animation: fsFadeUp 0.52s ease-out;
    box-shadow: var(--hero-shadow);
    position: relative;
    overflow: hidden;
}

.fs-hero-photo {
    background-size: cover;
    background-position: right 72%;
    min-height: 228px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}

.fs-hero-eyebrow {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: #7DD3FC;
    margin-bottom: 0.45rem;
    display: inline-flex;
    align-items: center;
    gap: 8px;
}

.fs-hero-title {
    font-size: clamp(1.8rem, 3vw, 2.45rem);
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #FFFFFF;
    margin: 0 0 0.4rem 0;
    line-height: 1.12;
    text-shadow: 0 4px 20px rgba(0, 0, 0, 0.45);
}

.fs-hero-subtitle {
    font-size: 0.96rem;
    color: #E2EFFB;
    margin: 0;
    max-width: 660px;
    line-height: 1.55;
    text-shadow: 0 2px 12px rgba(0, 0, 0, 0.45);
}

.fs-hero-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 1rem;
}

.fs-hero-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 0.28rem 0.74rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    background: rgba(6, 17, 33, 0.68);
    border: 1px solid rgba(186, 230, 253, 0.34);
    color: #F0F9FF;
    backdrop-filter: blur(8px);
}

.fs-card {
    background: var(--bg-card);
    border: 1px solid var(--border-ice);
    border-radius: 16px;
    padding: 1.12rem 1.25rem;
    backdrop-filter: blur(14px);
    box-shadow: var(--card-shadow);
    transition: transform 0.24s cubic-bezier(0.2, 0.8, 0.2, 1), border-color 0.24s ease, box-shadow 0.24s ease;
    animation: fsFadeUp 0.45s ease-out both;
    height: 100%;
}

.fs-card:hover {
    border-color: var(--border-ice-strong);
    background: var(--bg-card-hover);
    transform: translateY(-3px);
    box-shadow: var(--card-shadow-hover);
}

.fs-kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
    gap: 0.85rem;
    margin-bottom: 1rem;
}

.fs-corridor-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
    gap: 0.8rem;
}

.fs-tips-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 0.75rem;
    margin-top: 0.8rem;
}

.fs-kpi-label {
    font-size: 0.70rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--text-muted);
    margin-bottom: 0.35rem;
    word-break: keep-all;
}

.fs-kpi-value {
    font-size: clamp(1.26rem, 1.85vw, 1.66rem);
    font-weight: 800;
    color: var(--text-strong);
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}

.fs-kpi-sub {
    font-size: 0.77rem;
    color: var(--accent-sub);
    margin-top: 0.35rem;
    line-height: 1.35;
}

.fs-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.34rem 0.84rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

.fs-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
    animation: fsPulse 2.2s infinite ease-in-out;
}

.fs-avatar-wrap {
    display: flex;
    align-items: center;
    gap: 1.05rem;
}

.fs-avatar-img {
    width: 72px;
    height: 72px;
    border-radius: 50%;
    object-fit: cover;
    border: 2.5px solid rgba(56, 189, 248, 0.72);
    box-shadow: 0 0 22px rgba(56, 189, 248, 0.34);
    animation: fsFloatSoft 4.5s ease-in-out infinite;
    flex-shrink: 0;
}

.fs-logo-img {
    width: 44px;
    height: 44px;
    border-radius: 11px;
    object-fit: cover;
    box-shadow: 0 6px 18px rgba(56, 189, 248, 0.28);
    flex-shrink: 0;
}

.fs-story-img {
    width: 100%;
    border-radius: 16px;
    border: 1px solid var(--border-ice);
    box-shadow: var(--card-shadow);
    object-fit: cover;
    max-height: 280px;
    transition: transform 0.35s ease;
}

.fs-story-img:hover {
    transform: scale(1.012);
}

.fs-banner {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.6rem;
    padding: 0.65rem 1.05rem;
    border-radius: 12px;
    font-size: 0.82rem;
    margin-bottom: 1rem;
    border: 1px solid var(--border-ice);
    background: var(--bg-card);
    backdrop-filter: blur(10px);
    animation: fsFadeUp 0.42s ease-out;
}

.fs-banner-demo {
    border-color: var(--banner-demo-border);
    background: var(--banner-demo-bg);
    color: var(--banner-demo-text);
}

.fs-banner-live {
    border-color: var(--banner-live-border);
    background: var(--banner-live-bg);
    color: var(--banner-live-text);
}

.fs-section-title {
    font-size: 1.06rem;
    font-weight: 700;
    color: var(--text-strong);
    margin: 0.4rem 0 0.75rem 0;
    letter-spacing: -0.01em;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.fs-factor-row {
    background: var(--factor-bg);
    border: 1px solid var(--border-ice);
    border-radius: 12px;
    padding: 0.76rem 0.96rem;
    margin-bottom: 0.58rem;
    transition: transform 0.2s ease, border-color 0.2s ease;
}

.fs-factor-row:hover {
    border-color: var(--border-ice-strong);
    transform: translateX(3px);
}

.fs-tip-card {
    background: var(--factor-bg);
    border: 1px solid var(--border-ice);
    border-radius: 13px;
    padding: 0.84rem 0.96rem;
    transition: transform 0.2s ease, border-color 0.2s ease;
}

.fs-tip-card:hover {
    transform: translateY(-2px);
    border-color: rgba(245, 158, 11, 0.55);
}

.fs-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--divider-color), transparent);
    margin: 1.35rem 0;
}

.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"] {
    background: var(--btn-primary-bg);
    color: var(--btn-primary-text);
    font-weight: 700;
    border: none;
    border-radius: 11px;
    box-shadow: 0 6px 20px rgba(2, 132, 199, 0.26);
    transition: all 0.22s cubic-bezier(0.2, 0.8, 0.2, 1);
}

.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover {
    filter: brightness(1.07);
    transform: translateY(-2px);
    box-shadow: 0 10px 24px rgba(2, 132, 199, 0.36);
}

.stButton > button,
.stFormSubmitButton > button {
    border-radius: 11px;
    transition: all 0.18s ease;
    background: var(--btn-sec-bg);
    color: var(--text-strong);
    border: 1px solid var(--border-ice);
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    border-color: var(--border-ice-strong);
    color: var(--accent-sub);
}

/* Native text & inputs harmony */
[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] li,
[data-testid="stAppViewContainer"] label,
[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3,
[data-testid="stAppViewContainer"] h4 {
    color: var(--text-primary);
}

[data-testid="stAppViewContainer"] .fs-hero-title,
[data-testid="stAppViewContainer"] .fs-hero-title span {
    color: #FFFFFF !important;
}

[data-testid="stAppViewContainer"] .fs-hero-subtitle {
    color: #E2EFFB !important;
}

[data-testid="stAppViewContainer"] .fs-hero-eyebrow {
    color: #7DD3FC !important;
}

[data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] p {
    color: var(--text-muted) !important;
}

[data-testid="stExpander"] {
    background: var(--factor-bg);
    border: 1px solid var(--border-ice);
    border-radius: 12px;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary p {
    color: var(--text-strong) !important;
}

[data-testid="stChatMessage"] {
    background: var(--bg-card);
    border: 1px solid var(--border-ice);
    border-radius: 14px;
    padding: 0.75rem 1rem;
}

/* Inline code & form input contrast across both Dark and Light modes */
[data-testid="stAppViewContainer"] code {
    background: var(--code-bg) !important;
    color: var(--code-text) !important;
    padding: 0.12rem 0.42rem !important;
    border-radius: 6px !important;
    border: 1px solid var(--border-ice) !important;
}

[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
[data-baseweb="input"],
[data-baseweb="base-input"],
[data-testid="stNumberInput"] > div > div,
[data-testid="stNumberInput"] input,
[data-testid="stNumberInput"] button {
    background-color: var(--input-bg) !important;
    border-color: var(--border-ice) !important;
    color: var(--text-strong) !important;
}

[data-baseweb="select"] span,
[data-baseweb="select"] svg,
[data-baseweb="input"] input,
[data-testid="stNumberInput"] svg {
    color: var(--text-strong) !important;
    fill: var(--text-strong) !important;
}

[data-testid="stRadio"] label p,
[data-testid="stCheckbox"] label p {
    color: var(--text-primary) !important;
}

/* Tabs styling */
[data-testid="stTabs"] button {
    color: var(--text-muted) !important;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: var(--accent-sub) !important;
    border-bottom-color: var(--accent-sub) !important;
}

/* Clean custom scrollbars */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: var(--scroll-track); }
::-webkit-scrollbar-thumb { background: var(--scroll-thumb); border-radius: 99px; }

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation: none !important;
        transition: none !important;
    }
}

footer { visibility: hidden; }
"""

_DARK_VARS = """
:root {
    --app-bg: radial-gradient(ellipse 90% 52% at 15% -12%, rgba(56, 189, 248, 0.18), transparent 60%),
              radial-gradient(ellipse 70% 45% at 88% 8%, rgba(245, 158, 11, 0.08), transparent 55%),
              linear-gradient(180deg, #050C17 0%, #091526 55%, #06101E 100%);
    --mist-layer: radial-gradient(circle at 25% 30%, rgba(186, 230, 253, 0.045) 0%, transparent 40%),
                  radial-gradient(circle at 75% 60%, rgba(125, 211, 252, 0.04) 0%, transparent 45%);
    --header-bg: rgba(5, 12, 23, 0.72);
    --sidebar-bg: linear-gradient(180deg, rgba(6, 14, 26, 0.98) 0%, rgba(10, 23, 42, 0.98) 100%);
    --sidebar-text: #E2EEF9;
    --nav-hover: rgba(56, 189, 248, 0.14);
    --hero-bg: linear-gradient(135deg, rgba(13, 33, 60, 0.90) 0%, rgba(8, 20, 38, 0.94) 60%, rgba(12, 42, 70, 0.88) 100%);
    --hero-shadow: 0 20px 46px rgba(0, 0, 0, 0.44), inset 0 1px 0 rgba(255, 255, 255, 0.10);
    --bg-card: linear-gradient(160deg, rgba(16, 34, 58, 0.80) 0%, rgba(10, 22, 40, 0.78) 100%);
    --bg-card-hover: rgba(19, 41, 70, 0.92);
    --factor-bg: rgba(10, 22, 40, 0.78);
    --input-bg: rgba(10, 22, 40, 0.88);
    --code-bg: rgba(15, 34, 58, 0.90);
    --code-text: #7DD3FC;
    --border-ice: rgba(125, 211, 252, 0.17);
    --border-ice-strong: rgba(56, 189, 248, 0.44);
    --text-primary: #E8F2FC;
    --text-strong: #FFFFFF;
    --text-muted: #9AB5D1;
    --accent-sub: #7DD3FC;
    --divider-color: rgba(125, 211, 252, 0.30);
    --card-shadow: 0 10px 28px rgba(0, 0, 0, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    --card-shadow-hover: 0 16px 36px rgba(0, 0, 0, 0.36), 0 0 20px rgba(56, 189, 248, 0.10);
    --banner-demo-border: rgba(234, 179, 8, 0.42);
    --banner-demo-bg: rgba(234, 179, 8, 0.11);
    --banner-demo-text: #FDE68A;
    --banner-live-border: rgba(34, 197, 94, 0.42);
    --banner-live-bg: rgba(34, 197, 94, 0.12);
    --banner-live-text: #BBF7D0;
    --btn-primary-bg: linear-gradient(135deg, #0284C7 0%, #38BDF8 58%, #7DD3FC 100%);
    --btn-primary-text: #031120;
    --btn-sec-bg: rgba(14, 29, 51, 0.82);
    --scroll-track: #060E1B;
    --scroll-thumb: rgba(56, 189, 248, 0.32);
}
"""

_LIGHT_VARS = """
:root {
    --app-bg: radial-gradient(ellipse 90% 52% at 15% -12%, rgba(56, 189, 248, 0.20), transparent 60%),
              radial-gradient(ellipse 65% 42% at 90% 5%, rgba(251, 191, 36, 0.12), transparent 55%),
              linear-gradient(180deg, #F0F6FC 0%, #E7F0F9 55%, #EFF5FB 100%);
    --mist-layer: radial-gradient(circle at 25% 30%, rgba(255, 255, 255, 0.55) 0%, transparent 45%),
                  radial-gradient(circle at 75% 60%, rgba(186, 230, 253, 0.30) 0%, transparent 48%);
    --header-bg: rgba(240, 246, 252, 0.82);
    --sidebar-bg: linear-gradient(180deg, #FFFFFF 0%, #F1F6FC 100%);
    --sidebar-text: #0F2942;
    --nav-hover: rgba(2, 132, 199, 0.10);
    --hero-bg: linear-gradient(135deg, #0C2542 0%, #10355C 60%, #0E4B78 100%);
    --hero-shadow: 0 18px 38px rgba(12, 37, 66, 0.20);
    --bg-card: rgba(255, 255, 255, 0.90);
    --bg-card-hover: #FFFFFF;
    --factor-bg: rgba(255, 255, 255, 0.86);
    --input-bg: #FFFFFF;
    --code-bg: #E0F2FE;
    --code-text: #0369A1;
    --border-ice: rgba(15, 41, 66, 0.12);
    --border-ice-strong: rgba(2, 132, 199, 0.42);
    --text-primary: #17324D;
    --text-strong: #0B2036;
    --text-muted: #526D87;
    --accent-sub: #0369A1;
    --divider-color: rgba(2, 132, 199, 0.26);
    --card-shadow: 0 8px 24px rgba(15, 41, 66, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.9);
    --card-shadow-hover: 0 14px 32px rgba(15, 41, 66, 0.14);
    --banner-demo-border: rgba(217, 119, 6, 0.42);
    --banner-demo-bg: rgba(254, 243, 199, 0.85);
    --banner-demo-text: #92400E;
    --banner-live-border: rgba(22, 163, 74, 0.38);
    --banner-live-bg: rgba(220, 252, 231, 0.88);
    --banner-live-text: #166534;
    --btn-primary-bg: linear-gradient(135deg, #0369A1 0%, #0284C7 60%, #0EA5E9 100%);
    --btn-primary-text: #FFFFFF;
    --btn-sec-bg: #FFFFFF;
    --scroll-track: #E6EFF8;
    --scroll-thumb: rgba(2, 132, 199, 0.35);
}
"""


def inject_theme() -> None:
    """Inject active Dark or Light CSS theme into the current Streamlit page."""
    palette = _LIGHT_VARS if is_light_mode() else _DARK_VARS
    st.markdown(f"<style>{palette}{_SHARED_ANIMATIONS_AND_LAYOUT}</style>", unsafe_allow_html=True)
