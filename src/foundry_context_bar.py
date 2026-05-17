"""
Foundry Context Bar — thin top HUD strip rendered above every Foundry page.

Shows: active target, last data hub refresh, threat level, and provider
availability badges (Anthropic / OpenAI / Gemini / Ollama / browser-use).

Designed to be rendered ONCE at the top of each foundry page renderer.
"""

import os
import time
import html as html_module

import streamlit as st


PAL_MONO = "'JetBrains Mono','Fira Code',Consolas,monospace"
PAL_BG = "#06080d"
PAL_PANEL = "#0a0d13"
PAL_LINE = "rgba(220,230,245,0.08)"
PAL_LINE_2 = "rgba(220,230,245,0.16)"
PAL_CYAN = "#5ee0ff"
PAL_GOLD = "#ffb86b"
PAL_GREEN = "#4ade80"
PAL_RED = "#ff4d5e"
PAL_AMBER = "#ff9f1a"
PAL_TEXT = "#e6ecf3"
PAL_TEXT_MID = "#9aa6b8"
PAL_TEXT_DIM = "#5d6776"


def _esc(s):
    return html_module.escape(str(s)) if s is not None else "—"


def _provider_badges() -> str:
    badges = []
    providers = [
        ("Anthropic", bool(os.environ.get("ANTHROPIC_API_KEY"))),
        ("OpenAI", bool(os.environ.get("OPENAI_API_KEY"))),
        (
            "Gemini",
            bool(os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")),
        ),
    ]
    # Ollama check (cached implicitly via low-cost ping)
    try:
        import requests

        ok = requests.get("http://localhost:11434/api/tags", timeout=1).ok
    except Exception:
        ok = False
    providers.append(("Ollama", ok))

    # browser-use
    try:
        import browser_use  # noqa: F401

        bu = True
    except ImportError:
        bu = False
    providers.append(("BrwUse", bu))

    for name, available in providers:
        color = PAL_GREEN if available else PAL_TEXT_DIM
        sym = "●" if available else "○"
        badges.append(
            f'<span style="font-family:{PAL_MONO};font-size:0.58rem;'
            f'color:{color};margin-left:10px;letter-spacing:0.08em;">'
            f"{sym} {name}</span>"
        )
    return "".join(badges)


def _threat_label():
    """Heuristic threat level from the cached data hub (if any)."""
    hub = st.session_state.get("ts_data_hub") or {}
    score = hub.get("overall_score")
    if score is None:
        return "—", PAL_TEXT_DIM
    try:
        s = float(score)
    except Exception:
        return "—", PAL_TEXT_DIM
    if s >= 70:
        return "FAVOURABLE", PAL_GREEN
    if s >= 50:
        return "MODERATE", PAL_AMBER
    if s >= 30:
        return "ELEVATED", PAL_GOLD
    return "CRITICAL", PAL_RED


def render_foundry_context_bar(active_module: str = ""):
    """Render the thin context bar (top HUD)."""
    hub = st.session_state.get("ts_data_hub") or {}
    loc = st.session_state.get("ts_location") or {}
    lat = loc.get("lat") if loc else hub.get("lat")
    lon = loc.get("lon") if loc else hub.get("lon")

    last_ts = hub.get("_timestamp")
    if last_ts:
        age_s = int(time.time() - last_ts)
        if age_s < 60:
            age_str = f"{age_s}s"
        elif age_s < 3600:
            age_str = f"{age_s // 60}m"
        else:
            age_str = f"{age_s // 3600}h"
        age_color = PAL_GREEN if age_s < 600 else PAL_AMBER if age_s < 1800 else PAL_RED
    else:
        age_str, age_color = "—", PAL_TEXT_DIM

    threat, threat_color = _threat_label()

    coord_html = (
        f'<span style="color:{PAL_TEXT};">' f"{lat:.4f}, {lon:.4f}</span>"
        if (lat is not None and lon is not None)
        else f'<span style="color:{PAL_TEXT_DIM};">no target</span>'
    )

    addr = (loc or {}).get("address", {}) or {}
    location_label = (
        addr.get("city")
        or addr.get("town")
        or addr.get("village")
        or addr.get("country")
        or ""
    )
    loc_pill = ""
    if location_label:
        loc_pill = (
            f'<span style="font-family:{PAL_MONO};font-size:0.58rem;'
            f'color:{PAL_GOLD};margin-left:8px;letter-spacing:0.06em;">'
            f"· {_esc(location_label)[:40]}</span>"
        )

    bar = (
        '<div style="display:flex;justify-content:space-between;align-items:center;'
        f"background:linear-gradient(90deg,{PAL_PANEL},#06080d);"
        f"border:1px solid {PAL_LINE};border-radius:3px;"
        f"padding:6px 14px;margin-bottom:10px;font-family:{PAL_MONO};"
        'font-size:0.62rem;letter-spacing:0.1em;">'
        # Left: module + target
        "<div>"
        f'<span style="color:{PAL_CYAN};text-transform:uppercase;">⛛ FOUNDRY</span>'
        f'<span style="color:{PAL_TEXT_DIM};margin:0 8px;">›</span>'
        f'<span style="color:{PAL_TEXT};text-transform:uppercase;">'
        f'{_esc(active_module or "module")}</span>'
        f'<span style="color:{PAL_TEXT_DIM};margin:0 8px;">›</span>'
        f"{coord_html}"
        f"{loc_pill}"
        "</div>"
        # Right: threat + age + providers
        '<div style="display:flex;align-items:center;">'
        f'<span style="color:{PAL_TEXT_DIM};">THREAT</span>'
        f'<span style="color:{threat_color};margin:0 12px 0 4px;font-weight:600;">'
        f"{_esc(threat)}</span>"
        f'<span style="color:{PAL_TEXT_DIM};">REFRESH</span>'
        f'<span style="color:{age_color};margin:0 4px;">{_esc(age_str)}</span>'
        f"{_provider_badges()}"
        "</div>"
        "</div>"
    )
    st.markdown(bar, unsafe_allow_html=True)
