"""
Browser-Use Chat — Map-driven AI assistant with web search.

User clicks a point on an interactive map. The module aggregates local data
from the data_hub + ad-hoc fetches (weather, news, Wikipedia, Overpass POIs)
and feeds the dossier to an AI chat. The user can then ask follow-up questions.

The "browser-use" backend is pluggable:
  1. If `BROWSER_USE_ENDPOINT` env var is set, POST to that HTTP endpoint
     (compatible with browser-use server: github.com/browser-use/browser-use).
  2. Else if `OLLAMA_HOST` is reachable, use a local Ollama model.
  3. Else fall back to a rule-based summarizer that builds a structured
     dossier and synthesizes findings from the cached web-search APIs we
     already use (Wikipedia + GDELT + ReliefWeb + DuckDuckGo Instant Answer).

No API keys required for the fallback path.
"""

from __future__ import annotations

import html as html_module
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

import requests
import streamlit as st

try:
    import folium
    from streamlit_folium import st_folium

    HAS_FOLIUM = True
except ImportError:
    HAS_FOLIUM = False

logger = logging.getLogger(__name__)

CHAT_HISTORY_KEY = "bu_chat_history"
DOSSIER_KEY = "bu_dossier"
LAST_POINT_KEY = "bu_last_point"
MAX_HISTORY = 60

OPS_BG = "#03060d"
OPS_PANEL = "#0a0f1c"
OPS_CYAN = "#00d4ff"
OPS_GREEN = "#00ff9c"
OPS_AMBER = "#ffb020"


# ---------------------------------------------------------------------------
# Backend detection / dispatcher
# ---------------------------------------------------------------------------


def _backend_status() -> Dict[str, Any]:
    """Return availability flags for each chat backend."""
    bu_url = os.environ.get("BROWSER_USE_ENDPOINT", "").strip()
    ollama_host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").strip()

    bu_ok = False
    if bu_url:
        try:
            r = requests.get(bu_url.rstrip("/") + "/health", timeout=2)
            bu_ok = r.status_code == 200
        except Exception:
            bu_ok = False

    ollama_ok = False
    ollama_models: List[str] = []
    try:
        r = requests.get(f"{ollama_host}/api/tags", timeout=2)
        if r.status_code == 200:
            ollama_ok = True
            ollama_models = [m.get("name", "") for m in r.json().get("models", [])]
    except Exception:
        ollama_ok = False

    return {
        "browser_use": {"available": bu_ok, "url": bu_url},
        "ollama": {
            "available": ollama_ok,
            "host": ollama_host,
            "models": ollama_models,
        },
        "fallback": True,
    }


def _call_browser_use(prompt: str, dossier: Dict[str, Any], url: str) -> Optional[str]:
    """Forward to browser-use server."""
    try:
        body = {"task": prompt, "context": dossier, "max_steps": 12}
        r = requests.post(url.rstrip("/") + "/run", json=body, timeout=120)
        if r.status_code == 200:
            data = r.json()
            return data.get("result") or data.get("answer") or json.dumps(data)[:2000]
    except Exception as exc:
        logger.debug("browser-use call failed: %s", exc)
    return None


def _call_ollama(
    prompt: str, dossier: Dict[str, Any], host: str, model: str
) -> Optional[str]:
    """Call local Ollama with chat-style messages."""
    try:
        sys_msg = (
            "You are a geospatial intelligence analyst. Use the dossier JSON "
            "to answer concisely. If data is missing, say so. Be precise."
        )
        msg = f"DOSSIER:\n{json.dumps(dossier, default=str)[:8000]}\n\nUSER: {prompt}"
        r = requests.post(
            f"{host}/api/chat",
            json={
                "model": model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": msg},
                ],
            },
            timeout=120,
        )
        if r.status_code == 200:
            return r.json().get("message", {}).get("content", "")
    except Exception as exc:
        logger.debug("ollama call failed: %s", exc)
    return None


# ---------------------------------------------------------------------------
# Dossier builders — local data + web search APIs (free, no keys)
# ---------------------------------------------------------------------------


@st.cache_data(ttl=900, show_spinner=False)
def _reverse_geocode(lat: float, lon: float) -> Dict[str, Any]:
    try:
        r = requests.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={
                "lat": lat,
                "lon": lon,
                "format": "jsonv2",
                "zoom": 14,
                "addressdetails": 1,
            },
            headers={"User-Agent": "TerraScout-AI/1.0"},
            timeout=10,
        )
        if r.status_code == 200:
            return r.json()
    except Exception as exc:
        logger.debug("nominatim failed: %s", exc)
    return {}


@st.cache_data(ttl=600, show_spinner=False)
def _wikipedia_summary(lat: float, lon: float) -> List[Dict[str, Any]]:
    try:
        r = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "geosearch",
                "gscoord": f"{lat}|{lon}",
                "gsradius": 10000,
                "gslimit": 5,
                "format": "json",
            },
            timeout=10,
        )
        if r.status_code != 200:
            return []
        items = r.json().get("query", {}).get("geosearch", [])
        out = []
        for it in items[:5]:
            title = it.get("title", "")
            try:
                s = requests.get(
                    f"https://en.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(title)}",
                    timeout=8,
                )
                if s.status_code == 200:
                    sj = s.json()
                    out.append(
                        {
                            "title": title,
                            "extract": sj.get("extract", "")[:500],
                            "url": sj.get("content_urls", {})
                            .get("desktop", {})
                            .get("page", ""),
                        }
                    )
            except Exception:
                pass
        return out
    except Exception as exc:
        logger.debug("wikipedia failed: %s", exc)
        return []


@st.cache_data(ttl=300, show_spinner=False)
def _gdelt_local_news(
    lat: float, lon: float, radius_km: float = 50
) -> List[Dict[str, Any]]:
    try:
        # GDELT GEO 2.0 — geolocated news
        r = requests.get(
            "https://api.gdeltproject.org/api/v2/geo/geo",
            params={
                "query": f"near:{lat},{lon},{radius_km}km",
                "format": "geojson",
                "mode": "PointData",
                "timespan": "7d",
                "limit": 25,
            },
            timeout=10,
        )
        if r.status_code != 200:
            return []
        feats = r.json().get("features", []) or []
        out = []
        for f in feats[:15]:
            props = f.get("properties", {}) or {}
            out.append(
                {
                    "name": props.get("name", ""),
                    "html": (props.get("html", "") or "")[:300],
                    "count": props.get("count", 0),
                }
            )
        return out
    except Exception as exc:
        logger.debug("gdelt failed: %s", exc)
        return []


@st.cache_data(ttl=600, show_spinner=False)
def _weather_now(lat: float, lon: float) -> Dict[str, Any]:
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code,pressure_msl",
            },
            timeout=10,
        )
        if r.status_code == 200:
            return r.json().get("current", {})
    except Exception as exc:
        logger.debug("weather failed: %s", exc)
    return {}


@st.cache_data(ttl=600, show_spinner=False)
def _elevation(lat: float, lon: float) -> Optional[float]:
    try:
        r = requests.get(
            "https://api.opentopodata.org/v1/srtm90m",
            params={"locations": f"{lat},{lon}"},
            timeout=10,
        )
        if r.status_code == 200:
            res = r.json().get("results", [])
            if res:
                return res[0].get("elevation")
    except Exception:
        pass
    return None


@st.cache_data(ttl=900, show_spinner=False)
def _nearby_pois(lat: float, lon: float, radius_m: int = 1500) -> List[Dict[str, Any]]:
    q = f"""
    [out:json][timeout:15];
    (
      node["amenity"](around:{radius_m},{lat},{lon});
      node["tourism"](around:{radius_m},{lat},{lon});
      node["historic"](around:{radius_m},{lat},{lon});
    );
    out body 30;
    """
    try:
        r = requests.post(
            "https://overpass-api.de/api/interpreter",
            data={"data": q},
            timeout=20,
            headers={"User-Agent": "TerraScout-AI/1.0"},
        )
        if r.status_code != 200:
            return []
        elems = r.json().get("elements", [])
        out = []
        for e in elems[:25]:
            tags = e.get("tags", {}) or {}
            kind = (
                tags.get("amenity")
                or tags.get("tourism")
                or tags.get("historic")
                or "poi"
            )
            out.append(
                {
                    "name": tags.get("name", "(unnamed)"),
                    "kind": kind,
                    "lat": e.get("lat"),
                    "lon": e.get("lon"),
                }
            )
        return out
    except Exception as exc:
        logger.debug("overpass failed: %s", exc)
        return []


def build_dossier(lat: float, lon: float) -> Dict[str, Any]:
    """Aggregate everything we know about this point into one dossier."""
    geo = _reverse_geocode(lat, lon)
    weather = _weather_now(lat, lon)
    elev = _elevation(lat, lon)
    wiki = _wikipedia_summary(lat, lon)
    news = _gdelt_local_news(lat, lon, radius_km=50)
    pois = _nearby_pois(lat, lon)

    # Pull from data_hub if a session is in progress
    hub_summary = None
    try:
        from src.data_hub import get_hub_data  # type: ignore

        hub = get_hub_data(lat, lon)
        if hub:
            hub_summary = {
                "overall_score": hub.get("overall_score"),
                "overall_label": hub.get("overall_label"),
                "scores": hub.get("scores"),
                "confidence": hub.get("confidence"),
            }
    except Exception:
        pass

    return {
        "coordinates": {"lat": lat, "lon": lon},
        "address": geo.get("display_name", ""),
        "address_detail": geo.get("address", {}),
        "elevation_m": elev,
        "weather_now": weather,
        "wikipedia_nearby": wiki,
        "recent_news_50km": news,
        "nearby_pois_1_5km": pois,
        "intelligence_hub": hub_summary,
        "_built_at": time.time(),
    }


# ---------------------------------------------------------------------------
# Fallback: rule-based dossier summarizer
# ---------------------------------------------------------------------------


def _fallback_answer(prompt: str, dossier: Dict[str, Any]) -> str:
    p = prompt.lower().strip()
    coords = dossier.get("coordinates", {})
    addr = dossier.get("address", "Unknown location")
    weather = dossier.get("weather_now", {}) or {}
    wiki = dossier.get("wikipedia_nearby", []) or []
    news = dossier.get("recent_news_50km", []) or []
    pois = dossier.get("nearby_pois_1_5km", []) or []
    hub = dossier.get("intelligence_hub") or {}

    def fmt_weather() -> str:
        if not weather:
            return "Weather data unavailable."
        t = weather.get("temperature_2m")
        h = weather.get("relative_humidity_2m")
        w = weather.get("wind_speed_10m")
        return f"Temp **{t}°C**, humidity **{h}%**, wind **{w} km/h**."

    if any(k in p for k in ("temp", "weather", "tempo", "meteo", "clima")):
        return fmt_weather()

    if any(k in p for k in ("news", "notizie", "guerra", "conflict")):
        if not news:
            return "No recent (last 7 days) geolocated news within 50 km."
        lines = [f"**{n['name']}** — mentions: {n['count']}" for n in news[:8]]
        return "Recent news within 50 km:\n\n" + "\n".join(lines)

    if any(k in p for k in ("wiki", "history", "storia", "what is", "cos'è", "info")):
        if not wiki:
            return f"No Wikipedia entries within 10 km of {addr}."
        lines = [f"**{w['title']}** — {w['extract'][:200]}" for w in wiki[:5]]
        return "Wikipedia nearby:\n\n" + "\n\n".join(lines)

    if any(k in p for k in ("nearby", "poi", "amenities", "vicino", "cosa c'è")):
        if not pois:
            return "No tagged POIs within 1.5 km."
        by_kind: Dict[str, int] = {}
        for poi in pois:
            by_kind[poi["kind"]] = by_kind.get(poi["kind"], 0) + 1
        breakdown = ", ".join(
            f"{k}: {v}" for k, v in sorted(by_kind.items(), key=lambda x: -x[1])[:8]
        )
        return f"Found **{len(pois)}** POIs within 1.5 km — {breakdown}."

    if any(k in p for k in ("score", "intel", "risk", "summary", "dossier", "report")):
        parts = [
            f"**Location:** {addr}",
            f"**Coordinates:** {coords.get('lat'):.4f}, {coords.get('lon'):.4f}",
            f"**Elevation:** {dossier.get('elevation_m')} m",
            fmt_weather(),
            f"**POIs nearby:** {len(pois)}, **News (7d):** {len(news)}, **Wiki entries:** {len(wiki)}",
        ]
        if hub:
            parts.append(
                f"**Overall intelligence score:** {hub.get('overall_score')} ({hub.get('overall_label')})"
            )
        return "\n\n".join(parts)

    # Default: structured dump
    return (
        f"I have a dossier on **{addr}** ({coords.get('lat'):.4f}, {coords.get('lon'):.4f}).\n\n"
        f"- {fmt_weather()}\n"
        f"- {len(wiki)} Wikipedia entries within 10 km\n"
        f"- {len(news)} news mentions in the last 7 days within 50 km\n"
        f"- {len(pois)} tagged POIs within 1.5 km\n\n"
        "Ask me about *weather*, *news*, *history*, *nearby POIs*, or *intelligence summary*."
    )


def ask_assistant(
    prompt: str, dossier: Dict[str, Any], backend: str, model: Optional[str] = None
) -> str:
    """Dispatch the user prompt to the chosen backend with fallback."""
    status = _backend_status()

    if backend == "browser-use" and status["browser_use"]["available"]:
        ans = _call_browser_use(prompt, dossier, status["browser_use"]["url"])
        if ans:
            return ans

    if backend == "ollama" and status["ollama"]["available"]:
        m = model or (
            status["ollama"]["models"][0] if status["ollama"]["models"] else "llama3.2"
        )
        ans = _call_ollama(prompt, dossier, status["ollama"]["host"], m)
        if ans:
            return ans

    return _fallback_answer(prompt, dossier)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------


def _render_status_strip(status: Dict[str, Any]) -> None:
    bu = status["browser_use"]
    ol = status["ollama"]
    bu_color = OPS_GREEN if bu["available"] else OPS_AMBER
    ol_color = OPS_GREEN if ol["available"] else OPS_AMBER
    bu_label = "ONLINE" if bu["available"] else "OFFLINE"
    ol_label = "ONLINE" if ol["available"] else "OFFLINE"
    st.markdown(
        f"""
        <div style="display:flex;gap:14px;padding:8px 12px;
                    background:rgba(10,15,28,0.85);
                    border:1px solid rgba(0,212,255,0.10);
                    border-radius:3px;font-family:'JetBrains Mono',monospace;
                    font-size:0.72rem;letter-spacing:0.10em;text-transform:uppercase;">
            <span style="color:#5a6a82;">BACKENDS:</span>
            <span style="color:{bu_color};">● BROWSER-USE {bu_label}</span>
            <span style="color:{ol_color};">● OLLAMA {ol_label}</span>
            <span style="color:{OPS_CYAN};">● FALLBACK READY</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_dossier_panel(dossier: Dict[str, Any]) -> None:
    coords = dossier.get("coordinates", {})
    addr = dossier.get("address", "—")
    weather = dossier.get("weather_now", {}) or {}
    elev = dossier.get("elevation_m")

    st.markdown(
        f"""
        <div style="background:{OPS_PANEL};border:1px solid rgba(0,212,255,0.12);
                    border-left:3px solid {OPS_CYAN};border-radius:3px;
                    padding:14px 16px;margin-bottom:10px;
                    font-family:'JetBrains Mono',monospace;">
            <div style="color:#5a6a82;font-size:0.65rem;letter-spacing:0.14em;
                        text-transform:uppercase;">DOSSIER · TARGET POINT</div>
            <div style="color:#e8eef8;font-size:0.95rem;margin-top:6px;">
                {html_module.escape(addr)}
            </div>
            <div style="color:{OPS_CYAN};font-size:0.78rem;margin-top:4px;">
                {coords.get('lat', 0):.5f} N · {coords.get('lon', 0):.5f} E
                · ELEV {elev if elev is not None else '—'} m
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("TEMP", f"{weather.get('temperature_2m', '—')} °C")
    with c2:
        st.metric("HUMID", f"{weather.get('relative_humidity_2m', '—')} %")
    with c3:
        st.metric("WIND", f"{weather.get('wind_speed_10m', '—')} km/h")
    with c4:
        st.metric("PRESS", f"{weather.get('pressure_msl', '—')} hPa")

    with st.expander("Wikipedia nearby (10 km radius)", expanded=False):
        wiki = dossier.get("wikipedia_nearby") or []
        if not wiki:
            st.caption("No entries.")
        for w in wiki:
            st.markdown(
                f"**{html_module.escape(w['title'])}** — "
                f"{html_module.escape((w['extract'] or '')[:300])} "
                f"[link]({w['url']})"
            )

    with st.expander("Recent geolocated news (50 km · 7 days · GDELT)", expanded=False):
        news = dossier.get("recent_news_50km") or []
        if not news:
            st.caption("No news mentions.")
        for n in news[:12]:
            st.markdown(
                f"- **{html_module.escape(n['name'])}** — mentions: {n['count']}"
            )

    with st.expander("Nearby POIs (1.5 km · OSM)", expanded=False):
        pois = dossier.get("nearby_pois_1_5km") or []
        if not pois:
            st.caption("No POIs.")
        for p in pois[:30]:
            st.markdown(
                f"- `{html_module.escape(p['kind']):>14}`  "
                f"{html_module.escape(p['name'])}"
            )


def render_browser_use_chat_tab() -> None:
    """Streamlit entry point for the Browser-Use Chat module."""
    st.markdown(
        """
        <div class="tab-header cyan">
            <h4>BROWSER-USE CHAT — POINT-DRIVEN AI ASSISTANT</h4>
            <p>Click any point on the map. The system aggregates a local dossier
            (weather, Wikipedia, geolocated news, OSM POIs, intelligence hub)
            and lets you query a connected AI agent in plain language.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if CHAT_HISTORY_KEY not in st.session_state:
        st.session_state[CHAT_HISTORY_KEY] = []

    status = _backend_status()
    _render_status_strip(status)

    # Backend / model controls
    with st.container():
        bc1, bc2, bc3 = st.columns([1, 1, 1])
        with bc1:
            backend_options = ["fallback"]
            if status["ollama"]["available"]:
                backend_options.insert(0, "ollama")
            if status["browser_use"]["available"]:
                backend_options.insert(0, "browser-use")
            backend = st.selectbox("BACKEND", backend_options, key="bu_backend")
        with bc2:
            ollama_models = status["ollama"]["models"] or [
                "llama3.2",
                "qwen2.5",
                "gemma2",
            ]
            model = st.selectbox(
                "OLLAMA MODEL",
                ollama_models,
                key="bu_model",
                disabled=(backend != "ollama"),
            )
        with bc3:
            radius = st.number_input(
                "NEWS RADIUS (km)",
                min_value=10,
                max_value=500,
                value=50,
                step=10,
                key="bu_radius",
            )

    # Map for point selection
    st.markdown("##### TARGET ACQUISITION — CLICK ON MAP")
    last = st.session_state.get(LAST_POINT_KEY) or {"lat": 41.9028, "lon": 12.4964}

    if HAS_FOLIUM:
        m = folium.Map(
            location=[last["lat"], last["lon"]],
            zoom_start=6,
            tiles="CartoDB dark_matter",
            prefer_canvas=True,
        )
        folium.Marker(
            [last["lat"], last["lon"]],
            tooltip="Current target",
            icon=folium.Icon(color="red", icon="crosshairs", prefix="fa"),
        ).add_to(m)
        out = st_folium(
            m, height=420, width=None, returned_objects=["last_clicked"], key="bu_map"
        )
        clicked = (out or {}).get("last_clicked")
        if clicked and clicked.get("lat") is not None:
            new_lat = float(clicked["lat"])
            new_lon = float(clicked["lng"])
            if abs(new_lat - last["lat"]) > 1e-5 or abs(new_lon - last["lon"]) > 1e-5:
                st.session_state[LAST_POINT_KEY] = {"lat": new_lat, "lon": new_lon}
                st.session_state[DOSSIER_KEY] = None
                st.rerun()
    else:
        st.warning(
            "folium / streamlit-folium not installed — using manual coordinate entry."
        )
        cc1, cc2, cc3 = st.columns([1, 1, 1])
        with cc1:
            lat_in = st.number_input(
                "LAT", value=float(last["lat"]), format="%.6f", key="bu_lat_in"
            )
        with cc2:
            lon_in = st.number_input(
                "LON", value=float(last["lon"]), format="%.6f", key="bu_lon_in"
            )
        with cc3:
            if st.button("SET TARGET", width='stretch'):
                st.session_state[LAST_POINT_KEY] = {"lat": lat_in, "lon": lon_in}
                st.session_state[DOSSIER_KEY] = None
                st.rerun()

    point = st.session_state.get(LAST_POINT_KEY)
    if not point:
        st.info("Click a point on the map to begin.")
        return

    # Build / refresh dossier
    if st.session_state.get(DOSSIER_KEY) is None:
        with st.spinner(
            "Aggregating dossier — geocoding · weather · Wikipedia · GDELT · OSM…"
        ):
            st.session_state[DOSSIER_KEY] = build_dossier(point["lat"], point["lon"])

    dossier = st.session_state[DOSSIER_KEY]

    rc1, rc2 = st.columns([1, 5])
    with rc1:
        if st.button("REFRESH", key="bu_refresh", width='stretch'):
            st.session_state[DOSSIER_KEY] = None
            st.rerun()

    _render_dossier_panel(dossier)

    # Chat history
    st.markdown("##### CHANNEL — ASK THE ASSISTANT")
    history = st.session_state[CHAT_HISTORY_KEY]
    if len(history) > MAX_HISTORY:
        history = history[-MAX_HISTORY:]
        st.session_state[CHAT_HISTORY_KEY] = history

    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask anything about this location…")
    if user_input:
        st.session_state[CHAT_HISTORY_KEY].append(
            {"role": "user", "content": user_input}
        )
        with st.chat_message("user"):
            st.markdown(user_input)
        with st.chat_message("assistant"):
            with st.spinner("Reasoning…"):
                answer = ask_assistant(
                    user_input,
                    dossier,
                    backend=st.session_state.get("bu_backend", "fallback"),
                    model=st.session_state.get("bu_model"),
                )
            st.markdown(answer)
        st.session_state[CHAT_HISTORY_KEY].append(
            {"role": "assistant", "content": answer}
        )

    # Quick-prompt buttons
    st.markdown("###### QUICK QUERIES")
    qc = st.columns(4)
    quick = [
        ("WEATHER", "What is the current weather at this location?"),
        ("NEWS", "What recent news has happened nearby?"),
        ("HISTORY", "What is the historical / Wikipedia background of this place?"),
        ("SUMMARY", "Give me a full intelligence summary of this point."),
    ]
    for col, (label, prompt) in zip(qc, quick):
        with col:
            if st.button(label, key=f"bu_q_{label}", width='stretch'):
                st.session_state[CHAT_HISTORY_KEY].append(
                    {"role": "user", "content": prompt}
                )
                ans = ask_assistant(
                    prompt,
                    dossier,
                    backend=st.session_state.get("bu_backend", "fallback"),
                    model=st.session_state.get("bu_model"),
                )
                st.session_state[CHAT_HISTORY_KEY].append(
                    {"role": "assistant", "content": ans}
                )
                st.rerun()

    if st.button("CLEAR CHANNEL", key="bu_clear"):
        st.session_state[CHAT_HISTORY_KEY] = []
        st.rerun()
