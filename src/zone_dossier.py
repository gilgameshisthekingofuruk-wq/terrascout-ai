"""
Zone Dossier — Palantir-style click-on-map aggregated intelligence panel.

Flow:
  1. User clicks anywhere on a world map.
  2. Reverse-geocode + invalidate cache + fetch data_hub for that point.
  3. Render a single dense dossier with ALL data sources, scores, threats, geo,
     satellite, climate, biodiversity, infrastructure, demographic — in one view.
  4. Buttons: "Send to Browser-Use Agent", "Send to Local Multimodal AI",
     "Open in Tile Segmenter", "Add to Comparator".

Design intent: HUD telemetry, mono-typed, dense, dark, Palantir Foundry feel.
"""

import html as html_module
import json
import logging
from datetime import datetime, timezone

import streamlit as st

try:
    import folium
    from streamlit_folium import st_folium

    HAS_MAP = True
except ImportError:
    HAS_MAP = False

from src.location_context import set_location, get_location
from src.data_hub import get_hub_data

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# THEME (matches PALANTIR overlay in styles_professional.css)
# ---------------------------------------------------------------------------
PAL_BG = "#06080d"
PAL_PANEL = "#0d1118"
PAL_CARD = "#11151d"
PAL_LINE = "rgba(220,230,245,0.06)"
PAL_LINE_2 = "rgba(220,230,245,0.14)"
PAL_CYAN = "#5ee0ff"
PAL_GOLD = "#ffb86b"
PAL_AMBER = "#ff9f1a"
PAL_RED = "#ff4d5e"
PAL_GREEN = "#4ade80"
PAL_TEXT = "#e6ecf3"
PAL_TEXT_MID = "#9aa6b8"
PAL_TEXT_DIM = "#5d6776"
PAL_MONO = "'JetBrains Mono','Fira Code',Consolas,monospace"


# ---------------------------------------------------------------------------
# Small HTML helpers
# ---------------------------------------------------------------------------
def _esc(s):
    return html_module.escape(str(s)) if s is not None else "—"


def _chip(label, value, color=PAL_CYAN):
    return (
        '<span style="display:inline-flex;align-items:center;gap:6px;'
        f"font-family:{PAL_MONO};font-size:0.62rem;text-transform:uppercase;"
        "letter-spacing:0.12em;padding:2px 8px;border-radius:2px;"
        f"border:1px solid {PAL_LINE_2};background:{PAL_PANEL};"
        f'color:{PAL_TEXT_MID};">'
        f'<span style="color:{PAL_TEXT_DIM};">{_esc(label)}</span>'
        f'<span style="color:{color};">{_esc(value)}</span></span>'
    )


def _kv(label, value, color=PAL_TEXT, mono=True):
    fam = PAL_MONO if mono else "Inter,sans-serif"
    return (
        '<div style="display:flex;justify-content:space-between;'
        f'padding:4px 0;border-bottom:1px dashed {PAL_LINE};">'
        f'<span style="font-family:{PAL_MONO};font-size:0.65rem;'
        f'text-transform:uppercase;letter-spacing:0.1em;color:{PAL_TEXT_DIM};">'
        f"{_esc(label)}</span>"
        f'<span style="font-family:{fam};font-size:0.78rem;color:{color};'
        f'font-variant-numeric:tabular-nums;">{_esc(value)}</span>'
        "</div>"
    )


def _section_header(title, accent=PAL_CYAN, count=None):
    badge = ""
    if count is not None:
        badge = (
            f'<span style="font-family:{PAL_MONO};font-size:0.6rem;'
            f"color:{PAL_BG};background:{accent};padding:1px 6px;"
            'border-radius:2px;margin-left:8px;letter-spacing:0.08em;">'
            f"{count}</span>"
        )
    return (
        '<div style="display:flex;align-items:center;justify-content:space-between;'
        f'margin:14px 0 6px;padding-bottom:4px;border-bottom:1px solid {accent}33;">'
        f'<div style="display:flex;align-items:center;font-family:{PAL_MONO};'
        f"font-size:0.74rem;font-weight:600;color:{accent};text-transform:uppercase;"
        'letter-spacing:0.16em;">'
        f'<span style="color:{accent};opacity:0.5;margin-right:8px;">▍</span>'
        f"{_esc(title)}{badge}</div>"
        f'<span style="font-family:{PAL_MONO};font-size:0.6rem;color:{PAL_TEXT_DIM};'
        f'letter-spacing:0.1em;">[{datetime.now(timezone.utc).strftime("%H%M%SZ")}]</span>'
        "</div>"
    )


def _frame_open(title=None, accent=PAL_CYAN):
    head = ""
    if title:
        head = (
            f'<div style="font-family:{PAL_MONO};font-size:0.68rem;'
            f"text-transform:uppercase;letter-spacing:0.14em;color:{accent};"
            f'margin-bottom:8px;">{_esc(title)}</div>'
        )
    return (
        f'<div class="pal-frame" style="background:{PAL_PANEL};'
        f"border:1px solid {PAL_LINE};padding:12px 14px;border-radius:4px;"
        f'margin-bottom:10px;">{head}'
    )


def _frame_close():
    return "</div>"


# ---------------------------------------------------------------------------
# Data extraction shortcuts
# ---------------------------------------------------------------------------
def _safe_get(d, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k)
        if cur is None:
            return default
    return cur


def _summarize_weather(w):
    if not isinstance(w, dict):
        return {}
    cur = w.get("current") or {}
    return {
        "temperature_C": cur.get("temperature_2m"),
        "humidity_%": cur.get("relative_humidity_2m"),
        "wind_kmh": cur.get("wind_speed_10m"),
        "precip_mm": cur.get("precipitation"),
        "cloud_%": cur.get("cloud_cover"),
    }


def _summarize_soil(s):
    if not isinstance(s, dict):
        return {}
    layers = (s.get("properties") or {}).get("layers", [])
    out = {}
    name_div = {
        "clay": 10,
        "sand": 10,
        "soc": 10,
        "phh2o": 10,
        "nitrogen": 100,
        "cec": 10,
        "silt": 10,
        "bdod": 100,
    }
    for lay in layers if isinstance(layers, list) else []:
        name = lay.get("name") if isinstance(lay, dict) else None
        if not name or name not in name_div:
            continue
        depths = lay.get("depths") or []
        if depths and isinstance(depths[0], dict):
            mean = (depths[0].get("values") or {}).get("mean")
            if mean is not None:
                out[name] = round(mean / name_div[name], 2)
    return out


def _summarize_elevation(e):
    if not isinstance(e, dict):
        return {}
    return {
        "elev_center_m": e.get("center_elevation"),
        "elev_min_m": e.get("min_elevation"),
        "elev_max_m": e.get("max_elevation"),
        "elev_range_m": (e.get("max_elevation", 0) or 0)
        - (e.get("min_elevation", 0) or 0),
    }


def _count_overpass(o):
    if not isinstance(o, dict):
        return 0
    els = o.get("elements")
    return len(els) if isinstance(els, list) else 0


# ---------------------------------------------------------------------------
# Map renderer
# ---------------------------------------------------------------------------
def _build_map(lat, lon, zoom=4):
    m = folium.Map(
        location=[lat, lon],
        zoom_start=zoom,
        tiles=None,
        control_scale=True,
        prefer_canvas=True,
    )
    folium.TileLayer(
        tiles="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
        attr="CartoDB Dark",
        name="Dark",
    ).add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/"
        "World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
        name="Satellite",
        overlay=False,
    ).add_to(m)

    folium.CircleMarker(
        [lat, lon],
        radius=8,
        color=PAL_CYAN,
        fill=True,
        fill_color=PAL_CYAN,
        fill_opacity=0.4,
        weight=2,
        popup="Active target",
    ).add_to(m)
    folium.CircleMarker(
        [lat, lon],
        radius=22,
        color=PAL_CYAN,
        fill=False,
        weight=1,
        opacity=0.4,
    ).add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)
    return m


# ---------------------------------------------------------------------------
# Section renderers
# ---------------------------------------------------------------------------
def _render_overall(hub):
    overall = hub.get("overall_score", 0)
    label = hub.get("overall_label", "—")
    color = hub.get("overall_color", PAL_CYAN)
    confidence = hub.get("confidence", 0) or 0
    if isinstance(confidence, dict):
        confidence = confidence.get("overall", 0)
    try:
        conf_pct = (
            round(float(confidence) * 100)
            if confidence <= 1
            else round(float(confidence))
        )
    except Exception:
        conf_pct = 0
    loc = hub.get("lat", 0), hub.get("lon", 0)

    st.markdown(
        '<div class="pal-frame" style="background:linear-gradient(135deg,'
        f"{color}11,{PAL_PANEL});border:1px solid {color}55;padding:18px 22px;"
        'margin-bottom:14px;">'
        '<div style="display:flex;justify-content:space-between;align-items:flex-start;'
        'gap:24px;flex-wrap:wrap;">'
        "<div>"
        f'<div style="font-family:{PAL_MONO};font-size:0.65rem;color:{PAL_TEXT_DIM};'
        'letter-spacing:0.18em;text-transform:uppercase;">'
        "CLASSIFIED // ZONE INTELLIGENCE DOSSIER</div>"
        f'<div style="font-family:{PAL_MONO};font-size:2.3rem;font-weight:600;'
        f'color:{color};line-height:1.1;letter-spacing:-0.02em;margin-top:4px;">'
        f'{overall:.1f}<span style="font-size:1rem;color:{PAL_TEXT_DIM};">/100</span></div>'
        f'<div style="font-family:{PAL_MONO};font-size:0.85rem;color:{color};'
        'letter-spacing:0.16em;text-transform:uppercase;margin-top:2px;">'
        f"{_esc(label)}</div>"
        "</div>"
        f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_TEXT_MID};'
        'text-align:right;line-height:1.6;">'
        f'<div>LAT  <span style="color:{PAL_TEXT};">{loc[0]:.5f}</span></div>'
        f'<div>LON  <span style="color:{PAL_TEXT};">{loc[1]:.5f}</span></div>'
        f'<div>CONF <span style="color:{PAL_GOLD};">{conf_pct}%</span></div>'
        f'<div>TIME <span style="color:{PAL_TEXT};">'
        f'{datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%MZ")}</span></div>'
        "</div>"
        "</div></div>",
        unsafe_allow_html=True,
    )


def _render_domain_scores(hub):
    scores = hub.get("scores", {}) or {}
    if not scores:
        return
    st.markdown(
        _section_header("Domain Telemetry", PAL_CYAN, len(scores)),
        unsafe_allow_html=True,
    )
    cols = st.columns(5)
    items = list(scores.items())
    for i, (k, v) in enumerate(items):
        try:
            v_num = float(v)
        except Exception:
            v_num = 0.0
        bar_color = (
            PAL_GREEN if v_num >= 70 else (PAL_AMBER if v_num >= 40 else PAL_RED)
        )
        with cols[i % 5]:
            st.markdown(
                f'<div style="background:{PAL_PANEL};border:1px solid {PAL_LINE};'
                f"border-left:2px solid {bar_color};border-radius:3px;"
                'padding:8px 10px;margin-bottom:8px;">'
                f'<div style="font-family:{PAL_MONO};font-size:0.58rem;'
                f'color:{PAL_TEXT_DIM};text-transform:uppercase;letter-spacing:0.12em;">'
                f'{_esc(k.replace("_", " "))}</div>'
                f'<div style="font-family:{PAL_MONO};font-size:1.4rem;color:{PAL_TEXT};'
                f'font-weight:600;font-variant-numeric:tabular-nums;">{v_num:.0f}</div>'
                f'<div style="height:3px;background:{PAL_BG};border-radius:1px;'
                'overflow:hidden;margin-top:4px;">'
                f'<div style="height:100%;width:{min(max(v_num,0),100)}%;'
                f'background:{bar_color};"></div></div>'
                "</div>",
                unsafe_allow_html=True,
            )


def _render_data_grid(hub):
    raw = hub.get("raw_data", {}) or {}
    weather = _summarize_weather(raw.get("weather", {}))
    soil = _summarize_soil(raw.get("soil", {}))
    elev = _summarize_elevation(raw.get("elevation", {}))

    earthquakes = raw.get("earthquakes", {}) or {}
    eq_features = (
        earthquakes.get("features", []) if isinstance(earthquakes, dict) else []
    )

    biodiv = raw.get("biodiversity", {}) or {}
    species_count = (biodiv.get("inat_total", 0) or 0) + (
        biodiv.get("gbif_total", 0) or 0
    )

    geopol = raw.get("geopolitical", {}) or {}
    sat = raw.get("satellite", {}) or {}
    pop = raw.get("population", {}) or {}
    fires = raw.get("firms_fires", {}) or {}
    volcanoes = raw.get("volcanoes", {}) or {}
    flood = raw.get("flood", {}) or {}
    marine = raw.get("marine", {}) or {}
    uv = raw.get("uv_pollen", {}) or {}
    aq = raw.get("openaq", []) or []
    geonames = raw.get("geonames", {}) or {}

    cols = st.columns(3)

    # Column 1: Climate / Atmosphere
    with cols[0]:
        st.markdown(
            _section_header("Climate & Atmosphere", PAL_CYAN), unsafe_allow_html=True
        )
        body = ""
        if weather:
            body += _kv("Temperature °C", weather.get("temperature_C", "—"))
            body += _kv("Humidity %", weather.get("humidity_%", "—"))
            body += _kv("Wind km/h", weather.get("wind_kmh", "—"))
            body += _kv("Precip mm", weather.get("precip_mm", "—"))
            body += _kv("Cloud %", weather.get("cloud_%", "—"))
        if uv:
            body += _kv("UV Index", uv.get("uv_index", "—"), color=PAL_GOLD)
            body += _kv("UV Risk", uv.get("uv_risk", "—"), color=PAL_GOLD)
            body += _kv("EU AQI", uv.get("european_aqi", "—"))
            body += _kv("US AQI", uv.get("us_aqi", "—"))
            body += _kv("Total Pollen", uv.get("total_pollen", "—"))
        st.markdown(
            _frame_open()
            + (body or "<em style='color:#5d6776'>no data</em>")
            + _frame_close(),
            unsafe_allow_html=True,
        )

        st.markdown(
            _section_header("Air Quality (OpenAQ)", PAL_CYAN), unsafe_allow_html=True
        )
        if isinstance(aq, list) and aq:
            body = ""
            for entry in aq[:5]:
                if not isinstance(entry, dict):
                    continue
                body += _kv(
                    entry.get("parameter", "?"),
                    f"{entry.get('value','?')} {entry.get('unit','')}",
                )
            st.markdown(_frame_open() + body + _frame_close(), unsafe_allow_html=True)
        else:
            st.markdown(
                _frame_open()
                + "<em style='color:#5d6776'>no stations</em>"
                + _frame_close(),
                unsafe_allow_html=True,
            )

    # Column 2: Earth / Terrain / Hazards
    with cols[1]:
        st.markdown(
            _section_header("Terrain & Geology", PAL_GREEN), unsafe_allow_html=True
        )
        body = ""
        body += _kv("Elev center m", elev.get("elev_center_m", "—"))
        body += _kv("Elev min m", elev.get("elev_min_m", "—"))
        body += _kv("Elev max m", elev.get("elev_max_m", "—"))
        body += _kv("Range m", elev.get("elev_range_m", "—"))
        if soil:
            body += _kv("Clay %", soil.get("clay", "—"))
            body += _kv("Sand %", soil.get("sand", "—"))
            body += _kv("Silt %", soil.get("silt", "—"))
            body += _kv("Soil pH", soil.get("phh2o", "—"))
            body += _kv("Org C g/kg", soil.get("soc", "—"))
            body += _kv("N g/kg", soil.get("nitrogen", "—"))
        st.markdown(
            _frame_open()
            + (body or "<em style='color:#5d6776'>no data</em>")
            + _frame_close(),
            unsafe_allow_html=True,
        )

        st.markdown(
            _section_header("Hazards & Threats", PAL_RED), unsafe_allow_html=True
        )
        body = ""
        body += _kv(
            "Earthquakes (yr)",
            len(eq_features) if isinstance(eq_features, list) else 0,
            color=PAL_RED if len(eq_features) > 10 else PAL_TEXT,
        )
        if isinstance(eq_features, list) and eq_features:
            try:
                mags = [
                    (f.get("properties", {}) or {}).get("mag", 0)
                    for f in eq_features
                    if isinstance(f, dict)
                ]
                mags = [m for m in mags if isinstance(m, (int, float))]
                if mags:
                    body += _kv("Max magnitude", round(max(mags), 1), color=PAL_RED)
                    body += _kv("Mean magnitude", round(sum(mags) / len(mags), 2))
            except Exception:
                pass
        body += _kv(
            "Fires (active)", _safe_get(fires, "count", default=0), color=PAL_AMBER
        )
        body += _kv("Volcanoes nearby", _safe_get(volcanoes, "count", default=0))
        body += _kv(
            "Nearest volcano km", _safe_get(volcanoes, "nearest_km", default="—")
        )
        body += _kv(
            "Flood risk",
            _safe_get(flood, "flood_risk_level", default="—"),
            color=PAL_AMBER,
        )
        body += _kv(
            "River discharge m³/s",
            _safe_get(flood, "current_discharge_m3s", default="—"),
        )
        st.markdown(_frame_open() + body + _frame_close(), unsafe_allow_html=True)

    # Column 3: Bio / Human / Geo
    with cols[2]:
        st.markdown(_section_header("Biodiversity", PAL_GREEN), unsafe_allow_html=True)
        body = _kv("Total observations", species_count)
        body += _kv(
            "iNaturalist",
            biodiv.get("inat_total", 0) if isinstance(biodiv, dict) else 0,
        )
        body += _kv(
            "GBIF records",
            biodiv.get("gbif_total", 0) if isinstance(biodiv, dict) else 0,
        )
        body += _kv(
            "Unique species (GBIF)",
            biodiv.get("gbif_unique_species", 0) if isinstance(biodiv, dict) else 0,
        )
        st.markdown(_frame_open() + body + _frame_close(), unsafe_allow_html=True)

        st.markdown(
            _section_header("Human / Demographic", PAL_GOLD), unsafe_allow_html=True
        )
        body = _kv("Population (3km)", _safe_get(pop, "population", default="—"))
        body += _kv("Density (km²)", _safe_get(pop, "density_km2", default="—"))
        body += _kv("Country", _safe_get(geopol, "country", "name", default="—"))
        body += _kv("Region", _safe_get(geopol, "admin1", default="—"))
        if geonames:
            body += _kv(
                "Nearest city", _safe_get(geonames, "nearest_city", "name", default="—")
            )
            body += _kv(
                "Population (city)",
                _safe_get(geonames, "nearest_city", "population", default="—"),
            )
            body += _kv(
                "Distance km",
                _safe_get(geonames, "nearest_city", "distance_km", default="—"),
            )
        st.markdown(_frame_open() + body + _frame_close(), unsafe_allow_html=True)

        st.markdown(
            _section_header("Marine (if coastal)", PAL_CYAN), unsafe_allow_html=True
        )
        if marine and marine.get("is_coastal"):
            body = _kv("Wave height m", marine.get("wave_height_m", "—"))
            body += _kv("Wave period s", marine.get("wave_period_s", "—"))
            body += _kv("Swell height m", marine.get("swell_height_m", "—"))
            body += _kv(
                "Marine risk", marine.get("marine_risk_level", "—"), color=PAL_GOLD
            )
            st.markdown(_frame_open() + body + _frame_close(), unsafe_allow_html=True)
        else:
            st.markdown(
                _frame_open()
                + "<em style='color:#5d6776'>inland location</em>"
                + _frame_close(),
                unsafe_allow_html=True,
            )


def _render_swot_and_recs(hub):
    swot = hub.get("swot", {}) or {}
    recs = hub.get("recommendations", []) or []

    if swot:
        st.markdown(_section_header("SWOT Synthesis", PAL_GOLD), unsafe_allow_html=True)
        cols = st.columns(4)
        groups = [
            ("Strengths", swot.get("strengths", []), PAL_GREEN),
            ("Weaknesses", swot.get("weaknesses", []), PAL_RED),
            ("Opportunities", swot.get("opportunities", []), PAL_CYAN),
            ("Threats", swot.get("threats", []), PAL_AMBER),
        ]
        for col, (title, items, color) in zip(cols, groups):
            with col:
                lines = "".join(
                    f'<li style="font-family:{PAL_MONO};font-size:0.7rem;'
                    f'color:{PAL_TEXT};margin-bottom:4px;line-height:1.45;">'
                    f"{_esc(it)[:140]}</li>"
                    for it in (items or [])[:6]
                )
                if not lines:
                    lines = (
                        f'<li style="font-family:{PAL_MONO};font-size:0.7rem;'
                        f'color:{PAL_TEXT_DIM};">—</li>'
                    )
                st.markdown(
                    f'<div style="background:{PAL_PANEL};border:1px solid {PAL_LINE};'
                    f"border-top:2px solid {color};padding:10px 12px;border-radius:3px;"
                    'min-height:170px;">'
                    f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{color};'
                    'text-transform:uppercase;letter-spacing:0.14em;margin-bottom:6px;">'
                    f"{title}</div>"
                    f'<ul style="margin:0;padding-left:14px;">{lines}</ul>'
                    "</div>",
                    unsafe_allow_html=True,
                )

    if recs:
        st.markdown(
            _section_header("Recommendations", PAL_GOLD, len(recs)),
            unsafe_allow_html=True,
        )
        for r in recs[:8]:
            st.markdown(
                f'<div style="background:{PAL_PANEL};border:1px solid {PAL_LINE};'
                f"border-left:2px solid {PAL_GOLD};padding:8px 12px;margin:4px 0;"
                f"border-radius:3px;font-family:{PAL_MONO};font-size:0.78rem;"
                f'color:{PAL_TEXT};">{_esc(r)}</div>',
                unsafe_allow_html=True,
            )


def _render_action_bar(hub):
    """Outbound dispatch buttons — cross-references other modules."""
    st.markdown(
        _section_header("Dispatch / Cross-Module Actions", PAL_AMBER),
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if st.button(
            "📡 Send to Browser-Use Agent", key="zd_send_brw", width='stretch'
        ):
            st.session_state["browser_use_payload"] = {
                "lat": hub.get("lat"),
                "lon": hub.get("lon"),
                "label": hub.get("overall_label"),
                "scores": hub.get("scores", {}),
                "summary": _build_text_summary(hub),
            }
            st.session_state["current_page"] = "browser_use_agent"
            st.rerun()
    with c2:
        if st.button(
            "🧠 Send to Local Multimodal AI",
            key="zd_send_local",
            width='stretch',
        ):
            st.session_state["local_ai_seed"] = {
                "lat": hub.get("lat"),
                "lon": hub.get("lon"),
                "summary": _build_text_summary(hub),
            }
            st.session_state["current_page"] = "tile_segmenter"
            st.rerun()
    with c3:
        if st.button(
            "🛰️ Open Tile Segmenter", key="zd_send_tiles", width='stretch'
        ):
            st.session_state["current_page"] = "tile_segmenter"
            st.rerun()
    with c4:
        if st.button(
            "🌐 Open Global Intel Chat", key="zd_send_chat", width='stretch'
        ):
            st.session_state["global_chat_seed"] = _build_text_summary(hub)
            st.session_state["current_page"] = "global_intel_chat"
            st.rerun()


def _build_text_summary(hub):
    """Plain-text summary used to seed AI agents."""
    lat = hub.get("lat")
    lon = hub.get("lon")
    label = hub.get("overall_label", "?")
    overall = hub.get("overall_score", 0)
    scores = hub.get("scores", {}) or {}
    raw = hub.get("raw_data", {}) or {}
    geopol = raw.get("geopolitical", {}) or {}
    weather = _summarize_weather(raw.get("weather", {}))
    soil = _summarize_soil(raw.get("soil", {}))
    elev = _summarize_elevation(raw.get("elevation", {}))

    lines = [
        f"Zone Dossier @ ({lat:.5f}, {lon:.5f})",
        f"Overall: {overall:.1f}/100 — {label}",
        f"Country: {_safe_get(geopol, 'country', 'name', default='—')}",
        f"Region: {_safe_get(geopol, 'admin1', default='—')}",
        "",
        "Domain scores:",
    ]
    for k, v in scores.items():
        try:
            lines.append(f"  - {k}: {float(v):.0f}")
        except Exception:
            pass
    lines += ["", "Weather (current):"]
    for k, v in weather.items():
        lines.append(f"  - {k}: {v}")
    lines += ["", "Soil:"]
    for k, v in soil.items():
        lines.append(f"  - {k}: {v}")
    lines += ["", "Elevation:"]
    for k, v in elev.items():
        lines.append(f"  - {k}: {v}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------
def render_zone_dossier_tab():
    """Single-page Palantir-style dossier driven by map clicks."""
    try:
        from src.foundry_context_bar import render_foundry_context_bar

        render_foundry_context_bar("Zone Dossier")
    except Exception:
        pass
    st.markdown(
        '<div class="pal-frame" style="margin-bottom:14px;">'
        f'<div style="font-family:{PAL_MONO};font-size:0.65rem;color:{PAL_TEXT_DIM};'
        'letter-spacing:0.18em;text-transform:uppercase;">'
        "TerraScout / Foundry-Style Module</div>"
        f'<div style="font-family:{PAL_MONO};font-size:1.15rem;color:{PAL_CYAN};'
        "letter-spacing:0.16em;text-transform:uppercase;font-weight:600;"
        'margin-top:2px;">Zone Dossier</div>'
        f'<div style="font-family:{PAL_MONO};font-size:0.72rem;color:{PAL_TEXT_MID};'
        'margin-top:4px;letter-spacing:0.04em;">'
        "Click anywhere on the world map to lock a target. The system aggregates "
        "scores, climate, terrain, soil, biodiversity, hazards, demographics, "
        "satellite, geopolitical and oceanographic data into a single dossier. "
        "Use dispatch actions to forward intelligence to AI agents."
        "</div></div>",
        unsafe_allow_html=True,
    )

    if not HAS_MAP:
        st.error(
            "folium / streamlit_folium required. `pip install folium streamlit-folium`"
        )
        return

    loc = get_location()
    if loc:
        cur_lat, cur_lon = loc["lat"], loc["lon"]
    else:
        cur_lat, cur_lon = 41.9028, 12.4964  # default Rome

    # Coordinate input row
    cc1, cc2, cc3, cc4 = st.columns([2, 2, 1.2, 1])
    with cc1:
        lat_in = st.number_input(
            "Lat", -90.0, 90.0, float(cur_lat), format="%.5f", key="zd_lat"
        )
    with cc2:
        lon_in = st.number_input(
            "Lon", -180.0, 180.0, float(cur_lon), format="%.5f", key="zd_lon"
        )
    with cc3:
        zoom = st.slider("Zoom", 2, 14, 4, key="zd_zoom")
    with cc4:
        manual = st.button(
            "LOCK", type="primary", width='stretch', key="zd_lock"
        )

    # If manual lock pressed, use input values
    if manual:
        set_location(lat_in, lon_in, source="zone_dossier_manual")
        loc = get_location()
        cur_lat, cur_lon = loc["lat"], loc["lon"]

    map_col, info_col = st.columns([2.4, 1])

    with map_col:
        m = _build_map(cur_lat, cur_lon, zoom=zoom)
        result = st_folium(
            m,
            height=460,
            width=None,
            key="zd_map",
            returned_objects=["last_clicked"],
        )
        clicked = result.get("last_clicked") if isinstance(result, dict) else None
        if clicked and isinstance(clicked, dict):
            click_lat = clicked.get("lat")
            click_lon = clicked.get("lng") or clicked.get("longitude")
            if click_lat is not None and click_lon is not None:
                # Only update if this is a NEW click (avoid reruns from same coord)
                last = st.session_state.get("_zd_last_click")
                if last != (click_lat, click_lon):
                    st.session_state["_zd_last_click"] = (click_lat, click_lon)
                    set_location(click_lat, click_lon, source="zone_dossier_click")
                    st.rerun()

    with info_col:
        loc = get_location()
        cur = loc if loc else {}
        addr = cur.get("address", {}) if cur else {}
        st.markdown(
            '<div class="pal-frame">'
            f'<div style="font-family:{PAL_MONO};font-size:0.65rem;'
            f'color:{PAL_TEXT_DIM};letter-spacing:0.16em;text-transform:uppercase;">'
            "Active Target</div>"
            + _kv("Lat", f"{cur.get('lat', cur_lat):.5f}")
            + _kv("Lon", f"{cur.get('lon', cur_lon):.5f}")
            + _kv(
                "City",
                addr.get("city") or addr.get("town") or addr.get("village") or "—",
            )
            + _kv("Country", addr.get("country", "—"))
            + _kv("Region", addr.get("state") or addr.get("region", "—"))
            + _kv("Source", cur.get("source", "—"))
            + "</div>",
            unsafe_allow_html=True,
        )

        if st.button("🔄 Refresh Dossier", key="zd_refresh", width='stretch'):
            from src.data_hub import invalidate_data_hub

            invalidate_data_hub()
            st.rerun()

        if st.button("📋 Export JSON", key="zd_export", width='stretch'):
            hub_preview = st.session_state.get("ts_data_hub")
            if hub_preview:
                # Trim raw_data to scalars to avoid huge payload
                trimmed = {
                    k: v
                    for k, v in hub_preview.items()
                    if k not in ("raw_data",) and not k.startswith("_")
                }
                trimmed["raw_data_summary"] = {
                    k: (len(v) if isinstance(v, (list, dict)) else "scalar")
                    for k, v in (hub_preview.get("raw_data") or {}).items()
                }
                st.download_button(
                    "Download dossier.json",
                    data=json.dumps(trimmed, default=str, indent=2),
                    file_name=f"dossier_{cur.get('lat', 0):.4f}_{cur.get('lon', 0):.4f}.json",
                    mime="application/json",
                    key="zd_dl_json",
                )

    # === Fetch & render dossier ===
    if not loc:
        st.info("Lock a target to generate dossier.")
        return

    with st.spinner("Aggregating intelligence sources…"):
        try:
            hub = get_hub_data(loc["lat"], loc["lon"])
        except Exception as e:
            logger.exception("Data hub fetch failed")
            st.error(f"Data fetch failed: {e}")
            return

    _render_overall(hub)
    _render_domain_scores(hub)
    _render_data_grid(hub)
    _render_swot_and_recs(hub)
    _render_action_bar(hub)

    # Raw expander for power users
    with st.expander("Raw aggregated payload (for debug)"):
        raw = hub.get("raw_data", {})
        st.json({k: type(v).__name__ for k, v in raw.items()}, expanded=False)
