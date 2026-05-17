"""
Animated Heatmap — temporal seismic activity playback.

Pulls historical earthquakes from the USGS catalog (free, keyless) over a
date window and animates them on a folium HeatMapWithTime so the user can
SEE swarm migration, aftershock decay, and fault activation through time.

USGS endpoint: https://earthquake.usgs.gov/fdsnws/event/1/query
"""

from __future__ import annotations

import datetime as _dt
import html as html_module
import logging
from datetime import timezone
from typing import Any, Dict, List, Tuple

import requests
import streamlit as st

logger = logging.getLogger(__name__)

try:
    import folium
    from folium.plugins import HeatMapWithTime, MarkerCluster
    from streamlit_folium import st_folium

    HAS_FOLIUM = True
except ImportError:
    folium = None  # type: ignore
    HeatMapWithTime = None  # type: ignore
    MarkerCluster = None  # type: ignore
    st_folium = None  # type: ignore
    HAS_FOLIUM = False

try:
    import plotly.graph_objects as go

    HAS_PLOTLY = True
except ImportError:
    go = None  # type: ignore
    HAS_PLOTLY = False

PAL_MONO = "'JetBrains Mono','Fira Code',Consolas,monospace"
PAL_PANEL = "#0d1118"
PAL_LINE = "rgba(220,230,245,0.08)"
PAL_CYAN = "#5ee0ff"
PAL_GOLD = "#ffb86b"
PAL_TEXT = "#e6ecf3"
PAL_TEXT_MID = "#9aa6b8"

USGS_BASE = "https://earthquake.usgs.gov/fdsnws/event/1/query"


@st.cache_data(ttl=900, show_spinner=False)
def fetch_quake_window(
    min_lat: float,
    max_lat: float,
    min_lon: float,
    max_lon: float,
    start_iso: str,
    end_iso: str,
    min_magnitude: float,
    limit: int = 5000,
) -> List[Dict[str, Any]]:
    """Fetch earthquakes in a bounding box and time window from USGS."""
    params = {
        "format": "geojson",
        "minlatitude": min_lat,
        "maxlatitude": max_lat,
        "minlongitude": min_lon,
        "maxlongitude": max_lon,
        "starttime": start_iso,
        "endtime": end_iso,
        "minmagnitude": min_magnitude,
        "limit": min(20000, max(10, int(limit))),
        "orderby": "time",
    }
    try:
        r = requests.get(USGS_BASE, params=params, timeout=15)
        if not r.ok:
            return []
        data = r.json() or {}
    except (requests.RequestException, ValueError) as exc:
        logger.warning("usgs fetch failed: %s", exc)
        return []

    out: List[Dict[str, Any]] = []
    features = data.get("features") or []
    for f in features:
        if not isinstance(f, dict):
            continue
        props = f.get("properties") or {}
        geom = f.get("geometry") or {}
        coords = geom.get("coordinates") or []
        if len(coords) < 2:
            continue
        out.append(
            {
                "lat": float(coords[1]),
                "lon": float(coords[0]),
                "depth_km": float(coords[2]) if len(coords) > 2 else 0.0,
                "mag": float(props.get("mag") or 0.0),
                "time_ms": int(props.get("time") or 0),
                "place": str(props.get("place") or ""),
                "url": str(props.get("url") or ""),
            }
        )
    return out


def _bucket_quakes(
    quakes: List[Dict[str, Any]],
    bucket_hours: int,
) -> Tuple[List[List[List[float]]], List[str]]:
    """
    Bucket events into time frames.

    Returns:
      - frames: list of frames, each is a list of [lat, lon, weight]
      - labels: ISO timestamp label for each frame
    """
    if not quakes:
        return [], []

    times = [q["time_ms"] for q in quakes if q["time_ms"]]
    if not times:
        return [], []

    t0 = min(times)
    t1 = max(times)
    bucket_ms = max(1, bucket_hours) * 3_600_000

    n_frames = max(1, (t1 - t0) // bucket_ms + 1)
    n_frames = int(min(n_frames, 240))  # safety cap for browser smoothness

    frames: List[List[List[float]]] = [[] for _ in range(n_frames)]
    for q in quakes:
        idx = int((q["time_ms"] - t0) // bucket_ms)
        idx = max(0, min(n_frames - 1, idx))
        weight = max(0.05, (q["mag"] or 0.0) / 8.0)
        frames[idx].append([q["lat"], q["lon"], float(weight)])

    labels = [
        _dt.datetime.fromtimestamp((t0 + i * bucket_ms) / 1000.0, tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%M"
        )
        for i in range(n_frames)
    ]
    return frames, labels


def _render_magnitude_histogram(quakes: List[Dict[str, Any]]) -> None:
    if not HAS_PLOTLY or not quakes:
        return
    mags = [q["mag"] for q in quakes if q["mag"] is not None]
    if not mags:
        return
    fig = go.Figure(
        data=[
            go.Histogram(
                x=mags,
                xbins=dict(start=0, end=10, size=0.25),
                marker=dict(color=PAL_CYAN, line=dict(color=PAL_LINE, width=1)),
            )
        ]
    )
    fig.update_layout(
        title=dict(text="Magnitude distribution", font=dict(family=PAL_MONO, color=PAL_GOLD)),
        height=280,
        margin=dict(l=20, r=20, t=40, b=30),
        paper_bgcolor=PAL_PANEL,
        plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    fig.update_xaxes(title="magnitude", gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig.update_yaxes(title="count", gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    st.plotly_chart(fig, width='stretch', key="hma_mag_hist")


def _render_depth_vs_mag(quakes: List[Dict[str, Any]]) -> None:
    if not HAS_PLOTLY or not quakes:
        return
    depths = [q["depth_km"] for q in quakes]
    mags = [q["mag"] for q in quakes]
    times = [_dt.datetime.fromtimestamp(q["time_ms"] / 1000.0, tz=timezone.utc) for q in quakes]
    fig = go.Figure(
        data=[
            go.Scatter(
                x=mags,
                y=depths,
                mode="markers",
                marker=dict(
                    size=[max(4, m * 2.5) for m in mags],
                    color=[t.timestamp() for t in times],
                    colorscale="Cividis",
                    showscale=True,
                    colorbar=dict(title="time", tickfont=dict(color=PAL_TEXT_MID)),
                    line=dict(color=PAL_LINE, width=0.5),
                ),
                hovertext=[q["place"] for q in quakes],
                hoverinfo="text+x+y",
            )
        ]
    )
    fig.update_layout(
        title=dict(text="Depth vs magnitude (color = time)", font=dict(family=PAL_MONO, color=PAL_GOLD)),
        height=320,
        margin=dict(l=20, r=20, t=40, b=30),
        paper_bgcolor=PAL_PANEL,
        plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    fig.update_xaxes(title="magnitude", gridcolor=PAL_LINE)
    fig.update_yaxes(title="depth (km)", autorange="reversed", gridcolor=PAL_LINE)
    st.plotly_chart(fig, width='stretch', key="hma_depth_mag")


def render_heatmap_animator_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "◈ ANIMATED SEISMIC HEATMAP</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "USGS catalog · time-bucketed playback · watch swarm migration & aftershock decay.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_FOLIUM:
        st.error("folium not available — `pip install folium streamlit-folium` to enable.")
        return

    today = _dt.date.today()
    default_start = today - _dt.timedelta(days=30)

    c1, c2 = st.columns(2)
    with c1:
        date_range = st.date_input(
            "Date range",
            value=(default_start, today),
            max_value=today,
            key="hma_dates",
        )
        min_mag = st.slider("Min magnitude", 0.0, 8.0, 4.5, 0.1, key="hma_minmag")
        bucket_hours = st.select_slider(
            "Frame size",
            options=[1, 3, 6, 12, 24, 48, 72, 168],
            value=24,
            format_func=lambda h: f"{h} h" if h < 24 else f"{h // 24} day",
            key="hma_bucket",
        )
    with c2:
        bbox_preset = st.selectbox(
            "Region preset",
            [
                "🌍 Global",
                "🇮🇹 Italy & Adriatic",
                "🇯🇵 Japan archipelago",
                "🇺🇸 California / Nevada",
                "🇨🇱 Chile subduction zone",
                "🇮🇸 Iceland rift",
                "🇮🇩 Indonesia arc",
                "🇹🇷 Anatolian fault",
                "📐 Custom bbox",
            ],
            key="hma_preset",
        )
        bbox_map = {
            "🌍 Global": (-60.0, 75.0, -180.0, 180.0),
            "🇮🇹 Italy & Adriatic": (35.0, 47.5, 6.0, 19.5),
            "🇯🇵 Japan archipelago": (24.0, 46.0, 122.0, 146.0),
            "🇺🇸 California / Nevada": (32.0, 42.5, -125.0, -114.0),
            "🇨🇱 Chile subduction zone": (-56.0, -17.0, -76.0, -66.0),
            "🇮🇸 Iceland rift": (62.5, 67.5, -25.0, -13.0),
            "🇮🇩 Indonesia arc": (-11.0, 7.0, 94.0, 142.0),
            "🇹🇷 Anatolian fault": (35.0, 43.0, 26.0, 45.0),
        }
        if bbox_preset == "📐 Custom bbox":
            min_lat = st.number_input("min lat", -90.0, 90.0, 35.0, 0.5, key="hma_min_lat")
            max_lat = st.number_input("max lat", -90.0, 90.0, 47.5, 0.5, key="hma_max_lat")
            min_lon = st.number_input("min lon", -180.0, 180.0, 6.0, 0.5, key="hma_min_lon")
            max_lon = st.number_input("max lon", -180.0, 180.0, 19.5, 0.5, key="hma_max_lon")
        else:
            min_lat, max_lat, min_lon, max_lon = bbox_map[bbox_preset]

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date, end_date = default_start, today

    if not st.button("Fetch & animate", key="hma_run", type="primary"):
        st.info("Pick range/region/threshold then click **Fetch & animate**.")
        return

    start_iso = _dt.datetime.combine(start_date, _dt.time.min).isoformat()
    end_iso = _dt.datetime.combine(end_date, _dt.time.max).isoformat()

    with st.spinner("Querying USGS earthquake catalog…"):
        quakes = fetch_quake_window(
            min_lat=min_lat,
            max_lat=max_lat,
            min_lon=min_lon,
            max_lon=max_lon,
            start_iso=start_iso,
            end_iso=end_iso,
            min_magnitude=float(min_mag),
        )

    if not quakes:
        st.warning(
            "No events match those filters — try widening the date range, lowering the magnitude, "
            "or picking a more active region."
        )
        return

    # KPIs
    n = len(quakes)
    max_mag = max(q["mag"] for q in quakes)
    mean_depth = sum(q["depth_km"] for q in quakes) / max(1, n)
    span_days = max(1, (end_date - start_date).days)
    rate = n / span_days

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Events", f"{n:,}")
    k2.metric("Max magnitude", f"M{max_mag:.1f}")
    k3.metric("Mean depth", f"{mean_depth:.1f} km")
    k4.metric("Rate", f"{rate:.1f}/day")

    frames, labels = _bucket_quakes(quakes, int(bucket_hours))
    if not frames:
        st.warning("Could not build animation frames — falling back to static map.")
    cx = (min_lat + max_lat) / 2.0
    cy = (min_lon + max_lon) / 2.0

    m = folium.Map(
        location=[cx, cy],
        zoom_start=4 if (max_lat - min_lat) > 20 else 6,
        tiles="CartoDB dark_matter",
        control_scale=True,
    )

    if frames:
        HeatMapWithTime(
            frames,
            index=labels,
            radius=18,
            auto_play=True,
            max_opacity=0.85,
            min_opacity=0.05,
            use_local_extrema=False,
            gradient={"0.0": "#1f3b6e", "0.4": "#3aa9d9", "0.7": "#ffb86b", "1.0": "#ff4d4d"},
        ).add_to(m)

    # Optional marker overlay for top-N strongest
    top = sorted(quakes, key=lambda q: q["mag"], reverse=True)[:25]
    cluster = MarkerCluster(name="Top 25 strongest").add_to(m)
    for q in top:
        ts = _dt.datetime.fromtimestamp(q["time_ms"] / 1000.0, tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%M UTC"
        )
        place = html_module.escape(q["place"][:120])
        url = html_module.escape(q["url"])
        popup = (
            f"<div style='font-family:{PAL_MONO};font-size:11px;'>"
            f"<b>M{q['mag']:.1f}</b> · depth {q['depth_km']:.0f} km<br>"
            f"{place}<br>{ts}<br>"
            f"<a href='{url}' target='_blank'>USGS event page</a></div>"
        )
        folium.CircleMarker(
            location=[q["lat"], q["lon"]],
            radius=max(3, q["mag"] * 1.6),
            color="#ff6f6f",
            fill=True,
            fill_color="#ff6f6f",
            fill_opacity=0.55,
            weight=1,
            popup=folium.Popup(popup, max_width=300),
        ).add_to(cluster)

    folium.LayerControl(collapsed=True).add_to(m)
    st_folium(m, width='stretch', height=560, key="hma_folium")

    # Charts
    col_l, col_r = st.columns(2)
    with col_l:
        _render_magnitude_histogram(quakes)
    with col_r:
        _render_depth_vs_mag(quakes)

    # Provenance
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        "Source · USGS FDSNWS event catalog · "
        f"{html_module.escape(start_date.isoformat())} → {html_module.escape(end_date.isoformat())} · "
        f"M≥{min_mag:.1f} · {n:,} events · {len(frames)} frames @ {bucket_hours} h</div>",
        unsafe_allow_html=True,
    )
