"""
Aurora Density 3D — volumetric event density map.

Aggregates events from any of three free public catalogs (USGS earthquakes,
NASA EONET disasters, GDELT global events) into a 3D voxel grid:
  - X axis: longitude
  - Y axis: latitude
  - Z axis: time (binned into evenly spaced slices)

Renders an aurora-style 3D volume + isosurface where colour = event count.
Lets the user SEE pulses of activity migrating through space and time.
"""

from __future__ import annotations

import datetime as _dt
import html as html_module
import logging
from datetime import timezone
from typing import Any, Dict, List, Tuple

import numpy as np
import requests
import streamlit as st

logger = logging.getLogger(__name__)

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
PAL_GREEN = "#4ade80"
PAL_TEXT = "#e6ecf3"
PAL_TEXT_MID = "#9aa6b8"

USGS = "https://earthquake.usgs.gov/fdsnws/event/1/query"
EONET = "https://eonet.gsfc.nasa.gov/api/v3/events"


@st.cache_data(ttl=900, show_spinner=False)
def fetch_usgs_events(
    min_lat: float, max_lat: float, min_lon: float, max_lon: float,
    start_iso: str, end_iso: str, min_mag: float,
) -> List[Dict[str, Any]]:
    try:
        r = requests.get(
            USGS,
            params={
                "format": "geojson",
                "minlatitude": min_lat, "maxlatitude": max_lat,
                "minlongitude": min_lon, "maxlongitude": max_lon,
                "starttime": start_iso, "endtime": end_iso,
                "minmagnitude": min_mag, "limit": 20000,
                "orderby": "time",
            },
            timeout=15,
        )
        if not r.ok:
            return []
        feats = (r.json() or {}).get("features", []) or []
    except (requests.RequestException, ValueError) as exc:
        logger.warning("usgs fetch failed: %s", exc)
        return []
    out = []
    for f in feats:
        if not isinstance(f, dict):
            continue
        coords = (f.get("geometry") or {}).get("coordinates") or []
        props = f.get("properties") or {}
        if len(coords) < 2:
            continue
        out.append(
            {
                "lat": float(coords[1]),
                "lon": float(coords[0]),
                "time_ms": int(props.get("time") or 0),
                "weight": max(0.1, float(props.get("mag") or 0.0)),
                "label": f"M{props.get('mag', 0):.1f} {props.get('place', '')[:60]}",
            }
        )
    return out


@st.cache_data(ttl=900, show_spinner=False)
def fetch_eonet_events(days: int = 365) -> List[Dict[str, Any]]:
    try:
        r = requests.get(
            EONET,
            params={"days": days, "status": "all", "limit": 5000},
            timeout=15,
        )
        if not r.ok:
            return []
        events = (r.json() or {}).get("events", []) or []
    except (requests.RequestException, ValueError) as exc:
        logger.warning("eonet fetch failed: %s", exc)
        return []
    out = []
    for ev in events:
        geos = ev.get("geometry") or []
        for geo in geos:
            coords = geo.get("coordinates") or []
            if not isinstance(coords, list) or len(coords) < 2:
                continue
            try:
                lon, lat = float(coords[0]), float(coords[1])
            except (TypeError, ValueError):
                continue
            date_str = geo.get("date") or ""
            try:
                dt = _dt.datetime.fromisoformat(date_str.replace("Z", "+00:00"))
                ts_ms = int(dt.timestamp() * 1000)
            except (ValueError, TypeError):
                continue
            cats = ev.get("categories") or [{}]
            cat_title = (cats[0] or {}).get("title", "Event") if cats else "Event"
            out.append(
                {
                    "lat": lat,
                    "lon": lon,
                    "time_ms": ts_ms,
                    "weight": 1.0,
                    "label": f"{cat_title}: {ev.get('title', '')[:60]}",
                }
            )
    return out


def _voxelize(
    events: List[Dict[str, Any]],
    bbox: Tuple[float, float, float, float],
    nx: int, ny: int, nt: int,
) -> Tuple[np.ndarray, List[float], List[float], List[_dt.datetime]]:
    """
    Bin events into a (nt, ny, nx) voxel grid.

    Returns: (counts_3d, lon_centers, lat_centers, time_centers)
    """
    min_lat, max_lat, min_lon, max_lon = bbox
    if not events:
        return np.zeros((nt, ny, nx)), [], [], []

    times = [e["time_ms"] for e in events if e.get("time_ms")]
    t0, t1 = min(times), max(times)
    if t1 == t0:
        t1 = t0 + 1
    tbin = (t1 - t0) / nt

    lat_step = (max_lat - min_lat) / max(1, ny)
    lon_step = (max_lon - min_lon) / max(1, nx)

    counts = np.zeros((nt, ny, nx), dtype=float)
    for e in events:
        la, lo = e["lat"], e["lon"]
        if not (min_lat <= la <= max_lat and min_lon <= lo <= max_lon):
            continue
        iy = int(min(ny - 1, max(0, (la - min_lat) // max(1e-9, lat_step))))
        ix = int(min(nx - 1, max(0, (lo - min_lon) // max(1e-9, lon_step))))
        it = int(min(nt - 1, max(0, (e["time_ms"] - t0) // max(1, tbin))))
        counts[it, iy, ix] += float(e.get("weight", 1.0))

    lat_centers = [min_lat + (i + 0.5) * lat_step for i in range(ny)]
    lon_centers = [min_lon + (i + 0.5) * lon_step for i in range(nx)]
    time_centers = [
        _dt.datetime.fromtimestamp((t0 + (i + 0.5) * tbin) / 1000.0, tz=timezone.utc)
        for i in range(nt)
    ]
    return counts, lon_centers, lat_centers, time_centers


def render_aurora_density_3d_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "✦ AURORA DENSITY 3D</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "Volumetric event density · X=lon, Y=lat, Z=time · isosurface + volume rendering.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly required.")
        return

    today = _dt.date.today()
    default_start = today - _dt.timedelta(days=180)

    c1, c2, c3 = st.columns(3)
    with c1:
        source = st.selectbox(
            "Event source",
            ["USGS earthquakes", "NASA EONET disasters"],
            key="ad3_src",
        )
        date_range = st.date_input(
            "Date range",
            value=(default_start, today),
            max_value=today,
            key="ad3_dates",
        )
    with c2:
        bbox_preset = st.selectbox(
            "Region",
            [
                "🌍 Global",
                "🇮🇹 Italy & Adriatic",
                "🇯🇵 Japan archipelago",
                "🇺🇸 California / Nevada",
                "🇨🇱 Chile zone",
                "🌏 Pacific Ring of Fire",
                "📐 Custom",
            ],
            key="ad3_preset",
        )
        bmap = {
            "🌍 Global": (-60.0, 75.0, -180.0, 180.0),
            "🇮🇹 Italy & Adriatic": (35.0, 47.5, 6.0, 19.5),
            "🇯🇵 Japan archipelago": (24.0, 46.0, 122.0, 146.0),
            "🇺🇸 California / Nevada": (32.0, 42.5, -125.0, -114.0),
            "🇨🇱 Chile zone": (-56.0, -17.0, -76.0, -66.0),
            "🌏 Pacific Ring of Fire": (-50.0, 65.0, 100.0, -70.0),
        }
        if bbox_preset == "📐 Custom":
            min_lat = st.number_input("min lat", -90.0, 90.0, 30.0, 0.5, key="ad3_min_lat")
            max_lat = st.number_input("max lat", -90.0, 90.0, 50.0, 0.5, key="ad3_max_lat")
            min_lon = st.number_input("min lon", -180.0, 180.0, -10.0, 0.5, key="ad3_min_lon")
            max_lon = st.number_input("max lon", -180.0, 180.0, 30.0, 0.5, key="ad3_max_lon")
        elif bbox_preset == "🌏 Pacific Ring of Fire":
            # Wraps the dateline — clamp to a single hemisphere to keep math sane
            min_lat, max_lat, min_lon, max_lon = -50.0, 65.0, 100.0, 180.0
        else:
            min_lat, max_lat, min_lon, max_lon = bmap[bbox_preset]
    with c3:
        nx = st.slider("Lon bins", 8, 40, 18, 2, key="ad3_nx")
        ny = st.slider("Lat bins", 8, 40, 14, 2, key="ad3_ny")
        nt = st.slider("Time bins", 6, 36, 18, 2, key="ad3_nt")
        min_mag = st.slider("Min magnitude (USGS)", 0.0, 8.0, 4.0, 0.1, key="ad3_mag")
        render_mode = st.selectbox(
            "Render mode",
            ["Volume", "Isosurface", "Both"],
            key="ad3_mode",
        )

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date, end_date = default_start, today

    if not st.button("Build aurora", key="ad3_run", type="primary"):
        st.info("Pick source/region/range/bins then click **Build aurora**.")
        return

    start_iso = _dt.datetime.combine(start_date, _dt.time.min).isoformat()
    end_iso = _dt.datetime.combine(end_date, _dt.time.max).isoformat()

    with st.spinner(f"Fetching {source}…"):
        if source == "USGS earthquakes":
            events = fetch_usgs_events(
                min_lat, max_lat, min_lon, max_lon, start_iso, end_iso, float(min_mag)
            )
        else:
            days = max(1, (end_date - start_date).days)
            events = [
                e for e in fetch_eonet_events(days)
                if min_lat <= e["lat"] <= max_lat
                and min_lon <= e["lon"] <= max_lon
            ]

    if not events:
        st.warning("No events match. Try widening date range, lowering threshold, or different region.")
        return

    counts, lon_c, lat_c, t_c = _voxelize(
        events, (min_lat, max_lat, min_lon, max_lon), nx, ny, nt
    )

    # KPIs
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Events", f"{len(events):,}")
    k2.metric("Voxels", f"{nt}×{ny}×{nx}")
    k3.metric("Peak voxel", f"{counts.max():.1f}")
    k4.metric("Active voxels", f"{int((counts > 0).sum()):,} / {counts.size:,}")

    # Build coordinate meshgrids for plotly Volume
    # plotly Volume expects flat x, y, z, value arrays
    XX, YY, ZZ = np.meshgrid(lon_c, lat_c, list(range(nt)), indexing="xy")
    # rearrange counts to match meshgrid orientation
    # counts is (nt, ny, nx); we want flatten to match XX which is (ny, nx, nt)
    vals = np.transpose(counts, (1, 2, 0))  # (ny, nx, nt)

    fig = go.Figure()
    if render_mode in ("Volume", "Both"):
        fig.add_trace(
            go.Volume(
                x=XX.flatten(),
                y=YY.flatten(),
                z=ZZ.flatten(),
                value=vals.flatten(),
                isomin=max(0.5, float(counts.max()) * 0.1),
                isomax=float(counts.max()),
                opacity=0.18,
                surface_count=14,
                colorscale=[
                    [0.0, "#06080d"],
                    [0.15, "#1f3b6e"],
                    [0.4, "#3aa9d9"],
                    [0.65, "#5ee0ff"],
                    [0.85, "#ffb86b"],
                    [1.0, "#ff6f6f"],
                ],
                showscale=True,
                colorbar=dict(title="density", tickfont=dict(color=PAL_TEXT_MID)),
            )
        )
    if render_mode in ("Isosurface", "Both"):
        fig.add_trace(
            go.Isosurface(
                x=XX.flatten(),
                y=YY.flatten(),
                z=ZZ.flatten(),
                value=vals.flatten(),
                isomin=max(1.0, float(counts.max()) * 0.3),
                isomax=float(counts.max()),
                surface_count=4,
                opacity=0.55,
                colorscale="Viridis",
                showscale=False,
                caps=dict(x_show=False, y_show=False, z_show=False),
            )
        )

    fig.update_layout(
        height=680,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL,
        plot_bgcolor=PAL_PANEL,
        scene=dict(
            xaxis=dict(title="lon", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(title="lat", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(title="time bin", color=PAL_CYAN, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            aspectratio=dict(x=1, y=1, z=0.7),
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.0)),
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig, width='stretch', key="ad3_volume")

    # Time-series of total events per bin
    bin_totals = counts.sum(axis=(1, 2))
    fig2 = go.Figure(
        data=[
            go.Scatter(
                x=t_c,
                y=bin_totals,
                mode="lines+markers",
                fill="tozeroy",
                marker=dict(size=6, color=PAL_GOLD),
                line=dict(color=PAL_CYAN, width=2),
                fillcolor="rgba(94,224,255,0.18)",
            )
        ]
    )
    fig2.update_layout(
        title=dict(text="Activity over time (Σ density per bin)", font=dict(family=PAL_MONO, color=PAL_GOLD)),
        height=300,
        margin=dict(l=20, r=20, t=40, b=30),
        paper_bgcolor=PAL_PANEL,
        plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    fig2.update_xaxes(title="time", gridcolor=PAL_LINE)
    fig2.update_yaxes(title="density", gridcolor=PAL_LINE)
    st.plotly_chart(fig2, width='stretch', key="ad3_timeline")

    # Provenance
    safe_src = html_module.escape(source)
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · {safe_src} · {len(events):,} events · "
        f"{html_module.escape(start_date.isoformat())} → {html_module.escape(end_date.isoformat())} · "
        f"voxel grid {nt}×{ny}×{nx}</div>",
        unsafe_allow_html=True,
    )


__all__ = ["render_aurora_density_3d_tab", "fetch_usgs_events", "fetch_eonet_events"]
