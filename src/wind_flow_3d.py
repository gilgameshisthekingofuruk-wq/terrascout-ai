"""
Wind Flow 3D — animated atmospheric vector field visualization.

Pulls hourly wind components (u10, v10) at multiple pressure levels from
Open-Meteo (free, keyless), then renders an animated 3D vector cone field
showing direction + speed at each point. Color encodes wind speed.

Free public API: https://api.open-meteo.com/v1/forecast
"""

from __future__ import annotations

import datetime as _dt
import html as html_module
import logging
import math
from typing import Dict, Tuple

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
PAL_TEXT = "#e6ecf3"
PAL_TEXT_MID = "#9aa6b8"

OPEN_METEO = "https://api.open-meteo.com/v1/forecast"

# Pressure levels → approximate altitude (m)
PRESSURE_TO_ALT = {
    1000: 110,
    925: 766,
    850: 1457,
    700: 3013,
    500: 5574,
    300: 9164,
}


@st.cache_data(ttl=900, show_spinner=False)
def fetch_wind_field(
    lats: Tuple[float, ...],
    lons: Tuple[float, ...],
    pressures: Tuple[int, ...],
) -> Dict[Tuple[float, float, int], Dict[str, float]]:
    """
    Fetch wind u/v components at each (lat, lon, pressure) point.

    Returns dict keyed by (lat, lon, pressure) → {u, v, speed, dir_deg}.
    """
    out: Dict[Tuple[float, float, int], Dict[str, float]] = {}
    hourly_vars = []
    for p in pressures:
        hourly_vars.append(f"wind_speed_{p}hPa")
        hourly_vars.append(f"wind_direction_{p}hPa")

    for la in lats:
        for lo in lons:
            try:
                r = requests.get(
                    OPEN_METEO,
                    params={
                        "latitude": la,
                        "longitude": lo,
                        "hourly": ",".join(hourly_vars),
                        "forecast_days": 1,
                    },
                    timeout=10,
                )
                if not r.ok:
                    continue
                data = r.json() or {}
            except (requests.RequestException, ValueError) as exc:
                logger.warning("open-meteo wind fetch failed: %s", exc)
                continue

            hourly = data.get("hourly") or {}
            # Take the first hour
            for p in pressures:
                speed_arr = hourly.get(f"wind_speed_{p}hPa") or []
                dir_arr = hourly.get(f"wind_direction_{p}hPa") or []
                if not speed_arr or not dir_arr:
                    continue
                spd = float(speed_arr[0] or 0.0)
                dir_deg = float(dir_arr[0] or 0.0)
                # u/v from meteorological convention: dir_deg is FROM direction
                # Convert to vector (toward direction)
                rad = math.radians((dir_deg + 180) % 360)
                u = spd * math.sin(rad)
                v = spd * math.cos(rad)
                out[(float(la), float(lo), int(p))] = {
                    "u": u,
                    "v": v,
                    "speed": spd,
                    "dir_deg": dir_deg,
                }
    return out


def _wind_speed_color(spd_kmh: float) -> str:
    """Beaufort-style color ramp for wind speed in km/h."""
    if spd_kmh < 5:
        return "#1f3b6e"  # calm — deep blue
    if spd_kmh < 12:
        return "#3aa9d9"  # light breeze
    if spd_kmh < 28:
        return "#5ee0ff"  # moderate
    if spd_kmh < 50:
        return "#ffb86b"  # strong
    if spd_kmh < 75:
        return "#ff6f6f"  # gale
    return "#aa55ff"  # storm / hurricane


def render_wind_flow_3d_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "≋ WIND FLOW 3D</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "Open-Meteo · vector field at 6 pressure levels (1000–300 hPa) · "
        "directional cones colour-coded by speed.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly required — `pip install plotly>=6.0`.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        center_lat = st.number_input(
            "Center latitude", -60.0, 75.0, 41.9, 0.5, format="%.2f", key="wf3_lat"
        )
        center_lon = st.number_input(
            "Center longitude", -180.0, 180.0, 12.5, 0.5, format="%.2f", key="wf3_lon"
        )
    with c2:
        half_span = st.slider("Half-span (°)", 0.5, 10.0, 3.0, 0.5, key="wf3_span")
        grid_n = st.select_slider(
            "Grid resolution", options=[3, 4, 5, 6, 7], value=4, key="wf3_grid"
        )
    with c3:
        levels_choice = st.multiselect(
            "Pressure levels (hPa)",
            list(PRESSURE_TO_ALT.keys()),
            default=[1000, 850, 500, 300],
            key="wf3_levels",
        )
        cone_size = st.slider("Cone scale", 0.05, 1.0, 0.25, 0.05, key="wf3_size")

    if not st.button("Fetch & render wind field", key="wf3_run", type="primary"):
        st.info("Pick area + levels then click **Fetch & render wind field**.")
        return

    if not levels_choice:
        st.warning("Select at least one pressure level.")
        return

    lats = tuple(
        round(float(v), 4)
        for v in np.linspace(center_lat - half_span, center_lat + half_span, grid_n)
    )
    lons = tuple(
        round(float(v), 4)
        for v in np.linspace(center_lon - half_span, center_lon + half_span, grid_n)
    )
    pressures = tuple(sorted(levels_choice))

    n_points = grid_n * grid_n
    with st.spinner(f"Querying Open-Meteo for {n_points} grid points × {len(pressures)} levels…"):
        field = fetch_wind_field(lats, lons, pressures)

    if not field:
        st.error("Open-Meteo returned no usable data — try a smaller area or different region.")
        return

    # Build cone arrays
    xs, ys, zs, us, vs, ws, speeds = [], [], [], [], [], [], []
    for (la, lo, p), v in field.items():
        xs.append(lo)
        ys.append(la)
        zs.append(PRESSURE_TO_ALT.get(p, 0))
        us.append(v["u"])
        vs.append(v["v"])
        ws.append(0.0)  # vertical component not provided
        speeds.append(v["speed"])

    fig = go.Figure(
        data=[
            go.Cone(
                x=xs, y=ys, z=zs,
                u=us, v=vs, w=ws,
                colorscale=[
                    [0.0, "#1f3b6e"],
                    [0.2, "#3aa9d9"],
                    [0.4, "#5ee0ff"],
                    [0.6, "#ffb86b"],
                    [0.8, "#ff6f6f"],
                    [1.0, "#aa55ff"],
                ],
                sizemode="absolute",
                sizeref=cone_size,
                showscale=True,
                colorbar=dict(title="km/h", tickfont=dict(color=PAL_TEXT_MID)),
                anchor="tail",
                hovertemplate=(
                    "lat %{y:.2f} · lon %{x:.2f}<br>"
                    "alt %{z:,.0f} m<br>"
                    "speed %{norm:.1f} km/h<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        height=620,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL,
        plot_bgcolor=PAL_PANEL,
        scene=dict(
            xaxis=dict(title="lon", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(title="lat", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(title="altitude (m)", color=PAL_CYAN, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            aspectratio=dict(x=1, y=1, z=0.7),
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.1)),
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig, width='stretch', key="wf3_cones")

    # KPIs
    all_speeds = [v["speed"] for v in field.values()]
    if all_speeds:
        max_spd = max(all_speeds)
        mean_spd = sum(all_speeds) / len(all_speeds)
        # Vector mean direction
        u_sum = sum(v["u"] for v in field.values())
        v_sum = sum(v["v"] for v in field.values())
        mean_dir = (math.degrees(math.atan2(u_sum, v_sum)) + 360) % 360
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Samples", f"{len(field):,}")
        k2.metric("Max speed", f"{max_spd:.1f} km/h")
        k3.metric("Mean speed", f"{mean_spd:.1f} km/h")
        k4.metric("Vector mean dir", f"{mean_dir:.0f}°")

    # Vertical profile chart: speed vs pressure level
    profile = {p: [] for p in pressures}
    for (la, lo, p), v in field.items():
        profile[p].append(v["speed"])
    avg_by_p = [sum(profile[p]) / max(1, len(profile[p])) for p in pressures]
    alts = [PRESSURE_TO_ALT.get(p, 0) for p in pressures]
    fig2 = go.Figure(
        data=[
            go.Scatter(
                x=avg_by_p,
                y=alts,
                mode="lines+markers",
                marker=dict(size=10, color=PAL_GOLD, line=dict(color=PAL_LINE, width=1)),
                line=dict(color=PAL_CYAN, width=2),
                hovertemplate="alt %{y:,.0f} m · speed %{x:.1f} km/h<extra></extra>",
            )
        ]
    )
    fig2.update_layout(
        title=dict(text="Mean wind speed vs altitude", font=dict(family=PAL_MONO, color=PAL_GOLD)),
        height=320,
        margin=dict(l=20, r=20, t=40, b=30),
        paper_bgcolor=PAL_PANEL,
        plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    fig2.update_xaxes(title="km/h", gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig2.update_yaxes(title="altitude (m)", gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    st.plotly_chart(fig2, width='stretch', key="wf3_profile")

    # Provenance
    safe_lat = html_module.escape(f"{center_lat:.2f}")
    safe_lon = html_module.escape(f"{center_lon:.2f}")
    pressures_str = html_module.escape(", ".join(str(p) for p in pressures))
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · Open-Meteo forecast · {grid_n}×{grid_n} grid · "
        f"levels {pressures_str} hPa · centre {safe_lat}, {safe_lon} · "
        f"fetched {_dt.datetime.now().strftime('%H:%M')}</div>",
        unsafe_allow_html=True,
    )


__all__ = ["render_wind_flow_3d_tab", "fetch_wind_field"]
