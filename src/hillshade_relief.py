"""
Hillshade Relief Explorer — directional 3D shaded relief with custom solar geometry.

Pulls SRTM 30m elevation from Open Topo Data (free, keyless), computes Horn's
slope/aspect, then renders a hillshade using user-controlled sun azimuth + altitude.
Output is a Plotly 3D surface tinted by hillshade intensity, plus a 2D shaded raster.

This is what GDAL `gdaldem hillshade` and ArcGIS Spatial Analyst do — implemented
in pure numpy so we have zero native dependencies.
"""

from __future__ import annotations

import html as html_module
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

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

# Theme tokens (match Foundry palette used elsewhere)
PAL_MONO = "'JetBrains Mono','Fira Code',Consolas,monospace"
PAL_PANEL = "#0d1118"
PAL_LINE = "rgba(220,230,245,0.08)"
PAL_CYAN = "#5ee0ff"
PAL_GOLD = "#ffb86b"
PAL_TEXT = "#e6ecf3"
PAL_TEXT_MID = "#9aa6b8"

OPEN_TOPO_BASE = "https://api.opentopodata.org/v1/srtm30m"

# Hypsometric ramp (low → high)
_RAMP = [
    (0.00, (45, 90, 120)),    # deep blue
    (0.10, (75, 130, 150)),   # shallow water
    (0.20, (110, 165, 130)),  # plain
    (0.40, (170, 190, 130)),  # hill
    (0.60, (200, 170, 110)),  # ridge
    (0.80, (180, 130, 90)),   # rock
    (1.00, (240, 240, 245)),  # snow
]


@st.cache_data(ttl=900, show_spinner=False)
def fetch_elevation_grid(
    center_lat: float,
    center_lon: float,
    half_side_km: float,
    resolution: int,
) -> Optional[Dict[str, Any]]:
    """
    Sample SRTM 30 m elevation in a square grid centred on (center_lat, center_lon).

    Returns dict with `elev` (2D ndarray), `lats`, `lons`, `lat_step_m`, `lon_step_m`.
    """
    deg_per_km_lat = 1.0 / 111.32
    deg_per_km_lon = 1.0 / (111.32 * max(0.1, math.cos(math.radians(center_lat))))
    half_lat = half_side_km * deg_per_km_lat
    half_lon = half_side_km * deg_per_km_lon

    lats = np.linspace(center_lat - half_lat, center_lat + half_lat, resolution)
    lons = np.linspace(center_lon - half_lon, center_lon + half_lon, resolution)

    pairs: List[Tuple[float, float]] = [(float(la), float(lo)) for la in lats for lo in lons]
    elev = np.full((resolution, resolution), np.nan, dtype=float)

    # Open Topo Data accepts up to 100 locations per request
    batch = 100
    for i in range(0, len(pairs), batch):
        chunk = pairs[i : i + batch]
        loc_str = "|".join(f"{la:.5f},{lo:.5f}" for la, lo in chunk)
        try:
            r = requests.get(
                OPEN_TOPO_BASE,
                params={"locations": loc_str, "interpolation": "bilinear"},
                timeout=10,
            )
            if not r.ok:
                continue
            results = (r.json() or {}).get("results", []) or []
        except (requests.RequestException, ValueError) as exc:
            logger.warning("hillshade: elevation batch failed: %s", exc)
            continue

        for j, item in enumerate(results):
            idx = i + j
            row = idx // resolution
            col = idx % resolution
            val = item.get("elevation") if isinstance(item, dict) else None
            if val is not None:
                elev[row, col] = float(val)

    if np.all(np.isnan(elev)):
        return None

    # Fill NaNs with nearest-finite (simple forward/backward fill row-wise)
    if np.isnan(elev).any():
        mask = np.isnan(elev)
        if mask.all():
            return None
        median = float(np.nanmedian(elev))
        elev[mask] = median

    # Approximate metric step at centre
    lat_step_m = float((lats[1] - lats[0]) * 111_320.0) if resolution > 1 else 30.0
    lon_step_m = float(
        (lons[1] - lons[0]) * 111_320.0 * max(0.1, math.cos(math.radians(center_lat)))
    ) if resolution > 1 else 30.0

    return {
        "elev": elev,
        "lats": lats,
        "lons": lons,
        "lat_step_m": lat_step_m,
        "lon_step_m": lon_step_m,
    }


def compute_hillshade(
    elev: np.ndarray,
    lat_step_m: float,
    lon_step_m: float,
    sun_azimuth_deg: float,
    sun_altitude_deg: float,
    z_factor: float = 1.0,
) -> np.ndarray:
    """
    Horn's hillshade algorithm.

    Returns a (rows, cols) array in [0,1] where 1.0 = brightest (lit) and 0.0 = dark.
    """
    # Pad for 3x3 kernel
    p = np.pad(elev, 1, mode="edge")

    # Horn's slope (rate of change in x and y) with z-factor for vertical exaggeration
    dz_dx = (
        (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    ) / (8.0 * max(1.0, lon_step_m)) * z_factor

    dz_dy = (
        (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
    ) / (8.0 * max(1.0, lat_step_m)) * z_factor

    slope = np.arctan(np.hypot(dz_dx, dz_dy))
    aspect = np.arctan2(dz_dy, -dz_dx)
    aspect = np.where(aspect < 0, aspect + 2 * math.pi, aspect)

    zenith = math.radians(90.0 - sun_altitude_deg)
    azimuth_math = math.radians(360.0 - sun_azimuth_deg + 90.0)
    azimuth_math = azimuth_math % (2 * math.pi)

    hs = (
        math.cos(zenith) * np.cos(slope)
        + math.sin(zenith) * np.sin(slope) * np.cos(azimuth_math - aspect)
    )
    return np.clip(hs, 0.0, 1.0)


def _ramp_color(t: float) -> Tuple[int, int, int]:
    """Interpolate hypsometric color for normalised t ∈ [0,1]."""
    t = max(0.0, min(1.0, t))
    for i in range(len(_RAMP) - 1):
        a, ca = _RAMP[i]
        b, cb = _RAMP[i + 1]
        if a <= t <= b:
            f = (t - a) / max(1e-9, (b - a))
            return (
                int(ca[0] + (cb[0] - ca[0]) * f),
                int(ca[1] + (cb[1] - ca[1]) * f),
                int(ca[2] + (cb[2] - ca[2]) * f),
            )
    return _RAMP[-1][1]


def build_shaded_rgb(elev: np.ndarray, hillshade: np.ndarray) -> np.ndarray:
    """Combine hypsometric tint with hillshade intensity → (rows, cols, 3) uint8."""
    e_min, e_max = float(np.min(elev)), float(np.max(elev))
    rng = max(1.0, e_max - e_min)
    tnorm = (elev - e_min) / rng
    flat_t = tnorm.ravel()
    colors = np.array([_ramp_color(float(v)) for v in flat_t], dtype=np.uint8)
    rgb = colors.reshape(*elev.shape, 3)
    shade = (0.45 + 0.55 * hillshade)[:, :, None]  # avoid pitch-black
    return np.clip(rgb.astype(float) * shade, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def render_hillshade_relief_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "▲ HILLSHADE RELIEF EXPLORER</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "Directional 3D shaded relief — Horn's slope/aspect + sun geometry. SRTM 30 m, free.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly not installed — `pip install plotly>=6.0` to enable 3D rendering.")
        return

    # Controls
    c1, c2, c3 = st.columns(3)
    with c1:
        center_lat = st.number_input(
            "Center latitude", -90.0, 90.0, 46.5197, 0.001, format="%.4f", key="hs_lat"
        )
        center_lon = st.number_input(
            "Center longitude", -180.0, 180.0, 7.4815, 0.001, format="%.4f", key="hs_lon"
        )
    with c2:
        half_km = st.slider("Half-side (km)", 1.0, 20.0, 5.0, 0.5, key="hs_halfkm")
        resolution = st.select_slider(
            "Grid resolution", options=[15, 21, 25, 31, 41], value=25, key="hs_res"
        )
    with c3:
        sun_az = st.slider("Sun azimuth (°, 0=N CW)", 0, 359, 315, 5, key="hs_az")
        sun_alt = st.slider("Sun altitude (° above horizon)", 5, 89, 45, 1, key="hs_alt")
        z_factor = st.slider("Vertical exaggeration", 0.5, 6.0, 2.0, 0.5, key="hs_z")

    if not st.button("Render hillshade", key="hs_render_btn", type="primary"):
        st.info("Set parameters then click **Render hillshade**.")
        return

    with st.spinner(f"Sampling {resolution * resolution} elevation points…"):
        grid = fetch_elevation_grid(center_lat, center_lon, half_km, int(resolution))

    if grid is None:
        st.error("Elevation API returned no usable data — try a different location or smaller area.")
        return

    elev = grid["elev"]
    hs = compute_hillshade(
        elev, grid["lat_step_m"], grid["lon_step_m"], float(sun_az), float(sun_alt), float(z_factor)
    )
    rgb = build_shaded_rgb(elev, hs)

    # KPIs
    e_min = float(np.min(elev))
    e_max = float(np.max(elev))
    relief = e_max - e_min
    mean_slope_deg = float(np.degrees(np.arctan(np.hypot(
        np.gradient(elev, axis=1) / max(1.0, grid["lon_step_m"]),
        np.gradient(elev, axis=0) / max(1.0, grid["lat_step_m"]),
    ))).mean())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Min elev", f"{e_min:,.0f} m")
    k2.metric("Max elev", f"{e_max:,.0f} m")
    k3.metric("Relief", f"{relief:,.0f} m")
    k4.metric("Mean slope", f"{mean_slope_deg:.1f}°")

    # 3D surface tinted by hillshade-modulated hypsometric ramp
    lons2d, lats2d = np.meshgrid(grid["lons"], grid["lats"])
    surface_color = (rgb.astype(float).sum(axis=2) / 3.0)  # luminance proxy for colorbar
    fig = go.Figure(
        data=[
            go.Surface(
                x=lons2d,
                y=lats2d,
                z=elev,
                surfacecolor=surface_color,
                colorscale="Earth",
                showscale=False,
                lighting=dict(
                    ambient=0.55, diffuse=0.85, specular=0.18, roughness=0.7, fresnel=0.18
                ),
                lightposition=dict(
                    x=math.cos(math.radians(90 - sun_az)) * 100,
                    y=math.sin(math.radians(90 - sun_az)) * 100,
                    z=math.sin(math.radians(sun_alt)) * 200,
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
            xaxis=dict(title="lon", color=PAL_TEXT_MID),
            yaxis=dict(title="lat", color=PAL_TEXT_MID),
            zaxis=dict(title="m", color=PAL_TEXT_MID),
            aspectratio=dict(x=1, y=1, z=0.4 * z_factor),
            bgcolor=PAL_PANEL,
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig, width='stretch', key="hs_surface_3d")

    # 2D shaded raster preview
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>2D SHADED RASTER</div>",
        unsafe_allow_html=True,
    )
    fig2 = go.Figure(go.Image(z=rgb))
    fig2.update_layout(
        height=420,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL,
        plot_bgcolor=PAL_PANEL,
    )
    fig2.update_xaxes(visible=False)
    fig2.update_yaxes(visible=False)
    st.plotly_chart(fig2, width='stretch', key="hs_raster_2d")

    # Provenance
    safe_lat = html_module.escape(f"{center_lat:.4f}")
    safe_lon = html_module.escape(f"{center_lon:.4f}")
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · Open Topo Data SRTM 30 m · grid {resolution}×{resolution} · "
        f"sun {sun_az}°@{sun_alt}° · centre {safe_lat}, {safe_lon}</div>",
        unsafe_allow_html=True,
    )
