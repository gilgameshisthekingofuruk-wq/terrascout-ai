"""
Time-Lapse Satellite Viewer — multi-year satellite imagery comparison.

Pulls NASA GIBS WMTS tiles (MODIS Terra true-colour, Sentinel-2,
VIIRS true-colour, Landsat) for a chosen date range and renders an
interactive slider that swaps the basemap so the user can SEE
deforestation, urban growth, lake retreat, fire scars over time.

No API key required — NASA GIBS is fully public.
"""

from __future__ import annotations

import datetime as _dt
import logging
from typing import Any, Dict, List

import streamlit as st

logger = logging.getLogger(__name__)

try:
    import folium
    from streamlit_folium import st_folium

    HAS_FOLIUM = True
except ImportError:
    folium = None  # type: ignore
    st_folium = None  # type: ignore
    HAS_FOLIUM = False

# Theme
PAL_MONO = "'JetBrains Mono','Fira Code',Consolas,monospace"
PAL_PANEL = "#0d1118"
PAL_LINE = "rgba(220,230,245,0.08)"
PAL_CYAN = "#5ee0ff"
PAL_GOLD = "#ffb86b"
PAL_TEXT = "#e6ecf3"
PAL_TEXT_MID = "#9aa6b8"
PAL_TEXT_DIM = "#5d6776"


# ---------------------------------------------------------------------------
# NASA GIBS layer registry (all free, no key)
# ---------------------------------------------------------------------------
# Format string includes {date} placeholder
GIBS_LAYERS: Dict[str, Dict[str, Any]] = {
    "modis_terra_truecolor": {
        "name": "MODIS Terra True Colour",
        "layer_id": "MODIS_Terra_CorrectedReflectance_TrueColor",
        "tile_matrix_set": "GoogleMapsCompatible_Level9",
        "max_zoom": 9,
        "min_date": "2000-02-24",
        "supports_daily": True,
    },
    "modis_aqua_truecolor": {
        "name": "MODIS Aqua True Colour",
        "layer_id": "MODIS_Aqua_CorrectedReflectance_TrueColor",
        "tile_matrix_set": "GoogleMapsCompatible_Level9",
        "max_zoom": 9,
        "min_date": "2002-07-04",
        "supports_daily": True,
    },
    "viirs_snpp": {
        "name": "VIIRS SNPP True Colour",
        "layer_id": "VIIRS_SNPP_CorrectedReflectance_TrueColor",
        "tile_matrix_set": "GoogleMapsCompatible_Level9",
        "max_zoom": 9,
        "min_date": "2015-11-24",
        "supports_daily": True,
    },
    "viirs_noaa20": {
        "name": "VIIRS NOAA-20 True Colour",
        "layer_id": "VIIRS_NOAA20_CorrectedReflectance_TrueColor",
        "tile_matrix_set": "GoogleMapsCompatible_Level9",
        "max_zoom": 9,
        "min_date": "2018-04-04",
        "supports_daily": True,
    },
    "landsat_natural": {
        "name": "Landsat Natural Colour",
        "layer_id": "Landsat_WELD_CorrectedReflectance_TrueColor_Global_Annual",
        "tile_matrix_set": "GoogleMapsCompatible_Level12",
        "max_zoom": 12,
        "min_date": "2000-01-01",
        "supports_daily": False,   # annual product
    },
    "fires": {
        "name": "MODIS Active Fires",
        "layer_id": "MODIS_Fires_All",
        "tile_matrix_set": "GoogleMapsCompatible_Level9",
        "max_zoom": 9,
        "min_date": "2000-11-01",
        "supports_daily": True,
    },
    "snow_cover": {
        "name": "MODIS Snow Cover",
        "layer_id": "MODIS_Terra_NDSI_Snow_Cover",
        "tile_matrix_set": "GoogleMapsCompatible_Level8",
        "max_zoom": 8,
        "min_date": "2000-02-24",
        "supports_daily": True,
    },
    "ndvi": {
        "name": "MODIS NDVI 8-Day",
        "layer_id": "MODIS_Terra_NDVI_8Day",
        "tile_matrix_set": "GoogleMapsCompatible_Level7",
        "max_zoom": 7,
        "min_date": "2000-02-18",
        "supports_daily": False,
    },
}


def _gibs_url(layer_cfg: Dict[str, Any], date_str: str) -> str:
    """Construct a GIBS WMTS tile URL template."""
    return (
        "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/"
        f"{layer_cfg['layer_id']}/default/{date_str}/"
        f"{layer_cfg['tile_matrix_set']}/{{z}}/{{y}}/{{x}}.jpg"
    )


def _date_range(
    start: _dt.date, end: _dt.date, step_days: int
) -> List[_dt.date]:
    """Return a list of dates [start, ..., end] at step_days intervals."""
    if start > end:
        start, end = end, start
    out: List[_dt.date] = []
    cur = start
    while cur <= end:
        out.append(cur)
        cur += _dt.timedelta(days=step_days)
    if out and out[-1] != end:
        out.append(end)
    return out


def _build_map(
    lat: float, lon: float, layer_cfg: Dict[str, Any], date_str: str,
    zoom: int = 8,
):
    """Build a folium Map with the GIBS WMTS tile layer for `date_str`."""
    if not HAS_FOLIUM:
        return None

    m = folium.Map(
        location=[lat, lon],
        zoom_start=zoom,
        tiles=None,
        control_scale=True,
    )
    # Dark base
    folium.TileLayer(
        tiles=(
            "https://server.arcgisonline.com/ArcGIS/rest/services/"
            "Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"
        ),
        attr="Esri",
        name="Dark base",
        overlay=False,
        control=True,
    ).add_to(m)
    # GIBS layer for the chosen date
    folium.TileLayer(
        tiles=_gibs_url(layer_cfg, date_str),
        attr="NASA GIBS",
        name=f"{layer_cfg['name']} — {date_str}",
        overlay=True,
        control=True,
        max_zoom=layer_cfg.get("max_zoom", 9),
    ).add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    folium.Marker(
        [lat, lon],
        popup=f"Center: {lat:.4f}, {lon:.4f}<br/>{date_str}",
        icon=folium.Icon(color="orange", icon="crosshairs", prefix="fa"),
    ).add_to(m)
    return m


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def render_timelapse_satellite_tab():
    """Streamlit page entry — multi-year satellite slider."""
    try:
        from src.foundry_context_bar import render_foundry_context_bar

        render_foundry_context_bar("Satellite Time-Lapse")
    except Exception:
        pass

    st.markdown(
        '<div class="pal-frame" style="margin-bottom:14px;">'
        f'<div style="font-family:{PAL_MONO};font-size:0.65rem;'
        f"color:{PAL_TEXT_DIM};letter-spacing:0.18em;text-transform:uppercase;\">"
        "NASA GIBS · 8 layers · daily-to-annual cadence</div>"
        f'<div style="font-family:{PAL_MONO};font-size:1.15rem;color:{PAL_CYAN};'
        "letter-spacing:0.16em;text-transform:uppercase;font-weight:600;"
        'margin-top:2px;">Satellite Time-Lapse</div>'
        f'<div style="font-family:{PAL_MONO};font-size:0.72rem;color:{PAL_TEXT_MID};'
        'margin-top:4px;letter-spacing:0.04em;">'
        "Drag the slider to scrub through years of MODIS / VIIRS / Landsat "
        "imagery and observe deforestation, urban growth, fire scars, snow "
        "retreat, NDVI cycles. All layers are free / public.</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    if not HAS_FOLIUM:
        st.error(
            "folium / streamlit-folium required. "
            "Install with: `pip install folium streamlit-folium`."
        )
        return

    # ── Inputs ──────────────────────────────────────────────────────────
    cc = st.columns([2, 2, 2, 2])
    with cc[0]:
        lat = st.number_input(
            "Latitude", -90.0, 90.0, 0.0, step=0.5, format="%.4f",
            key="tls_lat",
        )
    with cc[1]:
        lon = st.number_input(
            "Longitude", -180.0, 180.0, 0.0, step=0.5, format="%.4f",
            key="tls_lon",
        )
    with cc[2]:
        zoom = st.slider("Zoom", 3, 9, 6, key="tls_zoom")
    with cc[3]:
        layer_key = st.selectbox(
            "NASA GIBS Layer",
            list(GIBS_LAYERS.keys()),
            format_func=lambda k: GIBS_LAYERS[k]["name"],
            key="tls_layer",
        )

    layer_cfg = GIBS_LAYERS[layer_key]

    # Date range
    today = _dt.date.today()
    min_d = _dt.date.fromisoformat(layer_cfg["min_date"])
    default_start = max(min_d, _dt.date(today.year - 5, 1, 1))
    default_end = today - _dt.timedelta(days=2)

    dc = st.columns([2, 2, 1])
    with dc[0]:
        start = st.date_input(
            "Start date", default_start, min_value=min_d, max_value=today,
            key="tls_start",
        )
    with dc[1]:
        end = st.date_input(
            "End date", default_end, min_value=min_d, max_value=today,
            key="tls_end",
        )
    with dc[2]:
        step_days = st.selectbox(
            "Step", [1, 7, 30, 90, 180, 365],
            index=4,
            format_func=lambda d: f"{d} d",
            key="tls_step",
        )

    dates = _date_range(start, end, step_days)
    if not dates:
        st.warning("Date range produces no frames. Adjust start / end.")
        return

    n_frames = len(dates)
    st.markdown(
        f'<div style="font-family:{PAL_MONO};font-size:0.72rem;'
        f"color:{PAL_TEXT_MID};margin:6px 0;\">"
        f"<b style='color:{PAL_CYAN};'>{n_frames}</b> frames "
        f"({start} → {end}, step {step_days}d)"
        "</div>",
        unsafe_allow_html=True,
    )

    # Slider through frames
    frame_idx = st.slider(
        "Frame", 0, max(0, n_frames - 1), 0, key="tls_frame",
    )
    current_date = dates[frame_idx]
    date_str = current_date.isoformat()

    # ── Stats strip ─────────────────────────────────────────────────────
    cs = st.columns(4)

    def _stat(col, label, value, color=PAL_CYAN):
        col.markdown(
            f'<div style="background:{PAL_PANEL};border:1px solid {PAL_LINE};'
            f"border-left:2px solid {color};padding:8px 12px;border-radius:3px;\">"
            f'<div style="font-family:{PAL_MONO};font-size:0.6rem;color:{PAL_TEXT_DIM};'
            f"letter-spacing:0.12em;text-transform:uppercase;\">{label}</div>"
            f'<div style="font-family:{PAL_MONO};font-size:1.05rem;color:{color};'
            f"font-weight:600;\">{value}</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    _stat(cs[0], "Date", date_str, PAL_GOLD)
    _stat(cs[1], "Frame", f"{frame_idx + 1} / {n_frames}")
    _stat(cs[2], "Layer", layer_cfg["name"])
    _stat(cs[3], "Center", f"{lat:.3f}, {lon:.3f}")

    # ── Map render ──────────────────────────────────────────────────────
    m = _build_map(lat, lon, layer_cfg, date_str, zoom=zoom)
    if m is None:
        st.error("Map render failed.")
        return
    st_folium(m, height=560, width=None, key=f"tls_map_{frame_idx}")

    # ── Side-by-side comparison (start vs end) ──────────────────────────
    if n_frames >= 2 and st.checkbox(
        "Show start vs end side-by-side", value=False, key="tls_compare"
    ):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(
                f"<b style='font-family:{PAL_MONO};color:{PAL_GOLD};'>"
                f"START — {dates[0].isoformat()}</b>",
                unsafe_allow_html=True,
            )
            ma = _build_map(lat, lon, layer_cfg, dates[0].isoformat(), zoom=zoom)
            st_folium(ma, height=420, key="tls_map_start")
        with col_b:
            st.markdown(
                f"<b style='font-family:{PAL_MONO};color:{PAL_CYAN};'>"
                f"END — {dates[-1].isoformat()}</b>",
                unsafe_allow_html=True,
            )
            mb = _build_map(lat, lon, layer_cfg, dates[-1].isoformat(), zoom=zoom)
            st_folium(mb, height=420, key="tls_map_end")


__all__ = [
    "GIBS_LAYERS",
    "render_timelapse_satellite_tab",
    "HAS_FOLIUM",
]
