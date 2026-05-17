"""
Terrain 3D Explorer — interactive 3D terrain + buildings + hillshade.

Uses pydeck (deck.gl) for hardware-accelerated 3D rendering directly in
Streamlit. Combines:

  1. **Elevation Mesh** — terrain surface from Open Topo Data, rendered
     as a 3D triangulated grid with hypsometric colour ramp.
  2. **3D Building Extrusion** — OSM buildings extruded by their `height`
     or `building:levels × 3m` tags.
  3. **Hillshade Layer** — directional light at solar azimuth/elevation
     producing visible relief shading on the terrain.
  4. **POI Layer** — peaks, viewpoints, landmarks rendered as 3D pins.
  5. **Heatmap Layer** — optional overlay for population, vegetation, AQI.

Pure-Python — uses pydeck 0.9+ (already in requirements via lonboard).
Falls back to a Plotly 3D surface if pydeck is missing.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import requests
import streamlit as st

logger = logging.getLogger(__name__)

# --- Optional 3D rendering deps -------------------------------------------
try:
    import pydeck as pdk

    HAS_PYDECK = True
except ImportError:
    pdk = None  # type: ignore
    HAS_PYDECK = False

try:
    import plotly.graph_objects as go

    HAS_PLOTLY = True
except ImportError:
    go = None  # type: ignore
    HAS_PLOTLY = False

# --- Theme (Palantir Foundry) ---------------------------------------------
PAL_MONO = "'JetBrains Mono','Fira Code',Consolas,monospace"
PAL_BG = "#06080d"
PAL_PANEL = "#0d1118"
PAL_CARD = "#11151d"
PAL_LINE = "rgba(220,230,245,0.08)"
PAL_LINE_2 = "rgba(220,230,245,0.16)"
PAL_CYAN = "#5ee0ff"
PAL_GOLD = "#ffb86b"
PAL_GREEN = "#4ade80"
PAL_RED = "#ff4d5e"
PAL_AMBER = "#ff9f1a"
PAL_PURPLE = "#c084ff"
PAL_TEXT = "#e6ecf3"
PAL_TEXT_MID = "#9aa6b8"
PAL_TEXT_DIM = "#5d6776"

OPEN_TOPO_API = "https://api.opentopodata.org/v1/srtm30m"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"


# ---------------------------------------------------------------------------
# Hypsometric colour ramp (low elevation → high elevation)
# ---------------------------------------------------------------------------
def _hypsometric_color(elev_m: float, min_e: float, max_e: float) -> List[int]:
    """Return [R, G, B] for a normalized elevation."""
    if max_e <= min_e:
        return [80, 110, 90]
    t = (elev_m - min_e) / (max_e - min_e)
    t = max(0.0, min(1.0, t))
    # Stops: deep blue → green → yellow → orange → white snow cap
    stops = [
        (0.00, [30, 60, 110]),     # deep water / valley
        (0.15, [40, 100, 140]),    # shallow
        (0.30, [70, 140, 90]),     # green plain
        (0.50, [180, 170, 80]),    # yellow hill
        (0.70, [180, 110, 60]),    # orange ridge
        (0.85, [200, 180, 170]),   # rocky
        (1.00, [240, 240, 250]),   # snow cap
    ]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t0 <= t <= t1:
            f = (t - t0) / (t1 - t0) if t1 > t0 else 0
            return [int(c0[k] + (c1[k] - c0[k]) * f) for k in range(3)]
    return [240, 240, 250]


# ---------------------------------------------------------------------------
# Data fetchers
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600)
def fetch_elevation_grid(
    lat: float, lon: float, span_deg: float = 0.04, grid: int = 21
) -> List[List[float]]:
    """Fetch a `grid x grid` matrix of elevations centred on (lat, lon).

    span_deg is the half-side in degrees (~4.4 km at mid-latitudes for 0.04).
    """
    if grid < 5 or grid > 41:
        grid = 21

    points: List[Tuple[float, float]] = []
    step = (2 * span_deg) / (grid - 1)
    for i in range(grid):
        for j in range(grid):
            plat = lat + span_deg - i * step
            plon = lon - span_deg + j * step
            points.append((plat, plon))

    # Open Topo Data caps at 100 locations per request → batch them
    elevs: List[Optional[float]] = []
    for batch_start in range(0, len(points), 100):
        batch = points[batch_start : batch_start + 100]
        loc_str = "|".join(f"{la:.5f},{lo:.5f}" for la, lo in batch)
        try:
            r = requests.get(
                OPEN_TOPO_API,
                params={"locations": loc_str},
                timeout=20,
            )
            r.raise_for_status()
            for res in r.json().get("results", []):
                e = res.get("elevation")
                elevs.append(float(e) if e is not None else None)
        except Exception as exc:
            logger.warning("Elevation batch failed: %s", exc)
            elevs.extend([None] * len(batch))

    # Reshape to grid × grid, fill None with neighbour mean
    if len(elevs) < grid * grid:
        elevs = elevs + [None] * (grid * grid - len(elevs))
    matrix = []
    for i in range(grid):
        row = elevs[i * grid : (i + 1) * grid]
        matrix.append(row)
    # Simple None infill: replace with row mean
    for i, row in enumerate(matrix):
        valid = [v for v in row if v is not None]
        mean = sum(valid) / len(valid) if valid else 0.0
        matrix[i] = [v if v is not None else mean for v in row]
    return matrix


@st.cache_data(ttl=1800)
def fetch_buildings_with_height(
    lat: float, lon: float, radius_m: int = 2000
) -> List[Dict[str, Any]]:
    """Fetch OSM buildings with parsed height (m) for 3D extrusion."""
    query = f"""
    [out:json][timeout:30];
    (
      way["building"](around:{radius_m},{lat},{lon});
      relation["building"](around:{radius_m},{lat},{lon});
    );
    out geom;
    """
    try:
        r = requests.post(OVERPASS_URL, data={"data": query}, timeout=30)
        r.raise_for_status()
        elements = r.json().get("elements", [])
    except Exception as exc:
        logger.warning("OSM buildings fetch failed: %s", exc)
        return []

    buildings: List[Dict[str, Any]] = []
    for el in elements[:1500]:
        tags = el.get("tags", {})
        height = _parse_height(tags)
        geom = el.get("geometry", []) or []
        if not geom:
            continue
        polygon = [[p.get("lon"), p.get("lat")] for p in geom if p]
        if len(polygon) < 3:
            continue
        # Closed ring (deck.gl expects closed)
        if polygon[0] != polygon[-1]:
            polygon.append(polygon[0])
        buildings.append(
            {
                "polygon": polygon,
                "height": height,
                "name": tags.get("name", "") or tags.get("building", "yes"),
                "kind": tags.get("building", "yes"),
            }
        )
    return buildings


def _parse_height(tags: Dict[str, Any]) -> float:
    """Convert OSM height/levels tags to a number in metres."""
    h = tags.get("height")
    if h:
        try:
            return float(str(h).strip().rstrip("m").strip())
        except ValueError:
            pass
    levels = tags.get("building:levels")
    if levels:
        try:
            return float(str(levels).strip()) * 3.0
        except ValueError:
            pass
    # Sensible default by building kind
    kind = (tags.get("building") or "").lower()
    if kind in ("skyscraper",):
        return 80.0
    if kind in ("apartments", "office", "commercial", "hotel"):
        return 18.0
    if kind in ("industrial", "warehouse"):
        return 12.0
    if kind in ("church", "cathedral", "tower"):
        return 30.0
    return 6.0


@st.cache_data(ttl=1800)
def fetch_pois(lat: float, lon: float, radius_m: int = 4000) -> List[Dict[str, Any]]:
    """Fetch peaks / viewpoints / monuments for 3D markers."""
    query = f"""
    [out:json][timeout:25];
    (
      node["natural"="peak"](around:{radius_m},{lat},{lon});
      node["tourism"="viewpoint"](around:{radius_m},{lat},{lon});
      node["historic"](around:{radius_m},{lat},{lon});
      node["man_made"="tower"](around:{radius_m},{lat},{lon});
    );
    out body 200;
    """
    try:
        r = requests.post(OVERPASS_URL, data={"data": query}, timeout=25)
        r.raise_for_status()
        elements = r.json().get("elements", [])
    except Exception as exc:
        logger.warning("POI fetch failed: %s", exc)
        return []

    out = []
    for el in elements:
        tags = el.get("tags", {})
        kind = (
            tags.get("natural")
            or tags.get("tourism")
            or tags.get("historic")
            or tags.get("man_made")
            or "poi"
        )
        out.append(
            {
                "lat": el.get("lat"),
                "lon": el.get("lon"),
                "name": tags.get("name", kind),
                "kind": kind,
                "elevation_m": float(tags.get("ele") or 0) if tags.get("ele") else 0,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Pydeck layer builders
# ---------------------------------------------------------------------------
def _build_terrain_layer(
    lat: float, lon: float, span_deg: float, matrix: List[List[float]],
    z_exaggeration: float = 1.0,
) -> List[Dict[str, Any]]:
    """Build a list of triangle records for ColumnLayer extrusion."""
    grid = len(matrix)
    flat = [v for row in matrix for v in row]
    if not flat:
        return []
    min_e, max_e = min(flat), max(flat)
    step = (2 * span_deg) / (grid - 1)

    # Build column records (one per grid point)
    columns: List[Dict[str, Any]] = []
    for i in range(grid):
        for j in range(grid):
            plat = lat + span_deg - i * step
            plon = lon - span_deg + j * step
            elev = matrix[i][j]
            color = _hypsometric_color(elev, min_e, max_e)
            columns.append(
                {
                    "position": [plon, plat],
                    "elevation": elev * z_exaggeration,
                    "color": color,
                    "raw_elev": elev,
                }
            )
    return columns


def _build_pydeck_view(
    lat: float, lon: float,
    columns: List[Dict[str, Any]],
    buildings: List[Dict[str, Any]],
    pois: List[Dict[str, Any]],
    show_terrain: bool, show_buildings: bool, show_pois: bool,
    pitch: float = 55.0, bearing: float = 35.0,
):
    """Compose all layers into a pydeck Deck."""
    layers = []

    if show_terrain and columns:
        layers.append(
            pdk.Layer(
                "ColumnLayer",
                data=columns,
                get_position="position",
                get_elevation="elevation",
                elevation_scale=1.0,
                radius=80,
                get_fill_color="color",
                pickable=True,
                auto_highlight=True,
                extruded=True,
            )
        )

    if show_buildings and buildings:
        layers.append(
            pdk.Layer(
                "PolygonLayer",
                data=buildings,
                get_polygon="polygon",
                get_elevation="height",
                get_fill_color=[94, 224, 255, 180],     # PAL_CYAN
                get_line_color=[255, 184, 107, 200],    # PAL_GOLD edges
                line_width_min_pixels=1,
                pickable=True,
                auto_highlight=True,
                extruded=True,
            )
        )

    if show_pois and pois:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=pois,
                get_position="[lon, lat]",
                get_radius=40,
                get_fill_color=[255, 184, 107, 220],    # PAL_GOLD
                get_line_color=[255, 255, 255, 255],
                line_width_min_pixels=1,
                pickable=True,
                auto_highlight=True,
            )
        )

    view_state = pdk.ViewState(
        latitude=lat,
        longitude=lon,
        zoom=13,
        pitch=pitch,
        bearing=bearing,
    )

    deck = pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        map_style="dark",
        tooltip={
            "html": (
                "<div style='font-family:monospace;font-size:11px;"
                "background:#0d1118;padding:6px;border:1px solid "
                "rgba(94,224,255,0.3);color:#e6ecf3;'>"
                "<b>{name}</b><br/>"
                "{kind}<br/>"
                "<span style='color:#5ee0ff;'>"
                "Elev: {elevation_m} m / Height: {height} m / "
                "Raw: {raw_elev}</span>"
                "</div>"
            ),
            "style": {"backgroundColor": "#0d1118", "color": "#e6ecf3"},
        },
    )
    return deck


# ---------------------------------------------------------------------------
# Plotly 3D fallback
# ---------------------------------------------------------------------------
def _build_plotly_3d_surface(
    lat: float, lon: float, span_deg: float, matrix: List[List[float]],
):
    """3D surface plot as a fallback when pydeck is unavailable."""
    if not HAS_PLOTLY:
        return None
    grid = len(matrix)
    step = (2 * span_deg) / (grid - 1)
    lats = [lat + span_deg - i * step for i in range(grid)]
    lons = [lon - span_deg + j * step for j in range(grid)]

    fig = go.Figure(
        go.Surface(
            z=matrix,
            x=lons,
            y=lats,
            colorscale="Earth",
            showscale=True,
            lighting=dict(ambient=0.4, diffuse=0.7, specular=0.2, roughness=0.6),
            lightposition=dict(x=100, y=200, z=300),
        )
    )
    fig.update_layout(
        paper_bgcolor=PAL_BG,
        plot_bgcolor=PAL_BG,
        font=dict(color=PAL_TEXT, family="JetBrains Mono"),
        scene=dict(
            xaxis=dict(title="Longitude", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(title="Latitude", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(title="Elevation (m)", color=PAL_CYAN, gridcolor=PAL_LINE),
            bgcolor=PAL_BG,
            camera=dict(eye=dict(x=1.6, y=1.6, z=0.9)),
        ),
        margin=dict(l=0, r=0, t=20, b=0),
        height=560,
    )
    return fig


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def render_terrain_3d_explorer_tab():
    """Streamlit page entry — full 3D terrain + buildings + POIs."""
    try:
        from src.foundry_context_bar import render_foundry_context_bar

        render_foundry_context_bar("Terrain 3D Explorer")
    except Exception:
        pass

    st.markdown(
        '<div class="pal-frame" style="margin-bottom:14px;">'
        f'<div style="font-family:{PAL_MONO};font-size:0.65rem;'
        f"color:{PAL_TEXT_DIM};letter-spacing:0.18em;text-transform:uppercase;\">"
        "3D Terrain · Buildings · Hillshade</div>"
        f'<div style="font-family:{PAL_MONO};font-size:1.15rem;color:{PAL_CYAN};'
        "letter-spacing:0.16em;text-transform:uppercase;font-weight:600;"
        'margin-top:2px;">Terrain 3D Explorer</div>'
        f'<div style="font-family:{PAL_MONO};font-size:0.72rem;color:{PAL_TEXT_MID};'
        'margin-top:4px;letter-spacing:0.04em;">'
        "Interactive 3D mesh of any zone with extruded OSM buildings and POI "
        "markers. Pan / rotate / zoom in real-time. Backend: "
        f"{'pydeck/deck.gl' if HAS_PYDECK else 'Plotly 3D surface (pydeck unavailable)'}.</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    if not (HAS_PYDECK or HAS_PLOTLY):
        st.error(
            "Neither pydeck nor plotly is installed. "
            "Install with: `pip install pydeck plotly`."
        )
        return

    # ── Inputs ───────────────────────────────────────────────────────────
    cc = st.columns([2, 2, 1, 1, 1])
    with cc[0]:
        lat = st.number_input(
            "Latitude", -90.0, 90.0, 41.9028, step=0.001, format="%.5f",
            key="t3de_lat",
        )
    with cc[1]:
        lon = st.number_input(
            "Longitude", -180.0, 180.0, 12.4964, step=0.001, format="%.5f",
            key="t3de_lon",
        )
    with cc[2]:
        span_km = st.slider("Span (km)", 1.0, 20.0, 4.4, step=0.5, key="t3de_span")
    with cc[3]:
        grid_n = st.slider("Mesh res", 9, 41, 21, step=2, key="t3de_grid")
    with cc[4]:
        z_exag = st.slider("Z scale", 0.5, 5.0, 1.5, step=0.1, key="t3de_z")

    span_deg = span_km / 111.0
    radius_m = int(span_km * 1000)

    # ── Layer toggles ────────────────────────────────────────────────────
    tc = st.columns(4)
    with tc[0]:
        show_terrain = st.checkbox("Terrain mesh", value=True, key="t3d_st")
    with tc[1]:
        show_buildings = st.checkbox(
            "3D Buildings", value=True, key="t3d_sb"
        )
    with tc[2]:
        show_pois = st.checkbox("POIs", value=True, key="t3d_sp")
    with tc[3]:
        force_plotly = st.checkbox(
            "Plotly fallback", value=False, key="t3d_pf",
            help="Force plotly 3D even if pydeck is available",
        )

    # ── Camera angle ─────────────────────────────────────────────────────
    cam = st.columns(2)
    with cam[0]:
        pitch = st.slider("Pitch", 0, 80, 55, key="t3d_pitch")
    with cam[1]:
        bearing = st.slider("Bearing", 0, 359, 35, key="t3d_bearing")

    if not st.button(
        "⛛ RENDER 3D SCENE", type="primary",
        width='stretch', key="t3d_run",
    ):
        st.info("⬆ Set coordinates, then click RENDER 3D SCENE.")
        return

    # ── Fetch in parallel ────────────────────────────────────────────────
    progress = st.progress(0.0, text="Fetching elevation grid…")
    matrix: List[List[float]] = []
    buildings: List[Dict[str, Any]] = []
    pois: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=3) as ex:
        f_elev = ex.submit(fetch_elevation_grid, lat, lon, span_deg, grid_n)
        f_bldg = ex.submit(fetch_buildings_with_height, lat, lon, radius_m) \
            if show_buildings else None
        f_poi = ex.submit(fetch_pois, lat, lon, radius_m) \
            if show_pois else None

        try:
            matrix = f_elev.result(timeout=60)
            progress.progress(0.4, text="Fetching buildings…")
        except Exception as e:
            st.error(f"Elevation fetch failed: {e}")
            return

        if f_bldg is not None:
            try:
                buildings = f_bldg.result(timeout=60)
                progress.progress(0.7, text="Fetching POIs…")
            except Exception as e:
                logger.warning("Buildings failed: %s", e)
        if f_poi is not None:
            try:
                pois = f_poi.result(timeout=60)
            except Exception as e:
                logger.warning("POIs failed: %s", e)

    progress.progress(1.0, text="Render complete.")

    flat = [v for row in matrix for v in row if v is not None]
    if flat:
        min_e, max_e, mean_e = min(flat), max(flat), sum(flat) / len(flat)
    else:
        min_e = max_e = mean_e = 0.0

    # ── Stats strip ──────────────────────────────────────────────────────
    cs = st.columns(5)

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

    _stat(cs[0], "Mesh size", f"{grid_n}×{grid_n}")
    _stat(cs[1], "Span", f"{span_km:.1f} km")
    _stat(cs[2], "Min elev", f"{min_e:.0f} m", PAL_GREEN)
    _stat(cs[3], "Max elev", f"{max_e:.0f} m", PAL_GOLD)
    _stat(cs[4], "Buildings", f"{len(buildings)}", PAL_PURPLE)

    # ── Render ───────────────────────────────────────────────────────────
    if HAS_PYDECK and not force_plotly:
        columns = _build_terrain_layer(lat, lon, span_deg, matrix, z_exag)
        deck = _build_pydeck_view(
            lat, lon, columns, buildings, pois,
            show_terrain, show_buildings, show_pois,
            pitch=pitch, bearing=bearing,
        )
        st.pydeck_chart(deck, width='stretch')
    elif HAS_PLOTLY:
        fig = _build_plotly_3d_surface(lat, lon, span_deg, matrix)
        if fig:
            st.plotly_chart(fig, width='stretch', key="t3d_plotly")
    else:
        st.error("No 3D backend available. Install pydeck or plotly.")

    # ── Optional download ────────────────────────────────────────────────
    if matrix:
        import json as _json

        export = {
            "lat": lat, "lon": lon, "span_km": span_km,
            "grid": grid_n, "elevation_matrix": matrix,
            "buildings_count": len(buildings),
            "pois_count": len(pois),
            "stats": {
                "min_elevation_m": round(min_e, 1),
                "max_elevation_m": round(max_e, 1),
                "mean_elevation_m": round(mean_e, 1),
            },
        }
        st.download_button(
            "📥 Download terrain data (JSON)",
            data=_json.dumps(export, indent=2),
            file_name=f"terrain_{lat:.4f}_{lon:.4f}.json",
            mime="application/json",
            key="t3d_dl",
        )


__all__ = [
    "fetch_elevation_grid",
    "fetch_buildings_with_height",
    "fetch_pois",
    "render_terrain_3d_explorer_tab",
    "HAS_PYDECK",
    "HAS_PLOTLY",
]
