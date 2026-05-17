"""
Voxel Cosmos — volumetric 3D structure-density explorer.

Builds a 3-D occupancy lattice of OSM structures (buildings, towers, peaks,
historic sites, viewpoints, wind/solar farms) around a chosen location. Each
voxel sums the structure count weighted by tag importance. Renders as a Plotly
Volume (alpha-blended density cloud) and an Isosurface (translucent contour
shells), with a stacked Z-slice waterfall and a per-category bar chart.

Free public data: OpenStreetMap Overpass API.
"""

from __future__ import annotations

import datetime as _dt
import html as html_module
import logging
import math
from typing import Any, Dict, List, Tuple

import numpy as np
import requests
import streamlit as st

logger = logging.getLogger(__name__)

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    HAS_PLOTLY = True
except ImportError:
    go = None  # type: ignore
    make_subplots = None  # type: ignore
    HAS_PLOTLY = False

PAL_MONO = "'JetBrains Mono','Fira Code',Consolas,monospace"
PAL_PANEL = "#0d1118"
PAL_LINE = "rgba(220,230,245,0.08)"
PAL_CYAN = "#5ee0ff"
PAL_GOLD = "#ffb86b"
PAL_GREEN = "#4ade80"
PAL_RED = "#ff6f6f"
PAL_PURPLE = "#c084ff"
PAL_TEXT = "#e6ecf3"
PAL_TEXT_MID = "#9aa6b8"

OVERPASS = "https://overpass-api.de/api/interpreter"
OPEN_TOPO = "https://api.opentopodata.org/v1/srtm30m"

# Per-category z-band (metres above ground) and tag importance weight
CATEGORY_BANDS: Dict[str, Dict[str, Any]] = {
    "peak": {"z_lo": 200, "z_hi": 4000, "weight": 1.0, "color": "#ff6f6f"},
    "viewpoint": {"z_lo": 50, "z_hi": 800, "weight": 0.7, "color": "#ffb86b"},
    "tower": {"z_lo": 30, "z_hi": 250, "weight": 0.9, "color": "#5ee0ff"},
    "skyscraper": {"z_lo": 60, "z_hi": 400, "weight": 1.5, "color": "#aa55ff"},
    "building": {"z_lo": 4, "z_hi": 60, "weight": 0.4, "color": "#4ade80"},
    "historic": {"z_lo": 10, "z_hi": 80, "weight": 1.2, "color": "#ffb86b"},
    "wind_turbine": {"z_lo": 80, "z_hi": 200, "weight": 1.1, "color": "#5ee0ff"},
    "communication_tower": {"z_lo": 50, "z_hi": 300, "weight": 0.9, "color": "#aa55ff"},
}


# ============================================================================
# Data fetcher
# ============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def fetch_structures(lat: float, lon: float, radius_m: int) -> List[Dict[str, Any]]:
    """Pull mixed-category points + ways from OSM via Overpass."""
    q = f"""
    [out:json][timeout:30];
    (
      node["natural"="peak"](around:{radius_m},{lat},{lon});
      node["tourism"="viewpoint"](around:{radius_m},{lat},{lon});
      node["man_made"="tower"](around:{radius_m},{lat},{lon});
      node["man_made"="communications_tower"](around:{radius_m},{lat},{lon});
      node["historic"](around:{radius_m},{lat},{lon});
      node["power"="generator"]["generator:source"="wind"](around:{radius_m},{lat},{lon});
      way["building"="skyscraper"](around:{radius_m},{lat},{lon});
      way["building"](around:{radius_m},{lat},{lon});
    );
    out body center 1500;
    """
    try:
        r = requests.post(OVERPASS, data={"data": q}, timeout=30)
        if not r.ok:
            return []
        elements = (r.json() or {}).get("elements", []) or []
    except (requests.RequestException, ValueError) as exc:
        logger.warning("Overpass fetch failed: %s", exc)
        return []

    out: List[Dict[str, Any]] = []
    for el in elements[:1500]:
        tags = el.get("tags") or {}
        # Resolve coordinate (node = lat/lon, way = center)
        if "lat" in el and "lon" in el:
            la, lo = float(el["lat"]), float(el["lon"])
        elif "center" in el and isinstance(el["center"], dict):
            la = float(el["center"].get("lat") or 0)
            lo = float(el["center"].get("lon") or 0)
        else:
            continue
        if la == 0 and lo == 0:
            continue

        # Categorise
        cat = "building"
        if tags.get("natural") == "peak":
            cat = "peak"
        elif tags.get("tourism") == "viewpoint":
            cat = "viewpoint"
        elif tags.get("man_made") in ("tower",):
            cat = "tower"
        elif tags.get("man_made") == "communications_tower":
            cat = "communication_tower"
        elif tags.get("historic"):
            cat = "historic"
        elif tags.get("power") == "generator":
            cat = "wind_turbine"
        elif tags.get("building") == "skyscraper":
            cat = "skyscraper"

        # Vertical estimate
        ele = tags.get("ele")
        height = tags.get("height")
        try:
            z_est = float(str(ele).strip()) if ele else None
        except (ValueError, TypeError):
            z_est = None
        if z_est is None:
            try:
                z_est = float(str(height).strip().rstrip("m").strip()) if height else None
            except (ValueError, TypeError):
                z_est = None

        out.append(
            {
                "lat": la,
                "lon": lo,
                "category": cat,
                "z_est": z_est,
                "name": str(tags.get("name", ""))[:80],
            }
        )
    return out


@st.cache_data(ttl=900, show_spinner=False)
def fetch_ground_elevation(lat: float, lon: float) -> float:
    try:
        r = requests.get(
            OPEN_TOPO, params={"locations": f"{lat:.5f},{lon:.5f}"}, timeout=8
        )
        if not r.ok:
            return 0.0
        results = (r.json() or {}).get("results") or []
        if not results:
            return 0.0
        v = results[0].get("elevation")
        return float(v) if v is not None else 0.0
    except (requests.RequestException, ValueError):
        return 0.0


# ============================================================================
# Voxelization
# ============================================================================
def voxelize_structures(
    structures: List[Dict[str, Any]],
    center_lat: float, center_lon: float,
    half_km: float, ground_elev: float,
    nx: int, ny: int, nz: int,
) -> Tuple[np.ndarray, Dict[str, int], List[float], List[float], List[float]]:
    """
    Bin structures into a (nz, ny, nx) voxel grid.

    Z bins are user-relative metres above the local ground.
    Returns (counts, per_category_count, lon_centers, lat_centers, z_centers).
    """
    deg_lat = 1.0 / 111.32
    deg_lon = 1.0 / (111.32 * max(0.1, math.cos(math.radians(center_lat))))
    h_lat = half_km * deg_lat
    h_lon = half_km * deg_lon
    lat_lo, lat_hi = center_lat - h_lat, center_lat + h_lat
    lon_lo, lon_hi = center_lon - h_lon, center_lon + h_lon

    z_lo, z_hi = 0.0, 400.0  # default vertical band (m above ground)
    # Stretch z range to cover any peak elevations
    for s in structures:
        if s.get("z_est") is not None:
            local_z = float(s["z_est"]) - ground_elev
            if local_z > z_hi:
                z_hi = float(local_z) * 1.05
    z_hi = max(z_hi, 50.0)

    counts = np.zeros((nz, ny, nx), dtype=float)
    per_cat: Dict[str, int] = {k: 0 for k in CATEGORY_BANDS}
    lat_step = (lat_hi - lat_lo) / max(1, ny)
    lon_step = (lon_hi - lon_lo) / max(1, nx)
    z_step = (z_hi - z_lo) / max(1, nz)

    for s in structures:
        la, lo = s["lat"], s["lon"]
        if not (lat_lo <= la <= lat_hi and lon_lo <= lo <= lon_hi):
            continue
        cat = s["category"]
        per_cat[cat] = per_cat.get(cat, 0) + 1
        weight = float(CATEGORY_BANDS.get(cat, {}).get("weight", 1.0))

        # Vertical placement: prefer z_est, else fall back to category midband
        if s.get("z_est") is not None:
            z_local = float(s["z_est"]) - ground_elev
        else:
            band = CATEGORY_BANDS.get(cat, {"z_lo": 4, "z_hi": 30})
            z_local = (band["z_lo"] + band["z_hi"]) * 0.5
        z_local = max(0.0, min(z_hi - 1e-6, z_local))

        ix = int(min(nx - 1, max(0, (lo - lon_lo) // max(1e-9, lon_step))))
        iy = int(min(ny - 1, max(0, (la - lat_lo) // max(1e-9, lat_step))))
        iz = int(min(nz - 1, max(0, z_local // max(1e-9, z_step))))
        counts[iz, iy, ix] += weight

    lat_centers = [lat_lo + (i + 0.5) * lat_step for i in range(ny)]
    lon_centers = [lon_lo + (i + 0.5) * lon_step for i in range(nx)]
    z_centers = [z_lo + (i + 0.5) * z_step for i in range(nz)]
    return counts, per_cat, lon_centers, lat_centers, z_centers


# ============================================================================
# Streamlit UI
# ============================================================================
def render_voxel_cosmos_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "▦ VOXEL COSMOS</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "Volumetric 3-D occupancy lattice of structures (buildings · towers · peaks · "
        "viewpoints · historic · wind turbines · skyscrapers).</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly required.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        center_lat = st.number_input(
            "Center latitude", -85.0, 85.0, 41.9028, 0.001, format="%.5f", key="vox_lat"
        )
        center_lon = st.number_input(
            "Center longitude", -180.0, 180.0, 12.4964, 0.001, format="%.5f", key="vox_lon"
        )
    with c2:
        half_km = st.slider("Half-side (km)", 0.5, 10.0, 3.0, 0.5, key="vox_half")
        nx = st.slider("Lon bins", 6, 28, 14, 2, key="vox_nx")
        ny = st.slider("Lat bins", 6, 28, 14, 2, key="vox_ny")
    with c3:
        nz = st.slider("Vertical bins", 4, 24, 12, 2, key="vox_nz")
        render_mode = st.selectbox(
            "Render mode", ["Volume", "Isosurface", "Both"], key="vox_mode"
        )
        iso_levels = st.slider(
            "Isosurface levels", 2, 8, 4, key="vox_iso"
        )

    if not st.button("Build voxel cosmos", key="vox_run", type="primary"):
        st.info("Pick centre + grid + render mode then click **Build voxel cosmos**.")
        return

    radius_m = int(half_km * 1000 * 1.5)
    with st.spinner(f"Querying OSM Overpass within {radius_m} m…"):
        structs = fetch_structures(center_lat, center_lon, radius_m)
    if not structs:
        st.warning("No structures returned in that bbox. Try a larger half-side or a denser area.")
        return
    with st.spinner("Resolving ground elevation…"):
        g_elev = fetch_ground_elevation(center_lat, center_lon)

    counts, per_cat, lon_c, lat_c, z_c = voxelize_structures(
        structs, center_lat, center_lon, half_km, g_elev,
        int(nx), int(ny), int(nz),
    )

    if counts.sum() == 0:
        st.warning("All structures fell outside the voxel bounds. Try a larger half-side.")
        return

    # KPIs
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Structures", f"{len(structs):,}")
    k2.metric("In-volume voxels", f"{int((counts > 0).sum()):,} / {counts.size:,}")
    k3.metric("Peak voxel", f"{counts.max():.1f}")
    k4.metric("Mean voxel", f"{counts.mean():.2f}")
    k5.metric("Ground elev", f"{g_elev:,.0f} m")
    k6.metric("Z range", f"0–{z_c[-1] + (z_c[1]-z_c[0])/2:,.0f} m")

    # ─── (a) 3-D Volume / Isosurface ──────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(a) VOLUMETRIC 3D LATTICE</div>",
        unsafe_allow_html=True,
    )
    XX, YY, ZZ = np.meshgrid(lon_c, lat_c, z_c, indexing="xy")
    vals = np.transpose(counts, (1, 2, 0))  # (ny, nx, nz)
    fig_a = go.Figure()
    if render_mode in ("Volume", "Both"):
        fig_a.add_trace(
            go.Volume(
                x=XX.flatten(), y=YY.flatten(), z=ZZ.flatten(),
                value=vals.flatten(),
                isomin=max(0.5, float(counts.max()) * 0.08),
                isomax=float(counts.max()),
                opacity=0.18,
                surface_count=14,
                colorscale=[
                    [0.0, "#06080d"], [0.18, "#1f3b6e"], [0.40, "#3aa9d9"],
                    [0.65, "#5ee0ff"], [0.85, "#ffb86b"], [1.0, "#ff6f6f"],
                ],
                colorbar=dict(title="density", tickfont=dict(color=PAL_TEXT_MID)),
            )
        )
    if render_mode in ("Isosurface", "Both"):
        fig_a.add_trace(
            go.Isosurface(
                x=XX.flatten(), y=YY.flatten(), z=ZZ.flatten(),
                value=vals.flatten(),
                isomin=max(1.0, float(counts.max()) * 0.25),
                isomax=float(counts.max()),
                surface_count=int(iso_levels),
                opacity=0.55,
                colorscale="Viridis",
                showscale=False,
                caps=dict(x_show=False, y_show=False, z_show=False),
            )
        )

    # Add structure points as 3D scatter for context
    pts_lat = []
    pts_lon = []
    pts_z = []
    pts_col = []
    pts_text = []
    for s in structs:
        z_local = (
            float(s["z_est"]) - g_elev if s.get("z_est") is not None
            else (CATEGORY_BANDS.get(s["category"], {"z_lo": 4, "z_hi": 30})["z_lo"]
                  + CATEGORY_BANDS.get(s["category"], {"z_lo": 4, "z_hi": 30})["z_hi"]) * 0.5
        )
        z_local = max(0.0, z_local)
        pts_lat.append(s["lat"])
        pts_lon.append(s["lon"])
        pts_z.append(z_local)
        pts_col.append(CATEGORY_BANDS.get(s["category"], {"color": "#9aa6b8"})["color"])
        pts_text.append(f"{s['category']}: {s['name'] or '(unnamed)'}<br>z={z_local:.0f} m")

    fig_a.add_trace(
        go.Scatter3d(
            x=pts_lon, y=pts_lat, z=pts_z,
            mode="markers",
            marker=dict(
                size=4, color=pts_col, opacity=0.85,
                line=dict(color=PAL_LINE, width=0.4),
            ),
            text=pts_text,
            hovertemplate="%{text}<extra></extra>",
            name="structures",
            showlegend=False,
        )
    )
    fig_a.update_layout(
        height=720, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        scene=dict(
            xaxis=dict(title="lon", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(title="lat", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(title="z (m above ground)", color=PAL_CYAN, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            aspectratio=dict(x=1, y=1, z=0.7),
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.0)),
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_a, width='stretch', key="vox_a")

    # ─── (b) Z-slice waterfall + per-category bars ─────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(b) Z-SLICE STACK + CATEGORY BREAKDOWN</div>",
        unsafe_allow_html=True,
    )
    fig_b = make_subplots(
        rows=1, cols=2, subplot_titles=("Z-slice density (lon×lat per height)", "Structures by category"),
        column_widths=[0.6, 0.4],
    )
    # Z-slice: collapse vertical axis into per-row sums shown as a stacked heatmap
    # Use the "max" projection per (lat, lon) across z, but indicate height via colour
    proj = counts.sum(axis=0)  # (ny, nx)
    fig_b.add_trace(
        go.Heatmap(
            z=proj, x=lon_c, y=lat_c,
            colorscale="Plasma",
            colorbar=dict(title="Σ density", x=0.50),
        ),
        row=1, col=1,
    )
    # Per-category bar
    cat_names = [k for k, v in per_cat.items() if v > 0]
    cat_vals = [per_cat[k] for k in cat_names]
    cat_colors = [CATEGORY_BANDS.get(k, {"color": "#9aa6b8"})["color"] for k in cat_names]
    fig_b.add_trace(
        go.Bar(
            x=cat_names, y=cat_vals,
            marker=dict(color=cat_colors, line=dict(color=PAL_LINE, width=1)),
            hovertemplate="%{x}: %{y}<extra></extra>",
            showlegend=False,
        ),
        row=1, col=2,
    )
    fig_b.update_xaxes(title="lon", row=1, col=1, gridcolor=PAL_LINE)
    fig_b.update_yaxes(title="lat", row=1, col=1, gridcolor=PAL_LINE)
    fig_b.update_xaxes(title="", row=1, col=2)
    fig_b.update_yaxes(title="count", row=1, col=2, gridcolor=PAL_LINE)
    fig_b.update_layout(
        height=440, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_b, width='stretch', key="vox_b")

    # ─── (c) Vertical histogram (height profile) ───────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(c) VERTICAL DENSITY PROFILE</div>",
        unsafe_allow_html=True,
    )
    z_profile = counts.sum(axis=(1, 2))
    fig_c = go.Figure(
        data=[
            go.Bar(
                x=z_profile, y=z_c,
                orientation="h",
                marker=dict(
                    color=z_profile, colorscale="Cividis",
                    showscale=True, colorbar=dict(title="Σ"),
                    line=dict(color=PAL_LINE, width=1),
                ),
                hovertemplate="z=%{y:.0f} m<br>Σ=%{x:.1f}<extra></extra>",
            )
        ]
    )
    fig_c.update_layout(
        height=380, margin=dict(l=30, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    fig_c.update_xaxes(title="Σ density", gridcolor=PAL_LINE)
    fig_c.update_yaxes(title="height (m above ground)", gridcolor=PAL_LINE)
    st.plotly_chart(fig_c, width='stretch', key="vox_c")

    # Provenance
    safe_lat = html_module.escape(f"{center_lat:.4f}")
    safe_lon = html_module.escape(f"{center_lon:.4f}")
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · OSM Overpass + Open Topo Data · centre {safe_lat}, {safe_lon} · "
        f"voxel grid {nz}×{ny}×{nx} · {len(structs):,} structures · ground {g_elev:,.0f} m · "
        f"computed {_dt.datetime.now().strftime('%H:%M')}</div>",
        unsafe_allow_html=True,
    )


__all__ = ["render_voxel_cosmos_tab", "fetch_structures", "voxelize_structures"]
