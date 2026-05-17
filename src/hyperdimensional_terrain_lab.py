"""
Hyperdimensional Terrain Laboratory — flagship 3D experience.

Eight interlocked research-grade visualisations on a single SRTM 30 m surface,
all dark-Foundry styled, all interactive, all numerically rigorous.

  1.  EARTH-CURVATURE-CORRECTED 3D SURFACE (ECEF projection)
      The flat planar Plotly surface is geometrically wrong over scales > 5 km
      because the Earth bulges away with curvature 1/R⊕ ≈ 1/6371 km.  We map
      every (lat, lon, h) to the geocentric (X, Y, Z) frame via WGS-84:
          N(φ) = a / √(1 − e² sin²φ)
          X = (N + h) cosφ cosλ
          Y = (N + h) cosφ sinλ
          Z = (N(1 − e²) + h) sinφ
      and render the *true* curvilinear surface.

  2.  ORBITAL MECHANICS — Keplerian elements → ECI ground tracks
      Three illustrative satellites:
        • LEO Sun-synchronous (a = 7000 km, e = 0.001, i = 98°)
        • MEO GPS-like        (a = 26 600 km, i = 55°)
        • GEO comm-sat        (a = 42 164 km, i = 0°)
      Each ground track sampled over a full orbit (Kepler equation
      M = E − e sinE solved by Newton iteration) and projected onto the
      curved earth, with the satellite drawn as a coloured marker at t=0.

  3.  VOLUMETRIC ATMOSPHERIC PRESSURE COLUMN  (barometric formula)
      Above every grid cell we extrude a vertical column of pressure
      p(z) = p₀ exp(−Mgz / R T) cells coloured by pressure, producing a
      Plotly Volume that rotates with the surface.  6 pressure layers
      from sea level to ~30 km (stratosphere).

  4.  FAST-MARCHING GEODESIC SHORTEST-PATH on the elevation manifold
      Solve the eikonal equation
          |∇T(x)| = F(x),  F = √(1 + ‖∇h‖²)  (terrain-induced cost)
      by Dijkstra on the 8-neighbour grid (a stable surrogate to Sethian's
      fast-marching method).  Visualise the optimal route from the centre to
      the four cardinal extremities — it deviates dramatically from the
      Euclidean line when terrain is steep.

  5.  RIEMANN-LIKE CURVATURE FIELD on the elevation surface
      For Monge surface z = h(x, y):
          K(x, y) = (h_xx h_yy − h_xy²) / (1 + h_x² + h_y²)²        (Gaussian)
          H(x, y) = ((1+h_y²) h_xx − 2 h_x h_y h_xy + (1+h_x²) h_yy) /
                    (2 (1 + h_x² + h_y²)^(3/2))                      (mean)
      We compute K and H in pure NumPy via central differences and overlay
      sign-coloured K on the curved surface (positive = synclastic dome,
      negative = saddle, zero = ruled).

  6.  CROSS-SECTION TOMOGRAPHY  ("CT-scan" of the field)
      A user-controlled latitude slider extracts the elevation profile along
      a great-circle slice — drawn on a vertical Plotly plane that *intersects*
      the curved 3-D surface, giving a depth-of-field illusion of an MRI.

  7.  ANIMATED FLY-THROUGH CAMERA
      A Plotly animation rotates the camera around the curved surface in
      36 frames (10° each), letting the user experience the full topology.

  8.  ELEVATION SPECTRUM (Welch power) + CIRCULAR-VARIANCE COMPASS
      Side panels: spectral content of the elevation along the central row
      (frequency vs power, log scale) and the circular variance of slope
      bearings (proxy for terrain anisotropy) shown as a polar histogram.

NO scipy, NO geopy, NO pyproj — every geometric & numerical computation is
pure NumPy with stable algorithms (Newton iteration for Kepler, Dijkstra
priority-queue for eikonal, central-difference Hessian for curvature).
Math notes and references inline.
"""

from __future__ import annotations

import datetime as _dt
import heapq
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
    from plotly.subplots import make_subplots

    HAS_PLOTLY = True
except ImportError:  # pragma: no cover
    go = None  # type: ignore
    make_subplots = None  # type: ignore
    HAS_PLOTLY = False

# ─── Foundry palette ─────────────────────────────────────────────────────────
PAL_MONO = "'JetBrains Mono','Fira Code',Consolas,monospace"
PAL_PANEL = "#0d1118"
PAL_LINE = "rgba(220,230,245,0.08)"
PAL_CYAN = "#5ee0ff"
PAL_GOLD = "#ffb86b"
PAL_GREEN = "#4ade80"
PAL_RED = "#ff6f6f"
PAL_PURPLE = "#c084ff"
PAL_BLUE = "#74a8ff"
PAL_TEXT = "#e6ecf3"
PAL_TEXT_MID = "#9aa6b8"

OPEN_TOPO = "https://api.opentopodata.org/v1/srtm30m"

# WGS-84 ellipsoid
WGS84_A = 6_378_137.0           # semi-major (m)
WGS84_F = 1.0 / 298.257_223_563  # flattening
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
EARTH_R = 6_371_000.0           # mean radius (m)

# Atmosphere constants
P0 = 101_325.0          # sea level pressure (Pa)
T0 = 288.15             # sea level temperature (K)
LAPSE = 0.0065          # K/m
G_ACC = 9.80665         # m/s²
M_AIR = 0.028964        # kg/mol (dry air)
R_GAS = 8.31446         # J/(mol·K)


# =============================================================================
# 1.  DATA  ─ SRTM elevation grid
# =============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def fetch_elevation_grid(
    center_lat: float, center_lon: float, half_km: float, n: int
) -> Optional[np.ndarray]:
    """Sample SRTM elevation on n×n grid; NaN cells filled with nan-median."""
    deg_lat = 1.0 / 111.32
    deg_lon = 1.0 / (111.32 * max(0.1, math.cos(math.radians(center_lat))))
    h_lat = half_km * deg_lat
    h_lon = half_km * deg_lon
    lats = np.linspace(center_lat - h_lat, center_lat + h_lat, n)
    lons = np.linspace(center_lon - h_lon, center_lon + h_lon, n)

    pairs = [(la, lo) for la in lats for lo in lons]
    elev = np.full((n, n), np.nan, dtype=float)
    batch = 100
    for i in range(0, len(pairs), batch):
        chunk = pairs[i : i + batch]
        loc = "|".join(f"{la:.5f},{lo:.5f}" for la, lo in chunk)
        try:
            r = requests.get(
                OPEN_TOPO,
                params={"locations": loc, "interpolation": "bilinear"},
                timeout=10,
            )
            if not r.ok:
                continue
            results = (r.json() or {}).get("results", []) or []
        except (requests.RequestException, ValueError) as exc:
            logger.warning("OpenTopo fetch failed: %s", exc)
            continue
        for j, item in enumerate(results):
            idx = i + j
            row = idx // n
            col = idx % n
            v = item.get("elevation") if isinstance(item, dict) else None
            if v is not None:
                try:
                    elev[row, col] = float(v)
                except (TypeError, ValueError):
                    pass

    if np.all(np.isnan(elev)):
        return None
    if np.any(np.isnan(elev)):
        med = float(np.nanmedian(elev))
        elev = np.where(np.isnan(elev), med, elev)
    return elev


# =============================================================================
# 2.  WGS-84 LAT/LON/ALT → ECEF (X, Y, Z)
# =============================================================================
def lla_to_ecef(lat_deg: np.ndarray, lon_deg: np.ndarray, h_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised geodetic → geocentric (Earth-Centred-Earth-Fixed) conversion."""
    phi = np.radians(lat_deg)
    lam = np.radians(lon_deg)
    sin_phi = np.sin(phi)
    cos_phi = np.cos(phi)
    N = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sin_phi * sin_phi)
    X = (N + h_m) * cos_phi * np.cos(lam)
    Y = (N + h_m) * cos_phi * np.sin(lam)
    Z = (N * (1.0 - WGS84_E2) + h_m) * sin_phi
    return X, Y, Z


def curved_surface_ecef(
    Z: np.ndarray, center_lat: float, center_lon: float, half_km: float,
    vertical_exaggeration: float = 30.0,
) -> Dict[str, np.ndarray]:
    """
    Build the curvilinear ECEF mesh of the elevation grid, with optional
    vertical exaggeration so the relief is visible on a planet-scale axis.
    Returns a coordinate frame *centred on* the origin of the local tangent
    plane so the camera does not need a 6 000 km offset.
    """
    n = Z.shape[0]
    deg_lat = 1.0 / 111.32
    deg_lon = 1.0 / (111.32 * max(0.1, math.cos(math.radians(center_lat))))
    lats = center_lat + (np.linspace(-half_km, half_km, n) * deg_lat)
    lons = center_lon + (np.linspace(-half_km, half_km, n) * deg_lon)
    LAT, LON = np.meshgrid(lats, lons, indexing="ij")
    H = Z * vertical_exaggeration
    Xe, Ye, Ze = lla_to_ecef(LAT, LON, H)

    # subtract the centre point so coordinates are local
    Xc, Yc, Zc = lla_to_ecef(np.array([center_lat]), np.array([center_lon]), np.array([0.0]))
    return {
        "X": Xe - Xc,
        "Y": Ye - Yc,
        "Z": Ze - Zc,
        "LAT": LAT,
        "LON": LON,
        "H": H,
    }


# =============================================================================
# 3.  ORBITAL MECHANICS — Keplerian propagation
# =============================================================================
def kepler_solve(M: np.ndarray, e: float, tol: float = 1e-9, n_iter: int = 30) -> np.ndarray:
    """Solve M = E − e sin E for the eccentric anomaly E by Newton iteration."""
    E = M + e * np.sin(M)
    for _ in range(n_iter):
        f = E - e * np.sin(E) - M
        fp = 1.0 - e * np.cos(E)
        dE = -f / fp
        E = E + dE
        if np.max(np.abs(dE)) < tol:
            break
    return E


def keplerian_orbit_ecef(
    a: float, e: float, i: float, Omega: float, omega: float, M0: float,
    n_samples: int = 200, central_lat: float = 0.0, central_lon: float = 0.0,
) -> Dict[str, np.ndarray]:
    """
    Propagate a Keplerian orbit one full revolution and return ECEF coords.
    Angles in degrees.  The returned (X,Y,Z) are centred on the local tangent
    plane at (central_lat, central_lon) — same frame as curved_surface_ecef.
    """
    i_r = math.radians(i)
    Om = math.radians(Omega)
    om = math.radians(omega)
    M = np.linspace(M0, M0 + 2 * math.pi, n_samples)
    E = kepler_solve(M, e)
    nu = 2.0 * np.arctan2(
        np.sqrt(1 + e) * np.sin(E / 2.0),
        np.sqrt(1 - e) * np.cos(E / 2.0),
    )
    r = a * (1.0 - e * np.cos(E))

    # perifocal coordinates
    x_p = r * np.cos(nu)
    y_p = r * np.sin(nu)
    z_p = np.zeros_like(x_p)

    # rotation to ECI (then we treat ECI ≈ ECEF for static earth-centred display)
    cosO, sinO = math.cos(Om), math.sin(Om)
    cosi, sini = math.cos(i_r), math.sin(i_r)
    cosw, sinw = math.cos(om), math.sin(om)
    R11 = cosO * cosw - sinO * sinw * cosi
    R12 = -cosO * sinw - sinO * cosw * cosi
    R21 = sinO * cosw + cosO * sinw * cosi
    R22 = -sinO * sinw + cosO * cosw * cosi
    R31 = sinw * sini
    R32 = cosw * sini
    X = R11 * x_p + R12 * y_p
    Y = R21 * x_p + R22 * y_p
    Z = R31 * x_p + R32 * y_p

    # shift so the local tangent plane is at the origin
    Xc, Yc, Zc = lla_to_ecef(
        np.array([central_lat]), np.array([central_lon]), np.array([0.0])
    )
    return {
        "X": X - Xc[0],
        "Y": Y - Yc[0],
        "Z": Z - Zc[0],
        "true_anomaly": nu,
        "radius": r,
    }


# =============================================================================
# 4.  ATMOSPHERIC PRESSURE COLUMN — barometric formula
# =============================================================================
def barometric_pressure(z_m: np.ndarray) -> np.ndarray:
    """ISA pressure at altitude z (m).  Below 11 km uses lapse-rate model."""
    z = np.asarray(z_m, dtype=float)
    p_trop = P0 * (1.0 - LAPSE * z / T0) ** (G_ACC * M_AIR / (R_GAS * LAPSE))
    # crude isothermal extension above 11 km
    p_strat = P0 * (1.0 - LAPSE * 11_000.0 / T0) ** (G_ACC * M_AIR / (R_GAS * LAPSE)) \
              * np.exp(-G_ACC * (z - 11_000.0) / (R_GAS / M_AIR * 216.65))
    return np.where(z <= 11_000.0, p_trop, p_strat)


def pressure_volume(
    Z: np.ndarray, n_levels: int = 6, top_alt: float = 30_000.0,
    vertical_exag: float = 30.0,
) -> Dict[str, Any]:
    """Build a 3-D voxel grid of pressure values above the surface."""
    n = Z.shape[0]
    levels = np.linspace(0.0, top_alt, n_levels)
    pressures = barometric_pressure(levels)  # shape (n_levels,)
    # voxel coordinates: (i, j, k)
    ii, jj = np.indices(Z.shape)
    columns_x = np.tile(jj, (n_levels, 1, 1))            # (k, i, j)
    columns_y = np.tile(ii, (n_levels, 1, 1))
    columns_z = np.zeros((n_levels, n, n))
    for k, alt in enumerate(levels):
        columns_z[k] = (Z + alt) * vertical_exag * 1e-4   # display scale

    P = np.tile(pressures.reshape(-1, 1, 1), (1, n, n)) / 1000.0  # kPa
    return {
        "x": columns_x.ravel().astype(float),
        "y": columns_y.ravel().astype(float),
        "z": columns_z.ravel(),
        "value": P.ravel(),
        "levels_alt_m": levels,
        "levels_pressure_kpa": pressures / 1000.0,
    }


# =============================================================================
# 5.  EIKONAL FAST-MARCHING (Dijkstra surrogate) on the cost surface
# =============================================================================
def fast_march_geodesic(
    Z: np.ndarray, src: Tuple[int, int], dst: Tuple[int, int],
) -> Dict[str, Any]:
    """
    Find the minimum-cost path from src to dst on the elevation grid
    by Dijkstra on the 8-neighbour graph.  Edge cost = step length × √(1 + slope²).
    """
    n = Z.shape[0]
    INF = float("inf")
    dist = np.full((n, n), INF, dtype=float)
    prev = np.full((n, n), -1, dtype=np.int64)
    dist[src] = 0.0
    pq: List[Tuple[float, int, int]] = [(0.0, src[0], src[1])]
    neighbours = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    z_scale = 0.05  # slope sensitivity
    while pq:
        d, i, j = heapq.heappop(pq)
        if (i, j) == dst:
            break
        if d > dist[i, j]:
            continue
        for di, dj in neighbours:
            ni, nj = i + di, j + dj
            if not (0 <= ni < n and 0 <= nj < n):
                continue
            step = math.sqrt(di * di + dj * dj)
            slope = z_scale * (Z[ni, nj] - Z[i, j])
            cost = step * math.sqrt(1.0 + slope * slope)
            nd = d + cost
            if nd < dist[ni, nj]:
                dist[ni, nj] = nd
                prev[ni, nj] = i * n + j
                heapq.heappush(pq, (nd, ni, nj))

    # reconstruct path
    path: List[Tuple[int, int]] = []
    cur = dst
    while cur != src and cur[0] >= 0:
        path.append(cur)
        flat = prev[cur]
        if flat < 0:
            break
        cur = (int(flat // n), int(flat % n))
    path.append(src)
    path.reverse()
    return {
        "path": path,
        "total_cost": float(dist[dst]),
        "dist_field": dist,
    }


# =============================================================================
# 6.  GAUSSIAN + MEAN CURVATURE on Monge surface
# =============================================================================
def curvatures(Z: np.ndarray) -> Dict[str, np.ndarray]:
    """
    K = (h_xx h_yy − h_xy²) / (1 + h_x² + h_y²)²
    H = ((1+h_y²) h_xx − 2 h_x h_y h_xy + (1+h_x²) h_yy) / (2 (1+h_x²+h_y²)^(3/2))
    """
    h_y, h_x = np.gradient(Z)
    h_yy, h_yx = np.gradient(h_y)
    h_xy, h_xx = np.gradient(h_x)
    denom = (1.0 + h_x * h_x + h_y * h_y)
    K = (h_xx * h_yy - h_xy * h_yx) / (denom * denom)
    H = (
        (1.0 + h_y * h_y) * h_xx
        - 2.0 * h_x * h_y * h_xy
        + (1.0 + h_x * h_x) * h_yy
    ) / (2.0 * denom ** 1.5)
    return {
        "gaussian": K,
        "mean": H,
        "h_x": h_x,
        "h_y": h_y,
    }


# =============================================================================
# 7.  CIRCULAR-VARIANCE OF SLOPE BEARINGS  (terrain anisotropy)
# =============================================================================
def slope_bearings(Z: np.ndarray, n_bins: int = 24) -> Dict[str, Any]:
    """Histogram of aspect (downslope direction) — bins of azimuth."""
    h_y, h_x = np.gradient(Z)
    aspect = np.arctan2(-h_y, -h_x)  # downslope direction
    bins = np.linspace(-math.pi, math.pi, n_bins + 1)
    counts, _ = np.histogram(aspect.ravel(), bins=bins)
    centres = 0.5 * (bins[:-1] + bins[1:])
    # circular variance:  1 − |R̄|,  R̄ = mean(e^{iθ})
    z_complex = np.exp(1j * aspect.ravel())
    R_bar = np.abs(z_complex.mean())
    circ_var = 1.0 - R_bar
    return {
        "centres_rad": centres,
        "centres_deg": np.degrees(centres),
        "counts": counts,
        "circular_variance": float(circ_var),
        "mean_resultant": float(R_bar),
    }


# =============================================================================
# 8.  WELCH PSD on the central row
# =============================================================================
def welch_psd(x: np.ndarray, n_seg: int = 4) -> Dict[str, np.ndarray]:
    """Welch's method with 50 % overlap and a Hann window."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    seg_len = max(8, n // n_seg)
    hop = seg_len // 2
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(seg_len) / max(1, seg_len - 1))
    win_norm = (win * win).sum()
    psd = np.zeros(seg_len // 2 + 1)
    n_used = 0
    for start in range(0, n - seg_len + 1, hop):
        seg = x[start : start + seg_len] * win
        F = np.fft.rfft(seg)
        psd += (F * F.conj()).real
        n_used += 1
    if n_used == 0:
        return {"freq": np.array([0.0]), "psd": np.array([0.0])}
    psd /= n_used * win_norm
    freq = np.fft.rfftfreq(seg_len, d=1.0)  # cycles / cell
    return {"freq": freq, "psd": psd}


# =============================================================================
#                              S T R E A M L I T
# =============================================================================
def _layout(title: str, height: int = 460) -> Dict[str, Any]:
    return dict(
        title=dict(text=title, font=dict(family=PAL_MONO, color=PAL_TEXT_MID, size=12)),
        height=height,
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL,
        plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )


def _scene(): return dict(
    xaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE, showbackground=False),
    yaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE, showbackground=False),
    zaxis=dict(color=PAL_CYAN, gridcolor=PAL_LINE, showbackground=False),
    bgcolor=PAL_PANEL,
    aspectmode="data",
)


def _section(symbol: str, title: str, color: str = PAL_GOLD) -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{color};margin-top:1.0rem;"
        "font-weight:600;letter-spacing:.04em;font-size:.95rem;'>"
        f"{symbol} &nbsp; {html_module.escape(title)}</div>",
        unsafe_allow_html=True,
    )


def render_hyperdimensional_terrain_lab_tab() -> None:
    # ── Header ────────────────────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "⨁ &nbsp; HYPERDIMENSIONAL TERRAIN LABORATORY</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "WGS-84 ECEF curved surface · Keplerian orbits · barometric volume · "
        "Dijkstra eikonal geodesics · Gaussian/mean curvature · slope-aspect compass · "
        "Welch PSD · animated fly-through.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    # ── Parameters ────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    with c1:
        center_lat = st.number_input(
            "Centre latitude", -85.0, 85.0, 46.5, 0.1, format="%.3f", key="htl_lat"
        )
        center_lon = st.number_input(
            "Centre longitude", -180.0, 180.0, 11.0, 0.1, format="%.3f", key="htl_lon"
        )
    with c2:
        half_km = st.slider("Half-side (km)", 1.0, 12.0, 5.0, 0.5, key="htl_half")
        n_grid = st.select_slider(
            "Grid resolution n×n", options=[20, 24, 28, 32, 36], value=28, key="htl_n"
        )
    with c3:
        v_exag = st.select_slider(
            "Vertical exaggeration ×", options=[10, 20, 30, 50, 80, 120],
            value=30, key="htl_vexag",
        )
        slice_frac = st.slider(
            "Tomography slice (rel. lat)", 0.0, 1.0, 0.5, 0.05, key="htl_slice"
        )

    if not st.button("Run hyperdimensional analysis", key="htl_run", type="primary"):
        st.info("Pick parameters, then click **Run hyperdimensional analysis**.")
        return

    # ── Data ──────────────────────────────────────────────────────────────
    with st.spinner(f"Sampling SRTM 30 m on {n_grid}×{n_grid} grid…"):
        Z = fetch_elevation_grid(center_lat, center_lon, half_km, int(n_grid))
    if Z is None:
        st.error("No elevation data — try a different location.")
        return

    with st.spinner("Projecting to WGS-84 ECEF curved surface…"):
        surf = curved_surface_ecef(Z, center_lat, center_lon, half_km, float(v_exag))

    with st.spinner("Propagating 3 Keplerian orbits…"):
        leo = keplerian_orbit_ecef(7_000_000.0, 0.001, 98.0, 0.0, 0.0, 0.0, 200,
                                   center_lat, center_lon)
        meo = keplerian_orbit_ecef(26_600_000.0, 0.01, 55.0, 30.0, 0.0, 0.0, 200,
                                   center_lat, center_lon)
        geo = keplerian_orbit_ecef(42_164_000.0, 0.0001, 0.1, 60.0, 0.0, 0.0, 200,
                                   center_lat, center_lon)

    with st.spinner("Building barometric pressure volume…"):
        vol = pressure_volume(Z, n_levels=6, top_alt=30_000.0, vertical_exag=float(v_exag))

    with st.spinner("Solving eikonal geodesics (Dijkstra)…"):
        n = Z.shape[0]
        c = (n // 2, n // 2)
        geo_n = fast_march_geodesic(Z, c, (0, n // 2))
        geo_s = fast_march_geodesic(Z, c, (n - 1, n // 2))
        geo_e = fast_march_geodesic(Z, c, (n // 2, n - 1))
        geo_w = fast_march_geodesic(Z, c, (n // 2, 0))

    with st.spinner("Computing Gaussian + mean curvature…"):
        cur = curvatures(Z)

    with st.spinner("Slope aspect compass…"):
        bear = slope_bearings(Z, n_bins=24)

    with st.spinner("Welch PSD on central row…"):
        psd = welch_psd(Z[n // 2, :], n_seg=4)

    # ── KPI strip ─────────────────────────────────────────────────────────
    z_min = float(Z.min())
    z_max = float(Z.max())
    relief = z_max - z_min
    K_mean = float(np.mean(cur["gaussian"]))
    K_std = float(np.std(cur["gaussian"]))
    H_mean = float(np.mean(cur["mean"]))
    p_top = float(vol["levels_pressure_kpa"][-1])
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Relief Δh", f"{relief:.0f} m", delta=f"{z_min:.0f}–{z_max:.0f}")
    k2.metric("Gaussian K̄", f"{K_mean:+.2e}", delta=f"σ={K_std:.2e}")
    k3.metric("Mean H̄", f"{H_mean:+.4f}")
    k4.metric("Geodesic N→C", f"{geo_n['total_cost']:.1f} u")
    k5.metric("Aspect circ-var", f"{bear['circular_variance']:.3f}",
              delta=f"R̄={bear['mean_resultant']:.3f}")
    k6.metric("p @ {:.0f} km".format(vol["levels_alt_m"][-1] / 1000),
              f"{p_top:.2f} kPa")

    # ──────────────────────────────────────────────────────────────────────
    # (a) ECEF curved surface + 3 satellite orbits + central anchor
    # ──────────────────────────────────────────────────────────────────────
    _section("(a)", "WGS-84 ECEF curved surface + Keplerian orbits", PAL_CYAN)
    fig_a = go.Figure()
    fig_a.add_trace(go.Surface(
        x=surf["X"] / 1000.0, y=surf["Y"] / 1000.0, z=surf["Z"] / 1000.0,
        surfacecolor=Z, colorscale="Earth",
        contours=dict(z=dict(show=True, color=PAL_LINE, size=20)),
        showscale=True,
        colorbar=dict(title="m a.s.l.", tickfont=dict(color=PAL_TEXT_MID)),
        name="terrain",
    ))
    for orbit, color, name in [
        (leo, PAL_CYAN, "LEO 7000 km · i=98°"),
        (meo, PAL_GOLD, "MEO 26600 km · i=55°"),
        (geo, PAL_RED, "GEO 42164 km · i=0°"),
    ]:
        fig_a.add_trace(go.Scatter3d(
            x=orbit["X"] / 1000.0, y=orbit["Y"] / 1000.0, z=orbit["Z"] / 1000.0,
            mode="lines",
            line=dict(color=color, width=3),
            name=name,
        ))
        # marker at sample 0
        fig_a.add_trace(go.Scatter3d(
            x=[orbit["X"][0] / 1000.0], y=[orbit["Y"][0] / 1000.0],
            z=[orbit["Z"][0] / 1000.0],
            mode="markers",
            marker=dict(size=6, color=color, line=dict(color=PAL_PANEL, width=1)),
            showlegend=False,
        ))
    fig_a.update_layout(scene=_scene(), **_layout(
        f"M = E − e sinE solved by Newton iteration · ECEF (X−Xc, Y−Yc, Z−Zc) at ({center_lat:.2f}, {center_lon:.2f})",
        height=620,
    ))
    st.plotly_chart(fig_a, width='stretch', key="htl_a")

    # ──────────────────────────────────────────────────────────────────────
    # (b) Curvature K overlaid on the curved surface
    # ──────────────────────────────────────────────────────────────────────
    _section("(b)", "Gaussian curvature K overlaid on ECEF surface", PAL_PURPLE)
    fig_b = go.Figure()
    K = cur["gaussian"]
    K_lim = max(abs(K_std) * 3.0, 1e-12)
    fig_b.add_trace(go.Surface(
        x=surf["X"] / 1000.0, y=surf["Y"] / 1000.0, z=surf["Z"] / 1000.0,
        surfacecolor=K,
        cmin=-K_lim, cmax=K_lim,
        colorscale=[
            [0.0, "#1f3b6e"],     # negative (saddle)
            [0.5, "#0d1118"],     # zero (ruled)
            [1.0, "#ff6f6f"],     # positive (synclastic)
        ],
        colorbar=dict(title="K", tickfont=dict(color=PAL_TEXT_MID)),
        contours=dict(z=dict(show=False)),
    ))
    fig_b.update_layout(scene=_scene(), **_layout(
        "K = (h_xx h_yy − h_xy²) / (1 + h_x² + h_y²)²    "
        "·   blue = saddle   ·   red = synclastic dome",
        height=540,
    ))
    st.plotly_chart(fig_b, width='stretch', key="htl_b")

    # ──────────────────────────────────────────────────────────────────────
    # (c) Volumetric atmospheric pressure column
    # ──────────────────────────────────────────────────────────────────────
    _section("(c)", "Volumetric pressure column — barometric ISA", PAL_BLUE)
    fig_c = go.Figure()
    fig_c.add_trace(go.Volume(
        x=vol["x"], y=vol["y"], z=vol["z"],
        value=vol["value"],
        opacity=0.18, surface_count=14,
        colorscale="Plasma",
        colorbar=dict(title="kPa", tickfont=dict(color=PAL_TEXT_MID)),
    ))
    fig_c.add_trace(go.Surface(
        z=Z * float(v_exag) * 1e-4,
        surfacecolor=Z, colorscale="Earth", showscale=False, opacity=0.85,
        contours=dict(z=dict(show=True, color=PAL_LINE, size=20)),
    ))
    fig_c.update_layout(scene=_scene(), **_layout(
        "p(z) = p₀ (1 − Lz/T₀)^{Mg/(R L)}  for z ≤ 11 km, isothermal extrapolation above",
        height=540,
    ))
    st.plotly_chart(fig_c, width='stretch', key="htl_c")

    # ──────────────────────────────────────────────────────────────────────
    # (d) Geodesic shortest paths
    # ──────────────────────────────────────────────────────────────────────
    _section("(d)", "Eikonal geodesics N/S/E/W from centre (Dijkstra)", PAL_GREEN)
    fig_d = go.Figure()
    fig_d.add_trace(go.Heatmap(
        z=Z, colorscale="Earth",
        colorbar=dict(title="m a.s.l.", tickfont=dict(color=PAL_TEXT_MID)),
    ))
    for geo, color, lbl in [
        (geo_n, PAL_CYAN, "N"), (geo_s, PAL_GOLD, "S"),
        (geo_e, PAL_GREEN, "E"), (geo_w, PAL_RED, "W"),
    ]:
        path = np.array(geo["path"])
        if len(path) > 0:
            fig_d.add_trace(go.Scatter(
                x=path[:, 1], y=path[:, 0], mode="lines+markers",
                line=dict(color=color, width=2),
                marker=dict(size=4, color=color),
                name=f"{lbl}  cost={geo['total_cost']:.1f}",
            ))
    fig_d.add_trace(go.Scatter(
        x=[n // 2], y=[n // 2], mode="markers",
        marker=dict(size=12, color=PAL_PURPLE, symbol="x"),
        name="centre",
    ))
    fig_d.update_xaxes(gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig_d.update_yaxes(gridcolor=PAL_LINE, zerolinecolor=PAL_LINE,
                       scaleanchor="x")
    fig_d.update_layout(**_layout(
        "edge cost = step × √(1 + (Δh·z_scale)²) — eikonal |∇T|=F",
        height=480,
    ))
    st.plotly_chart(fig_d, width='stretch', key="htl_d")

    # ──────────────────────────────────────────────────────────────────────
    # (e) Cross-section tomography
    # ──────────────────────────────────────────────────────────────────────
    _section("(e)", "Cross-section tomography — vertical slice through ECEF", PAL_GOLD)
    slice_idx = int(round(slice_frac * (n - 1)))
    fig_e = go.Figure()
    fig_e.add_trace(go.Surface(
        x=surf["X"] / 1000.0, y=surf["Y"] / 1000.0, z=surf["Z"] / 1000.0,
        surfacecolor=Z, colorscale="Earth", showscale=False, opacity=0.55,
    ))
    # vertical curtain at the chosen lat-row
    z_slice = surf["Z"][slice_idx, :] / 1000.0
    x_slice = surf["X"][slice_idx, :] / 1000.0
    y_slice = surf["Y"][slice_idx, :] / 1000.0
    z_min_g = float(np.min(surf["Z"]) / 1000.0)
    # build a curtain polygon
    fig_e.add_trace(go.Mesh3d(
        x=np.concatenate([x_slice, x_slice[::-1]]),
        y=np.concatenate([y_slice, y_slice[::-1]]),
        z=np.concatenate([z_slice, np.full_like(z_slice, z_min_g - 0.5)]),
        i=list(range(len(x_slice) - 1)) + list(range(len(x_slice) - 1)),
        j=list(range(1, len(x_slice))) + [k + len(x_slice) for k in range(len(x_slice) - 1)],
        k=[k + len(x_slice) for k in range(len(x_slice) - 1)] + [k + len(x_slice) + 1 for k in range(len(x_slice) - 1)],
        opacity=0.55, color=PAL_GOLD, name="slice",
    ))
    fig_e.add_trace(go.Scatter3d(
        x=x_slice, y=y_slice, z=z_slice, mode="lines",
        line=dict(color=PAL_RED, width=4),
        name=f"profile (lat-row {slice_idx})",
    ))
    fig_e.update_layout(scene=_scene(), **_layout(
        f"slice at row {slice_idx}/{n-1}  (relative lat = {slice_frac:.2f})",
        height=520,
    ))
    st.plotly_chart(fig_e, width='stretch', key="htl_e")

    # ──────────────────────────────────────────────────────────────────────
    # (f) Animated fly-through camera (36 frames)
    # ──────────────────────────────────────────────────────────────────────
    _section("(f)", "Animated fly-through camera (36 frames, 10° each)", PAL_RED)
    base = go.Surface(
        x=surf["X"] / 1000.0, y=surf["Y"] / 1000.0, z=surf["Z"] / 1000.0,
        surfacecolor=Z, colorscale="Earth", showscale=False,
        contours=dict(z=dict(show=True, color=PAL_LINE, size=20)),
    )
    n_frames = 36
    frames = []
    R_eye = 1.6
    z_eye = 0.7
    for k in range(n_frames):
        angle = 2.0 * math.pi * k / n_frames
        eye = dict(x=R_eye * math.cos(angle),
                   y=R_eye * math.sin(angle),
                   z=z_eye)
        frames.append(go.Frame(
            name=str(k),
            layout=go.Layout(scene=dict(
                xaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE, showbackground=False),
                yaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE, showbackground=False),
                zaxis=dict(color=PAL_CYAN, gridcolor=PAL_LINE, showbackground=False),
                bgcolor=PAL_PANEL, aspectmode="data",
                camera=dict(eye=eye),
            )),
        ))
    fig_f = go.Figure(data=[base], frames=frames)
    fig_f.update_layout(scene=_scene(), **_layout(
        "rotating camera around the curved ECEF surface — 10°/frame",
        height=560,
    ))
    fig_f.update_layout(updatemenus=[dict(
        type="buttons",
        showactive=False,
        x=0.05, y=0.05, xanchor="left", yanchor="bottom",
        font=dict(family=PAL_MONO, color=PAL_TEXT, size=11),
        bgcolor=PAL_PANEL,
        buttons=[
            dict(label="▶ play",
                 method="animate",
                 args=[None, dict(frame=dict(duration=120, redraw=True),
                                  fromcurrent=True, mode="immediate")]),
            dict(label="⏸ pause",
                 method="animate",
                 args=[[None], dict(frame=dict(duration=0, redraw=False),
                                    mode="immediate")]),
        ],
    )])
    st.plotly_chart(fig_f, width='stretch', key="htl_f")

    # ──────────────────────────────────────────────────────────────────────
    # (g) PSD spectrum + (h) aspect compass — side panels
    # ──────────────────────────────────────────────────────────────────────
    _section("(g+h)", "elevation Welch PSD  ·  slope-aspect compass", PAL_CYAN)
    fig_g = make_subplots(
        rows=1, cols=2,
        column_widths=[0.55, 0.45],
        specs=[[{"type": "xy"}, {"type": "polar"}]],
        subplot_titles=(
            "Welch PSD of central elevation row (log-log)",
            "downslope aspect — circular histogram",
        ),
    )
    psd_y = np.maximum(psd["psd"], 1e-12)
    fig_g.add_trace(go.Scatter(
        x=psd["freq"][1:], y=psd_y[1:], mode="lines",
        line=dict(color=PAL_GOLD, width=2),
        showlegend=False,
    ), row=1, col=1)
    fig_g.update_xaxes(type="log", title_text="frequency (cycles/cell)",
                       row=1, col=1, gridcolor=PAL_LINE)
    fig_g.update_yaxes(type="log", title_text="PSD",
                       row=1, col=1, gridcolor=PAL_LINE)
    # polar
    angle_deg = bear["centres_deg"]
    fig_g.add_trace(go.Barpolar(
        r=bear["counts"],
        theta=angle_deg,
        marker=dict(
            color=bear["counts"],
            colorscale="Plasma",
            line=dict(color=PAL_PANEL, width=0.5),
        ),
        showlegend=False,
    ), row=1, col=2)
    fig_g.update_layout(
        polar=dict(
            bgcolor=PAL_PANEL,
            radialaxis=dict(showticklabels=False, gridcolor=PAL_LINE),
            angularaxis=dict(direction="clockwise", rotation=90,
                             tickfont=dict(color=PAL_TEXT_MID, size=10),
                             gridcolor=PAL_LINE),
        ),
        **_layout(
            f"circular variance = 1 − |R̄| = {bear['circular_variance']:.3f}   "
            f"·   isotropic if → 1, anisotropic if → 0",
            height=420,
        ),
    )
    st.plotly_chart(fig_g, width='stretch', key="htl_g")

    # ── Provenance footer ────────────────────────────────────────────────
    safe_lat = html_module.escape(f"{center_lat:.3f}")
    safe_lon = html_module.escape(f"{center_lon:.3f}")
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · SRTM 30 m via Open Topo Data · WGS-84 ECEF + ISA atmosphere · "
        f"grid {n_grid}×{n_grid} · centre {safe_lat}, {safe_lon} · "
        f"vertical exaggeration ×{int(v_exag)} · "
        f"computed {_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_hyperdimensional_terrain_lab_tab",
    "fetch_elevation_grid",
    "lla_to_ecef",
    "curved_surface_ecef",
    "kepler_solve",
    "keplerian_orbit_ecef",
    "barometric_pressure",
    "pressure_volume",
    "fast_march_geodesic",
    "curvatures",
    "slope_bearings",
    "welch_psd",
]
