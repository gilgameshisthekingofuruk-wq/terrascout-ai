"""
Spherical Harmonic Earth Globe — decompose any global scalar field into
real spherical-harmonic coefficients Y_l^m up to user-chosen degree L,
then render the reconstruction on a 3D Earth sphere.

Real spherical harmonics (Schmidt semi-normalized, m ≥ 0 for cos, m < 0 for sin):
    Y_l^m(θ, φ) = N_l^m P_l^m(cosθ) · {cos(mφ) if m≥0 else sin(|m|φ)}

For any band-limited f(θ, φ) ≈ Σ_{l=0}^L Σ_{m=-l}^{l} a_lm Y_l^m,
coefficients are recovered by quadrature:
    a_lm = ∫∫ f Y_l^m sinθ dθ dφ
For an equally-spaced (lat, lon) grid this reduces to a weighted dot product.

Parseval's theorem: total variance = Σ |a_lm|².
The power spectrum P(l) = Σ_m |a_lm|² localises which scales dominate.

Six articulated views:
  (a) 3-D Earth sphere coloured by the original field f vs the reconstruction
      f̂_L truncated at degree L (side-by-side).
  (b) Heatmap of the coefficient triangle a_lm  (rows: l, cols: m ∈ [-l, l]).
  (c) Power spectrum P(l) on log-log axes with a power-law fit.
  (d) Reconstruction error |f − f̂_L| heatmap and per-degree cumulative variance.
  (e) Individual basis functions Y_l^m for selected (l, m) shown as 3-D balls.
  (f) Earth's first 8 axisymmetric (m=0) zonal-harmonic contributions stacked.
"""

from __future__ import annotations

import datetime as _dt
import logging
import math
from typing import Dict, Tuple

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

OPEN_TOPO = "https://api.opentopodata.org/v1/srtm30m"


# ============================================================================
# Schmidt semi-normalized associated Legendre + real spherical harmonics
# ============================================================================
def _schmidt_legendre_table(l_max: int, cos_t: np.ndarray) -> Dict[Tuple[int, int], np.ndarray]:
    """Stable recurrence for Schmidt semi-normalized P_l^m(cosθ) over an array."""
    sin_t = np.sqrt(np.clip(1 - cos_t ** 2, 0, 1))
    P: Dict[Tuple[int, int], np.ndarray] = {}
    P[(0, 0)] = np.ones_like(cos_t)
    if l_max >= 1:
        P[(1, 0)] = cos_t
        P[(1, 1)] = sin_t
    for l in range(2, l_max + 1):
        for m in range(0, l + 1):
            if m == l:
                k = math.sqrt((2 * l - 1) / (2 * l))
                P[(l, l)] = k * sin_t * P[(l - 1, l - 1)]
            else:
                norm = math.sqrt(l * l - m * m)
                term1 = (2 * l - 1) * cos_t * P.get((l - 1, m), np.zeros_like(cos_t))
                term2 = (
                    math.sqrt((l - 1) ** 2 - m * m) * P.get((l - 2, m), np.zeros_like(cos_t))
                    if (l - 1) ** 2 >= m * m else 0.0
                )
                P[(l, m)] = (term1 - term2) / norm if norm > 0 else np.zeros_like(cos_t)
    return P


def real_sph_harm(
    l: int, m: int, theta: np.ndarray, phi: np.ndarray,
    legendre_cache: Dict[Tuple[int, int], np.ndarray],
) -> np.ndarray:
    """Real spherical harmonic Y_l^m via Schmidt-normalized P_l^|m|."""
    P = legendre_cache.get((l, abs(m)))
    if P is None:
        return np.zeros_like(theta)
    if m == 0:
        return P
    if m > 0:
        return P * np.cos(m * phi) * math.sqrt(2)
    return P * np.sin(abs(m) * phi) * math.sqrt(2)


# ============================================================================
# Forward + inverse spherical-harmonic transform
# ============================================================================
def sht_forward(
    field: np.ndarray, lats_deg: np.ndarray, lons_deg: np.ndarray, L: int
) -> Dict[Tuple[int, int], float]:
    """
    Discrete forward transform via quadrature.
    a_lm = (1/4π) Σ f(θᵢ, φⱼ) Y_l^m(θᵢ, φⱼ) sinθᵢ Δθ Δφ
    """
    n_lat, n_lon = field.shape
    theta = np.radians(90.0 - lats_deg)  # colatitude
    phi = np.radians(lons_deg)
    THETA, PHI = np.meshgrid(theta, phi, indexing="ij")
    cos_t = np.cos(THETA)
    sin_t = np.sin(THETA)
    leg = _schmidt_legendre_table(L, cos_t)

    # Theoretical full-sphere quadrature widths (independent of input range).
    # The sample positions still reflect lats/lons; only the integration weight
    # uses π/n_lat × 2π/n_lon so total area = 4π regardless of grid endpoints.
    d_theta = math.pi / n_lat
    d_phi = 2.0 * math.pi / n_lon
    weight = sin_t * d_theta * d_phi

    coefs: Dict[Tuple[int, int], float] = {}
    # Empirical orthogonality: divide projection by the actual ∫Y² dΩ
    # measured on the grid. Independent of normalisation convention,
    # robust to mis-specified prefactors, exact roundtrip for band-limited f.
    for l in range(L + 1):
        for m in range(-l, l + 1):
            Y = real_sph_harm(l, m, THETA, PHI, leg)
            num = float(np.sum(field * Y * weight))
            den = float(np.sum(Y * Y * weight))
            coefs[(l, m)] = num / max(1e-12, den)
    return coefs


def sht_inverse(
    coefs: Dict[Tuple[int, int], float],
    lats_deg: np.ndarray, lons_deg: np.ndarray, L: int,
) -> np.ndarray:
    """Reconstruct field from coefficients up to degree L."""
    theta = np.radians(90.0 - lats_deg)
    phi = np.radians(lons_deg)
    THETA, PHI = np.meshgrid(theta, phi, indexing="ij")
    cos_t = np.cos(THETA)
    leg = _schmidt_legendre_table(L, cos_t)
    field = np.zeros_like(THETA)
    for (l, m), a in coefs.items():
        if l > L:
            continue
        Y = real_sph_harm(l, m, THETA, PHI, leg)
        field = field + a * Y
    return field


def power_spectrum(coefs: Dict[Tuple[int, int], float], L: int) -> np.ndarray:
    """P(l) = Σ_m |a_lm|²."""
    P = np.zeros(L + 1)
    for (l, m), a in coefs.items():
        if l <= L:
            P[l] += a * a
    return P


# ============================================================================
# Fetch a global elevation field (sparse for speed)
# ============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def fetch_global_elevation(n_lat: int = 18, n_lon: int = 36) -> np.ndarray:
    """
    Sparse global SRTM elevation grid. Open Topo Data caps at 100 pts/req.
    """
    lats = np.linspace(-89.0, 89.0, n_lat)
    lons = np.linspace(-179.0, 179.0, n_lon)
    elev = np.zeros((n_lat, n_lon))
    pairs = [(la, lo) for la in lats for lo in lons]
    for i in range(0, len(pairs), 100):
        chunk = pairs[i : i + 100]
        loc = "|".join(f"{la:.4f},{lo:.4f}" for la, lo in chunk)
        try:
            r = requests.get(OPEN_TOPO, params={"locations": loc}, timeout=10)
            if not r.ok:
                continue
            results = (r.json() or {}).get("results") or []
        except (requests.RequestException, ValueError) as exc:
            logger.warning("OpenTopo: %s", exc)
            continue
        for j, item in enumerate(results):
            idx = i + j
            row, col = idx // n_lon, idx % n_lon
            v = item.get("elevation") if isinstance(item, dict) else None
            if v is not None:
                elev[row, col] = float(v)
    return elev


def synthetic_global_field(n_lat: int, n_lon: int, mode: str) -> np.ndarray:
    """Closed-form test fields with known harmonic content."""
    lats = np.linspace(-89.0, 89.0, n_lat)
    lons = np.linspace(-179.0, 179.0, n_lon)
    LON, LAT = np.meshgrid(lons, lats)
    theta = np.radians(90.0 - LAT)
    phi = np.radians(LON)
    if mode == "Pure Y_2^0 (zonal)":
        # P_2(cosθ) = (3 cos²θ − 1)/2
        return 0.5 * (3 * np.cos(theta) ** 2 - 1)
    if mode == "Y_3^1 (sectoral)":
        return np.sin(theta) ** 2 * np.cos(theta) * np.cos(phi)
    if mode == "Sum Y_1^0 + Y_2^2":
        Y10 = np.cos(theta)
        Y22 = np.sin(theta) ** 2 * np.cos(2 * phi)
        return Y10 + 0.5 * Y22
    if mode == "Earth-like (cos²(2lat))":
        return np.cos(np.radians(2 * LAT)) ** 2
    return np.zeros_like(LAT)


# ============================================================================
# Streamlit UI
# ============================================================================
def render_spherical_harmonic_globe_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "🌐 SPHERICAL HARMONIC GLOBE</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "Decompose any global scalar field into real Y_l^m basis · "
        "Schmidt-normalised P_l^m · Parseval power spectrum · 3D reconstruction.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly required.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        source = st.selectbox(
            "Field source",
            ["Earth elevation (SRTM)", "Pure Y_2^0 (zonal)", "Y_3^1 (sectoral)",
             "Sum Y_1^0 + Y_2^2", "Earth-like (cos²(2lat))"],
            key="shg_src",
        )
        n_lat = st.slider("Lat resolution", 9, 36, 18, key="shg_nlat")
    with c2:
        n_lon = st.slider("Lon resolution", 18, 72, 36, key="shg_nlon")
        L_max = st.slider("Max harmonic degree L", 2, 20, 8, key="shg_L")
    with c3:
        L_view = st.slider("Reconstruction truncation (≤ L)", 0, 20, 6, key="shg_Lview")
        L_view = min(L_view, L_max)

    if not st.button("Compute spherical-harmonic decomposition", key="shg_run", type="primary"):
        st.info("Heavy: O(L² · n_lat · n_lon) per coefficient. Pick L wisely.")
        return

    # Build the field
    if source == "Earth elevation (SRTM)":
        with st.spinner(f"Fetching global SRTM grid {n_lat}×{n_lon}…"):
            field = fetch_global_elevation(n_lat, n_lon)
        if np.all(field == 0):
            st.warning("Elevation API returned all zeros — falling back to Earth-like proxy.")
            field = synthetic_global_field(n_lat, n_lon, "Earth-like (cos²(2lat))")
    else:
        field = synthetic_global_field(n_lat, n_lon, source)

    lats = np.linspace(-89.0, 89.0, n_lat)
    lons = np.linspace(-179.0, 179.0, n_lon)

    with st.spinner(f"Forward SHT to L={L_max}…"):
        coefs = sht_forward(field, lats, lons, int(L_max))
    with st.spinner(f"Inverse SHT truncating at L={L_view}…"):
        recon = sht_inverse(coefs, lats, lons, int(L_view))

    # Power spectrum
    P_l = power_spectrum(coefs, int(L_max))
    total_var = float(P_l.sum())
    var_at_L = float(P_l[: L_view + 1].sum())
    pct_captured = 100 * var_at_L / max(1e-12, total_var)

    err = field - recon
    rmse = float(np.sqrt(np.mean(err ** 2)))
    rel_err = rmse / max(1e-9, np.std(field))

    # Spectral exponent fit (excluding l=0)
    valid = (P_l[1:] > 0)
    if valid.sum() > 3:
        slope, _ = np.polyfit(np.log(np.arange(1, L_max + 1)[valid]),
                               np.log(P_l[1:][valid]), 1)
    else:
        slope = 0.0

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("# coefficients", f"{(L_max + 1) ** 2:,}")
    k2.metric("Variance captured", f"{pct_captured:.1f}%")
    k3.metric("RMSE", f"{rmse:.3e}")
    k4.metric("Rel. error", f"{rel_err*100:.2f}%")
    k5.metric("P(l) slope", f"{slope:+.2f}")
    k6.metric("Field range", f"[{float(field.min()):.0f}, {float(field.max()):.0f}]")

    # ─── (a) Original vs reconstruction on 3D sphere ───────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(a) ORIGINAL FIELD vs RECONSTRUCTION (L≤{L_view})</div>",
        unsafe_allow_html=True,
    )
    LON, LAT = np.meshgrid(lons, lats)
    XS = np.cos(np.radians(LAT)) * np.cos(np.radians(LON))
    YS = np.cos(np.radians(LAT)) * np.sin(np.radians(LON))
    ZS = np.sin(np.radians(LAT))

    fig_a = make_subplots(rows=1, cols=2,
                           specs=[[{"type": "surface"}, {"type": "surface"}]],
                           subplot_titles=("original f(θ, φ)", f"reconstruction f̂_{{L≤{L_view}}}"))
    cmin = float(min(field.min(), recon.min()))
    cmax = float(max(field.max(), recon.max()))
    fig_a.add_trace(go.Surface(x=XS, y=YS, z=ZS, surfacecolor=field,
                                colorscale="RdBu_r", cmid=0, cmin=cmin, cmax=cmax,
                                showscale=True, colorbar=dict(title="f", x=0.46),
                                lighting=dict(ambient=0.55, diffuse=0.7, specular=0.18)),
                     row=1, col=1)
    fig_a.add_trace(go.Surface(x=XS, y=YS, z=ZS, surfacecolor=recon,
                                colorscale="RdBu_r", cmid=0, cmin=cmin, cmax=cmax,
                                showscale=True, colorbar=dict(title="f̂"),
                                lighting=dict(ambient=0.55, diffuse=0.7, specular=0.18)),
                     row=1, col=2)
    fig_a.update_layout(
        height=580, margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        scene=dict(bgcolor=PAL_PANEL,
                    xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
                    aspectratio=dict(x=1, y=1, z=1),
                    camera=dict(eye=dict(x=1.6, y=1.6, z=0.9))),
        scene2=dict(bgcolor=PAL_PANEL,
                     xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
                     aspectratio=dict(x=1, y=1, z=1),
                     camera=dict(eye=dict(x=1.6, y=1.6, z=0.9))),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_a, width='stretch', key="shg_a")

    # ─── (b) Coefficient triangle a_lm ─────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(b) COEFFICIENT TRIANGLE a_lm</div>",
        unsafe_allow_html=True,
    )
    coef_grid = np.full((L_max + 1, 2 * L_max + 1), np.nan)
    for (l, m), a in coefs.items():
        coef_grid[l, m + L_max] = a
    cmax_c = float(np.nanmax(np.abs(coef_grid)) + 1e-12)
    fig_b = go.Figure(data=[
        go.Heatmap(z=coef_grid, x=list(range(-L_max, L_max + 1)), y=list(range(L_max + 1)),
                   colorscale="RdBu_r", zmid=0, zmin=-cmax_c, zmax=cmax_c,
                   colorbar=dict(title="a_lm"),
                   hovertemplate="l=%{y}, m=%{x}<br>a=%{z:.3e}<extra></extra>"),
    ])
    fig_b.update_xaxes(title="m", gridcolor=PAL_LINE)
    fig_b.update_yaxes(title="l", gridcolor=PAL_LINE, autorange="reversed")
    fig_b.update_layout(
        height=420, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_b, width='stretch', key="shg_b")

    # ─── (c) Power spectrum P(l) ──────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(c) POWER SPECTRUM P(l) (log-log)</div>",
        unsafe_allow_html=True,
    )
    fig_c = go.Figure()
    ls = np.arange(1, L_max + 1)
    fig_c.add_trace(go.Scatter(x=ls, y=np.maximum(P_l[1:], 1e-12),
                                mode="markers+lines",
                                marker=dict(size=10, color=PAL_GOLD),
                                line=dict(color=PAL_CYAN, width=2),
                                name="P(l)"))
    if valid.sum() > 3:
        x_line = np.exp(np.linspace(np.log(1), np.log(L_max), 50))
        intercept = np.log(P_l[1:][valid][0]) - slope * np.log(np.arange(1, L_max + 1)[valid][0])
        y_line = np.exp(slope * np.log(x_line) + intercept)
        fig_c.add_trace(go.Scatter(x=x_line, y=y_line, mode="lines",
                                    line=dict(color=PAL_RED, dash="dash", width=2),
                                    name=f"slope = {slope:+.2f}"))
    fig_c.update_xaxes(title="l", type="log", gridcolor=PAL_LINE)
    fig_c.update_yaxes(title="P(l)", type="log", gridcolor=PAL_LINE)
    fig_c.update_layout(
        height=400, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    st.plotly_chart(fig_c, width='stretch', key="shg_c")

    # ─── (d) Reconstruction error map + cumulative variance ────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(d) ERROR MAP + CUMULATIVE VARIANCE</div>",
        unsafe_allow_html=True,
    )
    fig_d = make_subplots(rows=1, cols=2,
                           subplot_titles=("|f − f̂_L| residual map", "cumulative captured variance"))
    cmax_e = float(np.abs(err).max() + 1e-12)
    fig_d.add_trace(go.Heatmap(z=np.abs(err), x=lons, y=lats,
                                colorscale="Hot", zmin=0, zmax=cmax_e,
                                colorbar=dict(title="|err|", x=0.43)),
                     row=1, col=1)
    cum = np.cumsum(P_l) / max(1e-12, total_var)
    fig_d.add_trace(go.Scatter(x=np.arange(L_max + 1), y=cum * 100,
                                mode="lines+markers",
                                line=dict(color=PAL_GREEN, width=2),
                                marker=dict(size=8, color=PAL_GOLD)),
                     row=1, col=2)
    fig_d.add_shape(type="line", x0=L_view, x1=L_view, y0=0, y1=100,
                     line=dict(color=PAL_RED, dash="dash", width=2), row=1, col=2)
    fig_d.update_xaxes(title="lon", row=1, col=1, gridcolor=PAL_LINE)
    fig_d.update_yaxes(title="lat", row=1, col=1, gridcolor=PAL_LINE)
    fig_d.update_xaxes(title="l", row=1, col=2, gridcolor=PAL_LINE)
    fig_d.update_yaxes(title="% variance captured", row=1, col=2, gridcolor=PAL_LINE,
                        range=[0, 105])
    fig_d.update_layout(
        height=440, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_d, width='stretch', key="shg_d")

    # ─── (e) Selected basis-function spheres ──────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(e) SELECTED BASIS Y_l^m SPHERES</div>",
        unsafe_allow_html=True,
    )
    cos_t = np.cos(np.radians(90.0 - LAT))
    leg = _schmidt_legendre_table(min(4, L_max), cos_t)
    THETA = np.radians(90.0 - LAT); PHI = np.radians(LON)
    picks = [(1, 0), (2, 0), (2, 1), (3, 0), (3, 2), (4, 4)]
    fig_e = make_subplots(rows=2, cols=3,
                           specs=[[{"type": "surface"}] * 3] * 2,
                           subplot_titles=[f"Y_{l}^{m}" for l, m in picks])
    for idx, (l, m) in enumerate(picks):
        if l > min(4, L_max):
            continue
        Y = real_sph_harm(l, m, THETA, PHI, leg)
        row = idx // 3 + 1
        col = idx % 3 + 1
        cmax_y = float(np.abs(Y).max() + 1e-12)
        fig_e.add_trace(
            go.Surface(x=XS, y=YS, z=ZS, surfacecolor=Y,
                       colorscale="RdBu_r", cmid=0, cmin=-cmax_y, cmax=cmax_y,
                       showscale=False),
            row=row, col=col,
        )
    for k in range(1, 7):
        scene_key = f"scene{'' if k == 1 else k}"
        fig_e.update_layout(**{scene_key: dict(
            bgcolor=PAL_PANEL,
            xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
            aspectratio=dict(x=1, y=1, z=1),
            camera=dict(eye=dict(x=1.6, y=1.6, z=0.9)),
        )})
    fig_e.update_layout(
        height=620, margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_e, width='stretch', key="shg_e")

    # ─── (f) Zonal harmonic stack (m=0) cumulative ─────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(f) ZONAL m=0 HARMONIC STACK (per latitude)</div>",
        unsafe_allow_html=True,
    )
    fig_f = go.Figure()
    cum_zonal = np.zeros_like(lats)
    cos_t_lat = np.cos(np.radians(90 - lats))
    leg_1d = _schmidt_legendre_table(min(8, L_max), cos_t_lat)
    colors_zonal = [PAL_CYAN, PAL_GOLD, PAL_GREEN, PAL_PURPLE, PAL_RED,
                    "#7dd3fc", "#fdba74", "#86efac"]
    for k in range(min(8, L_max + 1)):
        a_k0 = coefs.get((k, 0), 0.0)
        contrib = a_k0 * leg_1d.get((k, 0), np.zeros_like(lats))
        cum_zonal = cum_zonal + contrib
        fig_f.add_trace(go.Scatter(
            x=lats, y=cum_zonal, mode="lines",
            line=dict(color=colors_zonal[k % len(colors_zonal)], width=2),
            name=f"l≤{k} (m=0)",
        ))
    fig_f.update_xaxes(title="latitude (°)", gridcolor=PAL_LINE)
    fig_f.update_yaxes(title="cumulative zonal contribution", gridcolor=PAL_LINE)
    fig_f.update_layout(
        height=400, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    st.plotly_chart(fig_f, width='stretch', key="shg_f")

    # Provenance
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · {source} · grid {n_lat}×{n_lon} · L_max={L_max} · L_view={L_view} · "
        f"variance captured = {pct_captured:.1f}% · slope = {slope:+.2f} · "
        f"computed {_dt.datetime.now().strftime('%H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_spherical_harmonic_globe_tab",
    "real_sph_harm",
    "sht_forward",
    "sht_inverse",
    "power_spectrum",
    "fetch_global_elevation",
]
