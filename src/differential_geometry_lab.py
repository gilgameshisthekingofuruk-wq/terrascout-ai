"""
Differential Geometry & Riemannian Curvature Laboratory.

Treats a real SRTM elevation field z = f(x, y) as a 2-manifold embedded
in ℝ³ (Monge patch) and computes the full apparatus of classical
differential geometry from first principles in pure NumPy:

  1. METRIC TENSOR g_ij (induced from ℝ³ embedding)
       g_11 = 1 + f_x²,   g_12 = g_21 = f_x f_y,   g_22 = 1 + f_y²
       g = det(g_ij) = 1 + f_x² + f_y²

  2. INVERSE METRIC g^ij = (1/g) · adj(g_ij)

  3. CHRISTOFFEL SYMBOLS OF THE SECOND KIND Γ^k_ij
       Γ^k_ij = ½ g^kl (∂_i g_jl + ∂_j g_il − ∂_l g_ij)

  4. RIEMANN CURVATURE TENSOR R^l_ijk
       R^l_ijk = ∂_i Γ^l_jk − ∂_j Γ^l_ik + Γ^l_im Γ^m_jk − Γ^l_jm Γ^m_ik

  5. RICCI TENSOR R_ij = R^k_ikj  and  SCALAR CURVATURE R = g^ij R_ij

  6. GAUSSIAN CURVATURE K and MEAN CURVATURE H from the second
     fundamental form for a Monge patch:
       K = (f_xx f_yy − f_xy²) / (1 + f_x² + f_y²)²
       H = ((1 + f_y²) f_xx − 2 f_x f_y f_xy + (1 + f_x²) f_yy)
           / (2 (1 + f_x² + f_y²)^(3/2))
       κ₁,₂ = H ± √(H² − K)

  7. GEODESIC INTEGRATION via the geodesic equation
       d²x^k/dt² = −Γ^k_ij (dx^i/dt)(dx^j/dt)
     RK4 in the (lat, lon) coordinate manifold from a user start point
     in a user direction.

  8. PARALLEL TRANSPORT around a closed square loop:
       d V^k / dt + Γ^k_ij V^i (dx^j/dt) = 0
     The angular discrepancy between the transported vector and the
     original is the HOLONOMY ANGLE = ∫∫ K dA (Gauss-Bonnet for simply
     connected regions).

Six coordinated visualisations (all Plotly):
  (a) 3-D Monge patch surface coloured by Gaussian curvature K with
      principal-curvature direction quivers at sampled points.
  (b) Twin heatmaps of mean curvature H and scalar curvature R.
  (c) 9-component Christoffel-symbol panel (Γ^1_11, Γ^1_12, …, Γ^2_22).
  (d) Geodesic from a user-chosen point in a user-chosen direction,
      overlaid on the 3-D surface and on a 2-D map.
  (e) Parallel-transport demonstration: a small square loop with the
      original tangent vector, the transported tangent vector, and
      the holonomy angle alongside the Gauss-Bonnet integral.
  (f) Curvature spectrum: histogram of K, H, R values + scatter of (K, H)
      showing the discriminant H²−K with parabolic-elliptic-hyperbolic
      classification regions.
"""

from __future__ import annotations

import datetime as _dt
import html as html_module
import logging
import math
from typing import Dict, Optional, Tuple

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
# Data fetcher
# ============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def fetch_grid(
    center_lat: float, center_lon: float, half_km: float, n: int
) -> Optional[np.ndarray]:
    deg_lat = 1.0 / 111.32
    deg_lon = 1.0 / (111.32 * max(0.1, math.cos(math.radians(center_lat))))
    lats = np.linspace(center_lat - half_km * deg_lat, center_lat + half_km * deg_lat, n)
    lons = np.linspace(center_lon - half_km * deg_lon, center_lon + half_km * deg_lon, n)
    pairs = [(la, lo) for la in lats for lo in lons]
    elev = np.full((n, n), np.nan, dtype=float)
    for i in range(0, len(pairs), 100):
        chunk = pairs[i : i + 100]
        loc = "|".join(f"{la:.5f},{lo:.5f}" for la, lo in chunk)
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
            row, col = idx // n, idx % n
            v = item.get("elevation") if isinstance(item, dict) else None
            if v is not None:
                elev[row, col] = float(v)
    if np.all(np.isnan(elev)):
        return None
    if np.isnan(elev).any():
        elev[np.isnan(elev)] = float(np.nanmedian(elev))
    return elev


# ============================================================================
# Metric, Christoffel, Riemann, Ricci, scalar curvature
# ============================================================================
def metric_and_inverse(
    Z: np.ndarray, dx: float, dy: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (g, g_inv, det_g), each shape (n, n, 2, 2) or (n, n).
    """
    fx = np.gradient(Z, dx, axis=1)
    fy = np.gradient(Z, dy, axis=0)
    n = Z.shape[0]
    g = np.zeros((n, n, 2, 2))
    g[..., 0, 0] = 1.0 + fx ** 2
    g[..., 0, 1] = fx * fy
    g[..., 1, 0] = fx * fy
    g[..., 1, 1] = 1.0 + fy ** 2
    det_g = g[..., 0, 0] * g[..., 1, 1] - g[..., 0, 1] ** 2
    det_g = np.where(det_g <= 0, 1e-12, det_g)
    g_inv = np.zeros_like(g)
    g_inv[..., 0, 0] = g[..., 1, 1] / det_g
    g_inv[..., 1, 1] = g[..., 0, 0] / det_g
    g_inv[..., 0, 1] = -g[..., 0, 1] / det_g
    g_inv[..., 1, 0] = -g[..., 1, 0] / det_g
    return g, g_inv, det_g


def christoffel_symbols(
    g: np.ndarray, g_inv: np.ndarray, dx: float, dy: float
) -> np.ndarray:
    """
    Γ^k_ij = ½ g^kl (∂_i g_jl + ∂_j g_il − ∂_l g_ij).
    Returns array of shape (n, n, 2, 2, 2) indexed as gamma[..., k, i, j].
    Coordinate indices: 0 = x (lon), 1 = y (lat).
    """
    n = g.shape[0]
    # Partial derivatives of g_ij with respect to coord 0 (x) and coord 1 (y)
    # axis 1 of the array corresponds to lon (x); axis 0 to lat (y)
    dg_dx = np.gradient(g, dx, axis=1)  # ∂_x g_ij
    dg_dy = np.gradient(g, dy, axis=0)  # ∂_y g_ij
    # Stack to a single array: dg[..., d, i, j] = ∂_d g_ij
    dg = np.zeros((n, n, 2, 2, 2))
    dg[..., 0, :, :] = dg_dx  # ∂_x
    dg[..., 1, :, :] = dg_dy  # ∂_y

    gamma = np.zeros((n, n, 2, 2, 2))  # gamma[..., k, i, j]
    for k in range(2):
        for i in range(2):
            for j in range(2):
                s = np.zeros((n, n))
                for ll in range(2):
                    # ½ g^kl (∂_i g_jl + ∂_j g_il − ∂_l g_ij)
                    term = (dg[..., i, j, ll] + dg[..., j, i, ll] - dg[..., ll, i, j])
                    s = s + g_inv[..., k, ll] * term
                gamma[..., k, i, j] = 0.5 * s
    return gamma


def riemann_tensor(gamma: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """
    R^l_ijk = ∂_i Γ^l_jk − ∂_j Γ^l_ik + Γ^l_im Γ^m_jk − Γ^l_jm Γ^m_ik.
    Returns shape (n, n, 2, 2, 2, 2) with R[..., l, i, j, k].
    """
    n = gamma.shape[0]
    # ∂_d Γ^l_ij  → array indexed [..., d, l, i, j]
    dG_dx = np.gradient(gamma, dx, axis=1)
    dG_dy = np.gradient(gamma, dy, axis=0)
    dG = np.zeros((n, n, 2, 2, 2, 2))
    dG[..., 0, :, :, :] = dG_dx
    dG[..., 1, :, :, :] = dG_dy

    R = np.zeros((n, n, 2, 2, 2, 2))
    for ll in range(2):
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    # ∂_i Γ^l_jk − ∂_j Γ^l_ik
                    term1 = dG[..., i, ll, j, k] - dG[..., j, ll, i, k]
                    # Γ^l_im Γ^m_jk − Γ^l_jm Γ^m_ik
                    term2 = np.zeros((n, n))
                    for m in range(2):
                        term2 = term2 + gamma[..., ll, i, m] * gamma[..., m, j, k]
                        term2 = term2 - gamma[..., ll, j, m] * gamma[..., m, i, k]
                    R[..., ll, i, j, k] = term1 + term2
    return R


def ricci_and_scalar(
    R: np.ndarray, g_inv: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """R_ij = R^k_ikj;  R = g^ij R_ij."""
    n = R.shape[0]
    Ric = np.zeros((n, n, 2, 2))
    for i in range(2):
        for j in range(2):
            s = np.zeros((n, n))
            for k in range(2):
                s = s + R[..., k, i, k, j]
            Ric[..., i, j] = s
    R_scalar = np.zeros((n, n))
    for i in range(2):
        for j in range(2):
            R_scalar = R_scalar + g_inv[..., i, j] * Ric[..., i, j]
    return Ric, R_scalar


# ============================================================================
# Closed-form Gaussian / mean curvature for a Monge patch
# ============================================================================
def gauss_mean_curvature(
    Z: np.ndarray, dx: float, dy: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (K, H, kappa1, kappa2) as 2D arrays.
    For z = f(x, y):
       K = (f_xx f_yy − f_xy²) / (1 + f_x² + f_y²)²
       H = ((1 + f_y²) f_xx − 2 f_x f_y f_xy + (1 + f_x²) f_yy)
           / (2 (1 + f_x² + f_y²)^(3/2))
       κ_{1,2} = H ± √(max(0, H² − K))
    """
    fx = np.gradient(Z, dx, axis=1)
    fy = np.gradient(Z, dy, axis=0)
    fxx = np.gradient(fx, dx, axis=1)
    fyy = np.gradient(fy, dy, axis=0)
    fxy = np.gradient(fx, dy, axis=0)
    denom2 = (1.0 + fx ** 2 + fy ** 2)
    K = (fxx * fyy - fxy ** 2) / denom2 ** 2
    H = (
        (1.0 + fy ** 2) * fxx - 2.0 * fx * fy * fxy + (1.0 + fx ** 2) * fyy
    ) / (2.0 * denom2 ** 1.5)
    disc = np.maximum(0.0, H ** 2 - K)
    kappa1 = H + np.sqrt(disc)
    kappa2 = H - np.sqrt(disc)
    return K, H, kappa1, kappa2


# ============================================================================
# Geodesic integration (RK4 of the geodesic ODE)
# ============================================================================
def _gamma_at(gamma: np.ndarray, x: float, y: float) -> np.ndarray:
    """Bilinear interpolate Christoffel tensor at fractional grid coord (y, x)."""
    n = gamma.shape[0]
    x = max(0.0, min(n - 1.001, x))
    y = max(0.0, min(n - 1.001, y))
    x0 = int(x); y0 = int(y)
    fx = x - x0; fy = y - y0
    g00 = gamma[y0, x0]
    g01 = gamma[y0, x0 + 1]
    g10 = gamma[y0 + 1, x0]
    g11 = gamma[y0 + 1, x0 + 1]
    return (
        g00 * (1 - fy) * (1 - fx)
        + g01 * (1 - fy) * fx
        + g10 * fy * (1 - fx)
        + g11 * fy * fx
    )


def integrate_geodesic(
    gamma: np.ndarray,
    start_x: float, start_y: float,
    dir_x: float, dir_y: float,
    step: float, n_steps: int,
) -> np.ndarray:
    """
    RK4 integration of d²x^k/dt² = − Γ^k_ij ẋ^i ẋ^j.
    State = (x, y, vx, vy). Returns positions array shape (n_steps+1, 2).
    """
    norm = math.hypot(dir_x, dir_y)
    if norm < 1e-9:
        return np.array([[start_x, start_y]])
    s = np.array([start_x, start_y, dir_x / norm, dir_y / norm], dtype=float)

    def f(state):
        x, y, vx, vy = state
        G = _gamma_at(gamma, x, y)
        # d²x^k/dt² = − Γ^k_ij v^i v^j
        v = np.array([vx, vy])
        ax = -np.einsum("ij,i,j->", G[0], v, v)
        ay = -np.einsum("ij,i,j->", G[1], v, v)
        return np.array([vx, vy, ax, ay])

    out = [(s[0], s[1])]
    for _ in range(n_steps):
        k1 = f(s)
        k2 = f(s + 0.5 * step * k1)
        k3 = f(s + 0.5 * step * k2)
        k4 = f(s + step * k3)
        s = s + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        if not (0 <= s[0] < gamma.shape[0] - 1 and 0 <= s[1] < gamma.shape[0] - 1):
            break
        out.append((s[0], s[1]))
    return np.array(out)


# ============================================================================
# Parallel transport around a square loop → holonomy
# ============================================================================
def parallel_transport_loop(
    gamma: np.ndarray, K_field: np.ndarray, det_g: np.ndarray,
    cx: float, cy: float, side: float, n_per_side: int = 30,
) -> Dict[str, float]:
    """
    Transport unit vector V starting along +x around a square loop centred at
    (cx, cy) of side `side` (in grid cells). Returns rotation angle (radians)
    and the Gauss-Bonnet area integral ∫∫ K dA over the enclosed square.
    """
    half = side / 2.0
    corners = [
        (cx - half, cy - half), (cx + half, cy - half),
        (cx + half, cy + half), (cx - half, cy + half),
        (cx - half, cy - half),
    ]
    V = np.array([1.0, 0.0])
    for k in range(4):
        x0, y0 = corners[k]
        x1, y1 = corners[k + 1]
        dx = (x1 - x0) / n_per_side
        dy = (y1 - y0) / n_per_side
        ds = math.hypot(dx, dy)
        if ds < 1e-9:
            continue
        for s in range(n_per_side):
            x = x0 + dx * s
            y = y0 + dy * s
            G = _gamma_at(gamma, x, y)
            # dV^k / dt = − Γ^k_ij V^i (dx^j/dt)
            v_dir = np.array([dx, dy])
            dV0 = -np.einsum("ij,i,j->", G[0], V, v_dir)
            dV1 = -np.einsum("ij,i,j->", G[1], V, v_dir)
            V = V + np.array([dV0, dV1])
            # Renormalise to keep numerical stability bounded
            n_v = np.linalg.norm(V)
            if n_v > 1e-9:
                V = V / n_v

    final_angle = math.atan2(V[1], V[0])
    rotation = final_angle  # initial angle was 0

    # Gauss-Bonnet check: ∫∫ K dA over the enclosed square
    x_lo = int(max(0, cx - half))
    x_hi = int(min(K_field.shape[1] - 1, cx + half))
    y_lo = int(max(0, cy - half))
    y_hi = int(min(K_field.shape[0] - 1, cy + half))
    if x_hi > x_lo and y_hi > y_lo:
        # dA = √det(g) dx dy, with dx=dy=1 cell
        K_patch = K_field[y_lo:y_hi, x_lo:x_hi]
        dA = np.sqrt(np.maximum(0.0, det_g[y_lo:y_hi, x_lo:x_hi]))
        integral = float((K_patch * dA).sum())
    else:
        integral = 0.0
    return {
        "rotation_rad": float(rotation),
        "rotation_deg": float(math.degrees(rotation)),
        "gauss_bonnet_integral": integral,
        "final_V": V.tolist(),
    }


# ============================================================================
# Streamlit UI
# ============================================================================
def render_differential_geometry_lab_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "△ DIFFERENTIAL GEOMETRY LAB</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "Metric · Christoffel · Riemann · Ricci · scalar R · Gauss/mean curvature · "
        "geodesics · parallel transport · holonomy.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly required.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        center_lat = st.number_input(
            "Center latitude", -85.0, 85.0, 46.0, 0.1, format="%.3f", key="dgl_lat"
        )
        center_lon = st.number_input(
            "Center longitude", -180.0, 180.0, 11.0, 0.1, format="%.3f", key="dgl_lon"
        )
    with c2:
        half_km = st.slider("Half-side (km)", 1.0, 10.0, 4.0, 0.5, key="dgl_half")
        n = st.select_slider(
            "Grid n×n", options=[16, 20, 24, 28, 32], value=24, key="dgl_n"
        )
    with c3:
        geo_dir_deg = st.slider("Geodesic initial direction (°)", 0, 359, 45, 5, key="dgl_dir")
        loop_side = st.slider("Holonomy loop side (cells)", 4, 12, 6, key="dgl_loop")
        n_geo_steps = st.slider("Geodesic steps", 50, 500, 200, 10, key="dgl_geo_n")

    if not st.button("Run differential geometry pipeline", key="dgl_run", type="primary"):
        st.info("Heavy: full Riemann tensor over n² cells + RK4 geodesic + parallel transport.")
        return

    with st.spinner(f"Sampling SRTM {n}×{n}…"):
        Z = fetch_grid(center_lat, center_lon, half_km, int(n))
    if Z is None:
        st.error("Elevation fetch failed.")
        return

    cell_m = (2 * half_km * 1000) / max(1, n - 1)
    # Use cell index spacing dx=dy=1 (we work in dimensionless grid coords)
    # Z is in metres but coordinates are cell indices.
    Z_norm = Z / max(1.0, cell_m)  # rescale so f_x has same units as x

    with st.spinner("Computing metric, Christoffel, Riemann, Ricci, scalar R…"):
        g, g_inv, det_g = metric_and_inverse(Z_norm, 1.0, 1.0)
        gamma = christoffel_symbols(g, g_inv, 1.0, 1.0)
        R_tensor = riemann_tensor(gamma, 1.0, 1.0)
        Ric, R_scalar = ricci_and_scalar(R_tensor, g_inv)

    with st.spinner("Closed-form Gaussian / mean curvature for the Monge patch…"):
        K, H, kappa1, kappa2 = gauss_mean_curvature(Z_norm, 1.0, 1.0)

    with st.spinner(f"Integrating geodesic ({n_geo_steps} RK4 steps)…"):
        cx_start, cy_start = n / 2, n / 2
        ang = math.radians(float(geo_dir_deg))
        path = integrate_geodesic(
            gamma, cx_start, cy_start, math.cos(ang), math.sin(ang),
            step=0.5, n_steps=int(n_geo_steps),
        )

    with st.spinner(f"Parallel transport around {loop_side}×{loop_side} loop…"):
        holonomy = parallel_transport_loop(
            gamma, K, det_g, cx_start, cy_start, float(loop_side)
        )

    # KPIs
    K_mean = float(K.mean())
    H_mean = float(H.mean())
    R_mean = float(R_scalar.mean())
    n_elliptic = int((K > 1e-9).sum())
    n_hyperbolic = int((K < -1e-9).sum())
    n_parabolic = int((np.abs(K) <= 1e-9).sum())

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("⟨K⟩ Gauss", f"{K_mean:+.3e}")
    k2.metric("⟨H⟩ mean curv", f"{H_mean:+.3e}")
    k3.metric("⟨R⟩ scalar", f"{R_mean:+.3e}")
    k4.metric("Holonomy", f"{holonomy['rotation_deg']:+.2f}°")
    k5.metric("∫∫ K dA", f"{holonomy['gauss_bonnet_integral']:+.4f}")
    k6.metric("E/H/P cells",
              f"{n_elliptic}/{n_hyperbolic}/{n_parabolic}",
              delta="elliptic/hyperbolic/parabolic")

    # ─── (a) 3D surface coloured by Gaussian curvature ──────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(a) MANIFOLD SURFACE COLOURED BY GAUSSIAN CURVATURE K</div>",
        unsafe_allow_html=True,
    )
    fig_a = go.Figure(
        data=[
            go.Surface(
                z=Z, surfacecolor=K,
                colorscale="RdBu_r", cmid=0,
                colorbar=dict(title="K", tickfont=dict(color=PAL_TEXT_MID)),
                showscale=True,
                lighting=dict(ambient=0.45, diffuse=0.7, specular=0.18, roughness=0.65),
            )
        ]
    )
    # Geodesic path overlaid in 3D
    if len(path) > 1:
        path_z = np.array([
            Z[int(min(n - 1, max(0, p[1]))), int(min(n - 1, max(0, p[0])))]
            for p in path
        ])
        fig_a.add_trace(
            go.Scatter3d(
                x=path[:, 0], y=path[:, 1], z=path_z + 1.0,  # lift 1m above surface
                mode="lines",
                line=dict(color=PAL_GOLD, width=6),
                name="geodesic",
            )
        )
    fig_a.update_layout(
        height=620, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        scene=dict(
            xaxis=dict(title="x (col)", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(title="y (row)", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(title="z elev (m)", color=PAL_CYAN, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            camera=dict(eye=dict(x=1.5, y=1.5, z=0.9)),
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_a, width='stretch', key="dgl_a")

    # ─── (b) Mean curvature + scalar curvature heatmaps ─────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(b) MEAN CURVATURE H · SCALAR CURVATURE R</div>",
        unsafe_allow_html=True,
    )
    fig_b = make_subplots(rows=1, cols=2, subplot_titles=("Mean curvature H", "Scalar curvature R = g^ij R_ij"))
    cmax_h = float(np.abs(H).max() + 1e-12)
    cmax_r = float(np.abs(R_scalar).max() + 1e-12)
    fig_b.add_trace(
        go.Heatmap(z=H, colorscale="RdBu_r", zmid=0, zmin=-cmax_h, zmax=cmax_h,
                   colorbar=dict(title="H", x=0.43)),
        row=1, col=1,
    )
    fig_b.add_trace(
        go.Heatmap(z=R_scalar, colorscale="RdBu_r", zmid=0, zmin=-cmax_r, zmax=cmax_r,
                   colorbar=dict(title="R")),
        row=1, col=2,
    )
    fig_b.update_layout(
        height=420, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_b, width='stretch', key="dgl_b")

    # ─── (c) 9-component Christoffel panel ─────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(c) CHRISTOFFEL SYMBOLS Γ^k_ij  (8 components)</div>",
        unsafe_allow_html=True,
    )
    titles = [f"Γ^{k}_{{{i}{j}}}" for k in (1, 2) for i in (1, 2) for j in (1, 2)]
    fig_c = make_subplots(rows=2, cols=4, subplot_titles=titles)
    components = []
    for k in range(2):
        for i in range(2):
            for j in range(2):
                components.append(gamma[..., k, i, j])
    for idx, comp in enumerate(components):
        row = idx // 4 + 1
        col = idx % 4 + 1
        cmax = float(np.abs(comp).max() + 1e-12)
        fig_c.add_trace(
            go.Heatmap(z=comp, colorscale="RdBu_r", zmid=0, zmin=-cmax, zmax=cmax,
                       showscale=False),
            row=row, col=col,
        )
    fig_c.update_layout(
        height=520, margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT, size=11),
    )
    st.plotly_chart(fig_c, width='stretch', key="dgl_c")

    # ─── (d) Geodesic 2D + tangent vector field ─────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(d) GEODESIC FROM CENTRE @ {geo_dir_deg}° (curved by Γ)</div>",
        unsafe_allow_html=True,
    )
    fig_d = go.Figure()
    fig_d.add_trace(go.Heatmap(z=Z, colorscale="Earth", showscale=True,
                                colorbar=dict(title="elev (m)")))
    if len(path) > 1:
        fig_d.add_trace(
            go.Scatter(
                x=path[:, 0], y=path[:, 1], mode="lines+markers",
                line=dict(color=PAL_GOLD, width=3),
                marker=dict(size=4, color=PAL_GOLD),
                hovertemplate="(%{x:.2f},%{y:.2f})<extra></extra>",
                name="geodesic",
            )
        )
        # Initial direction vector (golden)
        fig_d.add_trace(
            go.Scatter(
                x=[cx_start, cx_start + math.cos(ang) * 4],
                y=[cy_start, cy_start + math.sin(ang) * 4],
                mode="lines",
                line=dict(color=PAL_RED, width=4),
                name="initial direction",
            )
        )
        # Holonomy loop
        half = loop_side / 2.0
        sq_x = [cx_start - half, cx_start + half, cx_start + half, cx_start - half, cx_start - half]
        sq_y = [cy_start - half, cy_start - half, cy_start + half, cy_start + half, cy_start - half]
        fig_d.add_trace(
            go.Scatter(x=sq_x, y=sq_y, mode="lines",
                        line=dict(color=PAL_PURPLE, width=2, dash="dash"),
                        name=f"holonomy loop ({loop_side}×{loop_side})"),
        )
    fig_d.update_layout(
        height=520, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    fig_d.update_xaxes(title="x (col)", gridcolor=PAL_LINE)
    fig_d.update_yaxes(title="y (row)", gridcolor=PAL_LINE, autorange="reversed")
    st.plotly_chart(fig_d, width='stretch', key="dgl_d")

    # ─── (e) Parallel transport + holonomy demo ─────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(e) HOLONOMY: TRANSPORTED VECTOR vs ORIGINAL (rotation = {holonomy['rotation_deg']:+.2f}°)</div>",
        unsafe_allow_html=True,
    )
    fig_e = go.Figure()
    # Show K field as background (Gauss-Bonnet relevant)
    fig_e.add_trace(
        go.Heatmap(z=K, colorscale="RdBu_r", zmid=0,
                   colorbar=dict(title="K"))
    )
    # Original vector (cyan)
    arrow_len = loop_side * 0.4
    fig_e.add_trace(go.Scatter(
        x=[cx_start, cx_start + arrow_len * 1.0],
        y=[cy_start, cy_start + arrow_len * 0.0],
        mode="lines+markers",
        line=dict(color=PAL_CYAN, width=4),
        marker=dict(size=[8, 14], color=PAL_CYAN, symbol=["circle", "triangle-right"]),
        name="original V₀ = (1, 0)",
    ))
    # Transported vector (gold)
    Vf = holonomy["final_V"]
    fig_e.add_trace(go.Scatter(
        x=[cx_start, cx_start + arrow_len * Vf[0]],
        y=[cy_start, cy_start + arrow_len * Vf[1]],
        mode="lines+markers",
        line=dict(color=PAL_GOLD, width=4),
        marker=dict(size=[8, 14], color=PAL_GOLD, symbol=["circle", "triangle-up"]),
        name=f"transported V_f = ({Vf[0]:.3f}, {Vf[1]:.3f})",
    ))
    # Loop
    half = loop_side / 2.0
    sq_x = [cx_start - half, cx_start + half, cx_start + half, cx_start - half, cx_start - half]
    sq_y = [cy_start - half, cy_start - half, cy_start + half, cy_start + half, cy_start - half]
    fig_e.add_trace(go.Scatter(x=sq_x, y=sq_y, mode="lines",
                                line=dict(color=PAL_PURPLE, width=2),
                                name="loop ∂Ω"))
    fig_e.update_layout(
        height=480, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
        annotations=[
            dict(
                x=cx_start, y=cy_start - half - 3,
                text=f"Gauss-Bonnet ∫∫ K dA = {holonomy['gauss_bonnet_integral']:+.4f}<br>"
                     f"holonomy ∮ = {holonomy['rotation_deg']:+.2f}°",
                showarrow=False, font=dict(color=PAL_GOLD, family=PAL_MONO),
                xref="x", yref="y",
            )
        ],
    )
    fig_e.update_xaxes(gridcolor=PAL_LINE)
    fig_e.update_yaxes(gridcolor=PAL_LINE, autorange="reversed")
    st.plotly_chart(fig_e, width='stretch', key="dgl_e")

    # ─── (f) Curvature spectrum ─────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(f) CURVATURE SPECTRUM + (K, H) DISCRIMINANT SCATTER</div>",
        unsafe_allow_html=True,
    )
    fig_f = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Curvature value distributions", "(K, H) scatter — H²−K classifier"),
    )
    fig_f.add_trace(
        go.Histogram(x=K.ravel(), nbinsx=40, name="K", marker=dict(color=PAL_CYAN), opacity=0.6),
        row=1, col=1,
    )
    fig_f.add_trace(
        go.Histogram(x=H.ravel(), nbinsx=40, name="H", marker=dict(color=PAL_GOLD), opacity=0.6),
        row=1, col=1,
    )
    fig_f.add_trace(
        go.Histogram(x=R_scalar.ravel(), nbinsx=40, name="R", marker=dict(color=PAL_PURPLE), opacity=0.6),
        row=1, col=1,
    )
    # (K, H) scatter coloured by H² − K (positive = real principal curvatures, negative = complex)
    discr = H ** 2 - K
    fig_f.add_trace(
        go.Scatter(
            x=K.ravel(), y=H.ravel(), mode="markers",
            marker=dict(
                size=4, color=discr.ravel(),
                colorscale="RdBu_r", cmid=0,
                showscale=True, colorbar=dict(title="H²−K", x=1.02),
                line=dict(color=PAL_LINE, width=0.2),
            ),
            hovertemplate="K=%{x:.3e}<br>H=%{y:.3e}<extra></extra>",
            name="(K, H)",
            showlegend=False,
        ),
        row=1, col=2,
    )
    fig_f.update_xaxes(title="value", row=1, col=1, gridcolor=PAL_LINE)
    fig_f.update_yaxes(title="count", row=1, col=1, gridcolor=PAL_LINE)
    fig_f.update_xaxes(title="K", row=1, col=2, gridcolor=PAL_LINE, zerolinecolor=PAL_TEXT_MID)
    fig_f.update_yaxes(title="H", row=1, col=2, gridcolor=PAL_LINE, zerolinecolor=PAL_TEXT_MID)
    fig_f.update_layout(
        height=440, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        barmode="overlay",
        legend=dict(font=dict(size=10)),
    )
    st.plotly_chart(fig_f, width='stretch', key="dgl_f")

    # Provenance
    safe_lat = html_module.escape(f"{center_lat:.3f}")
    safe_lon = html_module.escape(f"{center_lon:.3f}")
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · SRTM 30 m via Open Topo Data · centre {safe_lat}, {safe_lon} · "
        f"grid {n}×{n} · cell {cell_m:.0f} m · "
        f"⟨K⟩={K_mean:+.3e}  ⟨H⟩={H_mean:+.3e}  ⟨R⟩={R_mean:+.3e} · "
        f"holonomy {holonomy['rotation_deg']:+.2f}° vs ∫∫KdA={holonomy['gauss_bonnet_integral']:+.4f} · "
        f"computed {_dt.datetime.now().strftime('%H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_differential_geometry_lab_tab",
    "fetch_grid",
    "metric_and_inverse",
    "christoffel_symbols",
    "riemann_tensor",
    "ricci_and_scalar",
    "gauss_mean_curvature",
    "integrate_geodesic",
    "parallel_transport_loop",
]
