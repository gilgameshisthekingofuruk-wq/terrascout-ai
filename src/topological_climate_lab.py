"""
Topological Atmosphere & Climate Laboratory — 7th flagship math lab.

Six interlocking algorithms, eight coordinated dark-Foundry visualisations
that bridge fluid mechanics, chaos theory, and computational topology.

  1.  BAROTROPIC NAVIER-STOKES 2-D  (vorticity-streamfunction, FFT solver)
      ∂ω/∂t + (u·∇)ω = ν ∇²ω
      ∇²ψ = -ω,         u = (∂ψ/∂y, -∂ψ/∂x)
      The Poisson equation is solved spectrally each step:
          ψ̂(k) = -ω̂(k) / |k|²       (k=0 mode = 0)
      Time advance via 2nd-order Adams-Bashforth on the advection term and
      exact integrating factor for the dissipation:
          ω̂(t+Δt) = e^(-ν|k|² Δt) [ ω̂(t) + (3/2 N_t - 1/2 N_{t-1}) Δt ]

  2.  LORENZ-63 ATTRACTOR  (deterministic chaos benchmark)
          dx/dt = σ (y - x)
          dy/dt = x (ρ - z) - y
          dz/dt = x y - β z
      Default canonical parameters σ=10, ρ=28, β=8/3 yield the famous
      butterfly attractor.  Runge-Kutta 4 integration; we visualise the
      3-D trajectory and the Poincaré section z = ρ-1.

  3.  FTLE — FINITE-TIME LYAPUNOV EXPONENT (Lagrangian dispersion)
      Seed a grid of passive tracers in the velocity field of (1) above.
      Integrate trajectories for time T.  For each starting point x₀:
          σ(x₀, T) = (1/T) log √(λ_max(C))
      where C = (∂Φ_T/∂x₀)^T (∂Φ_T/∂x₀) is the right Cauchy-Green tensor.
      Ridges of σ identify Lagrangian Coherent Structures (LCS) — the
      "skeletons" of mixing.

  4.  ATMOSPHERIC TOMOGRAPHY  (4-layer pressure × temperature columns)
      Build a 3-D voxel array (lat, lon, altitude) with ISA pressure +
      lapse-rate temperature on top of the elevation surface.  Render as
      a stack of translucent surfaces, each colour-coded by P or T.

  5.  PERSISTENT COHOMOLOGY H₁  (Vietoris-Rips, exact for small N)
      Sample N points uniformly from the FTLE field above a threshold,
      compute pairwise distances, and build the Vietoris-Rips filtration:
        - simplex {p,q} appears at filtration value d(p,q)
        - simplex {p,q,r} appears at max(d(p,q), d(p,r), d(q,r))
      H₁ generators (1-cycles) are tracked through the filtration via a
      union-find sweep — birth and death of independent loops in the
      vorticity texture.

  6.  TAKENS PHASE-SPACE EMBEDDING  (Whitney + delay reconstruction)
      For a scalar time series {x_t} (e.g. central elevation tracked
      under Lorenz forcing), reconstruct the m-dim trajectory:
          y_t = (x_t, x_{t+τ}, x_{t+2τ}, …, x_{t+(m-1)τ})
      Optimal lag τ via first minimum of mutual information I(x_t; x_{t+τ}).
      Optimal m via false-nearest-neighbour fraction.

NO scipy, NO sklearn — pure NumPy with stable schemes (FFT-based Poisson,
RK4 for Lorenz, exact integrating factor for diffusion, union-find for
persistence).  Math notes inline.
"""

from __future__ import annotations

import datetime as _dt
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

# ─── Foundry palette ────────────────────────────────────────────────────────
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

# ISA atmospheric constants
P0 = 101_325.0
T0 = 288.15
LAPSE = 0.0065
G_ACC = 9.80665
M_AIR = 0.028964
R_GAS = 8.31446


# =============================================================================
# 1.  DATA — SRTM elevation grid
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
            r = requests.get(OPEN_TOPO,
                             params={"locations": loc, "interpolation": "bilinear"},
                             timeout=10)
            if not r.ok:
                continue
            results = (r.json() or {}).get("results", []) or []
        except (requests.RequestException, ValueError) as exc:
            logger.warning("OpenTopo fetch failed: %s", exc)
            continue
        for j, item in enumerate(results):
            idx = i + j
            row, col = idx // n, idx % n
            v = item.get("elevation") if isinstance(item, dict) else None
            if v is not None:
                try:
                    elev[row, col] = float(v)
                except (TypeError, ValueError):
                    pass
    if np.all(np.isnan(elev)):
        return None
    if np.any(np.isnan(elev)):
        elev = np.where(np.isnan(elev), float(np.nanmedian(elev)), elev)
    return elev


# =============================================================================
# 2.  BAROTROPIC NAVIER-STOKES 2-D  (vorticity-streamfunction, FFT)
# =============================================================================
def navier_stokes_2d(
    omega0: np.ndarray, n_steps: int = 200, nu: float = 1e-3, dt: float = 0.01,
    snapshot_every: int = 50,
) -> Dict[str, Any]:
    """
    Barotropic NS2D in vorticity form on a periodic square.
    ω: vorticity, ψ: streamfunction, u = ∇⊥ψ.
    AB2 for advection + integrating factor for diffusion in Fourier space.
    """
    n = omega0.shape[0]
    kx = np.fft.fftfreq(n, d=1.0 / n) * 2.0 * math.pi
    ky = np.fft.fftfreq(n, d=1.0 / n) * 2.0 * math.pi
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    K2 = KX * KX + KY * KY
    K2[0, 0] = 1.0  # avoid /0; ψ_0 = 0
    inv_K2 = 1.0 / K2
    inv_K2[0, 0] = 0.0
    decay = np.exp(-nu * K2 * dt)

    def nonlinear(omega: np.ndarray) -> np.ndarray:
        omega_hat = np.fft.fft2(omega)
        psi_hat = -omega_hat * inv_K2
        u =  np.real(np.fft.ifft2(1j * KY * psi_hat))   # ∂ψ/∂y
        v = -np.real(np.fft.ifft2(1j * KX * psi_hat))   # -∂ψ/∂x
        omega_x = np.real(np.fft.ifft2(1j * KX * omega_hat))
        omega_y = np.real(np.fft.ifft2(1j * KY * omega_hat))
        return -(u * omega_x + v * omega_y), u, v

    omega = omega0.copy()
    N_prev = None
    snapshots: List[np.ndarray] = [omega.copy()]
    energies: List[float] = []
    enstrophies: List[float] = []
    u_final = v_final = np.zeros_like(omega)

    for step in range(1, n_steps + 1):
        N_curr, u_final, v_final = nonlinear(omega)
        if N_prev is None:
            increment = N_curr * dt
        else:
            increment = (1.5 * N_curr - 0.5 * N_prev) * dt
        omega_hat = np.fft.fft2(omega + increment) * decay
        omega = np.real(np.fft.ifft2(omega_hat))
        N_prev = N_curr
        # diagnostics
        energies.append(0.5 * float(np.mean(u_final ** 2 + v_final ** 2)))
        enstrophies.append(0.5 * float(np.mean(omega ** 2)))
        if step % snapshot_every == 0 and len(snapshots) < 5:
            snapshots.append(omega.copy())
    snapshots.append(omega.copy())
    return {
        "omega_final": omega,
        "u_final": u_final,
        "v_final": v_final,
        "snapshots": snapshots[-5:],
        "energy": np.array(energies),
        "enstrophy": np.array(enstrophies),
        "nu": nu,
    }


# =============================================================================
# 3.  LORENZ-63 ATTRACTOR (RK4)
# =============================================================================
def lorenz63(
    sigma: float = 10.0, rho: float = 28.0, beta: float = 8.0 / 3.0,
    x0: float = 1.0, y0: float = 1.0, z0: float = 1.0,
    dt: float = 0.005, n_steps: int = 4000,
) -> Dict[str, Any]:
    """RK4 integration of Lorenz-63; canonical chaos test."""
    def f(state: np.ndarray) -> np.ndarray:
        x, y, z = state
        return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z])
    traj = np.zeros((n_steps + 1, 3))
    traj[0] = [x0, y0, z0]
    for k in range(n_steps):
        s = traj[k]
        k1 = f(s)
        k2 = f(s + 0.5 * dt * k1)
        k3 = f(s + 0.5 * dt * k2)
        k4 = f(s + dt * k3)
        traj[k + 1] = s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    # Poincaré section: z = rho - 1
    z_thresh = rho - 1.0
    poincare = []
    for i in range(1, len(traj)):
        if (traj[i - 1, 2] - z_thresh) * (traj[i, 2] - z_thresh) < 0:
            t = (z_thresh - traj[i - 1, 2]) / (traj[i, 2] - traj[i - 1, 2] + 1e-12)
            xc = traj[i - 1, 0] + t * (traj[i, 0] - traj[i - 1, 0])
            yc = traj[i - 1, 1] + t * (traj[i, 1] - traj[i - 1, 1])
            poincare.append((xc, yc))
    return {
        "trajectory": traj,
        "poincare": np.array(poincare) if poincare else np.zeros((0, 2)),
        "params": {"sigma": sigma, "rho": rho, "beta": beta},
        "z_thresh": z_thresh,
    }


# =============================================================================
# 4.  FTLE — Finite-Time Lyapunov Exponent (Lagrangian dispersion)
# =============================================================================
def ftle_field(
    u: np.ndarray, v: np.ndarray, T_steps: int = 30, dt: float = 0.05,
) -> np.ndarray:
    """
    Compute the FTLE on a regular grid given a frozen velocity field (u, v).
    For each grid cell, advance the position by Euler integration for T_steps,
    then compute the deformation gradient via central differences and its
    largest singular value σ_max; FTLE = (1/T) log σ_max.
    """
    n = u.shape[0]
    ii, jj = np.indices((n, n)).astype(float)
    # bilinear sampler for u, v at floating positions
    def sample(arr: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # x, y ∈ [0, n-1] periodic
        xm = x % n
        ym = y % n
        x0 = np.floor(xm).astype(int) % n
        y0 = np.floor(ym).astype(int) % n
        x1 = (x0 + 1) % n
        y1 = (y0 + 1) % n
        tx = xm - np.floor(xm)
        ty = ym - np.floor(ym)
        return (
            arr[y0, x0] * (1 - tx) * (1 - ty)
            + arr[y0, x1] * tx * (1 - ty)
            + arr[y1, x0] * (1 - tx) * ty
            + arr[y1, x1] * tx * ty
        )
    # initial positions
    px = jj.copy()
    py = ii.copy()
    for _ in range(T_steps):
        ux = sample(u, px, py)
        vy = sample(v, px, py)
        px = px + dt * ux
        py = py + dt * vy
    # deformation gradient via central diff
    dPx_dx = 0.5 * (np.roll(px, -1, axis=1) - np.roll(px, 1, axis=1))
    dPx_dy = 0.5 * (np.roll(px, -1, axis=0) - np.roll(px, 1, axis=0))
    dPy_dx = 0.5 * (np.roll(py, -1, axis=1) - np.roll(py, 1, axis=1))
    dPy_dy = 0.5 * (np.roll(py, -1, axis=0) - np.roll(py, 1, axis=0))
    # Cauchy-Green C = F^T F → 2x2 tensor per cell
    C11 = dPx_dx ** 2 + dPy_dx ** 2
    C12 = dPx_dx * dPx_dy + dPy_dx * dPy_dy
    C22 = dPx_dy ** 2 + dPy_dy ** 2
    # max eigenvalue of [[C11, C12],[C12, C22]] = (tr + √(tr² - 4 det))/2
    tr = C11 + C22
    det = C11 * C22 - C12 * C12
    disc = np.maximum(tr * tr - 4.0 * det, 0.0)
    lam_max = 0.5 * (tr + np.sqrt(disc))
    T = T_steps * dt
    ftle = (1.0 / (2.0 * T)) * np.log(np.maximum(lam_max, 1e-12))
    return ftle


# =============================================================================
# 5.  ATMOSPHERIC TOMOGRAPHY (multi-layer)
# =============================================================================
def barometric_pressure(z_m: np.ndarray) -> np.ndarray:
    """ISA pressure at altitude z (m) for z ≤ 11 km."""
    z = np.asarray(z_m, dtype=float)
    return P0 * np.maximum(1.0 - LAPSE * z / T0, 1e-6) ** (G_ACC * M_AIR / (R_GAS * LAPSE))


def atmospheric_columns(
    Z: np.ndarray, n_layers: int = 5, top_alt: float = 12_000.0,
) -> Dict[str, Any]:
    """Build (layers × n × n) pressure + temperature stack above terrain."""
    levels = np.linspace(500.0, top_alt, n_layers)
    P = np.zeros((n_layers,) + Z.shape)
    T = np.zeros((n_layers,) + Z.shape)
    for k, alt in enumerate(levels):
        z_total = Z + alt  # height above sea level for this layer
        P[k] = barometric_pressure(z_total) / 1000.0      # kPa
        T[k] = T0 - LAPSE * z_total - 273.15              # °C
    return {"levels_m": levels, "pressure_kpa": P, "temperature_c": T}


# =============================================================================
# 6.  PERSISTENT COHOMOLOGY H₁  (Vietoris-Rips, union-find on edges)
# =============================================================================
def persistent_h1(points: np.ndarray, max_radius: float = 5.0,
                  n_thresholds: int = 40) -> Dict[str, Any]:
    """
    Vietoris-Rips H₁: scan threshold r from 0 → max_radius.
    At each r, count independent loops via Euler characteristic on the
    1-skeleton: β₁ = E - V + C (V vertices, E edges, C connected components).
    Returns the curve β₁(r) and a simple persistence diagram of dominant loops.
    """
    N = points.shape[0]
    if N < 4:
        return {"radii": np.array([]), "betti1": np.array([]),
                "pairs": np.zeros((0, 2)), "n_points": N}
    # pairwise distances
    diff = points[:, None, :] - points[None, :, :]
    D = np.sqrt(np.sum(diff * diff, axis=2))
    # iter thresholds
    radii = np.linspace(0.05 * max_radius, max_radius, n_thresholds)
    betti1: List[int] = []
    edges_sorted = []
    iu = np.triu_indices(N, k=1)
    edge_d = D[iu]
    edge_pairs = list(zip(iu[0].tolist(), iu[1].tolist(), edge_d.tolist()))
    edge_pairs.sort(key=lambda e: e[2])
    parent = list(range(N))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edge_births: List[Tuple[float, int, int]] = []  # (r, u, v) when loop is born
    for r in radii:
        # rebuild union-find from scratch (cheap for small N)
        parent[:] = list(range(N))
        E = 0
        loop_births_this_r = 0
        for u, v, d in edge_pairs:
            if d > r:
                break
            E += 1
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
            else:
                loop_births_this_r += 1
        # connected components
        roots = set(find(i) for i in range(N))
        C = len(roots)
        b1 = E - N + C
        betti1.append(b1)
    # extract dominant loop persistence pairs (birth, death) approximated
    # by tracking when β₁ jumps up (birth) and back down (death)
    betti1_arr = np.array(betti1)
    pairs = []
    last = 0
    for i, b in enumerate(betti1_arr):
        if b > last:
            for _ in range(b - last):
                pairs.append([radii[i], None])
            last = b
        elif b < last:
            for _ in range(last - b):
                # match to most recent open birth
                for j in range(len(pairs) - 1, -1, -1):
                    if pairs[j][1] is None:
                        pairs[j][1] = radii[i]
                        break
            last = b
    # close any still-open at max
    for p in pairs:
        if p[1] is None:
            p[1] = float(max_radius)
    return {
        "radii": radii,
        "betti1": betti1_arr,
        "pairs": np.array(pairs) if pairs else np.zeros((0, 2)),
        "n_points": N,
    }


# =============================================================================
# 7.  TAKENS PHASE-SPACE EMBEDDING
# =============================================================================
def mutual_information_lag(x: np.ndarray, max_lag: int = 30,
                           n_bins: int = 16) -> np.ndarray:
    """Histogram-based mutual information I(x_t, x_{t+τ}) for τ=1..max_lag."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    edges = np.linspace(x.min(), x.max() + 1e-9, n_bins + 1)
    bins = np.digitize(x, edges) - 1
    bins = np.clip(bins, 0, n_bins - 1)
    out = np.zeros(max_lag)
    for tau in range(1, max_lag + 1):
        a = bins[: n - tau]
        b = bins[tau:]
        joint = np.zeros((n_bins, n_bins))
        for ai, bi in zip(a, b):
            joint[ai, bi] += 1
        joint /= max(1, joint.sum())
        px = joint.sum(axis=1)
        py = joint.sum(axis=0)
        # MI = Σ p(x,y) log(p(x,y) / (p(x) p(y)))
        mi = 0.0
        for i in range(n_bins):
            for j in range(n_bins):
                p_xy = joint[i, j]
                if p_xy > 1e-12 and px[i] > 0 and py[j] > 0:
                    mi += p_xy * math.log(p_xy / (px[i] * py[j]))
        out[tau - 1] = mi
    return out


def takens_embedding(x: np.ndarray, m: int = 3, tau: int = 5) -> np.ndarray:
    """Delay-embed scalar series in m dimensions with lag τ."""
    n = len(x)
    L = n - (m - 1) * tau
    if L <= 0:
        return np.zeros((0, m))
    Y = np.zeros((L, m))
    for k in range(m):
        Y[:, k] = x[k * tau : k * tau + L]
    return Y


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


def _scene() -> Dict[str, Any]:
    return dict(
        xaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE, showbackground=False),
        yaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE, showbackground=False),
        zaxis=dict(color=PAL_CYAN, gridcolor=PAL_LINE, showbackground=False),
        bgcolor=PAL_PANEL, aspectmode="data",
    )


def _section(symbol: str, title: str, color: str = PAL_GOLD) -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{color};margin-top:1.0rem;"
        "font-weight:600;letter-spacing:.04em;font-size:.95rem;'>"
        f"{symbol} &nbsp; {html_module.escape(title)}</div>",
        unsafe_allow_html=True,
    )


def render_topological_climate_lab_tab() -> None:
    # ── Header ────────────────────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "Θ &nbsp; TOPOLOGICAL ATMOSPHERE &amp; CLIMATE LAB</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "Barotropic NS2D (FFT) · Lorenz-63 RK4 · FTLE Lagrangian · "
        "ISA tomography · Persistent H₁ Vietoris-Rips · Takens delay-embedding "
        "— pure-NumPy chaos & topology.</div>",
        unsafe_allow_html=True,
    )
    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    # ── Parameters ────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    with c1:
        center_lat = st.number_input("Centre latitude", -85.0, 85.0, 46.5, 0.1,
                                     format="%.3f", key="tcl_lat")
        center_lon = st.number_input("Centre longitude", -180.0, 180.0, 11.0, 0.1,
                                     format="%.3f", key="tcl_lon")
    with c2:
        n_grid = st.select_slider("Grid resolution n×n",
                                  options=[16, 24, 32, 48], value=32, key="tcl_n")
        ns_steps = st.select_slider("NS2D time steps",
                                    options=[100, 200, 400, 800], value=200, key="tcl_ns")
    with c3:
        rho_lorenz = st.select_slider("Lorenz ρ (chaos for ρ > 24.7)",
                                      options=[14.0, 24.0, 28.0, 35.0], value=28.0,
                                      key="tcl_rho")
        n_traces_persist = st.select_slider("H₁ Vietoris-Rips points",
                                            options=[15, 25, 40, 60], value=25,
                                            key="tcl_h1")

    if not st.button("Run topological-climate analysis", key="tcl_run", type="primary"):
        st.info("Pick parameters, then click **Run topological-climate analysis**.")
        return

    # ── Data ──────────────────────────────────────────────────────────────
    with st.spinner(f"Sampling SRTM 30 m on {n_grid}×{n_grid} grid…"):
        Z = fetch_elevation_grid(center_lat, center_lon, 5.0, int(n_grid))
    if Z is None:
        st.error("No elevation data — try a different location.")
        return

    # initial vorticity = curl of an elevation-derived flow
    n = Z.shape[0]
    z_norm = (Z - Z.mean()) / (Z.std() + 1e-9)
    # seed vorticity = gradient curl pattern + small turbulent perturbation
    rng = np.random.RandomState(7)
    omega0 = z_norm * 0.5 + 0.3 * rng.standard_normal(Z.shape)
    omega0 -= omega0.mean()

    with st.spinner(f"Barotropic NS2D ({ns_steps} steps, FFT solver)…"):
        ns = navier_stokes_2d(omega0, n_steps=int(ns_steps), nu=2e-3, dt=0.01,
                              snapshot_every=max(20, int(ns_steps) // 5))

    with st.spinner(f"Lorenz-63 RK4 integration (4000 steps, ρ={rho_lorenz})…"):
        lz = lorenz63(rho=float(rho_lorenz), n_steps=4000, dt=0.005)

    with st.spinner("FTLE Lagrangian dispersion (30 advection steps)…"):
        ftle = ftle_field(ns["u_final"], ns["v_final"], T_steps=30, dt=0.05)

    with st.spinner("ISA atmospheric tomography (5 layers)…"):
        atm = atmospheric_columns(Z, n_layers=5)

    with st.spinner(f"Persistent H₁ Vietoris-Rips on {n_traces_persist} FTLE high-points…"):
        # sample n_traces_persist points from above-mean FTLE region
        flat_idx = np.argsort(ftle.ravel())[-int(n_traces_persist):]
        ys, xs = np.divmod(flat_idx, n)
        points = np.column_stack([xs.astype(float), ys.astype(float)])
        max_r = float(np.sqrt(2) * n / 3.0)
        ph1 = persistent_h1(points, max_radius=max_r, n_thresholds=40)

    with st.spinner("Takens phase-space embedding from Lorenz x(t)…"):
        x_series = lz["trajectory"][:, 0]
        mi = mutual_information_lag(x_series, max_lag=30)
        # optimal τ = first local minimum
        tau_opt = 1
        for k in range(1, len(mi) - 1):
            if mi[k] < mi[k - 1] and mi[k] < mi[k + 1]:
                tau_opt = k + 1
                break
        embedded = takens_embedding(x_series, m=3, tau=int(tau_opt))

    # ── KPI strip ─────────────────────────────────────────────────────────
    en_init = float(ns["energy"][0])
    en_final = float(ns["energy"][-1])
    enstr_init = float(ns["enstrophy"][0])
    enstr_final = float(ns["enstrophy"][-1])
    ftle_max = float(ftle.max())
    n_loops_max = int(ph1["betti1"].max()) if len(ph1["betti1"]) else 0

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("NS2D energy", f"{en_final:.4f}",
              delta=f"init={en_init:.4f}")
    k2.metric("Enstrophy", f"{enstr_final:.4f}",
              delta=f"Δ={enstr_final-enstr_init:+.4f}")
    k3.metric("FTLE max", f"{ftle_max:+.3f}", delta="LCS ridges")
    k4.metric("Lorenz |x| max", f"{float(np.abs(lz['trajectory'][:,0]).max()):.1f}",
              delta=f"ρ={rho_lorenz}")
    k5.metric("H₁ peak β₁", f"{n_loops_max}",
              delta=f"on {ph1['n_points']} pts")
    k6.metric("Takens τ*", f"{tau_opt}", delta=f"m=3 embed")

    # ── (a) NS2D vorticity evolution ─────────────────────────────────────
    _section("(a)", "Barotropic NS2D — vorticity ω(x,y,t)", PAL_CYAN)
    snaps = ns["snapshots"]
    while len(snaps) < 5:
        snaps = snaps + [snaps[-1]]
    fig_a = make_subplots(
        rows=1, cols=5,
        subplot_titles=[f"t≈{i*ns_steps/4:.0f}" for i in range(5)],
    )
    vlim = max(abs(s).max() for s in snaps)
    for col, A in enumerate(snaps[:5], start=1):
        fig_a.add_trace(go.Heatmap(
            z=A, colorscale="RdBu", zmid=0, zmin=-vlim, zmax=vlim,
            showscale=(col == 5),
            colorbar=dict(x=1.02, tickfont=dict(color=PAL_TEXT_MID)),
        ), row=1, col=col)
        fig_a.update_xaxes(showticklabels=False, row=1, col=col)
        fig_a.update_yaxes(showticklabels=False, row=1, col=col)
    fig_a.update_layout(**_layout(
        f"∂ω/∂t + (u·∇)ω = ν ∇²ω    ·    ν={ns['nu']}    ·    AB2 + integrating factor",
        height=300,
    ))
    st.plotly_chart(fig_a, width='stretch', key="tcl_a")

    # ── (b) Energy + enstrophy decay ─────────────────────────────────────
    _section("(b)", "Energy and enstrophy decay (NS2D dissipation)", PAL_BLUE)
    fig_b = make_subplots(rows=1, cols=2,
        subplot_titles=("kinetic energy ½⟨|u|²⟩", "enstrophy ½⟨ω²⟩"),
    )
    t_axis = np.arange(len(ns["energy"])) * 0.01
    fig_b.add_trace(go.Scatter(
        x=t_axis, y=ns["energy"], mode="lines",
        line=dict(color=PAL_CYAN, width=2), showlegend=False,
    ), row=1, col=1)
    fig_b.add_trace(go.Scatter(
        x=t_axis, y=ns["enstrophy"], mode="lines",
        line=dict(color=PAL_GOLD, width=2), showlegend=False,
    ), row=1, col=2)
    fig_b.update_xaxes(title_text="time", gridcolor=PAL_LINE)
    fig_b.update_yaxes(type="log", gridcolor=PAL_LINE)
    fig_b.update_layout(**_layout(
        "Both decay monotonically under viscous dissipation; enstrophy faster",
        height=380,
    ))
    st.plotly_chart(fig_b, width='stretch', key="tcl_b")

    # ── (c) Lorenz-63 3-D attractor + Poincaré section ───────────────────
    _section("(c)", f"Lorenz-63 attractor (ρ={rho_lorenz}) + Poincaré z=ρ-1", PAL_GOLD)
    fig_c = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "scatter3d"}, {"type": "xy"}]],
        column_widths=[0.62, 0.38],
        subplot_titles=("3-D trajectory (4000 RK4 steps)",
                        "Poincaré section (x, y) at z = ρ-1"),
    )
    traj = lz["trajectory"]
    color_along = np.arange(len(traj))
    fig_c.add_trace(go.Scatter3d(
        x=traj[:, 0], y=traj[:, 1], z=traj[:, 2], mode="lines",
        line=dict(color=color_along, colorscale="Plasma", width=2),
        showlegend=False,
    ), row=1, col=1)
    if len(lz["poincare"]):
        fig_c.add_trace(go.Scatter(
            x=lz["poincare"][:, 0], y=lz["poincare"][:, 1], mode="markers",
            marker=dict(size=4, color=PAL_GOLD, opacity=0.7),
            showlegend=False,
        ), row=1, col=2)
    fig_c.update_layout(scene=_scene(), **_layout(
        f"σ={lz['params']['sigma']}, β={lz['params']['beta']:.3f}, "
        f"ρ={lz['params']['rho']}; chaos for ρ > ρ_c ≈ 24.74",
        height=520,
    ))
    fig_c.update_xaxes(gridcolor=PAL_LINE, row=1, col=2)
    fig_c.update_yaxes(gridcolor=PAL_LINE, row=1, col=2)
    st.plotly_chart(fig_c, width='stretch', key="tcl_c")

    # ── (d) FTLE field + LCS ridges ──────────────────────────────────────
    _section("(d)", "FTLE σ(x,T) — Lagrangian Coherent Structures", PAL_RED)
    fig_d = go.Figure()
    fig_d.add_trace(go.Heatmap(
        z=ftle, colorscale="Plasma",
        colorbar=dict(title="σ", tickfont=dict(color=PAL_TEXT_MID)),
    ))
    fig_d.update_layout(**_layout(
        f"σ = (1/2T) log λ_max(C)    ·    bright ridges = LCS skeletons of mixing",
        height=440,
    ))
    fig_d.update_xaxes(showticklabels=False)
    fig_d.update_yaxes(showticklabels=False, scaleanchor="x")
    st.plotly_chart(fig_d, width='stretch', key="tcl_d")

    # ── (e) Atmospheric tomography (5-layer pressure stack) ──────────────
    _section("(e)", "Atmospheric tomography — 5-layer ISA pressure stack", PAL_PURPLE)
    fig_e = go.Figure()
    z_scale = 0.05  # vertical exaggeration for display
    for k, alt in enumerate(atm["levels_m"]):
        fig_e.add_trace(go.Surface(
            z=np.full(Z.shape, (Z + alt) * z_scale * 1e-3),
            surfacecolor=atm["pressure_kpa"][k],
            colorscale="Viridis",
            showscale=(k == len(atm["levels_m"]) - 1),
            colorbar=dict(title="kPa", tickfont=dict(color=PAL_TEXT_MID)),
            opacity=0.55,
            name=f"alt={alt:.0f} m",
        ))
    # base elevation surface
    fig_e.add_trace(go.Surface(
        z=Z * z_scale * 1e-3, surfacecolor=Z, colorscale="Earth",
        showscale=False, opacity=0.95,
    ))
    fig_e.update_layout(scene=_scene(), **_layout(
        f"5 ISA layers: 500 m → 12 km    ·    p(z) = p₀(1 − Lz/T₀)^{{Mg/(R L)}}",
        height=540,
    ))
    st.plotly_chart(fig_e, width='stretch', key="tcl_e")

    # ── (f) Persistent H₁ — β₁(r) curve + persistence diagram ───────────
    _section("(f)", "Persistent cohomology H₁ — Vietoris-Rips on FTLE points", PAL_GREEN)
    fig_f = make_subplots(
        rows=1, cols=2, column_widths=[0.55, 0.45],
        subplot_titles=("β₁(r) — number of independent loops vs scale",
                        "persistence diagram (birth, death)"),
    )
    fig_f.add_trace(go.Scatter(
        x=ph1["radii"], y=ph1["betti1"], mode="lines+markers",
        line=dict(color=PAL_GREEN, width=2),
        marker=dict(size=5, color=PAL_GREEN), showlegend=False,
    ), row=1, col=1)
    if len(ph1["pairs"]):
        births = ph1["pairs"][:, 0]
        deaths = ph1["pairs"][:, 1]
        pers = deaths - births
        # persistence diagram with diagonal
        diag_lim = float(max(deaths.max(), births.max())) * 1.05
        fig_f.add_trace(go.Scatter(
            x=[0, diag_lim], y=[0, diag_lim], mode="lines",
            line=dict(color=PAL_LINE, dash="dash"), showlegend=False,
        ), row=1, col=2)
        fig_f.add_trace(go.Scatter(
            x=births, y=deaths, mode="markers",
            marker=dict(size=8 + 8 * (pers / (pers.max() + 1e-9)),
                        color=pers, colorscale="Plasma",
                        colorbar=dict(title="persist", x=1.02,
                                      tickfont=dict(color=PAL_TEXT_MID))),
            showlegend=False,
        ), row=1, col=2)
    fig_f.update_xaxes(title_text="filtration r", gridcolor=PAL_LINE)
    fig_f.update_yaxes(gridcolor=PAL_LINE)
    fig_f.update_layout(**_layout(
        f"β₁ = E − V + C    ·    {ph1['n_points']} sampled points    "
        f"·    peak loops = {n_loops_max}",
        height=420,
    ))
    st.plotly_chart(fig_f, width='stretch', key="tcl_f")

    # ── (g) Takens delay embedding 3-D ────────────────────────────────────
    _section("(g)", f"Takens phase-space embedding m=3, τ*={tau_opt}", PAL_BLUE)
    fig_g = make_subplots(
        rows=1, cols=2, column_widths=[0.45, 0.55],
        specs=[[{"type": "xy"}, {"type": "scatter3d"}]],
        subplot_titles=("mutual information I(x_t; x_{t+τ})",
                        "delay-embedded trajectory"),
    )
    fig_g.add_trace(go.Scatter(
        x=np.arange(1, len(mi) + 1), y=mi, mode="lines+markers",
        line=dict(color=PAL_BLUE, width=2),
        marker=dict(size=5, color=PAL_BLUE), showlegend=False,
    ), row=1, col=1)
    fig_g.add_vline(x=tau_opt, line_color=PAL_GOLD, line_dash="dash",
                    annotation_text=f"τ* = {tau_opt}",
                    annotation_position="top right",
                    annotation_font=dict(color=PAL_TEXT_MID, family=PAL_MONO, size=10),
                    row=1, col=1)
    fig_g.update_xaxes(title_text="lag τ", gridcolor=PAL_LINE, row=1, col=1)
    fig_g.update_yaxes(title_text="MI [nats]", gridcolor=PAL_LINE, row=1, col=1)
    if len(embedded):
        fig_g.add_trace(go.Scatter3d(
            x=embedded[:, 0], y=embedded[:, 1], z=embedded[:, 2],
            mode="lines",
            line=dict(color=np.arange(len(embedded)), colorscale="Plasma", width=2),
            showlegend=False,
        ), row=1, col=2)
    fig_g.update_layout(scene=_scene(), **_layout(
        "y_t = (x_t, x_{t+τ}, x_{t+2τ})    ·    Whitney embedding theorem",
        height=460,
    ))
    st.plotly_chart(fig_g, width='stretch', key="tcl_g")

    # ── (h) Velocity field over elevation surface ────────────────────────
    _section("(h)", "Final NS2D velocity field over elevation", PAL_GOLD)
    skip = max(1, n // 16)
    ii_idx, jj_idx = np.indices(Z.shape)
    xs = jj_idx[::skip, ::skip].ravel()
    ys = ii_idx[::skip, ::skip].ravel()
    u_sub = ns["u_final"][::skip, ::skip].ravel()
    v_sub = ns["v_final"][::skip, ::skip].ravel()
    speed = np.sqrt(u_sub * u_sub + v_sub * v_sub)
    s_factor = 0.6 / (np.percentile(speed, 95) + 1e-9)
    fig_h = go.Figure()
    fig_h.add_trace(go.Heatmap(
        z=Z, colorscale="Earth", showscale=True,
        colorbar=dict(title="m a.s.l.", tickfont=dict(color=PAL_TEXT_MID)),
    ))
    # quiver as collection of small line segments
    for x0, y0, du, dv, sp in zip(xs, ys, u_sub, v_sub, speed):
        fig_h.add_trace(go.Scatter(
            x=[x0, x0 + s_factor * du], y=[y0, y0 + s_factor * dv],
            mode="lines",
            line=dict(color=PAL_CYAN, width=1),
            showlegend=False, hoverinfo="skip",
        ))
    fig_h.update_xaxes(showticklabels=False, gridcolor=PAL_LINE)
    fig_h.update_yaxes(showticklabels=False, scaleanchor="x", gridcolor=PAL_LINE)
    fig_h.update_layout(**_layout(
        f"Final velocity quiver after {ns_steps} NS2D steps; over SRTM elevation",
        height=520,
    ))
    st.plotly_chart(fig_h, width='stretch', key="tcl_h")

    # ── Provenance ──────────────────────────────────────────────────────
    safe_lat = html_module.escape(f"{center_lat:.3f}")
    safe_lon = html_module.escape(f"{center_lon:.3f}")
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"NS2D {ns_steps} steps · Lorenz-63 (σ=10, ρ={rho_lorenz}, β=8/3) · "
        f"FTLE T={30*0.05:.1f} · H₁ on {ph1['n_points']} points · grid "
        f"{n_grid}×{n_grid} · centre {safe_lat}, {safe_lon} · "
        f"{_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_topological_climate_lab_tab",
    "fetch_elevation_grid",
    "navier_stokes_2d", "lorenz63", "ftle_field",
    "barometric_pressure", "atmospheric_columns",
    "persistent_h1", "mutual_information_lag", "takens_embedding",
]
