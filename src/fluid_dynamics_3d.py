"""
Fluid Dynamics 3D — 2D incompressible Navier-Stokes with elevation as obstacle.

Solves the vorticity-streamfunction formulation of the 2-D incompressible
Navier-Stokes equations on a regular grid:

    ∂ω/∂t + (u · ∇)ω = ν ∇²ω
    ∇²ψ = -ω
    u =  ∂ψ/∂y,    v = -∂ψ/∂x

with optional terrain mask (cells where SRTM elevation > threshold are solid)
to simulate flow around real geographic obstacles.

Numerics:
  - Time integration: explicit RK4 with CFL-respecting Δt
  - Diffusion: 5-point Laplacian
  - Advection: upwind/centered finite difference
  - Poisson solve for ψ from ω via Jacobi iteration with terrain BCs

Six articulated views:
  (a) 3-D streamlines coloured by speed over the terrain surface
  (b) Vorticity ω heatmap (twin: initial vs final)
  (c) Streamfunction ψ contour map
  (d) Velocity magnitude |u| heatmap with arrow quivers
  (e) Pressure proxy field (Bernoulli ≈ p₀ - ½|u|²)
  (f) Turbulence cascade: kinetic-energy spectrum vs wavenumber on log-log
"""

from __future__ import annotations

import datetime as _dt
import logging
import math
from typing import Optional, Tuple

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
# Optional: real elevation as solid mask
# ============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def fetch_elev_grid(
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
# Navier-Stokes solver in vorticity-streamfunction form
# ============================================================================
def laplacian(f: np.ndarray, dx: float) -> np.ndarray:
    return (
        np.roll(f, 1, 0) + np.roll(f, -1, 0)
        + np.roll(f, 1, 1) + np.roll(f, -1, 1)
        - 4 * f
    ) / (dx * dx)


def grad_x(f: np.ndarray, dx: float) -> np.ndarray:
    return (np.roll(f, -1, 1) - np.roll(f, 1, 1)) / (2 * dx)


def grad_y(f: np.ndarray, dx: float) -> np.ndarray:
    return (np.roll(f, -1, 0) - np.roll(f, 1, 0)) / (2 * dx)


def poisson_solve(omega: np.ndarray, dx: float, n_iter: int = 200,
                   solid: Optional[np.ndarray] = None) -> np.ndarray:
    """Solve ∇²ψ = -ω via Jacobi iteration. ψ=0 on solid cells (no-slip)."""
    psi = np.zeros_like(omega)
    rhs = -omega * dx * dx
    for _ in range(n_iter):
        psi_new = 0.25 * (
            np.roll(psi, 1, 0) + np.roll(psi, -1, 0)
            + np.roll(psi, 1, 1) + np.roll(psi, -1, 1)
            - rhs
        )
        if solid is not None:
            psi_new = np.where(solid, 0.0, psi_new)
        psi = psi_new
    return psi


def navier_stokes_step(
    omega: np.ndarray, psi: np.ndarray,
    dx: float, dt: float, nu: float,
    solid: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One RK4 step of vorticity transport."""
    # Velocity from streamfunction
    u = grad_y(psi, dx)
    v = -grad_x(psi, dx)

    def rhs(om):
        adv = -(u * grad_x(om, dx) + v * grad_y(om, dx))
        diff = nu * laplacian(om, dx)
        out = adv + diff
        if solid is not None:
            out = np.where(solid, 0.0, out)
        return out

    k1 = rhs(omega)
    k2 = rhs(omega + 0.5 * dt * k1)
    k3 = rhs(omega + 0.5 * dt * k2)
    k4 = rhs(omega + dt * k3)
    omega_new = omega + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    if solid is not None:
        omega_new = np.where(solid, 0.0, omega_new)
    psi_new = poisson_solve(omega_new, dx, n_iter=80, solid=solid)
    return omega_new, psi_new, u, v


def initial_condition(n: int, mode: str) -> np.ndarray:
    """Pre-built initial vorticity fields."""
    y, x = np.mgrid[0:n, 0:n].astype(float)
    cx, cy = n / 2, n / 2
    if mode == "Single vortex":
        r = np.hypot(x - cx, y - cy)
        return 2.0 * np.exp(-r ** 2 / (2 * (n / 8) ** 2))
    if mode == "Double vortex (counter-rotating)":
        r1 = np.hypot(x - cx + n / 6, y - cy)
        r2 = np.hypot(x - cx - n / 6, y - cy)
        return 1.5 * (np.exp(-r1 ** 2 / (2 * (n / 12) ** 2))
                     - np.exp(-r2 ** 2 / (2 * (n / 12) ** 2)))
    if mode == "Kelvin-Helmholtz (shear layer)":
        return 0.5 * np.tanh(8 * (y - cy) / n) + 0.05 * np.sin(4 * np.pi * x / n)
    if mode == "Random turbulence":
        rng = np.random.RandomState(42)
        omega = rng.normal(0, 1, (n, n))
        # Smooth a bit
        for _ in range(3):
            omega = 0.25 * (
                np.roll(omega, 1, 0) + np.roll(omega, -1, 0)
                + np.roll(omega, 1, 1) + np.roll(omega, -1, 1)
            )
        return omega
    return np.zeros((n, n))


# ============================================================================
# Streamlit UI
# ============================================================================
def render_fluid_dynamics_3d_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "≈ FLUID DYNAMICS 3D</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "2D incompressible Navier-Stokes · vorticity-streamfunction · "
        "RK4 · Jacobi Poisson · optional terrain obstacles.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly required.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        ic_mode = st.selectbox(
            "Initial condition",
            ["Single vortex", "Double vortex (counter-rotating)",
             "Kelvin-Helmholtz (shear layer)", "Random turbulence"],
            key="fd_ic",
        )
        n = st.select_slider("Grid n×n", options=[24, 32, 48, 64], value=48, key="fd_n")
    with c2:
        n_steps = st.slider("Time steps", 20, 500, 200, 10, key="fd_steps")
        nu = st.select_slider("Viscosity ν", options=[0.001, 0.005, 0.01, 0.02, 0.05], value=0.005, key="fd_nu")
    with c3:
        use_terrain = st.checkbox("Use real terrain as obstacle", value=False, key="fd_terr")
        if use_terrain:
            center_lat = st.number_input("Lat", -85.0, 85.0, 46.0, 0.1, key="fd_lat")
            center_lon = st.number_input("Lon", -180.0, 180.0, 11.0, 0.1, key="fd_lon")
            half_km = st.slider("Half-side km", 1.0, 10.0, 4.0, 0.5, key="fd_half")
        else:
            center_lat = 46.0; center_lon = 11.0; half_km = 4.0

    if not st.button("Simulate fluid", key="fd_run", type="primary"):
        st.info("Heavy: O(N² · steps) RK4 + O(N² · 80) Jacobi Poisson per step.")
        return

    # Need at least a 2-cell grid for finite-difference spacing dx = 1/(n-1).
    n = max(int(n), 2)
    omega = initial_condition(n, ic_mode)
    omega_init = omega.copy()
    dx = 1.0 / (n - 1)
    # CFL: dt < dx² / (4ν) for diffusion
    dt = min(0.25 * dx ** 2 / nu, 0.005)

    solid = None
    Z_terrain = None
    if use_terrain:
        with st.spinner(f"Sampling SRTM {n}×{n}…"):
            Z_terrain = fetch_elev_grid(center_lat, center_lon, half_km, int(n))
        if Z_terrain is not None:
            threshold = float(np.percentile(Z_terrain, 70))
            solid = Z_terrain > threshold

    with st.spinner(f"Solving NS for {n_steps} steps (dt={dt:.4f})…"):
        psi = poisson_solve(omega, dx, n_iter=200, solid=solid)
        for _ in range(int(n_steps)):
            omega, psi, _, _ = navier_stokes_step(omega, psi, dx, dt, nu, solid=solid)

    # Final velocity
    u = grad_y(psi, dx)
    v = -grad_x(psi, dx)
    speed = np.hypot(u, v)

    # KPIs
    omega_max = float(np.abs(omega).max())
    speed_max = float(speed.max())
    enstrophy = float(0.5 * np.sum(omega ** 2) * dx * dx)
    kinetic = float(0.5 * np.sum(u ** 2 + v ** 2) * dx * dx)
    decay_pct = 100.0 * (1.0 - float(np.abs(omega).max() / max(1e-9, np.abs(omega_init).max())))

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Final t", f"{n_steps * dt:.3f}")
    k2.metric("max |ω|", f"{omega_max:.3f}")
    k3.metric("max |u|", f"{speed_max:.3f}")
    k4.metric("Enstrophy", f"{enstrophy:.3e}")
    k5.metric("Kinetic", f"{kinetic:.3e}")
    k6.metric("ω decay", f"{decay_pct:.1f}%")

    # ─── (a) 3D streamlines ─────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(a) 3D STREAMLINES OVER FIELD</div>",
        unsafe_allow_html=True,
    )
    fig_a = go.Figure()
    # Background: vorticity surface
    fig_a.add_trace(go.Surface(
        z=omega, surfacecolor=omega,
        colorscale="RdBu_r", cmid=0,
        showscale=True, colorbar=dict(title="ω"),
        opacity=0.85,
        lighting=dict(ambient=0.6, diffuse=0.6, specular=0.2, roughness=0.7),
    ))
    # Streamlines as 3D curves: integrate from seeds
    rng = np.random.RandomState(0)
    n_seeds = 30
    for _ in range(n_seeds):
        sx = rng.uniform(0, n - 1); sy = rng.uniform(0, n - 1)
        xs = [sx]; ys = [sy]
        speed_path = [float(speed[int(sy), int(sx)])]
        for _ in range(80):
            ix, iy = int(min(n - 2, max(0, sx))), int(min(n - 2, max(0, sy)))
            ux, uy = u[iy, ix], v[iy, ix]
            mag = math.hypot(ux, uy)
            if mag < 1e-9:
                break
            sx += ux / mag * 0.5
            sy += uy / mag * 0.5
            if not (0 <= sx < n and 0 <= sy < n):
                break
            xs.append(sx); ys.append(sy)
            speed_path.append(float(speed[int(min(n-1, sy)), int(min(n-1, sx))]))
        if len(xs) > 2:
            zs_path = [float(omega[int(min(n-1, ys[k])), int(min(n-1, xs[k]))]) for k in range(len(xs))]
            fig_a.add_trace(go.Scatter3d(
                x=xs, y=ys, z=zs_path, mode="lines",
                line=dict(color=speed_path, colorscale="Plasma", width=4),
                showlegend=False, hoverinfo="skip",
            ))
    fig_a.update_layout(
        height=620, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        scene=dict(
            xaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(title="ω", color=PAL_CYAN, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            aspectratio=dict(x=1, y=1, z=0.7),
            camera=dict(eye=dict(x=1.5, y=1.5, z=0.9)),
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_a, width='stretch', key="fd_a")

    # ─── (b) Initial vs final vorticity ─────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(b) VORTICITY EVOLUTION (t=0 vs final)</div>",
        unsafe_allow_html=True,
    )
    cmax = float(max(np.abs(omega_init).max(), np.abs(omega).max()) + 1e-12)
    fig_b = make_subplots(rows=1, cols=2, subplot_titles=("ω(t=0)", f"ω(t={n_steps*dt:.3f})"))
    fig_b.add_trace(go.Heatmap(z=omega_init, colorscale="RdBu_r", zmid=0, zmin=-cmax, zmax=cmax,
                                colorbar=dict(title="ω", x=0.46)), row=1, col=1)
    fig_b.add_trace(go.Heatmap(z=omega, colorscale="RdBu_r", zmid=0, zmin=-cmax, zmax=cmax,
                                colorbar=dict(title="ω")), row=1, col=2)
    fig_b.update_layout(
        height=420, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_b, width='stretch', key="fd_b")

    # ─── (c) Streamfunction contours ───────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(c) STREAMFUNCTION ψ CONTOURS</div>",
        unsafe_allow_html=True,
    )
    fig_c = go.Figure(data=[go.Contour(z=psi, colorscale="Viridis",
                                         contours=dict(showlabels=True),
                                         colorbar=dict(title="ψ"))])
    fig_c.update_layout(
        height=460, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_c, width='stretch', key="fd_c")

    # ─── (d) Velocity magnitude + arrow quivers ────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(d) VELOCITY MAGNITUDE + QUIVERS</div>",
        unsafe_allow_html=True,
    )
    fig_d = go.Figure()
    fig_d.add_trace(go.Heatmap(z=speed, colorscale="Plasma", colorbar=dict(title="|u|")))
    # Arrows on a sub-grid
    step = max(2, n // 16)
    ys, xs = np.mgrid[::step, ::step]
    for iy in range(0, n, step):
        for ix in range(0, n, step):
            su = u[iy, ix]; sv = v[iy, ix]
            mag = math.hypot(su, sv)
            if mag < 1e-9: continue
            scale = 0.8 * step / max(speed_max, 1e-9)
            fig_d.add_annotation(
                x=ix, y=iy, ax=ix - su * scale, ay=iy - sv * scale,
                xref="x", yref="y", axref="x", ayref="y",
                arrowhead=2, arrowsize=1, arrowwidth=1, arrowcolor=PAL_GOLD,
                showarrow=True, text="",
            )
    fig_d.update_layout(
        height=520, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_d, width='stretch', key="fd_d")

    # ─── (e) Pressure proxy ─────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(e) PRESSURE PROXY (Bernoulli p ≈ p₀ - ½|u|²)</div>",
        unsafe_allow_html=True,
    )
    p_proxy = -0.5 * (u ** 2 + v ** 2)
    fig_e = go.Figure(data=[go.Heatmap(z=p_proxy, colorscale="RdBu", zmid=0,
                                         colorbar=dict(title="p"))])
    fig_e.update_layout(
        height=420, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_e, width='stretch', key="fd_e")

    # ─── (f) Kinetic energy spectrum ────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(f) KINETIC ENERGY SPECTRUM E(k)</div>",
        unsafe_allow_html=True,
    )
    U = np.fft.fft2(u); V = np.fft.fft2(v)
    E_k = 0.5 * (np.abs(U) ** 2 + np.abs(V) ** 2)
    cy_k, cx_k = n // 2, n // 2
    yy, xx = np.indices((n, n))
    r = np.sqrt((yy - cy_k) ** 2 + (xx - cx_k) ** 2).astype(int)
    E_k_shift = np.fft.fftshift(E_k)
    bins = np.arange(0, r.max() + 1)
    E_radial = np.zeros(len(bins))
    for k in bins:
        mask = (r == k)
        if mask.any():
            E_radial[k] = E_k_shift[mask].mean()

    fig_f = go.Figure()
    valid = E_radial > 0
    fig_f.add_trace(go.Scatter(
        x=bins[valid][1:], y=E_radial[valid][1:],
        mode="markers+lines",
        marker=dict(size=8, color=PAL_GOLD),
        line=dict(color=PAL_CYAN, width=2),
        name="E(k)",
    ))
    if valid.sum() > 4:
        # Kolmogorov k^(-5/3) reference
        x_ref = bins[valid][1:]
        y_ref = E_radial[valid][1] * (x_ref / x_ref[0]) ** (-5/3)
        fig_f.add_trace(go.Scatter(
            x=x_ref, y=y_ref, mode="lines",
            line=dict(color=PAL_RED, dash="dash", width=2),
            name="Kolmogorov k⁻⁵/³",
        ))
    fig_f.update_xaxes(title="wavenumber k", type="log", gridcolor=PAL_LINE)
    fig_f.update_yaxes(title="E(k)", type="log", gridcolor=PAL_LINE)
    fig_f.update_layout(
        height=400, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    st.plotly_chart(fig_f, width='stretch', key="fd_f")

    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · pure-NumPy 2D Navier-Stokes (vorticity-streamfunction) · RK4 + Jacobi · "
        f"IC: {ic_mode} · {n}×{n} grid · {n_steps} steps · ν={nu} · "
        f"{'terrain obstacle on' if use_terrain else 'no obstacles'} · "
        f"computed {_dt.datetime.now().strftime('%H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_fluid_dynamics_3d_tab",
    "navier_stokes_step",
    "poisson_solve",
    "initial_condition",
    "laplacian", "grad_x", "grad_y",
]
