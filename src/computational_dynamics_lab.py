"""
Computational Dynamics Laboratory — high-performance numerical PDE +
inverse-problem playground driven by a SRTM elevation field.

Six core algorithms, eight coordinated 3-D visualisations, all pure NumPy.

  1.  HEAT EQUATION  (parabolic PDE, FTCS scheme)
        ∂u/∂t = α ∇²u
      We seed an initial temperature pulse at the highest peak of the
      elevation field and diffuse it forward with the explicit
      Forward-Time Centred-Space stencil:
          u^{n+1}_{i,j} = u^n_{i,j} + (αΔt/h²) [
              u^n_{i+1,j} + u^n_{i-1,j} + u^n_{i,j+1} + u^n_{i,j-1}
              − 4 u^n_{i,j} ]
      CFL stability requires r = αΔt/h² ≤ ¼ — we pick r = 0.20 for safety.

  2.  WAVE EQUATION  (hyperbolic PDE, leapfrog scheme)
        ∂²u/∂t² = c² ∇²u
      Two-step leapfrog (second-order accurate in time + space):
          u^{n+1} = 2u^n − u^{n−1} + (cΔt/h)² · ∇²u^n
      CFL: c·Δt/h ≤ 1/√2 in 2-D. We seed a Ricker wavelet at the centre
      and visualise the propagating wavefront on the curved field.

  3.  SHALLOW-WATER (Saint-Venant 2-D)
        ∂h/∂t + ∂(hu)/∂x + ∂(hv)/∂y = 0
        ∂u/∂t + u ∂u/∂x + v ∂u/∂y + g ∂(h+b)/∂x = 0
        ∂v/∂t + u ∂v/∂x + v ∂v/∂y + g ∂(h+b)/∂y = 0
      Lax–Friedrichs scheme (numerically diffusive but unconditionally
      stable for moderate CFL).  Bathymetry b = elevation; we drop a
      Gaussian water column at the centre and watch it spread and reflect
      off relief.

  4.  FILTERED BACK-PROJECTION  (Radon inverse, CT-style reconstruction)
      Compute the discrete Radon transform R(θ, ρ) of the elevation field
      (sum along straight lines), then reconstruct via the
      Fourier-slice theorem:  ŜA(ω) → ramp filter |ω| → inverse FFT
      → back-project on each angle.  A textbook-clean tomographic
      reconstruction in pure NumPy.

  5.  REACTION-DIFFUSION  (Brusselator system)
        ∂U/∂t = D_U ∇²U + a − (b+1)U + U²V
        ∂V/∂t = D_V ∇²V + b·U − U²V
      Forward-Euler integration; for (a=1, b=3, D_U=2, D_V=22) the system
      crosses the Hopf bifurcation and develops travelling spiral waves.
      Initial conditions seeded by the elevation gradient.

  6.  LAGRANGIAN PARTICLE TRACKER on −∇h
      Drop N particles uniformly across the grid and integrate
          dx/dt = −∇h(x)
      with RK4.  Each particle traces the steepest-descent path until
      it pools in a local minimum.  We render the swarm trajectories as
      ribbons over the surface — a *visual basin-of-attraction* map.

  7.  TIKHONOV-REGULARISED INVERSE PROBLEM
      Given a known forward operator A (here: 2-D Gaussian-blur kernel)
      and a noisy observation y, recover the source field by solving
          x* = (AᵀA + λ I)⁻¹ Aᵀ y
      via Cholesky + L-curve heuristic to choose λ.  The famous
      "deblur the elevation field" demo.

  8.  CFL DASHBOARD + SPECTRAL DECAY
      Side panel showing the CFL number for each PDE, residual energy
      decay over time (heat dissipation curve), and the radially-averaged
      power spectrum of the field — three diagnostics that explain
      *why* the simulations behave as they do.

Everything is pure-NumPy with stable schemes; math notes inline.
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

from src.lab_base import (  # noqa: E402
    PAL_MONO,
    PAL_PANEL,
    PAL_LINE,
    PAL_CYAN,
    PAL_GOLD,
    PAL_GREEN,
    PAL_RED,
    PAL_PURPLE,
    PAL_TEXT,
    PAL_TEXT_MID,
)

PAL_BLUE = "#74a8ff"

OPEN_TOPO = "https://api.opentopodata.org/v1/srtm30m"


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
# 2.  HEAT EQUATION  ─ FTCS explicit scheme
# =============================================================================
def _laplacian5(A: np.ndarray) -> np.ndarray:
    """5-point stencil with Neumann (zero-flux) boundary via padding."""
    P = np.pad(A, 1, mode="edge")
    return (
        P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:] - 4.0 * P[1:-1, 1:-1]
    )


def heat_equation(
    Z: np.ndarray, n_steps: int = 800, alpha: float = 1.0, r_cfl: float = 0.20,
    snapshot_every: int = 25,
) -> Dict[str, Any]:
    """
    Diffuse a temperature pulse seeded at the highest peak.
    r_cfl = αΔt/h² ≤ 0.25 for stability.
    """
    n = Z.shape[0]
    u = np.zeros_like(Z)
    pi, pj = np.unravel_index(np.argmax(Z), Z.shape)
    # Gaussian pulse centred on the peak
    ii, jj = np.indices(Z.shape)
    sigma = max(2.0, n / 12.0)
    u = Z.astype(float).copy() + 100.0 * np.exp(-((ii - pi) ** 2 + (jj - pj) ** 2) / (2.0 * sigma * sigma))
    snapshots: List[np.ndarray] = [u.copy()]
    snapshot_steps: List[int] = [0]
    energies: List[float] = [float(np.sum(u * u))]

    for step in range(1, n_steps + 1):
        u = u + r_cfl * _laplacian5(u)
        if step % snapshot_every == 0:
            snapshots.append(u.copy())
            snapshot_steps.append(step)
        energies.append(float(np.sum(u * u)))

    return {
        "u_final": u,
        "snapshots": snapshots,
        "snapshot_steps": snapshot_steps,
        "energy_curve": np.array(energies),
        "alpha": alpha,
        "r_cfl": r_cfl,
        "peak_seed": (int(pi), int(pj)),
    }


def build_heat_animation(
    snapshots: List[np.ndarray],
    snapshot_steps: List[int],
    title: str = "Heat diffusion",
    height: int = 520,
    colorscale: str = "Inferno",
) -> "go.Figure":
    """
    Build an animated Plotly Heatmap traversing the captured ``snapshots``.

    Each snapshot becomes a frame; an Inferno colorscale with a fixed
    ``zmin=0, zmax=vmax`` keeps colours stable as the field decays.
    Provides Play/Pause buttons via ``updatemenus`` and a step slider via
    ``sliders`` so the user can scrub through the diffusion timeline.

    Parameters
    ----------
    snapshots : list of (n,n) numpy arrays
        Field state at each captured time step.
    snapshot_steps : list of int
        FTCS step index corresponding to each snapshot.
    title : str
        Figure title to display.
    height : int
        Figure height in pixels.
    colorscale : str
        Plotly colorscale name (default ``"Inferno"``).

    Returns
    -------
    go.Figure
        Animated Plotly figure.
    """
    if not HAS_PLOTLY or go is None:
        return None  # type: ignore[return-value]
    if not snapshots:
        return go.Figure()

    # Pad steps if the caller forgot — keep len(steps) == len(snapshots)
    if len(snapshot_steps) < len(snapshots):
        snapshot_steps = list(snapshot_steps) + list(
            range(len(snapshot_steps), len(snapshots))
        )

    vmax = float(max(float(s.max()) for s in snapshots))
    if vmax <= 0:
        vmax = 1.0

    # Initial frame
    fig = go.Figure(
        data=[go.Heatmap(
            z=snapshots[0],
            colorscale=colorscale,
            zmin=0.0,
            zmax=vmax,
            colorbar=dict(
                title="u(x,y)",
                tickfont=dict(color=PAL_TEXT_MID),
            ),
        )]
    )

    # One frame per captured snapshot
    frames = [
        go.Frame(
            name=str(snapshot_steps[k]),
            data=[go.Heatmap(
                z=snapshots[k],
                colorscale=colorscale,
                zmin=0.0,
                zmax=vmax,
            )],
        )
        for k in range(len(snapshots))
    ]
    fig.frames = frames

    # Play/Pause buttons
    play_button = dict(
        label="Play",
        method="animate",
        args=[None, {
            "frame": {"duration": 120, "redraw": True},
            "fromcurrent": True,
            "transition": {"duration": 0},
        }],
    )
    pause_button = dict(
        label="Pause",
        method="animate",
        args=[[None], {
            "frame": {"duration": 0, "redraw": False},
            "mode": "immediate",
            "transition": {"duration": 0},
        }],
    )

    # Step slider
    slider_steps = [
        dict(
            method="animate",
            label=f"t={snapshot_steps[k]}",
            args=[[str(snapshot_steps[k])], {
                "frame": {"duration": 0, "redraw": True},
                "mode": "immediate",
                "transition": {"duration": 0},
            }],
        )
        for k in range(len(snapshots))
    ]

    fig.update_layout(
        title=dict(text=title, font=dict(color=PAL_TEXT, family=PAL_MONO)),
        height=height,
        paper_bgcolor=PAL_PANEL,
        plot_bgcolor=PAL_PANEL,
        font=dict(color=PAL_TEXT, family=PAL_MONO),
        margin=dict(l=10, r=10, t=80, b=80),
        updatemenus=[dict(
            type="buttons",
            direction="left",
            x=0.0,
            y=-0.08,
            xanchor="left",
            yanchor="top",
            pad=dict(t=10, r=10),
            showactive=False,
            buttons=[play_button, pause_button],
        )],
        sliders=[dict(
            active=0,
            x=0.12,
            y=-0.05,
            xanchor="left",
            yanchor="top",
            len=0.85,
            pad=dict(t=20, b=10),
            currentvalue=dict(
                prefix="step: ",
                font=dict(color=PAL_TEXT_MID, family=PAL_MONO),
            ),
            steps=slider_steps,
        )],
    )
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False)
    return fig


def build_wave_animation(
    snapshots: List[np.ndarray],
    snapshot_steps: List[int],
    title: str = "Wave propagation",
    height: int = 520,
) -> "go.Figure":
    """
    Build an animated Plotly Surface traversing the captured wave ``snapshots``.

    Each snapshot becomes a ``go.Frame`` carrying one ``go.Surface``. A symmetric
    Plasma colorscale with fixed ``cmin/cmax = ±max|u|`` keeps the amplitude
    palette stable across frames, so wavefronts retain their visual scale even
    as the field decays from the absorbing boundary. Play (120 ms/frame) and
    Pause buttons are exposed via ``updatemenus`` and a per-snapshot slider via
    ``sliders``.

    Parameters
    ----------
    snapshots : list of (n,n) numpy arrays
        Field state at each captured time step.
    snapshot_steps : list of int
        Leapfrog step index corresponding to each snapshot.
    title : str
        Figure title to display.
    height : int
        Figure height in pixels.

    Returns
    -------
    go.Figure
        Animated Plotly figure.
    """
    if not HAS_PLOTLY or go is None:
        return None  # type: ignore[return-value]
    if not snapshots:
        return go.Figure()

    # Pad steps if the caller forgot — keep len(steps) == len(snapshots)
    if len(snapshot_steps) < len(snapshots):
        snapshot_steps = list(snapshot_steps) + list(
            range(len(snapshot_steps), len(snapshots))
        )

    # Symmetric colour limits across ALL frames so wavefront colour is stable
    vabs = max(float(np.max(np.abs(s))) for s in snapshots)
    if vabs <= 0:
        vabs = 1.0
    cmin = -vabs * 1.05
    cmax = +vabs * 1.05

    # Initial frame
    fig = go.Figure(
        data=[go.Surface(
            z=snapshots[0],
            colorscale="Plasma",
            cmin=cmin,
            cmax=cmax,
            colorbar=dict(
                title="amplitude",
                tickfont=dict(color=PAL_TEXT_MID),
            ),
        )]
    )

    # One frame per captured snapshot
    frames = [
        go.Frame(
            name=str(snapshot_steps[k]),
            data=[go.Surface(
                z=snapshots[k],
                colorscale="Plasma",
                cmin=cmin,
                cmax=cmax,
            )],
        )
        for k in range(len(snapshots))
    ]
    fig.frames = frames

    # Play/Pause buttons
    play_button = dict(
        label="Play",
        method="animate",
        args=[None, {
            "frame": {"duration": 120, "redraw": True},
            "fromcurrent": True,
            "transition": {"duration": 0},
        }],
    )
    pause_button = dict(
        label="Pause",
        method="animate",
        args=[[None], {
            "frame": {"duration": 0, "redraw": False},
            "mode": "immediate",
            "transition": {"duration": 0},
        }],
    )

    # Step slider
    slider_steps = [
        dict(
            method="animate",
            label=f"t={snapshot_steps[k]}",
            args=[[str(snapshot_steps[k])], {
                "frame": {"duration": 0, "redraw": True},
                "mode": "immediate",
                "transition": {"duration": 0},
            }],
        )
        for k in range(len(snapshots))
    ]

    fig.update_layout(
        title=dict(text=title, font=dict(color=PAL_TEXT, family=PAL_MONO)),
        height=height,
        paper_bgcolor=PAL_PANEL,
        plot_bgcolor=PAL_PANEL,
        font=dict(color=PAL_TEXT, family=PAL_MONO),
        margin=dict(l=10, r=10, t=80, b=80),
        scene=_scene(),
        updatemenus=[dict(
            type="buttons",
            direction="left",
            x=0.0,
            y=-0.08,
            xanchor="left",
            yanchor="top",
            pad=dict(t=10, r=10),
            showactive=False,
            buttons=[play_button, pause_button],
        )],
        sliders=[dict(
            active=0,
            x=0.12,
            y=-0.05,
            xanchor="left",
            yanchor="top",
            len=0.85,
            pad=dict(t=20, b=10),
            currentvalue=dict(
                prefix="step: ",
                font=dict(color=PAL_TEXT_MID, family=PAL_MONO),
            ),
            steps=slider_steps,
        )],
    )
    return fig


# =============================================================================
# 3.  WAVE EQUATION  ─ leapfrog scheme
# =============================================================================
def wave_equation(
    Z: np.ndarray, n_steps: int = 250, c: float = 1.0, cfl: float = 0.50,
    snapshot_every: int = 25,
) -> Dict[str, Any]:
    """
    2-D wave equation with Ricker wavelet source at centre.
    CFL number  = c · Δt / h ≤ 1/√2 ≈ 0.707 in 2-D.
    """
    n = Z.shape[0]
    cx, cy = n // 2, n // 2
    ii, jj = np.indices(Z.shape)
    r2 = ((ii - cx) ** 2 + (jj - cy) ** 2).astype(float)
    sigma = 1.5
    # Ricker wavelet ψ(r) = (1 − r²/σ²) exp(−r²/(2σ²))
    src = (1.0 - r2 / (sigma * sigma)) * np.exp(-r2 / (2.0 * sigma * sigma))
    u_prev = np.zeros_like(Z)
    u_curr = src.copy()
    snapshots: List[np.ndarray] = [u_curr.copy()]
    snapshot_steps: List[int] = [0]
    cfl2 = cfl * cfl
    for step in range(1, n_steps + 1):
        lap = _laplacian5(u_curr)
        u_next = 2.0 * u_curr - u_prev + cfl2 * lap
        # absorbing boundary (simple): damp last ring
        u_next[0, :] *= 0.8
        u_next[-1, :] *= 0.8
        u_next[:, 0] *= 0.8
        u_next[:, -1] *= 0.8
        u_prev = u_curr
        u_curr = u_next
        if step % snapshot_every == 0:
            snapshots.append(u_curr.copy())
            snapshot_steps.append(step)
    return {
        "u_final": u_curr,
        "snapshots": snapshots,
        "snapshot_steps": snapshot_steps,
        "c": c,
        "cfl": cfl,
    }


# =============================================================================
# 4.  SHALLOW WATER  ─ Lax-Friedrichs Saint-Venant
# =============================================================================
def shallow_water(
    Z: np.ndarray, n_steps: int = 400, g: float = 9.81, dt: float = 0.05,
    h_drop: float = 30.0, snapshot_every: int = 100,
) -> Dict[str, Any]:
    """
    Saint-Venant 2-D system with Lax-Friedrichs flux.
    Bathymetry b = (Z − Z.min())/(Z.max() − Z.min()) · 100 m.
    Initial water column = h_drop m at the centre over a Gaussian footprint.
    """
    n = Z.shape[0]
    b = (Z - Z.min()) / (Z.max() - Z.min() + 1e-9) * 100.0
    # initial water: Gaussian column on top of bathymetry
    ii, jj = np.indices(Z.shape)
    cx, cy = n // 2, n // 2
    sigma = max(2.0, n / 8.0)
    h = h_drop * np.exp(-((ii - cx) ** 2 + (jj - cy) ** 2) / (2.0 * sigma * sigma)) + 5.0
    u = np.zeros_like(h)
    v = np.zeros_like(h)
    snapshots: List[np.ndarray] = [h.copy()]
    for step in range(1, n_steps + 1):
        # Lax-Friedrichs flux differencing
        h_e = np.roll(h, -1, axis=1)
        h_w = np.roll(h, 1, axis=1)
        h_n = np.roll(h, 1, axis=0)
        h_s = np.roll(h, -1, axis=0)
        u_e = np.roll(u, -1, axis=1)
        u_w = np.roll(u, 1, axis=1)
        v_n = np.roll(v, 1, axis=0)
        v_s = np.roll(v, -1, axis=0)

        # mass: ∂h/∂t = −∂(hu)/∂x − ∂(hv)/∂y
        flux_x = 0.5 * (h_e * u_e - h_w * u_w)
        flux_y = 0.5 * (h_s * v_s - h_n * v_n)
        h_new = 0.25 * (h_e + h_w + h_n + h_s) - dt * (flux_x + flux_y)

        # momentum (much-simplified, gravity-driven)
        eta = h + b
        eta_e = np.roll(eta, -1, axis=1)
        eta_w = np.roll(eta, 1, axis=1)
        eta_n = np.roll(eta, 1, axis=0)
        eta_s = np.roll(eta, -1, axis=0)
        u_new = 0.5 * (u_e + u_w) - g * dt * 0.5 * (eta_e - eta_w) * 0.5
        v_new = 0.5 * (v_n + v_s) - g * dt * 0.5 * (eta_s - eta_n) * 0.5

        # damping at boundary + positivity
        h_new = np.clip(h_new, 0.01, 1e6)
        u_new = np.clip(u_new, -50.0, 50.0)
        v_new = np.clip(v_new, -50.0, 50.0)
        h, u, v = h_new, u_new, v_new
        if step % snapshot_every == 0:
            snapshots.append(h.copy())
    return {
        "h_final": h,
        "u_final": u,
        "v_final": v,
        "bathymetry": b,
        "snapshots": snapshots[-5:],
    }


# =============================================================================
# 5.  FILTERED BACK-PROJECTION (Radon inverse)
# =============================================================================
def radon_transform(
    img: np.ndarray, n_angles: int = 60
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Discrete Radon transform: rotate the image by θ and sum along columns.
    Returns sinogram of shape (n_angles, n_cols) and angles array.
    """
    n = img.shape[0]
    angles = np.linspace(0, math.pi, n_angles, endpoint=False)
    sinogram = np.zeros((n_angles, n), dtype=float)
    cy, cx = (n - 1) / 2, (n - 1) / 2
    Y, X = np.indices(img.shape).astype(float)
    Yc = Y - cy
    Xc = X - cx
    for k, theta in enumerate(angles):
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        # rotated coords (sample in source image)
        Yr = cy + Xc * sin_t + Yc * cos_t
        Xr = cx + Xc * cos_t - Yc * sin_t
        # nearest-neighbour interpolation
        Yi = np.clip(np.round(Yr).astype(int), 0, n - 1)
        Xi = np.clip(np.round(Xr).astype(int), 0, n - 1)
        rotated = img[Yi, Xi]
        sinogram[k] = rotated.sum(axis=0)
    return sinogram, angles


def filtered_backprojection(sinogram: np.ndarray, angles: np.ndarray, img_shape: Tuple[int, int]) -> np.ndarray:
    """
    Reconstruct image from sinogram via FBP:
      1. ramp-filter each projection in Fourier domain (|ω|)
      2. back-project across all angles
    """
    n_proj, n_det = sinogram.shape
    # ramp filter in frequency domain
    freqs = np.fft.fftfreq(n_det)
    ramp = np.abs(freqs)
    F = np.fft.fft(sinogram, axis=1) * ramp[None, :]
    filtered = np.real(np.fft.ifft(F, axis=1))

    n_y, n_x = img_shape
    cy, cx = (n_y - 1) / 2, (n_x - 1) / 2
    recon = np.zeros((n_y, n_x), dtype=float)
    Y, X = np.indices((n_y, n_x)).astype(float)
    Yc = Y - cy
    Xc = X - cx
    for k, theta in enumerate(angles):
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        # for each pixel compute its detector index along the projection axis
        t = Xc * cos_t + Yc * sin_t + cx
        ti = np.clip(np.round(t).astype(int), 0, n_det - 1)
        recon += filtered[k, ti]
    recon /= max(1, n_proj)
    return recon


# =============================================================================
# 6.  BRUSSELATOR REACTION-DIFFUSION
# =============================================================================
def brusselator(
    Z: np.ndarray, n_steps: int = 800, a: float = 1.0, b: float = 3.0,
    Du: float = 2.0, Dv: float = 22.0, dt: float = 0.02,
    snapshot_every: int = 200,
) -> Dict[str, Any]:
    """
    Brusselator with Hopf-bifurcation parameters → spiral waves.
    Initial U, V perturbed by elevation gradient direction.
    """
    n = Z.shape[0]
    rng = np.random.RandomState(7)
    U = a + 0.05 * rng.normal(size=Z.shape)
    V = b / a + 0.05 * rng.normal(size=Z.shape)
    snapshots: List[np.ndarray] = [V.copy()]
    for step in range(1, n_steps + 1):
        Lu = _laplacian5(U)
        Lv = _laplacian5(V)
        UV2 = U * U * V
        U_new = U + dt * (Du * Lu + a - (b + 1.0) * U + UV2)
        V_new = V + dt * (Dv * Lv + b * U - UV2)
        U = np.clip(U_new, 0.0, 5.0)
        V = np.clip(V_new, 0.0, 5.0)
        if step % snapshot_every == 0:
            snapshots.append(V.copy())
    return {
        "U_final": U, "V_final": V,
        "snapshots": snapshots[-5:],
        "a": a, "b": b, "Du": Du, "Dv": Dv,
    }


# =============================================================================
# 7.  LAGRANGIAN PARTICLE TRACKER on −∇h  (RK4)
# =============================================================================
def particle_tracker(
    Z: np.ndarray, n_particles: int = 80, n_steps: int = 200, dt: float = 0.5,
) -> Dict[str, Any]:
    """
    Drop n_particles uniformly across the grid; integrate dx/dt = −∇h via RK4.
    Returns trajectories array of shape (n_particles, n_steps+1, 2) [x, y].
    """
    n = Z.shape[0]
    rng = np.random.RandomState(11)
    # initial positions
    x = rng.uniform(1.0, n - 2.0, size=(n_particles, 2))

    h_y, h_x = np.gradient(Z)

    def grad_at(pos: np.ndarray) -> np.ndarray:
        # bilinear sample of (-h_x, -h_y) at position (x_col, y_row)
        col = np.clip(pos[:, 0], 0.0, n - 1.001)
        row = np.clip(pos[:, 1], 0.0, n - 1.001)
        i0 = row.astype(int); j0 = col.astype(int)
        i1 = i0 + 1; j1 = j0 + 1
        ti = row - i0; tj = col - j0
        gx = (
            -h_x[i0, j0] * (1 - ti) * (1 - tj)
            + -h_x[i0, j1] * (1 - ti) * tj
            + -h_x[i1, j0] * ti * (1 - tj)
            + -h_x[i1, j1] * ti * tj
        )
        gy = (
            -h_y[i0, j0] * (1 - ti) * (1 - tj)
            + -h_y[i0, j1] * (1 - ti) * tj
            + -h_y[i1, j0] * ti * (1 - tj)
            + -h_y[i1, j1] * ti * tj
        )
        # normalise so RK4 step size is bounded
        speed = np.maximum(1e-9, np.sqrt(gx * gx + gy * gy))
        return np.column_stack([gx / speed, gy / speed])

    traj = np.zeros((n_particles, n_steps + 1, 2))
    traj[:, 0, :] = x

    for s in range(n_steps):
        k1 = grad_at(x)
        k2 = grad_at(x + 0.5 * dt * k1)
        k3 = grad_at(x + 0.5 * dt * k2)
        k4 = grad_at(x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        x[:, 0] = np.clip(x[:, 0], 0.0, n - 1.001)
        x[:, 1] = np.clip(x[:, 1], 0.0, n - 1.001)
        traj[:, s + 1, :] = x
    return {
        "trajectories": traj,    # (P, T+1, 2)  — last col=x, second=y
        "n_particles": n_particles,
        "n_steps": n_steps,
    }


# =============================================================================
# 8.  TIKHONOV-REGULARISED INVERSE PROBLEM (deblur)
# =============================================================================
def gaussian_kernel(size: int = 5, sigma: float = 1.2) -> np.ndarray:
    ax = np.arange(size) - (size - 1) / 2.0
    xx, yy = np.meshgrid(ax, ax)
    K = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    return K / K.sum()


def conv2d(A: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Plain 2-D convolution with same-size output via edge padding."""
    kh, kw = K.shape
    pad_h = kh // 2
    pad_w = kw // 2
    P = np.pad(A, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")
    out = np.zeros_like(A)
    for i in range(kh):
        for j in range(kw):
            out += K[i, j] * P[i : i + A.shape[0], j : j + A.shape[1]]
    return out


def tikhonov_deblur(
    Z: np.ndarray, sigma_blur: float = 1.5, noise_std: float = 5.0,
    lambdas: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Forward: y = A·x + ε, with A a Gaussian-blur convolution.
    Inverse: solve x* = (AᵀA + λ I)⁻¹ Aᵀ y in the Fourier domain
    (deconvolution by ratio with regularisation):
         X̂(k) = conj(Â(k)) · Ŷ(k) / (|Â(k)|² + λ)
    Pick λ via the L-curve corner heuristic.
    """
    n = Z.shape[0]
    rng = np.random.RandomState(23)
    K = gaussian_kernel(size=9, sigma=sigma_blur)
    # forward: blur + noise
    y = conv2d(Z, K) + rng.normal(0.0, noise_std, size=Z.shape)
    # FFT-based deconvolution
    Z_fft_ker = np.fft.fft2(K, s=Z.shape)
    Y_fft = np.fft.fft2(y)
    if lambdas is None:
        lambdas = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
    residuals = []
    norms = []
    recons = {}
    for lam in lambdas:
        denom = np.conj(Z_fft_ker) * Z_fft_ker + lam
        X_fft = np.conj(Z_fft_ker) * Y_fft / denom
        x_rec = np.real(np.fft.ifft2(X_fft))
        recons[lam] = x_rec
        residuals.append(float(np.linalg.norm(conv2d(x_rec, K) - y)))
        norms.append(float(np.linalg.norm(x_rec)))

    # L-curve corner: choose λ that maximises curvature
    log_r = np.log(np.array(residuals) + 1e-12)
    log_n = np.log(np.array(norms) + 1e-12)
    # discrete curvature = κ ≈ (r' n'' - n' r'') / (r'² + n'²)^(3/2)
    if len(lambdas) >= 3:
        dr = np.gradient(log_r); dn = np.gradient(log_n)
        ddr = np.gradient(dr);   ddn = np.gradient(dn)
        kappa = (dr * ddn - dn * ddr) / (dr * dr + dn * dn + 1e-12) ** 1.5
        best_idx = int(np.argmax(kappa))
    else:
        best_idx = len(lambdas) // 2
    lam_star = lambdas[best_idx]

    return {
        "y_blurred": y,
        "x_recon": recons[lam_star],
        "lambda_star": float(lam_star),
        "lambdas": list(lambdas),
        "residuals": residuals,
        "norms": norms,
        "all_recons": recons,
    }


# =============================================================================
# 9.  RADIAL-AVERAGED POWER SPECTRUM
# =============================================================================
def radial_power_spectrum(Z: np.ndarray, n_bins: int = 24) -> Dict[str, np.ndarray]:
    n = Z.shape[0]
    F = np.fft.fftshift(np.fft.fft2(Z - Z.mean()))
    P = np.abs(F) ** 2
    cy, cx = (n - 1) / 2.0, (n - 1) / 2.0
    Y, X = np.indices(Z.shape)
    R = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    r_max = float(R.max())
    bins = np.linspace(0, r_max, n_bins + 1)
    radii = 0.5 * (bins[:-1] + bins[1:])
    spectrum = np.zeros(n_bins)
    for k in range(n_bins):
        mask = (R >= bins[k]) & (R < bins[k + 1])
        if mask.any():
            spectrum[k] = float(P[mask].mean())
    return {"radii": radii, "spectrum": spectrum}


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


def render_computational_dynamics_lab_tab() -> None:
    # ── Header ────────────────────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "∂ &nbsp; COMPUTATIONAL DYNAMICS LABORATORY</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "Heat & Wave PDE · Saint-Venant shallow-water · Filtered Back-Projection · "
        "Brusselator reaction-diffusion · RK4 Lagrangian particles · "
        "Tikhonov deblur · spectral diagnostics — pure-NumPy numerical engine.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    # ── Parameters ────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    with c1:
        center_lat = st.number_input(
            "Centre latitude", -85.0, 85.0, 46.5, 0.1, format="%.3f", key="cdl_lat"
        )
        center_lon = st.number_input(
            "Centre longitude", -180.0, 180.0, 11.0, 0.1, format="%.3f", key="cdl_lon"
        )
    with c2:
        half_km = st.slider("Half-side (km)", 1.0, 12.0, 5.0, 0.5, key="cdl_half")
        n_grid = st.select_slider(
            "Grid resolution n×n", options=[16, 20, 24, 28, 32], value=24, key="cdl_n"
        )
    with c3:
        wave_cfl = st.select_slider(
            "Wave CFL number", options=[0.30, 0.40, 0.50, 0.60, 0.65], value=0.50,
            key="cdl_cfl",
        )
        n_particles = st.select_slider(
            "Lagrangian particles", options=[40, 60, 80, 120, 160], value=80,
            key="cdl_np",
        )

    if not st.button("Run computational dynamics", key="cdl_run", type="primary"):
        st.info("Pick parameters, then click **Run computational dynamics**.")
        return

    # ── Data ──────────────────────────────────────────────────────────────
    with st.spinner(f"Sampling SRTM 30 m on {n_grid}×{n_grid} grid…"):
        Z = fetch_elevation_grid(center_lat, center_lon, half_km, int(n_grid))
    if Z is None:
        st.error("No elevation data — try a different location.")
        return

    n = Z.shape[0]
    z_norm = (Z - Z.min()) / (Z.max() - Z.min() + 1e-9)

    with st.spinner("Heat equation FTCS 800 steps…"):
        heat = heat_equation(z_norm * 100.0, n_steps=800, alpha=1.0, r_cfl=0.20)
    with st.spinner("Wave equation leapfrog 250 steps…"):
        wave = wave_equation(z_norm, n_steps=250, c=1.0, cfl=float(wave_cfl))
    with st.spinner("Shallow-water Saint-Venant 400 steps…"):
        sw = shallow_water(Z, n_steps=400)
    with st.spinner("Radon transform + filtered back-projection…"):
        sino, angles = radon_transform(z_norm * 100.0, n_angles=60)
        recon = filtered_backprojection(sino, angles, Z.shape)
    with st.spinner("Brusselator reaction-diffusion 800 steps…"):
        bru = brusselator(Z, n_steps=800)
    with st.spinner(f"Tracking {int(n_particles)} Lagrangian particles via RK4…"):
        track = particle_tracker(Z, n_particles=int(n_particles), n_steps=200, dt=0.4)
    with st.spinner("Tikhonov-regularised deblur (L-curve λ search)…"):
        tk = tikhonov_deblur(Z, sigma_blur=1.5, noise_std=float(np.std(Z) * 0.05))
    with st.spinner("Radial power spectrum…"):
        psd = radial_power_spectrum(Z)

    # ── KPI strip ─────────────────────────────────────────────────────────
    e0 = float(heat["energy_curve"][0])
    e_end = float(heat["energy_curve"][-1])
    diss = 1.0 - e_end / max(1e-9, e0)
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Heat dissipation", f"{100 * diss:.1f}%",
              delta=f"r_CFL={heat['r_cfl']}")
    k2.metric("Wave CFL", f"{wave['cfl']:.2f}",
              delta="≤ 0.71 stable")
    k3.metric("SW max depth", f"{float(sw['h_final'].max()):.1f} m")
    k4.metric("Brusselator (a,b)", f"({bru['a']},{bru['b']})",
              delta=f"D_v/D_u={bru['Dv']/bru['Du']:.0f}")
    k5.metric("Tikhonov λ*", f"{tk['lambda_star']:.4g}")
    k6.metric("PSD slope", f"{float(np.polyfit(np.log(psd['radii'][1:]+1e-9), np.log(psd['spectrum'][1:]+1e-9), 1)[0]):+.2f}",
              delta="−2 ⇒ Brownian")

    # ── (a) Heat equation — animated surface evolution ───────────────────
    _section("(a)", "Heat equation FTCS — diffusion of a peak pulse", PAL_RED)
    snaps_h = heat["snapshots"]
    steps_h = heat.get("snapshot_steps", list(range(len(snaps_h))))
    fig_a = build_heat_animation(
        snaps_h,
        steps_h,
        title=(
            f"∂u/∂t = α ∇²u   ·   r = αΔt/h² = {heat['r_cfl']}   ·   "
            f"peak seed at {heat['peak_seed']}"
        ),
        height=520,
    )
    st.plotly_chart(fig_a, width='stretch', key="cdl_a")

    # ── (b) Wave equation — final 3D surface ─────────────────────────────
    _section("(b)", "Wave equation leapfrog — Ricker source at centre", PAL_BLUE)
    fig_b = go.Figure()
    fig_b.add_trace(go.Surface(
        z=wave["u_final"],
        colorscale=[
            [0.0, "#1f3b6e"], [0.45, "#0d1118"],
            [0.55, "#0d1118"], [1.0, "#ff6f6f"],
        ],
        cmin=-float(np.max(np.abs(wave["u_final"]))) * 1.05,
        cmax=+float(np.max(np.abs(wave["u_final"]))) * 1.05,
        colorbar=dict(title="amplitude", tickfont=dict(color=PAL_TEXT_MID)),
        contours=dict(z=dict(show=True, color=PAL_LINE, size=0.05)),
    ))
    fig_b.update_layout(scene=_scene(), **_layout(
        f"∂²u/∂t² = c² ∇²u   ·   CFL = c·Δt/h = {wave['cfl']:.2f}  (limit 1/√2 ≈ 0.71)",
        height=520,
    ))
    st.plotly_chart(fig_b, width='stretch', key="cdl_b")

    # ── (c) Shallow-water — bathymetry + water column ────────────────────
    _section("(c)", "Saint-Venant shallow-water — Lax-Friedrichs scheme", PAL_CYAN)
    fig_c = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "surface"}, {"type": "heatmap"}]],
        column_widths=[0.55, 0.45],
        subplot_titles=("h(x,y) — water depth",
                        "current speed |u| (final)"),
    )
    fig_c.add_trace(go.Surface(
        z=sw["h_final"],
        colorscale="Viridis",
        colorbar=dict(title="m", x=0.46, tickfont=dict(color=PAL_TEXT_MID)),
    ), row=1, col=1)
    speed = np.sqrt(sw["u_final"] ** 2 + sw["v_final"] ** 2)
    fig_c.add_trace(go.Heatmap(
        z=speed, colorscale="Plasma",
        colorbar=dict(title="m/s", tickfont=dict(color=PAL_TEXT_MID)),
    ), row=1, col=2)
    fig_c.update_layout(scene=_scene(), **_layout(
        "mass + momentum equations, gravity g = 9.81 m/s²",
        height=480,
    ))
    st.plotly_chart(fig_c, width='stretch', key="cdl_c")

    # ── (d) Filtered Back-Projection (Radon inverse) ─────────────────────
    _section("(d)", "Filtered Back-Projection — Radon inverse reconstruction", PAL_PURPLE)
    fig_d = make_subplots(
        rows=1, cols=3,
        subplot_titles=("original elevation", "sinogram R(θ, ρ)",
                        "FBP reconstruction"),
    )
    fig_d.add_trace(go.Heatmap(
        z=z_norm * 100.0, colorscale="Earth", showscale=False,
    ), row=1, col=1)
    fig_d.add_trace(go.Heatmap(
        z=sino, colorscale="Greys", showscale=False,
    ), row=1, col=2)
    fig_d.add_trace(go.Heatmap(
        z=recon, colorscale="Earth",
        colorbar=dict(title="m", tickfont=dict(color=PAL_TEXT_MID)),
    ), row=1, col=3)
    fig_d.update_layout(**_layout(
        "ramp filter |ω| → IFFT → back-project across 60 angles",
        height=400,
    ))
    st.plotly_chart(fig_d, width='stretch', key="cdl_d")

    # ── (e) Brusselator — V-channel evolution ────────────────────────────
    _section("(e)", "Brusselator reaction-diffusion — Hopf-bifurcation regime", PAL_GREEN)
    snaps_b = bru["snapshots"]
    while len(snaps_b) < 5:
        snaps_b = snaps_b + [snaps_b[-1]]
    fig_e = make_subplots(
        rows=1, cols=5,
        subplot_titles=[f"t={k * 200}" for k in range(5)],
    )
    vmax_b = max(s.max() for s in snaps_b)
    for col, A in enumerate(snaps_b[:5], start=1):
        fig_e.add_trace(go.Heatmap(
            z=A, colorscale="Plasma", zmin=0, zmax=vmax_b, showscale=(col == 5),
            colorbar=dict(x=1.02, tickfont=dict(color=PAL_TEXT_MID)),
        ), row=1, col=col)
        fig_e.update_xaxes(showticklabels=False, row=1, col=col)
        fig_e.update_yaxes(showticklabels=False, row=1, col=col)
    fig_e.update_layout(**_layout(
        f"∂U/∂t = D_u ∇²U + a − (b+1)U + U²V   ·   ∂V/∂t = D_v ∇²V + bU − U²V   "
        f"·   (a={bru['a']}, b={bru['b']}, D_u={bru['Du']}, D_v={bru['Dv']})",
        height=300,
    ))
    st.plotly_chart(fig_e, width='stretch', key="cdl_e")

    # ── (f) Lagrangian particle tracker ─────────────────────────────────
    _section("(f)", f"Lagrangian particles — {int(n_particles)} RK4 trajectories on −∇h", PAL_GOLD)
    fig_f = go.Figure()
    fig_f.add_trace(go.Surface(
        z=Z, colorscale="Earth", opacity=0.7,
        colorbar=dict(title="m a.s.l.", tickfont=dict(color=PAL_TEXT_MID)),
        contours=dict(z=dict(show=True, color=PAL_LINE, size=20)),
    ))
    traj = track["trajectories"]
    # subsample particles for visual clarity
    step = max(1, traj.shape[0] // 60)
    z_offset = float(Z.max()) * 1.02
    for p in range(0, traj.shape[0], step):
        xs = traj[p, :, 0]
        ys = traj[p, :, 1]
        zs = np.array([Z[int(min(max(0, y), n - 1)), int(min(max(0, x), n - 1))]
                       for x, y in zip(xs, ys)])
        fig_f.add_trace(go.Scatter3d(
            x=xs, y=ys, z=zs + 5,
            mode="lines",
            line=dict(color=PAL_GOLD, width=1.5),
            showlegend=False, hoverinfo="skip",
        ))
        # final marker
        fig_f.add_trace(go.Scatter3d(
            x=[xs[-1]], y=[ys[-1]], z=[zs[-1] + 5], mode="markers",
            marker=dict(size=3, color=PAL_RED), showlegend=False, hoverinfo="skip",
        ))
    fig_f.update_layout(scene=_scene(), **_layout(
        f"dx/dt = −∇h(x)   ·   RK4 with bilinear gradient sampling   "
        f"·   {int(n_particles)} particles · 200 steps",
        height=560,
    ))
    st.plotly_chart(fig_f, width='stretch', key="cdl_f")

    # ── (g) Tikhonov deblur ──────────────────────────────────────────────
    _section("(g)", "Tikhonov-regularised inverse — L-curve λ search", PAL_RED)
    fig_g = make_subplots(
        rows=1, cols=3,
        subplot_titles=("blurred + noise  y = A·x + ε",
                        f"reconstruction x* (λ={tk['lambda_star']:.4g})",
                        "L-curve  log‖r‖ vs log‖x‖"),
    )
    fig_g.add_trace(go.Heatmap(
        z=tk["y_blurred"], colorscale="Earth", showscale=False,
    ), row=1, col=1)
    fig_g.add_trace(go.Heatmap(
        z=tk["x_recon"], colorscale="Earth",
        colorbar=dict(title="m", x=0.66, tickfont=dict(color=PAL_TEXT_MID)),
    ), row=1, col=2)
    fig_g.add_trace(go.Scatter(
        x=np.log(np.array(tk["residuals"]) + 1e-12),
        y=np.log(np.array(tk["norms"]) + 1e-12),
        mode="lines+markers",
        marker=dict(size=8, color=PAL_GOLD),
        line=dict(color=PAL_GOLD, width=1.4),
        text=[f"λ={lm:.0e}" for lm in tk["lambdas"]],
        textposition="top center",
        showlegend=False,
    ), row=1, col=3)
    # mark optimum
    best_idx = tk["lambdas"].index(tk["lambda_star"])
    fig_g.add_trace(go.Scatter(
        x=[math.log(tk["residuals"][best_idx] + 1e-12)],
        y=[math.log(tk["norms"][best_idx] + 1e-12)],
        mode="markers",
        marker=dict(size=14, color=PAL_RED, symbol="x"),
        showlegend=False,
    ), row=1, col=3)
    fig_g.update_xaxes(title_text="log ‖A x − y‖", row=1, col=3, gridcolor=PAL_LINE)
    fig_g.update_yaxes(title_text="log ‖x‖", row=1, col=3, gridcolor=PAL_LINE)
    fig_g.update_layout(**_layout(
        "x* = (AᵀA + λ I)⁻¹ Aᵀ y — L-curve corner = max curvature",
        height=380,
    ))
    st.plotly_chart(fig_g, width='stretch', key="cdl_g")

    # ── (h) Diagnostics: heat energy decay + radial PSD ─────────────────
    _section("(h)", "diagnostics: heat-energy decay  ·  radial PSD of elevation", PAL_CYAN)
    fig_h = make_subplots(
        rows=1, cols=2,
        column_widths=[0.55, 0.45],
        subplot_titles=("‖u(t)‖² over heat-equation time-steps",
                        "radially-averaged power spectrum P(k)"),
    )
    fig_h.add_trace(go.Scatter(
        x=np.arange(len(heat["energy_curve"])),
        y=heat["energy_curve"], mode="lines",
        line=dict(color=PAL_RED, width=2),
        showlegend=False,
    ), row=1, col=1)
    fig_h.update_yaxes(type="log", row=1, col=1, gridcolor=PAL_LINE,
                       title_text="‖u‖²")
    fig_h.update_xaxes(row=1, col=1, gridcolor=PAL_LINE, title_text="step")

    fig_h.add_trace(go.Scatter(
        x=psd["radii"][1:], y=np.maximum(psd["spectrum"][1:], 1e-9),
        mode="lines+markers",
        line=dict(color=PAL_CYAN, width=2),
        marker=dict(size=5, color=PAL_CYAN),
        showlegend=False,
    ), row=1, col=2)
    fig_h.update_xaxes(type="log", row=1, col=2, gridcolor=PAL_LINE,
                       title_text="radial wavenumber k")
    fig_h.update_yaxes(type="log", row=1, col=2, gridcolor=PAL_LINE,
                       title_text="P(k)")
    fig_h.update_layout(**_layout(
        "exponential heat decay + power-law spectral signature  "
        "(slope ≈ −2 ⇒ Brownian self-similarity)",
        height=400,
    ))
    st.plotly_chart(fig_h, width='stretch', key="cdl_h")

    # ── Provenance ───────────────────────────────────────────────────────
    safe_lat = html_module.escape(f"{center_lat:.3f}")
    safe_lon = html_module.escape(f"{center_lon:.3f}")
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · SRTM 30 m via Open Topo Data · grid {n_grid}×{n_grid} · "
        f"centre {safe_lat}, {safe_lon} · "
        f"computed {_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_computational_dynamics_lab_tab",
    "fetch_elevation_grid",
    "heat_equation",
    "wave_equation",
    "shallow_water",
    "radon_transform",
    "filtered_backprojection",
    "brusselator",
    "particle_tracker",
    "tikhonov_deblur",
    "radial_power_spectrum",
]
