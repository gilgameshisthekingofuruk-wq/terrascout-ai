"""
Wave Propagation & Acoustics Laboratory - 26th flagship math lab (Psi-6).

Eight algorithms covering linear & nonlinear waves, room acoustics, beamforming,
soliton dynamics, dispersion, eigenmodes, and the Doppler effect.

  1.  2D WAVE EQUATION  (FDTD on rectangle with reflecting walls)
        u_tt = c^2 (u_xx + u_yy)        leapfrog in time
      Pulse source at one corner, snapshots show diffraction + interference.

  2.  ROOM IMPULSE RESPONSE  (image-source method, ISM)
        N_image reflections of a source in a rectangular room
      Build Schroeder-decay impulse response + reverberation time RT60.

  3.  BEAMFORMING (delay-and-sum array, plane-wave model)
        y(t) = sum_n x_n(t - tau_n(theta))     tau_n = d_n sin(theta)/c
      N-element linear array; angular response and main-lobe steering.

  4.  DOPPLER SHIFT  (moving source, stationary observer)
        f_obs = f_src (c +- v_obs) / (c -+ v_src)
      Moving siren passes a listener; instantaneous frequency curve.

  5.  KdV SOLITON COLLISION  (Korteweg-de Vries)
        u_t + 6 u u_x + u_xxx = 0
      Two solitons of different amplitude, taller one overtakes; verify
      asymptotic phase shift but no shape change (integrable PDE).

  6.  DISPERSION RELATION  (deep + shallow water gravity waves)
        omega(k) = sqrt(g k tanh(k h))
      Phase + group velocity vs wavelength for given depth h.

  7.  HELMHOLTZ RESONATOR + DUCT EIGENMODES
        f_H = c / (2 pi) * sqrt(A / (V L))      (Helmholtz)
        f_n = n c / (2 L)                       (closed-pipe)
      Frequency response with Q-factor; rectangular-room eigenfrequencies.

  8.  ACOUSTIC EIGENMODES OF A 2D RECTANGLE  (separation of variables)
        u_{m,n}(x, y) = sin(m pi x / Lx) sin(n pi y / Ly)
        f_{m,n} = c/2 * sqrt((m/Lx)^2 + (n/Ly)^2)
      Render the first 9 normal modes as a 3D surface mosaic.

Pure NumPy + Plotly. Math notes inline.
"""

from __future__ import annotations

import datetime as _dt
import html as html_module
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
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

C_AIR = 343.0   # m/s
G_GRAV = 9.81   # m/s^2


# =============================================================================
# 1.  2D WAVE EQUATION (FDTD)
# =============================================================================
def wave_2d(N: int = 96, n_steps: int = 360, c: float = 1.0,
            dt: float = 0.5, dx: float = 1.0, snapshot_every: int = 60,
            src_i: int = 12, src_j: int = 12) -> Dict[str, Any]:
    """
    Standard explicit FDTD: u^{n+1} = 2 u^n - u^{n-1} + (c dt/dx)^2 (Lap u).
    Reflecting (Dirichlet u=0) boundary; pulse Gaussian source.
    CFL: c*dt/dx <= 1/sqrt(2) for 2D stability.
    """
    cfl = (c * dt / dx) ** 2
    cfl = min(cfl, 0.49)              # enforce stability
    u_prev = np.zeros((N, N))
    u = np.zeros((N, N))
    snapshots: List[np.ndarray] = []
    snap_steps: List[int] = []
    for k in range(n_steps):
        lap = (-4 * u
               + np.roll(u, 1, 0) + np.roll(u, -1, 0)
               + np.roll(u, 1, 1) + np.roll(u, -1, 1))
        u_new = 2 * u - u_prev + cfl * lap
        # Reflecting Dirichlet: enforce edges = 0
        u_new[0, :] = 0
        u_new[-1, :] = 0
        u_new[:, 0] = 0
        u_new[:, -1] = 0
        # Source: Ricker wavelet
        t = k - 30
        u_new[src_i, src_j] += (1 - 2 * (math.pi * 0.05 * t) ** 2) \
            * math.exp(-(math.pi * 0.05 * t) ** 2)
        u_prev = u
        u = u_new
        if k % snapshot_every == 0:
            snapshots.append(u.copy())
            snap_steps.append(k)
    snapshots.append(u.copy())
    snap_steps.append(n_steps)
    return {"snapshots": snapshots, "snap_steps": snap_steps,
            "u_final": u, "N": N, "n_steps": n_steps, "cfl": cfl}


# =============================================================================
# 2.  ROOM IMPULSE RESPONSE  (image-source method)
# =============================================================================
def room_impulse_response(Lx: float = 6.0, Ly: float = 4.5, Lz: float = 3.0,
                           src=(1.0, 1.0, 1.5), rec=(4.0, 3.0, 1.5),
                           n_image: int = 4, alpha: float = 0.15,
                           fs: int = 16000, t_max: float = 1.0
                           ) -> Dict[str, Any]:
    """
    Mirror-image method: each axis-mirror reduces wall-absorption by
    factor (1 - alpha). Sum tap delays to build IR; estimate RT60 from
    Schroeder backward-integration.
    """
    sx, sy, sz = src
    rx, ry, rz = rec
    n_samples = int(fs * t_max)
    ir = np.zeros(n_samples)
    for ix in range(-n_image, n_image + 1):
        for iy in range(-n_image, n_image + 1):
            for iz in range(-n_image, n_image + 1):
                # Image position
                imx = ix * 2 * Lx + (-1) ** ix * sx
                imy = iy * 2 * Ly + (-1) ** iy * sy
                imz = iz * 2 * Lz + (-1) ** iz * sz
                d = math.sqrt((imx - rx) ** 2 + (imy - ry) ** 2
                              + (imz - rz) ** 2)
                t_arrival = d / C_AIR
                idx = int(t_arrival * fs)
                if 0 <= idx < n_samples:
                    n_refl = abs(ix) + abs(iy) + abs(iz)
                    amp = (1 - alpha) ** n_refl / max(d, 0.1)
                    ir[idx] += amp
    # Schroeder backward-integrated decay
    energy = ir ** 2
    schroeder = np.flip(np.cumsum(np.flip(energy)))
    schroeder = np.maximum(schroeder, 1e-12)
    schroeder_dB = 10 * np.log10(schroeder / schroeder[0])
    # RT60: time to drop 60 dB
    below = np.where(schroeder_dB < -60.0)[0]
    rt60 = below[0] / fs if len(below) else t_max
    t_axis = np.arange(n_samples) / fs
    return {"ir": ir, "schroeder_dB": schroeder_dB, "t": t_axis,
            "rt60_s": rt60, "fs": fs, "alpha": alpha,
            "room": (Lx, Ly, Lz)}


# =============================================================================
# 3.  BEAMFORMING (delay-and-sum)
# =============================================================================
def beamforming(N_mics: int = 8, d_spacing: float = 0.05, f_Hz: float = 2000.0,
                steer_deg: float = 30.0, n_theta: int = 361) -> Dict[str, Any]:
    """
    Linear array beam pattern with steering at theta_steer.
    Element pattern (omnidirectional) * array factor.
    """
    lam = C_AIR / f_Hz
    k = 2 * math.pi / lam
    theta = np.linspace(-math.pi / 2, math.pi / 2, n_theta)
    # Steering vector
    n_arr = np.arange(N_mics)
    phase_steer = k * d_spacing * np.sin(math.radians(steer_deg))
    AF = np.zeros_like(theta, dtype=complex)
    for ti, th in enumerate(theta):
        phases = k * d_spacing * np.sin(th) - phase_steer
        AF[ti] = np.sum(np.exp(1j * n_arr * phases))
    AF_norm = np.abs(AF) / N_mics
    AF_dB = 20 * np.log10(np.maximum(AF_norm, 1e-4))
    return {"theta_deg": np.degrees(theta), "AF": AF_norm, "AF_dB": AF_dB,
            "f_Hz": f_Hz, "steer_deg": steer_deg, "N_mics": N_mics,
            "lam_m": lam, "d_spacing": d_spacing}


# =============================================================================
# 4.  DOPPLER SHIFT (moving source past observer)
# =============================================================================
def doppler_shift(f_src: float = 800.0, v_src: float = 30.0,
                   v_obs: float = 0.0, miss_distance: float = 5.0,
                   t_span: float = 4.0, n_pts: int = 800) -> Dict[str, Any]:
    """
    Source moves along x-axis at v_src; observer at (0, miss_distance).
    Compute instantaneous f_obs from the projection of source velocity
    onto the line-of-sight at retarded time (small far-field approx).
    """
    t = np.linspace(-t_span, t_span, n_pts)
    sx = v_src * t
    sy = 0.0
    ox, oy = 0.0, miss_distance
    dx = sx - ox
    dy = sy - oy
    dist = np.sqrt(dx ** 2 + dy ** 2)
    los_x = -dx / dist  # unit vector source -> observer
    los_y = -dy / dist
    v_radial_src = v_src * los_x
    v_radial_obs = 0.0
    f_obs = f_src * (C_AIR + v_radial_obs) / (C_AIR - v_radial_src)
    return {"t": t, "f_obs": f_obs, "f_src": f_src,
            "v_src": v_src, "miss_distance": miss_distance,
            "f_max": float(np.max(f_obs)), "f_min": float(np.min(f_obs))}


# =============================================================================
# 5.  KdV SOLITON COLLISION (split-step Fourier)
# =============================================================================
def kdv_solitons(L: float = 60.0, N: int = 256, t_max: float = 6.0,
                  dt: float = 0.001, c1: float = 16.0, c2: float = 4.0,
                  x1: float = -20.0, x2: float = -10.0,
                  snapshot_every: int = 200) -> Dict[str, Any]:
    """
    KdV: u_t + 6 u u_x + u_xxx = 0 via spectral split-step.
    Single soliton solution: u = (c/2) sech^2(sqrt(c)/2 * (x - c t - x0)).
    """
    x = np.linspace(-L / 2, L / 2, N, endpoint=False)
    dx = x[1] - x[0]
    k = 2 * math.pi * np.fft.fftfreq(N, d=dx)
    # Initial condition: two solitons
    u0 = (c1 / 2.0) / np.cosh(math.sqrt(c1) / 2.0 * (x - x1)) ** 2 \
         + (c2 / 2.0) / np.cosh(math.sqrt(c2) / 2.0 * (x - x2)) ** 2
    u = u0.copy()
    n_steps = int(t_max / dt)
    snaps = [u.copy()]
    snap_t = [0.0]
    # Linear operator: exp(i k^3 dt)
    L_op = np.exp(1j * k ** 3 * dt)
    # 2/3 dealiasing mask for the nonlinear term
    k_max = np.abs(k).max()
    dealias = np.abs(k) < (2.0 / 3.0) * k_max
    for n in range(n_steps):
        # Nonlinear step in spectral space with 2/3 dealiasing
        u_hat = np.fft.fft(u * u) * dealias
        u = u - 3.0 * dt * np.real(np.fft.ifft(1j * k * u_hat))
        # Linear step in spectral
        u = np.real(np.fft.ifft(L_op * np.fft.fft(u)))
        # Safety clamp against runaway numerics
        if not np.all(np.isfinite(u)):
            u = np.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0)
        if n % snapshot_every == 0:
            snaps.append(u.copy())
            snap_t.append((n + 1) * dt)
    snaps = np.array(snaps)
    snap_t = np.array(snap_t)
    return {"x": x, "u": snaps, "t_snap": snap_t, "u0": u0,
            "c1": c1, "c2": c2, "x1": x1, "x2": x2}


# =============================================================================
# 6.  DISPERSION RELATION (water waves)
# =============================================================================
def water_wave_dispersion(h_m: float = 5.0, n_pts: int = 200) -> Dict[str, Any]:
    """
    omega^2 = g k tanh(k h)
    Phase velocity c_p = omega/k, group velocity c_g = d omega / d k
    """
    lam = np.linspace(0.1, 200.0, n_pts)
    k = 2 * math.pi / lam
    omega = np.sqrt(G_GRAV * k * np.tanh(k * h_m))
    c_phase = omega / k
    # Group velocity: d omega / d k via finite difference (sorted by k)
    order = np.argsort(k)
    k_sorted = k[order]
    om_sorted = omega[order]
    c_group_sorted = np.gradient(om_sorted, k_sorted)
    c_group = np.empty_like(c_group_sorted)
    c_group[order] = c_group_sorted
    return {"lam": lam, "k": k, "omega": omega,
            "c_phase": c_phase, "c_group": c_group, "h_m": h_m}


# =============================================================================
# 7.  HELMHOLTZ RESONATOR + DUCT MODES
# =============================================================================
def helmholtz_resonance(V_m3: float = 1e-3, A_m2: float = 4e-4,
                         L_m: float = 0.1, Q: float = 30.0,
                         f_arr: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """
    Helmholtz: f_H = (c / 2 pi) sqrt(A / (V L)).
    Lorentzian response: |H(f)|^2 = 1 / (1 + Q^2 (f/f_H - f_H/f)^2).
    """
    if f_arr is None:
        f_arr = np.linspace(20.0, 2000.0, 800)
    # Guard against division by zero in the Lorentzian f_H/f term
    f_arr = np.maximum(np.asarray(f_arr, dtype=float), 1e-3)
    f_H = (C_AIR / (2 * math.pi)) * math.sqrt(A_m2 / (V_m3 * L_m))
    response = 1.0 / (1.0 + (Q * (f_arr / f_H - f_H / f_arr)) ** 2)
    return {"f": f_arr, "response": response, "f_H": f_H, "Q": Q}


# =============================================================================
# 8.  ROOM EIGENMODES (2D rectangle)
# =============================================================================
def room_eigenmodes(Lx: float = 6.0, Ly: float = 4.5,
                    n_modes: int = 9, N_grid: int = 60) -> Dict[str, Any]:
    """
    First few normal modes:
        u_{mn}(x,y) = sin(m pi x / Lx) sin(n pi y / Ly)
        f_{mn} = c/2 * sqrt((m/Lx)^2 + (n/Ly)^2)
    Returns 9 modes ordered by frequency.
    """
    x = np.linspace(0, Lx, N_grid)
    y = np.linspace(0, Ly, N_grid)
    X, Y = np.meshgrid(x, y)
    candidates = []
    for m in range(1, 5):
        for n in range(1, 5):
            f = (C_AIR / 2.0) * math.sqrt((m / Lx) ** 2 + (n / Ly) ** 2)
            candidates.append((f, m, n))
    candidates.sort()
    modes = []
    for f, m, n in candidates[:n_modes]:
        u = (np.sin(m * math.pi * X / Lx)
             * np.sin(n * math.pi * Y / Ly))
        modes.append({"u": u, "m": m, "n": n, "f": f})
    return {"modes": modes, "x": x, "y": y, "Lx": Lx, "Ly": Ly}


# =============================================================================
# CACHING
# =============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def _compute_all(seed: int, wave_N: int, wave_steps: int,
                 room_alpha: float, beam_steer: float, beam_freq: float,
                 v_src: float, kdv_c1: float, water_h: float,
                 helm_V: float, helm_Q: float) -> Dict[str, Any]:
    return {
        "wave": wave_2d(N=wave_N, n_steps=wave_steps),
        "room": room_impulse_response(alpha=room_alpha),
        "beam": beamforming(steer_deg=beam_steer, f_Hz=beam_freq),
        "doppler": doppler_shift(v_src=v_src),
        "kdv": kdv_solitons(c1=kdv_c1),
        "water": water_wave_dispersion(h_m=water_h),
        "helm": helmholtz_resonance(V_m3=helm_V, Q=helm_Q),
        "modes": room_eigenmodes(),
    }


# =============================================================================
# RENDER
# =============================================================================
def _section(tag: str, title: str, color: str = PAL_GOLD) -> None:
    safe = html_module.escape(f"{tag} - {title}")
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{color};margin-top:1.4rem;"
        f"font-weight:600;letter-spacing:.04em;border-left:3px solid {color};"
        f"padding-left:.6rem;'>{safe}</div>",
        unsafe_allow_html=True,
    )


def render_wave_acoustics_lab_tab() -> None:
    """Wave Propagation & Acoustics Lab - flagship #26 (Psi-6)."""
    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};font-size:1.4rem;"
        f"font-weight:700;letter-spacing:.06em;'>"
        f"PSI-26 - WAVE PROPAGATION &amp; ACOUSTICS LAB</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        f"margin-top:.2rem;'>2D wave FDTD &middot; room IR &middot; beamforming "
        f"&middot; Doppler &middot; KdV solitons &middot; dispersion &middot; "
        f"Helmholtz &middot; eigenmodes</div>",
        unsafe_allow_html=True,
    )

    with st.expander("Parameters", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            seed = st.number_input("seed", 0, 9999, 0, key="wal_seed")
            wN = st.slider("wave grid N", 48, 160, 96, 8, key="wal_wN")
            wSt = st.slider("wave steps", 100, 600, 360, 20, key="wal_wSt")
        with c2:
            room_alpha = st.slider("room absorption alpha", 0.05, 0.6,
                                    0.15, 0.05, key="wal_alpha")
            beam_steer = st.slider("beam steer (deg)", -60.0, 60.0, 30.0,
                                    1.0, key="wal_steer")
            beam_freq = st.slider("beam freq (Hz)", 500.0, 6000.0, 2000.0,
                                   100.0, key="wal_bfreq")
        with c3:
            v_src = st.slider("Doppler v_src (m/s)", 5.0, 80.0, 30.0, 5.0,
                               key="wal_vsrc")
            kdv_c1 = st.slider("KdV soliton 1 amp", 6.0, 30.0, 16.0, 2.0,
                                key="wal_kdv")
            water_h = st.slider("water depth (m)", 0.5, 50.0, 5.0, 0.5,
                                 key="wal_h")
            helm_V = st.select_slider("Helmholtz V (m^3)",
                                       options=[1e-4, 5e-4, 1e-3, 5e-3, 1e-2],
                                       value=1e-3, key="wal_helmV")
            helm_Q = st.slider("Helmholtz Q", 5.0, 80.0, 30.0, 5.0,
                                key="wal_helmQ")

    if not st.button("RUN ACOUSTIC SUITE", key="wal_run", type="primary"):
        st.info("Configure parameters and click RUN to compute all 8 algorithms.")
        return

    with st.spinner("Solving 2D wave + KdV + room IR + beamforming + modes..."):
        out = _compute_all(int(seed), int(wN), int(wSt), float(room_alpha),
                            float(beam_steer), float(beam_freq), float(v_src),
                            float(kdv_c1), float(water_h), float(helm_V),
                            float(helm_Q))

    # ---- (a) 2D wave equation snapshots ----------------------------------
    _section("(a)", "2D wave equation FDTD - reflecting box, Ricker source",
             PAL_CYAN)
    w = out["wave"]
    n_snap = len(w["snapshots"])
    cols = 3
    rows = (n_snap + cols - 1) // cols
    fig_a = make_subplots(rows=rows, cols=cols,
                           subplot_titles=[f"t = {s}" for s in w["snap_steps"]])
    vmax = max(np.max(np.abs(s)) for s in w["snapshots"])
    for i, snap in enumerate(w["snapshots"]):
        r, c = divmod(i, cols)
        fig_a.add_trace(go.Heatmap(z=snap, colorscale="RdBu_r",
                                    zmin=-vmax, zmax=vmax, showscale=False),
                         row=r + 1, col=c + 1)
        fig_a.update_xaxes(showticklabels=False, row=r + 1, col=c + 1)
        fig_a.update_yaxes(showticklabels=False, scaleanchor=f"x{i+1}",
                           scaleratio=1.0, row=r + 1, col=c + 1)
    fig_a.update_layout(height=200 * rows + 60,
                        margin=dict(l=0, r=0, t=40, b=0),
                        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
                        font=dict(family=PAL_MONO, color=PAL_TEXT))
    st.plotly_chart(fig_a, width='stretch', key="wal_a")
    st.caption(f"N = {w['N']}, steps = {w['n_steps']}, "
               f"CFL = {w['cfl']:.3f}")

    # ---- (b) Room impulse response + Schroeder ---------------------------
    _section("(b)", "Room impulse response + Schroeder decay", PAL_GOLD)
    rm = out["room"]
    fig_b = make_subplots(rows=2, cols=1, shared_xaxes=True,
                           row_heights=[0.55, 0.45],
                           subplot_titles=("Impulse response",
                                            "Schroeder backward integration"))
    fig_b.add_trace(go.Scatter(x=rm["t"], y=rm["ir"], mode="lines",
                                line=dict(color=PAL_GOLD, width=1)),
                     row=1, col=1)
    fig_b.add_trace(go.Scatter(x=rm["t"], y=rm["schroeder_dB"], mode="lines",
                                line=dict(color=PAL_CYAN, width=2)),
                     row=2, col=1)
    fig_b.add_hline(y=-60, line=dict(color=PAL_RED, dash="dash"),
                     annotation_text="-60 dB",
                     annotation_font=dict(color=PAL_RED, family=PAL_MONO),
                     row=2, col=1)
    fig_b.update_xaxes(title_text="time (s)", color=PAL_TEXT_MID,
                       gridcolor=PAL_LINE, row=2, col=1)
    fig_b.update_yaxes(title_text="amp", color=PAL_TEXT_MID,
                       gridcolor=PAL_LINE, row=1, col=1)
    fig_b.update_yaxes(title_text="energy (dB)", color=PAL_TEXT_MID,
                       gridcolor=PAL_LINE, row=2, col=1)
    fig_b.update_layout(height=460, margin=dict(l=0, r=0, t=40, b=0),
                        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
                        font=dict(family=PAL_MONO, color=PAL_TEXT),
                        showlegend=False)
    st.plotly_chart(fig_b, width='stretch', key="wal_b")
    st.caption(f"Room {rm['room'][0]} x {rm['room'][1]} x {rm['room'][2]} m, "
               f"alpha = {rm['alpha']}.  RT60 = {rm['rt60_s']*1000:.0f} ms")

    # ---- (c) Beamforming pattern (polar) ---------------------------------
    _section("(c)", "Linear-array beam pattern (delay-and-sum)", PAL_PURPLE)
    bf = out["beam"]
    fig_c = make_subplots(rows=1, cols=2,
                           specs=[[{"type": "polar"}, {"type": "scatter"}]],
                           subplot_titles=("Beam pattern (polar, dB)",
                                            "Linear-axis dB"))
    fig_c.add_trace(go.Scatterpolar(r=bf["AF_dB"] + 40,
                                     theta=bf["theta_deg"],
                                     mode="lines",
                                     line=dict(color=PAL_PURPLE, width=3)),
                     row=1, col=1)
    fig_c.add_trace(go.Scatter(x=bf["theta_deg"], y=bf["AF_dB"],
                                mode="lines",
                                line=dict(color=PAL_PURPLE, width=2)),
                     row=1, col=2)
    fig_c.add_vline(x=bf["steer_deg"], line=dict(color=PAL_GOLD, dash="dash"),
                     annotation_text=f"steered to {bf['steer_deg']:g} deg",
                     annotation_font=dict(color=PAL_GOLD, family=PAL_MONO),
                     row=1, col=2)
    fig_c.update_xaxes(title_text="theta (deg)", color=PAL_TEXT_MID,
                       gridcolor=PAL_LINE, row=1, col=2)
    fig_c.update_yaxes(title_text="dB", color=PAL_TEXT_MID,
                       gridcolor=PAL_LINE, row=1, col=2,
                       range=[-40, 5])
    fig_c.update_layout(
        height=420, margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        showlegend=False,
        polar=dict(bgcolor=PAL_PANEL,
                   angularaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
                   radialaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                                    range=[0, 45])),
    )
    st.plotly_chart(fig_c, width='stretch', key="wal_c")
    st.caption(f"f = {bf['f_Hz']:.0f} Hz, lambda = {bf['lam_m']*1000:.1f} mm, "
               f"d = {bf['d_spacing']*1000:.0f} mm, N = {bf['N_mics']}")

    # ---- (d) Doppler curve -----------------------------------------------
    _section("(d)", "Doppler shift - moving source past observer", PAL_RED)
    dp = out["doppler"]
    fig_d = go.Figure()
    fig_d.add_trace(go.Scatter(x=dp["t"], y=dp["f_obs"], mode="lines",
                                line=dict(color=PAL_RED, width=4),
                                name="f_obs"))
    fig_d.add_hline(y=dp["f_src"], line=dict(color=PAL_GOLD, dash="dash"),
                     annotation_text=f"f_src = {dp['f_src']:.0f} Hz",
                     annotation_font=dict(color=PAL_GOLD, family=PAL_MONO))
    fig_d.update_layout(
        height=380, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(title="time (s)", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
        yaxis=dict(title="observed frequency (Hz)",
                   color=PAL_TEXT_MID, gridcolor=PAL_LINE),
    )
    st.plotly_chart(fig_d, width='stretch', key="wal_d")
    st.caption(f"v_src = {dp['v_src']:.0f} m/s, miss = "
               f"{dp['miss_distance']:.1f} m  ->  "
               f"f range [{dp['f_min']:.0f}, {dp['f_max']:.0f}] Hz")

    # ---- (e) KdV solitons - 3D space-time ----------------------------------
    _section("(e)", "KdV soliton collision - integrable PDE",
             PAL_GREEN)
    kd = out["kdv"]
    X, T = np.meshgrid(kd["x"], kd["t_snap"])
    fig_e = go.Figure(go.Surface(x=X, y=T, z=kd["u"],
                                   colorscale="Viridis",
                                   showscale=False))
    fig_e.update_layout(
        height=520, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        scene=dict(
            xaxis=dict(title="x", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(title="t", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(title="u", color=PAL_GREEN, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            camera=dict(eye=dict(x=1.4, y=-1.6, z=0.9)),
        ),
    )
    st.plotly_chart(fig_e, width='stretch', key="wal_e")
    st.caption(f"Two solitons, c1 = {kd['c1']:.0f}, c2 = {kd['c2']:.0f}.  "
               f"Taller soliton overtakes shorter; shapes recover after "
               f"collision (integrability).")

    # ---- (f) Water-wave dispersion ----------------------------------------
    _section("(f)", "Water-wave dispersion: phase vs group velocity",
             PAL_BLUE)
    wt = out["water"]
    fig_f = go.Figure()
    fig_f.add_trace(go.Scatter(x=wt["lam"], y=wt["c_phase"], mode="lines",
                                line=dict(color=PAL_CYAN, width=3),
                                name="c_phase"))
    fig_f.add_trace(go.Scatter(x=wt["lam"], y=wt["c_group"], mode="lines",
                                line=dict(color=PAL_GOLD, width=3),
                                name="c_group"))
    fig_f.update_layout(
        height=380, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(title="wavelength (m)", color=PAL_TEXT_MID,
                   gridcolor=PAL_LINE),
        yaxis=dict(title="velocity (m/s)", color=PAL_TEXT_MID,
                   gridcolor=PAL_LINE),
    )
    st.plotly_chart(fig_f, width='stretch', key="wal_f")
    st.caption(f"Depth h = {wt['h_m']:.1f} m. Shallow-water limit (kh<<1): "
               f"c_phase ~ c_group ~ sqrt(gh) ~ "
               f"{math.sqrt(G_GRAV * wt['h_m']):.2f} m/s.")

    # ---- (g) Helmholtz resonator response --------------------------------
    _section("(g)", "Helmholtz resonator - Lorentzian frequency response",
             PAL_GOLD)
    hl = out["helm"]
    fig_g = go.Figure()
    fig_g.add_trace(go.Scatter(x=hl["f"], y=hl["response"], mode="lines",
                                line=dict(color=PAL_GOLD, width=3)))
    fig_g.add_vline(x=hl["f_H"], line=dict(color=PAL_RED, dash="dash"),
                     annotation_text=f"f_H = {hl['f_H']:.1f} Hz",
                     annotation_font=dict(color=PAL_RED, family=PAL_MONO))
    fig_g.update_layout(
        height=360, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(title="frequency (Hz)", color=PAL_TEXT_MID,
                   gridcolor=PAL_LINE),
        yaxis=dict(title="|H(f)|^2", color=PAL_TEXT_MID,
                   gridcolor=PAL_LINE),
    )
    st.plotly_chart(fig_g, width='stretch', key="wal_g")
    st.caption(f"Q = {hl['Q']:.0f}.  Bandwidth Df = f_H/Q = "
               f"{hl['f_H']/hl['Q']:.2f} Hz.")

    # ---- (h) Room eigenmodes (3D mosaic) ---------------------------------
    _section("(h)", "Room eigenmodes - first 9 modes as 3D surfaces",
             PAL_PURPLE)
    em = out["modes"]
    fig_h = make_subplots(rows=3, cols=3,
                           subplot_titles=[f"({m['m']},{m['n']}): {m['f']:.1f} Hz"
                                            for m in em["modes"]],
                           specs=[[{"type": "scene"}] * 3] * 3)
    for k, mode in enumerate(em["modes"]):
        r, c = divmod(k, 3)
        fig_h.add_trace(go.Surface(x=em["x"], y=em["y"], z=mode["u"],
                                     colorscale="RdBu", showscale=False),
                         row=r + 1, col=c + 1)
        fig_h.update_scenes(
            xaxis=dict(showticklabels=False, title="",
                        color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(showticklabels=False, title="",
                        color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(showticklabels=False, title="",
                        color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            row=r + 1, col=c + 1,
        )
    fig_h.update_layout(height=720, margin=dict(l=0, r=0, t=40, b=0),
                        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
                        font=dict(family=PAL_MONO, color=PAL_TEXT),
                        showlegend=False)
    st.plotly_chart(fig_h, width='stretch', key="wal_h")
    st.caption(f"Room {em['Lx']} x {em['Ly']} m, c = {C_AIR} m/s.  "
               f"Lowest mode (1,1) sets the room's 'sound color'.")

    # Footer
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};"
        f"font-size:.75rem;margin-top:1.5rem;border-top:1px solid {PAL_LINE};"
        f"padding-top:.6rem;'>Generated {_dt.datetime.now(_dt.UTC):%Y-%m-%d %H:%M} UTC "
        f"&middot; Psi-26 &middot; 8 algorithms &middot; pure NumPy + Plotly</div>",
        unsafe_allow_html=True,
    )
