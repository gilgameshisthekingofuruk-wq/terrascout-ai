"""
Fluid Turbulence & Spectral-Analysis Laboratory — 14th flagship math lab (Delta).

Eight research-grade algorithms spanning isotropic turbulence, vortex
dynamics, Karman streets, Reynolds stress, LES sub-grid models, and
multifractal intermittency.

  1.  KOLMOGOROV K41  ENERGY SPECTRUM
        E(k) = C_K eps^(2/3) k^(-5/3)              (inertial range)
      Build a 3D synthetic isotropic turbulent field by populating Fourier
      modes with the K41 magnitude + random phase; compute the radial
      energy spectrum and confirm the −5/3 slope.

  2.  TAYLOR-GREEN VORTEX  (3D ribbons)
        u =  sin x cos y cos z
        v = -cos x sin y cos z
        w =  0
      Render closed streamline ribbons of the canonical 3D Taylor-Green
      flow (the standard turbulence-decay benchmark).

  3.  REYNOLDS STRESS TENSOR
        R_ij = <u'_i u'_j>            (turbulent momentum flux)
      Compute fluctuation field u' = u - <u> from a synthetic LES snapshot;
      visualise the 3x3 Reynolds stress tensor + anisotropy invariants
      II = -tr(b^2)/2, III = det(b) on Lumley's barycentric triangle.

  4.  KARMAN VORTEX STREET
      Periodic shedding behind a cylinder via a stylised 2D vorticity
      field omega(x,y,t) = sum_n A exp(-(...)^2) sin((omega t)).
      Compute Strouhal number St = f D / U; render snapshot + frequency
      spectrum.

  5.  SMAGORINSKY LES SUB-GRID MODEL
        nu_t = (C_s Delta)^2 |S|,   |S| = sqrt(2 S_ij S_ij)
      Compute the sub-grid eddy viscosity nu_t and turbulent kinetic
      energy production P = -<u'_i u'_j> ∂_i U_j on a synthetic mean
      shear flow.

  6.  VORTEX STRETCHING  (omega . nabla u)
      Track |omega|(t) under solid-body rotation + axial strain; show
      omega . nabla u term that dominates 3D turbulence.

  7.  ENERGY CASCADE  (multi-scale energy budget)
      Filter the K41 field at multiple cutoff wavenumbers k_c; report
      sub-grid energy E(>k_c) and dissipation rate epsilon estimate via
      eps = 2 nu int k^2 E(k) dk.

  8.  INTERMITTENCY STRUCTURE FUNCTIONS
        S_p(r) = <|u(x+r) - u(x)|^p>
      Compute structure functions of order p=2..6 along a 1D slice; fit
      log-log slopes zeta_p; compare to K41 (zeta_p = p/3) and
      She-Leveque (zeta_p = p/9 + 2 (1 - (2/3)^(p/3))).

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


# =============================================================================
# 1.  K41 SYNTHETIC TURBULENT FIELD + ENERGY SPECTRUM
# =============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def k41_synthetic_field(N: int = 32, eps: float = 1.0,
                        L_int: float = 8.0, eta: float = 1.0,
                        seed: int = 0, C_K: float = 1.5) -> Dict[str, Any]:
    """
    Build divergence-free isotropic 3D field with K41 spectrum E(k) ~ k^(-5/3).
    Returns velocity field (u, v, w), energy spectrum E(k), wavenumber bins.

    Per-mode amplitude derives from E(k) = C ε^(2/3) k^(-5/3), where C ≈ 1.5
    is Kolmogorov's constant and ε is the dissipation rate. Shell area 4πk^2
    converts the radial spectrum E(k) into a per-mode amplitude
    |û_k| = sqrt(E(k) / (4π k^2)), giving the correct physical normalization
    rather than a symbolic prefactor.
    """
    rng = np.random.default_rng(seed)
    # Wavenumbers
    k_axis = np.fft.fftfreq(N, d=1.0 / N)
    KX, KY, KZ = np.meshgrid(k_axis, k_axis, k_axis, indexing="ij")
    K2 = KX * KX + KY * KY + KZ * KZ
    K_mag = np.sqrt(K2)
    K_mag[0, 0, 0] = 1.0
    # Spectrum amplitude E(k) = C_K * eps^(2/3) * k^(-5/3), with cutoffs at low+high k
    k_low = 2 * np.pi / L_int
    k_high = 2 * np.pi / eta
    spec = np.zeros_like(K_mag)
    mask = (K_mag > k_low) & (K_mag < k_high)
    # K41: E(k) = C_K eps^(2/3) k^(-5/3); per-mode amplitude
    # |u_k| = sqrt(E(k) / (4*pi*k^2)) = sqrt(C_K * eps^(2/3)) * k^(-5/6) / sqrt(4*pi*k^2)
    spec[mask] = np.sqrt(C_K * eps ** (2.0 / 3.0)) * (K_mag[mask] ** (-5.0 / 6.0)) / np.sqrt(4.0 * np.pi * K_mag[mask] ** 2)
    # Random phases
    phase_u = np.exp(2j * np.pi * rng.uniform(size=K_mag.shape))
    phase_v = np.exp(2j * np.pi * rng.uniform(size=K_mag.shape))
    phase_w = np.exp(2j * np.pi * rng.uniform(size=K_mag.shape))
    Uh = spec * phase_u
    Vh = spec * phase_v
    Wh = spec * phase_w
    # Project to divergence free (k . u = 0)
    K_dot = (KX * Uh + KY * Vh + KZ * Wh) / np.maximum(K2, 1e-12)
    Uh -= KX * K_dot
    Vh -= KY * K_dot
    Wh -= KZ * K_dot
    Uh[0, 0, 0] = Vh[0, 0, 0] = Wh[0, 0, 0] = 0.0
    u = np.real(np.fft.ifftn(Uh)) * N ** 1.5
    v = np.real(np.fft.ifftn(Vh)) * N ** 1.5
    w = np.real(np.fft.ifftn(Wh)) * N ** 1.5
    # Radial energy spectrum
    E_k = 0.5 * (np.abs(Uh) ** 2 + np.abs(Vh) ** 2 + np.abs(Wh) ** 2)
    bins = np.arange(0, N // 2)
    E_radial = np.zeros(len(bins))
    counts = np.zeros(len(bins))
    K_int = np.round(K_mag).astype(int)
    for kb in bins:
        mb = (K_int == kb)
        E_radial[kb] = E_k[mb].sum()
        counts[kb] = mb.sum()
    return {"u": u, "v": v, "w": w,
            "k_bins": bins, "E_k": E_radial,
            "K_mag": K_mag,
            "k_low": k_low, "k_high": k_high}


# =============================================================================
# 2.  TAYLOR-GREEN VORTEX  (3D streamline ribbons)
# =============================================================================
def taylor_green_vortex_streamlines(n_seeds: int = 12,
                                     n_steps: int = 120,
                                     dt: float = 0.05) -> Dict[str, Any]:
    """RK4 integrate streamlines for the canonical Taylor-Green flow."""
    def velocity(x, y, z):
        u = np.sin(x) * np.cos(y) * np.cos(z)
        v = -np.cos(x) * np.sin(y) * np.cos(z)
        w = np.zeros_like(x) + 0.05 * np.sin(2 * z) * np.cos(x + y)
        return u, v, w
    rng = np.random.default_rng(0)
    seeds = rng.uniform(0.5, 2 * np.pi - 0.5, (n_seeds, 3))
    streams = []
    for s in range(n_seeds):
        x, y, z = seeds[s]
        xs = [x]; ys = [y]; zs = [z]
        for _ in range(n_steps):
            k1 = velocity(np.array([x]), np.array([y]), np.array([z]))
            k2 = velocity(np.array([x + 0.5 * dt * k1[0][0]]),
                          np.array([y + 0.5 * dt * k1[1][0]]),
                          np.array([z + 0.5 * dt * k1[2][0]]))
            k3 = velocity(np.array([x + 0.5 * dt * k2[0][0]]),
                          np.array([y + 0.5 * dt * k2[1][0]]),
                          np.array([z + 0.5 * dt * k2[2][0]]))
            k4 = velocity(np.array([x + dt * k3[0][0]]),
                          np.array([y + dt * k3[1][0]]),
                          np.array([z + dt * k3[2][0]]))
            x = x + (dt / 6.0) * (k1[0][0] + 2 * k2[0][0] + 2 * k3[0][0] + k4[0][0])
            y = y + (dt / 6.0) * (k1[1][0] + 2 * k2[1][0] + 2 * k3[1][0] + k4[1][0])
            z = z + (dt / 6.0) * (k1[2][0] + 2 * k2[2][0] + 2 * k3[2][0] + k4[2][0])
            x = x % (2 * np.pi); y = y % (2 * np.pi); z = z % (2 * np.pi)
            xs.append(x); ys.append(y); zs.append(z)
        streams.append({"x": np.array(xs), "y": np.array(ys), "z": np.array(zs)})
    # Sample velocity field volumetrically
    n_v = 24
    grid = np.linspace(0, 2 * np.pi, n_v)
    X, Y, Z = np.meshgrid(grid, grid, grid, indexing="ij")
    U, V, W = velocity(X, Y, Z)
    speed = np.sqrt(U * U + V * V + W * W)
    return {"streams": streams, "speed_volume": speed, "X": X, "Y": Y, "Z": Z}


# =============================================================================
# 3.  REYNOLDS STRESS TENSOR + LUMLEY TRIANGLE
# =============================================================================
def reynolds_stress(field: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Compute R_ij = <u'_i u'_j> from a 3D field."""
    u = field["u"]; v = field["v"]; w = field["w"]
    u_p = u - u.mean(); v_p = v - v.mean(); w_p = w - w.mean()
    R = np.array([
        [(u_p * u_p).mean(), (u_p * v_p).mean(), (u_p * w_p).mean()],
        [(u_p * v_p).mean(), (v_p * v_p).mean(), (v_p * w_p).mean()],
        [(u_p * w_p).mean(), (v_p * w_p).mean(), (w_p * w_p).mean()],
    ])
    K_kin = 0.5 * np.trace(R)
    # Anisotropy tensor b = R/(2K) - I/3
    b = R / (2.0 * K_kin + 1e-12) - np.eye(3) / 3.0
    II = -0.5 * np.trace(b @ b)
    III = np.linalg.det(b)
    return {"R": R, "K": float(K_kin), "b": b,
            "II": float(II), "III": float(III)}


# =============================================================================
# 4.  KARMAN VORTEX STREET
# =============================================================================
def karman_street(D: float = 1.0, U: float = 1.0, St: float = 0.21,
                  L: float = 20.0, H: float = 6.0,
                  n_x: int = 200, n_y: int = 60,
                  t: float = 0.0) -> Dict[str, Any]:
    """Stylised Karman street vorticity field with Strouhal-determined frequency."""
    x = np.linspace(0, L, n_x)
    y = np.linspace(-H / 2, H / 2, n_y)
    X, Y = np.meshgrid(x, y, indexing="xy")
    f = St * U / D
    omega_t = 2 * np.pi * f * t
    spacing = U / (2 * f)
    decay = np.exp(-((Y / (1.5 * D)) ** 2))
    # Alternating row of vortices, advected with the flow
    omega = np.zeros_like(X)
    for n in range(int(L / spacing)):
        x_n = D + n * spacing - U * (t - int(t / (1.0 / f)) * (1.0 / f))
        sign = 1.0 if n % 2 == 0 else -1.0
        y_n = (D / 2.5) * sign
        omega += sign * np.exp(-((X - x_n) ** 2 + (Y - y_n) ** 2) / (0.6 * D ** 2))
    omega *= decay
    # Mask cylinder
    cyl = (X ** 2 + Y ** 2) < (D / 2) ** 2
    omega[cyl] = 0.0
    return {"X": X, "Y": Y, "omega": omega,
            "Strouhal": St, "frequency": f, "U": U, "D": D, "t": t}


# =============================================================================
# 5.  SMAGORINSKY LES SUB-GRID
# =============================================================================
def smagorinsky_les(field: Dict[str, np.ndarray], C_s: float = 0.17,
                    Delta: float = 1.0) -> Dict[str, Any]:
    """Compute strain |S| and sub-grid eddy viscosity nu_t = (C_s Delta)^2 |S|."""
    u = field["u"]; v = field["v"]; w = field["w"]
    # Central differences (periodic)
    du_dx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) * 0.5
    du_dy = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) * 0.5
    du_dz = (np.roll(u, -1, axis=2) - np.roll(u, 1, axis=2)) * 0.5
    dv_dx = (np.roll(v, -1, axis=0) - np.roll(v, 1, axis=0)) * 0.5
    dv_dy = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) * 0.5
    dv_dz = (np.roll(v, -1, axis=2) - np.roll(v, 1, axis=2)) * 0.5
    dw_dx = (np.roll(w, -1, axis=0) - np.roll(w, 1, axis=0)) * 0.5
    dw_dy = (np.roll(w, -1, axis=1) - np.roll(w, 1, axis=1)) * 0.5
    dw_dz = (np.roll(w, -1, axis=2) - np.roll(w, 1, axis=2)) * 0.5
    S11 = du_dx; S22 = dv_dy; S33 = dw_dz
    S12 = 0.5 * (du_dy + dv_dx)
    S13 = 0.5 * (du_dz + dw_dx)
    S23 = 0.5 * (dv_dz + dw_dy)
    S_mag = np.sqrt(2.0 * (S11 ** 2 + S22 ** 2 + S33 ** 2)
                    + 4.0 * (S12 ** 2 + S13 ** 2 + S23 ** 2))
    nu_t = (C_s * Delta) ** 2 * S_mag
    # Slice to 2D for visualisation
    return {"nu_t_slice": nu_t[:, :, nu_t.shape[2] // 2],
            "S_mag_slice": S_mag[:, :, S_mag.shape[2] // 2],
            "nu_t_mean": float(nu_t.mean()),
            "nu_t_max": float(nu_t.max()),
            "C_s": C_s, "Delta": Delta}


# =============================================================================
# 6.  VORTEX STRETCHING omega . nabla u
# =============================================================================
def vortex_stretching(omega0: float = 1.0, alpha: float = 0.5,
                      t_max: float = 5.0, n_steps: int = 200) -> Dict[str, Any]:
    """
    Axial strain rate alpha applied to a vortex with axial vorticity omega_z.
    Solution: omega_z(t) = omega_z(0) exp(alpha t).  Pure 3D phenomenon.
    """
    t = np.linspace(0, t_max, n_steps)
    omega_z = omega0 * np.exp(alpha * t)
    # In a Burgers vortex, viscous balance: r ~ exp(-alpha t / 2), enstrophy alpha exp(alpha t)
    r_core = np.exp(-alpha * t * 0.5)
    enstrophy = (omega_z ** 2) * r_core ** 2
    return {"t": t, "omega_z": omega_z, "r_core": r_core,
            "enstrophy": enstrophy, "alpha": alpha}


# =============================================================================
# 7.  MULTI-SCALE ENERGY CASCADE
# =============================================================================
def energy_cascade(field: Dict[str, np.ndarray], n_cutoffs: int = 8,
                   nu: float = 0.01) -> Dict[str, Any]:
    """Filter K41 field at multiple cutoffs k_c; track sub-grid TKE."""
    K_mag = field["K_mag"]
    E_k = field["E_k"]
    bins = field["k_bins"]
    k_max = int(bins[-1])
    cutoffs = np.linspace(2, k_max - 1, n_cutoffs).astype(int)
    sub_grid_E = []
    diss = []
    for kc in cutoffs:
        sub_grid_E.append(float(E_k[kc:].sum()))
        diss.append(float(2 * nu * (E_k[:kc] * (bins[:kc] ** 2)).sum()))
    return {"cutoffs": cutoffs, "sub_grid_E": np.array(sub_grid_E),
            "dissipation": np.array(diss), "nu": nu}


# =============================================================================
# 8.  INTERMITTENCY STRUCTURE FUNCTIONS
# =============================================================================
def structure_functions(field: Dict[str, np.ndarray],
                        max_p: int = 6) -> Dict[str, Any]:
    """
    Compute longitudinal structure functions S_p(r) along x and fit zeta_p.
    K41 prediction: zeta_p = p/3.  She-Leveque: zeta_p = p/9 + 2 (1 - (2/3)^(p/3)).
    """
    u = field["u"]
    n = u.shape[0]
    rs = np.unique(np.logspace(0, np.log10(max(n // 4, 2)), 12).astype(int))
    rs = rs[(rs >= 1) & (rs < n // 2)]
    if len(rs) < 4:
        rs = np.array([1, 2, 4, 8])
    S = {}
    for p in range(1, max_p + 1):
        sp = []
        for r in rs:
            du = u[r:, :, :] - u[:-r, :, :]
            sp.append(float(np.mean(np.abs(du) ** p)))
        S[p] = np.array(sp)
    # Fit zeta_p in inertial range
    zeta = {}
    for p in range(1, max_p + 1):
        valid = S[p] > 0
        if valid.sum() >= 3:
            log_r = np.log(rs[valid].astype(float))
            log_S = np.log(S[p][valid])
            slope = np.polyfit(log_r, log_S, 1)[0]
            zeta[p] = float(slope)
        else:
            zeta[p] = 0.0
    K41 = {p: p / 3.0 for p in range(1, max_p + 1)}
    SL = {p: p / 9.0 + 2.0 * (1.0 - (2.0 / 3.0) ** (p / 3.0))
          for p in range(1, max_p + 1)}
    return {"rs": rs, "S": S, "zeta": zeta, "K41": K41, "SL": SL}


# =============================================================================
# Layout helpers
# =============================================================================
def _layout(title: str, height: int = 420) -> Dict[str, Any]:
    return dict(
        title=dict(text=title, font=dict(family=PAL_MONO, color=PAL_TEXT, size=12)),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT, size=10),
        margin=dict(l=40, r=20, t=50, b=40), height=height,
    )


def _section(idx: str, title: str, color: str) -> None:
    safe_t = html_module.escape(title)
    st.markdown(
        f"<div style='padding:6px 10px;border-left:3px solid {color};"
        f"background:rgba(255,255,255,0.02);margin-top:8px;margin-bottom:4px;"
        f"font-family:{PAL_MONO};color:{PAL_TEXT};font-size:13px;'>"
        f"<span style='color:{color};font-weight:600;'>{idx}</span>  {safe_t}</div>",
        unsafe_allow_html=True,
    )


# =============================================================================
# RENDER
# =============================================================================
def render_turbulence_spectral_lab_tab() -> None:
    st.markdown(
        f"<div style='padding:10px 14px;border:1px solid rgba(94,224,255,0.25);"
        f"border-radius:6px;background:rgba(13,17,24,0.6);font-family:{PAL_MONO};"
        f"color:{PAL_TEXT};font-size:12px;margin-bottom:12px;'>"
        f"<b style='color:{PAL_CYAN};'>Delta Fluid Turbulence & Spectral Lab</b>  "
        f"<span style='color:{PAL_TEXT_MID};'>"
        f"K41 -5/3 cascade - Taylor-Green ribbons - Reynolds stress - "
        f"Karman vortex street - Smagorinsky LES - vortex stretching - "
        f"energy cascade - intermittency"
        f"</span></div>",
        unsafe_allow_html=True,
    )
    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        eps_dis = st.select_slider("Dissipation rate eps",
                                   options=[0.1, 0.5, 1.0, 2.0, 5.0],
                                   value=1.0, key="tsl_eps")
        Cs = st.select_slider("Smagorinsky C_s",
                              options=[0.10, 0.13, 0.17, 0.20, 0.25],
                              value=0.17, key="tsl_cs")
    with c2:
        St_num = st.select_slider("Karman Strouhal St",
                                  options=[0.15, 0.18, 0.21, 0.25, 0.30],
                                  value=0.21, key="tsl_st")
        alpha_str = st.select_slider("Vortex strain rate alpha",
                                     options=[0.1, 0.3, 0.5, 0.8, 1.0],
                                     value=0.5, key="tsl_al")
    with c3:
        N_grid = st.select_slider("K41 grid N",
                                  options=[24, 32, 48, 64],
                                  value=32, key="tsl_n")
        karman_t = st.select_slider("Karman snapshot t",
                                    options=[0.0, 1.0, 2.0, 4.0, 8.0],
                                    value=2.0, key="tsl_t")

    if not st.button("Run turbulence analysis", key="tsl_run", type="primary"):
        st.info("Pick parameters, then click **Run turbulence analysis**.")
        return

    with st.spinner(f"K41 synthetic isotropic field N={N_grid}^3..."):
        k41 = k41_synthetic_field(N=int(N_grid), eps=float(eps_dis))
    with st.spinner("Taylor-Green vortex streamlines..."):
        tgv = taylor_green_vortex_streamlines()
    with st.spinner("Reynolds stress + Lumley invariants..."):
        rs = reynolds_stress(k41)
    with st.spinner(f"Karman street snapshot t={karman_t}..."):
        kar = karman_street(St=float(St_num), t=float(karman_t))
    with st.spinner(f"Smagorinsky LES (C_s={Cs})..."):
        les = smagorinsky_les(k41, C_s=float(Cs))
    with st.spinner(f"Vortex stretching alpha={alpha_str}..."):
        vs = vortex_stretching(alpha=float(alpha_str))
    with st.spinner("Energy cascade..."):
        ec = energy_cascade(k41)
    with st.spinner("Structure functions S_p(r)..."):
        sf = structure_functions(k41)

    # KPI
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    # Slope check
    valid = (k41["E_k"] > 0) & (k41["k_bins"] > 2) & (k41["k_bins"] < N_grid // 4)
    if valid.sum() > 3:
        slope_53 = np.polyfit(np.log(k41["k_bins"][valid].astype(float)),
                              np.log(k41["E_k"][valid]), 1)[0]
    else:
        slope_53 = 0.0
    k1.metric("K41 slope", f"{slope_53:.3f}", delta="theory -5/3=-1.667")
    k2.metric("Reynolds K", f"{rs['K']:.4f}")
    k3.metric("anisotropy II", f"{rs['II']:.4f}")
    k4.metric("Karman freq f", f"{kar['frequency']:.3f}",
              delta=f"St={kar['Strouhal']}")
    k5.metric("LES nu_t mean", f"{les['nu_t_mean']:.4f}")
    k6.metric("|omega| stretch", f"{float(vs['omega_z'][-1]):.3f}",
              delta=f"x{float(vs['omega_z'][-1]/vs['omega_z'][0]):.1f}")

    # (a) K41 spectrum
    _section("(a)", "Kolmogorov K41 energy spectrum", PAL_CYAN)
    fig_a = go.Figure()
    fig_a.add_trace(go.Scatter(
        x=k41["k_bins"][1:], y=k41["E_k"][1:], mode="lines+markers",
        line=dict(color=PAL_CYAN, width=2),
        marker=dict(size=4, color=PAL_CYAN),
        name="E(k) measured",
    ))
    # K41 reference line
    k_ref = np.linspace(2, N_grid / 4, 20)
    if k41["E_k"][2] > 0:
        E_ref = k41["E_k"][2] * (k_ref / 2.0) ** (-5.0 / 3.0)
        fig_a.add_trace(go.Scatter(
            x=k_ref, y=E_ref, mode="lines",
            line=dict(color=PAL_GOLD, width=2, dash="dash"),
            name="k^(-5/3)",
        ))
    fig_a.update_xaxes(title_text="k", type="log", gridcolor=PAL_LINE)
    fig_a.update_yaxes(title_text="E(k)", type="log", gridcolor=PAL_LINE)
    fig_a.update_layout(**_layout(
        f"E(k) = C_K eps^(2/3) k^(-5/3)   measured slope = {slope_53:.3f}",
        height=440))
    st.plotly_chart(fig_a, width='stretch', key="tsl_a")

    # (b) Taylor-Green 3D ribbons
    _section("(b)", "Taylor-Green vortex 3D streamline ribbons", PAL_PURPLE)
    fig_b = go.Figure()
    cmap = ["#5ee0ff", "#74a8ff", "#aa55ff", "#ff6f6f", "#ffb86b", "#4ade80"]
    for i, s in enumerate(tgv["streams"]):
        fig_b.add_trace(go.Scatter3d(
            x=s["x"], y=s["y"], z=s["z"], mode="lines",
            line=dict(color=cmap[i % len(cmap)], width=4),
            showlegend=False,
        ))
    fig_b.update_layout(**_layout(
        "u=sin x cos y cos z, v=-cos x sin y cos z   classic 3D Navier-Stokes benchmark",
        height=540))
    fig_b.update_layout(scene=dict(
        xaxis=dict(title="x", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE,
                   range=[0, 2 * math.pi]),
        yaxis=dict(title="y", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE,
                   range=[0, 2 * math.pi]),
        zaxis=dict(title="z", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE,
                   range=[0, 2 * math.pi]),
        bgcolor=PAL_PANEL,
        camera=dict(eye=dict(x=1.7, y=1.7, z=1.0)),
    ))
    st.plotly_chart(fig_b, width='stretch', key="tsl_b")

    # (c) Reynolds stress + Lumley
    _section("(c)", "Reynolds stress tensor + Lumley anisotropy invariants", PAL_GOLD)
    fig_c = make_subplots(rows=1, cols=2, column_widths=[0.45, 0.55],
        subplot_titles=("R_ij heatmap", "Lumley triangle (II vs III)"))
    fig_c.add_trace(go.Heatmap(
        z=rs["R"], colorscale="RdBu", zmid=0,
        colorbar=dict(title="R_ij"),
        x=["x", "y", "z"], y=["x", "y", "z"],
    ), row=1, col=1)
    # Lumley triangle vertices: 2C limit (II=1/4, III=-1/108), 1C (II=1/3, III=2/27),
    # axisymmetric line III^2 = (II/3)^3
    III_axi = np.linspace(-1.0 / 108.0, 2.0 / 27.0, 80)
    II_axi = 3.0 * np.cbrt(III_axi ** 2)
    fig_c.add_trace(go.Scatter(
        x=III_axi, y=II_axi, mode="lines",
        line=dict(color=PAL_TEXT_MID, width=1.5, dash="dot"),
        name="axisymmetric", showlegend=False,
    ), row=1, col=2)
    # 2C limit line
    II_2c = np.linspace(0, 1.0 / 3.0, 60)
    III_2c = II_2c * (3.0 * II_2c - 1.0) / 9.0
    # Plot point
    fig_c.add_trace(go.Scatter(
        x=[rs["III"]], y=[rs["II"]], mode="markers",
        marker=dict(color=PAL_RED, size=14, symbol="diamond",
                    line=dict(color="white", width=1)),
        name="current state",
    ), row=1, col=2)
    fig_c.update_xaxes(title_text="III = det(b)", row=1, col=2, gridcolor=PAL_LINE,
                       range=[-0.02, 0.08])
    fig_c.update_yaxes(title_text="II = -tr(b^2)/2", row=1, col=2, gridcolor=PAL_LINE,
                       range=[-0.05, 0.4])
    fig_c.update_layout(**_layout(
        f"K_kin = {rs['K']:.4f}, II = {rs['II']:.4f}, III = {rs['III']:.4f}",
        height=460))
    st.plotly_chart(fig_c, width='stretch', key="tsl_c")

    # (d) Karman vortex street
    _section("(d)", f"Karman vortex street (St={St_num}, f={kar['frequency']:.3f}, t={karman_t})", PAL_RED)
    fig_d = go.Figure()
    fig_d.add_trace(go.Heatmap(
        x=kar["X"][0], y=kar["Y"][:, 0], z=kar["omega"],
        colorscale="RdBu", zmid=0,
        colorbar=dict(title="ω_z"),
    ))
    # Cylinder
    th = np.linspace(0, 2 * np.pi, 100)
    fig_d.add_trace(go.Scatter(
        x=0.5 * kar["D"] * np.cos(th), y=0.5 * kar["D"] * np.sin(th),
        fill="toself", fillcolor="rgba(0,0,0,0.85)",
        line=dict(color=PAL_TEXT_MID, width=1.5),
        showlegend=False, hoverinfo="skip",
    ))
    fig_d.update_xaxes(title_text="x/D", gridcolor=PAL_LINE)
    fig_d.update_yaxes(title_text="y/D", gridcolor=PAL_LINE,
                       scaleanchor="x", scaleratio=1)
    fig_d.update_layout(**_layout(
        f"alternating shed vortices behind cylinder    St = f D / U = {St_num}",
        height=420))
    st.plotly_chart(fig_d, width='stretch', key="tsl_d")

    # (e) Smagorinsky LES
    _section("(e)", f"Smagorinsky LES sub-grid eddy viscosity (C_s={Cs})", PAL_GREEN)
    fig_e = make_subplots(rows=1, cols=2,
        subplot_titles=("|S| strain magnitude (mid-z slice)",
                        "ν_t = (C_s Δ)² |S|"))
    fig_e.add_trace(go.Heatmap(
        z=les["S_mag_slice"], colorscale="Viridis",
        colorbar=dict(title="|S|"),
    ), row=1, col=1)
    fig_e.add_trace(go.Heatmap(
        z=les["nu_t_slice"], colorscale="Plasma",
        colorbar=dict(title="ν_t"),
    ), row=1, col=2)
    for c in (1, 2):
        fig_e.update_xaxes(visible=False, row=1, col=c)
        fig_e.update_yaxes(visible=False, row=1, col=c, scaleanchor=f"x{c}", scaleratio=1)
    fig_e.update_layout(**_layout(
        f"ν_t mean = {les['nu_t_mean']:.4f}, max = {les['nu_t_max']:.4f}",
        height=420))
    st.plotly_chart(fig_e, width='stretch', key="tsl_e")

    # (f) Vortex stretching
    _section("(f)", f"Vortex stretching ω_z(t) = ω_0 e^(αt) for α={alpha_str}", PAL_BLUE)
    fig_f = make_subplots(rows=1, cols=2,
        subplot_titles=("vorticity ω_z(t)", "core radius + enstrophy"))
    fig_f.add_trace(go.Scatter(
        x=vs["t"], y=vs["omega_z"], mode="lines",
        line=dict(color=PAL_BLUE, width=2), showlegend=False,
    ), row=1, col=1)
    fig_f.update_xaxes(title_text="t", row=1, col=1, gridcolor=PAL_LINE)
    fig_f.update_yaxes(title_text="ω_z", row=1, col=1, gridcolor=PAL_LINE)
    fig_f.add_trace(go.Scatter(
        x=vs["t"], y=vs["r_core"], mode="lines",
        line=dict(color=PAL_GOLD, width=2), name="r_core",
    ), row=1, col=2)
    fig_f.add_trace(go.Scatter(
        x=vs["t"], y=vs["enstrophy"] / vs["enstrophy"].max(),
        mode="lines", line=dict(color=PAL_RED, width=2),
        name="enstrophy (norm)",
    ), row=1, col=2)
    fig_f.update_xaxes(title_text="t", row=1, col=2, gridcolor=PAL_LINE)
    fig_f.update_yaxes(title_text="value", row=1, col=2, gridcolor=PAL_LINE)
    fig_f.update_layout(**_layout(
        "Burgers vortex: vorticity grows as exp(αt), core shrinks as exp(-αt/2)",
        height=420))
    st.plotly_chart(fig_f, width='stretch', key="tsl_f")

    # (g) Energy cascade
    _section("(g)", "Multi-scale energy cascade", PAL_PURPLE)
    fig_g = go.Figure()
    fig_g.add_trace(go.Scatter(
        x=ec["cutoffs"], y=ec["sub_grid_E"], mode="lines+markers",
        line=dict(color=PAL_CYAN, width=2),
        marker=dict(size=8, color=PAL_CYAN),
        name="E(k > k_c)",
    ))
    fig_g.add_trace(go.Scatter(
        x=ec["cutoffs"], y=ec["dissipation"], mode="lines+markers",
        line=dict(color=PAL_GOLD, width=2),
        marker=dict(size=8, color=PAL_GOLD),
        name="ε = 2ν ∫ k² E dk",
    ))
    fig_g.update_xaxes(title_text="cutoff wavenumber k_c", gridcolor=PAL_LINE,
                       type="log")
    fig_g.update_yaxes(title_text="E or ε", gridcolor=PAL_LINE, type="log")
    fig_g.update_layout(**_layout(
        f"sub-grid TKE & viscous dissipation vs filter cutoff (ν={ec['nu']})",
        height=420))
    st.plotly_chart(fig_g, width='stretch', key="tsl_g")

    # (h) Intermittency structure functions
    _section("(h)", "Structure function exponents ζ_p (intermittency)", PAL_RED)
    fig_h = make_subplots(rows=1, cols=2,
        subplot_titles=("S_p(r) log-log", "ζ_p: K41 vs She-Leveque vs measured"))
    cmap = [PAL_CYAN, PAL_BLUE, PAL_GREEN, PAL_GOLD, PAL_PURPLE, PAL_RED]
    for p in range(1, 7):
        fig_h.add_trace(go.Scatter(
            x=sf["rs"], y=sf["S"][p], mode="lines+markers",
            line=dict(color=cmap[p - 1], width=1.5),
            name=f"p={p}",
        ), row=1, col=1)
    fig_h.update_xaxes(title_text="r", row=1, col=1, gridcolor=PAL_LINE, type="log")
    fig_h.update_yaxes(title_text="S_p(r)", row=1, col=1, gridcolor=PAL_LINE, type="log")
    p_vals = list(range(1, 7))
    fig_h.add_trace(go.Scatter(
        x=p_vals, y=[sf["K41"][p] for p in p_vals], mode="lines+markers",
        line=dict(color=PAL_GOLD, width=2, dash="dash"),
        marker=dict(size=10), name="K41 ζ=p/3",
    ), row=1, col=2)
    fig_h.add_trace(go.Scatter(
        x=p_vals, y=[sf["SL"][p] for p in p_vals], mode="lines+markers",
        line=dict(color=PAL_PURPLE, width=2, dash="dot"),
        marker=dict(size=10), name="She-Leveque",
    ), row=1, col=2)
    fig_h.add_trace(go.Scatter(
        x=p_vals, y=[sf["zeta"][p] for p in p_vals], mode="lines+markers",
        line=dict(color=PAL_CYAN, width=2),
        marker=dict(size=10), name="measured",
    ), row=1, col=2)
    fig_h.update_xaxes(title_text="order p", row=1, col=2, gridcolor=PAL_LINE)
    fig_h.update_yaxes(title_text="ζ_p", row=1, col=2, gridcolor=PAL_LINE)
    fig_h.update_layout(**_layout(
        "S_p(r) = <|u(x+r)-u(x)|^p>   K41: ζ_p = p/3   She-Leveque (intermittency-corrected)",
        height=460))
    st.plotly_chart(fig_h, width='stretch', key="tsl_h")

    # Footer
    st.markdown(
        f"<div style='padding:6px 10px;border-top:1px solid rgba(255,255,255,0.05);"
        f"margin-top:14px;font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:10px;'>"
        f"Delta Fluid Turbulence & Spectral Lab - pure NumPy - "
        f"eps={eps_dis} - C_s={Cs} - St={St_num} - alpha={alpha_str} - N={N_grid} - "
        f"{_dt.datetime.now(_dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}"
        f"</div>",
        unsafe_allow_html=True,
    )
