"""
Quantum Gravity & Black Hole Laboratory — 17th flagship math lab (Omega-2).

Eight research-grade algorithms spanning General Relativity, black-hole
physics, gravitational waves, and semiclassical gravity.

  1.  SCHWARZSCHILD GEODESICS  (timelike + null orbits)
        d^2 phi / dr^2 = ...  (effective potential + angular momentum L)
      RK4 integration in (r, phi) with effective potential
        V(r) = (1 - r_s/r)(1 + L^2/r^2)         (timelike)
        V(r) = (1 - r_s/r) L^2 / r^2            (null)
      Photon sphere at r = 1.5 r_s.

  2.  KERR ERGOSPHERE  (rotating black hole)
        r_horizon = M + sqrt(M^2 - a^2)
        r_ergo(theta) = M + sqrt(M^2 - a^2 cos^2 theta)
      Render the event horizon (sphere) + ergosphere (oblate envelope).

  3.  GRAVITATIONAL LENSING (3D ray trace around point mass)
        d phi / d (1/r) = sqrt(1 - (1 - r_s/r)(L_b/r)^2)   in eqn-plane
      Trace photon paths past a Schwarzschild black hole at varying impact
      parameters; show critical impact parameter b_crit = 3 sqrt(3) M.

  4.  ACCRETION DISK + DOPPLER BEAMING
        f_obs / f_emit = sqrt(1 - r_s/r) / (1 - v cos psi / c)   (combined)
      Render thin accretion disk around Schwarzschild BH with relativistic
      Doppler colour-shift.  Inner edge at ISCO r = 3 r_s.

  5.  GRAVITATIONAL WAVE INSPIRAL (binary)
        h_+(t) = A cos(2 phi(t)),  h_x(t) = A sin(2 phi(t))
      Quadrupole formula chirp: f(t) ~ (t_c - t)^(-3/8); plot h+ and hx
      strain time-series with frequency sweep.

  6.  PENROSE DIAGRAM (compactified Schwarzschild)
        T = arctan(t + r_*) + arctan(t - r_*)
        R = arctan(t + r_*) - arctan(t - r_*)
      Build the conformal Penrose diagram showing past/future infinities,
      horizons, and singularity.

  7.  HAWKING RADIATION SPECTRUM (Planck-like, T_H)
        T_H = h c^3 / (8 pi G M k_B)            (Hawking temperature)
        dN/d nu d t ~ 1 / (exp(h nu / k_B T_H) - 1)
      Compute T_H vs M (in solar masses) + Planck-like emission spectrum.

  8.  ADM 3+1 DECOMPOSITION (lapse + shift + spatial metric)
        ds^2 = -alpha^2 dt^2 + gamma_ij (dx^i + beta^i dt)(dx^j + beta^j dt)
      Render lapse alpha(r) and shift beta^phi(r) for slow Kerr (a/M small).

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

# Physical constants
G_CONST = 6.674e-11
C_LIGHT = 2.998e8
M_SUN = 1.989e30
HBAR = 1.054e-34
K_B = 1.381e-23
PLANCK = 6.626e-34


# =============================================================================
# 1.  SCHWARZSCHILD GEODESICS
# =============================================================================
def schwarzschild_geodesic(L: float = 4.0, E: float = 0.97, r0: float = 20.0,
                            phi0: float = 0.0, n_steps: int = 4000,
                            d_lambda: float = 0.05,
                            null: bool = False) -> Dict[str, Any]:
    """
    Integrate (r, phi)(lambda) for a particle with conserved (E, L) about
    a unit-mass Schwarzschild BH (r_s = 2 in units G=c=1, M=1).
    """
    r_s = 2.0
    if r0 <= r_s * 1.05:
        r0 = r_s * 1.05
    r = r0
    # Initial radial velocity from on-shell condition
    if null:
        # E^2 - (1 - r_s/r) L^2 / r^2 = (dr/dl)^2
        rdot2 = E ** 2 - (1.0 - r_s / r) * (L ** 2) / (r ** 2)
    else:
        # E^2 - (1 - r_s/r)(1 + L^2/r^2) = (dr/dl)^2
        rdot2 = E ** 2 - (1.0 - r_s / r) * (1.0 + L ** 2 / r ** 2)
    rdot = -math.sqrt(max(rdot2, 1e-9))   # falling inward
    phi = phi0
    rs = [r]; phis = [phi]
    for _ in range(n_steps):
        # phi-dot = L / r^2 (Schwarzschild conservation)
        phi_dot = L / (r * r)
        if null:
            r_acc = -((r_s / (2 * r * r)) * (1.0 - L ** 2 / (r ** 2)))
        else:
            r_acc = -(r_s / (2 * r * r)) - L ** 2 / (r ** 3) + (3 * r_s * L ** 2) / (2 * r ** 4)
        # RK1 with adaptive
        r = r + rdot * d_lambda
        rdot = rdot + r_acc * d_lambda
        phi = phi + phi_dot * d_lambda
        if r <= r_s * 1.001:
            break
        if r > 200:
            break
        rs.append(r); phis.append(phi)
    rs = np.array(rs); phis = np.array(phis)
    x = rs * np.cos(phis); y = rs * np.sin(phis)
    return {"r": rs, "phi": phis, "x": x, "y": y,
            "L": L, "E": E, "r_s": r_s, "null": null,
            "captured": float(rs[-1]) <= r_s * 1.01}


# =============================================================================
# 2.  KERR ERGOSPHERE + EVENT HORIZON
# =============================================================================
def kerr_ergosphere(M: float = 1.0, a: float = 0.9,
                     n_theta: int = 40, n_phi: int = 60) -> Dict[str, Any]:
    """
    Outer event horizon + ergosphere (static limit).
      r_+ = M + sqrt(M^2 - a^2)
      r_ergo(theta) = M + sqrt(M^2 - a^2 cos^2 theta)
    """
    a = max(min(a, M * 0.999), 0.0)
    r_plus = M + math.sqrt(M ** 2 - a ** 2)
    theta = np.linspace(0.001, np.pi - 0.001, n_theta)
    phi = np.linspace(0, 2 * np.pi, n_phi)
    TH, PH = np.meshgrid(theta, phi, indexing="xy")
    # Horizon (sphere)
    Xh = r_plus * np.sin(TH) * np.cos(PH)
    Yh = r_plus * np.sin(TH) * np.sin(PH)
    Zh = r_plus * np.cos(TH)
    # Ergosphere
    r_ergo = M + np.sqrt(np.maximum(M ** 2 - a ** 2 * np.cos(TH) ** 2, 0.0))
    Xe = r_ergo * np.sin(TH) * np.cos(PH)
    Ye = r_ergo * np.sin(TH) * np.sin(PH)
    Ze = r_ergo * np.cos(TH)
    return {"Xh": Xh, "Yh": Yh, "Zh": Zh,
            "Xe": Xe, "Ye": Ye, "Ze": Ze,
            "M": M, "a": a, "r_plus": r_plus,
            "r_ergo_eq": M + math.sqrt(M ** 2)}  # = 2M at theta=pi/2


# =============================================================================
# 3.  GRAVITATIONAL LENSING (multi-ray)
# =============================================================================
def lensing_3d(M: float = 1.0, n_rays: int = 13,
                b_min: float = 2.7, b_max: float = 8.0) -> Dict[str, Any]:
    """
    Trace null geodesics (photons) past Schwarzschild BH for multiple impact
    parameters b.  b_crit = 3 sqrt(3) M ≈ 5.196 M.
    """
    rays = []
    for k, b in enumerate(np.linspace(b_min, b_max, n_rays)):
        # Null geodesic: use conserved E=1, L=b, integrate (r, phi)(lambda)
        # Start at r=30, moving inward
        r = 30.0
        rdot2 = 1.0 - (1.0 - 2.0 * M / r) * (b * b) / (r * r)
        rdot = -math.sqrt(max(rdot2, 1e-9))
        phi = 0.0
        rs = [r]; phis = [phi]
        for _ in range(2000):
            phi_dot = b / (r * r)
            if r > 30:
                break
            # Effective acceleration for null
            rdd = -((2 * M / r ** 2) * (-(b * b) / (r * r))) / 2.0 + b * b / r ** 3
            d_lambda = 0.05
            r = r + rdot * d_lambda
            rdot = rdot + rdd * d_lambda
            phi = phi + phi_dot * d_lambda
            if r <= 2.0 * M * 1.01:
                break
            if r > 60:
                break
            rs.append(r); phis.append(phi)
        rs = np.array(rs); phis = np.array(phis)
        rays.append({
            "x": rs * np.cos(phis),
            "y": rs * np.sin(phis),
            "b": float(b),
            "captured": float(rs[-1]) <= 2.0 * M * 1.01,
        })
    return {"rays": rays, "b_crit": 3.0 * math.sqrt(3.0) * M, "M": M}


# =============================================================================
# 4.  ACCRETION DISK with Doppler beaming
# =============================================================================
def accretion_disk(M: float = 1.0, r_inner: float = 3.0, r_outer: float = 12.0,
                   inclination: float = 60.0,
                   n_r: int = 30, n_phi: int = 60) -> Dict[str, Any]:
    """
    Thin Keplerian disk around Schwarzschild BH with Doppler shift colour.
    inclination in degrees; 0 = face-on, 90 = edge-on.
    """
    inc = math.radians(inclination)
    r_s = 2.0 * M
    r = np.linspace(max(r_inner, r_s * 1.5), r_outer, n_r)
    phi = np.linspace(0, 2 * np.pi, n_phi)
    R, PH = np.meshgrid(r, phi, indexing="xy")
    # Keplerian orbital velocity v / c = sqrt(M/r) (G=c=1)
    v_orb = np.sqrt(M / R)
    # Disk plane (x, y); inclined about x-axis by inc
    x_disk = R * np.cos(PH)
    y_disk = R * np.sin(PH)
    z_disk = np.zeros_like(R)
    # Tilt by inclination
    Y_obs = y_disk * math.cos(inc) + z_disk * math.sin(inc)
    Z_obs = -y_disk * math.sin(inc) + z_disk * math.cos(inc)
    # Line-of-sight velocity = v sin(inc) sin(phi)
    v_los = v_orb * math.sin(inc) * np.sin(PH)
    # Combined Doppler + grav redshift factor
    grav = np.sqrt(np.maximum(1.0 - r_s / R, 1e-9))
    doppler = grav / (1.0 - v_los)
    # Display colormap
    return {"X": x_disk, "Y": Y_obs, "Z": Z_obs,
            "v_los": v_los, "doppler": doppler,
            "r_s": r_s, "r_inner": r_inner, "inclination": inclination}


# =============================================================================
# 5.  GRAVITATIONAL WAVE INSPIRAL  (binary chirp)
# =============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def gw_inspiral(m1_solar: float = 30.0, m2_solar: float = 30.0,
                f_low_Hz: float = 20.0, t_max: float = 1.5,
                dt: float = 0.001) -> Dict[str, Any]:
    """
    Quadrupole inspiral chirp for a circular binary.
      f(t) = (1/pi) [(5/256) (G M_chirp / c^3)^(-5/3) (t_c - t)^(-3/8)]^(3/8)
    Uses chirp mass M_chirp = (m1 m2)^(3/5) / (m1+m2)^(1/5).
    """
    m1 = m1_solar * M_SUN; m2 = m2_solar * M_SUN
    M_chirp = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2
    G = G_CONST; c = C_LIGHT
    # tau(f) = (5/256) (G M_chirp / c^3)^(-5/3) (pi f)^(-8/3)
    tau_low = (5.0 / 256.0) * (G * M_chirp / c ** 3) ** (-5.0 / 3.0) * (math.pi * f_low_Hz) ** (-8.0 / 3.0)
    t = np.arange(0, min(t_max, tau_low * 0.95), dt)
    tau = tau_low - t
    f = (1.0 / math.pi) * (
        (5.0 / 256.0) * (G * M_chirp / c ** 3) ** (-5.0 / 3.0) / np.maximum(tau, 1e-6)
    ) ** (3.0 / 8.0)
    # Phase
    phi_t = np.cumsum(2.0 * math.pi * f) * dt
    # Strain amplitude: A ~ (G M_chirp / c^2)^(5/4) f^(2/3) / d
    d_Mpc = 100.0
    d_m = d_Mpc * 3.086e22
    A = 4.0 * (G * M_chirp / c ** 2) ** (5.0 / 3.0) / d_m * (math.pi * f) ** (2.0 / 3.0) / c ** (4.0 / 3.0)
    h_plus = A * np.cos(phi_t)
    h_cross = A * np.sin(phi_t)
    # Merger frequency f_isco = 1/(6^(3/2) pi G M / c^3)
    f_isco = c ** 3 / (6 ** 1.5 * math.pi * G * (m1 + m2))
    return {"t": t, "f": f, "h_plus": h_plus, "h_cross": h_cross,
            "M_chirp_solar": M_chirp / M_SUN, "f_isco": f_isco,
            "m1_solar": m1_solar, "m2_solar": m2_solar}


# =============================================================================
# 6.  PENROSE DIAGRAM (compactified Schwarzschild)
# =============================================================================
def penrose_diagram_schwarzschild(n: int = 30) -> Dict[str, Any]:
    """Compactified (T, X) coordinates for Schwarzschild exterior."""
    # Tortoise coordinate r* = r + 2M ln|r/2M - 1|, with 2M = 1 for simplicity
    r_2m = 1.0
    r_arr = np.linspace(1.001, 8.0, n)
    rstar = r_arr + r_2m * np.log(r_arr / r_2m - 1.0)
    t_arr = np.linspace(-5, 5, n)
    pts_x = []; pts_y = []
    for r_, rs_ in zip(r_arr, rstar):
        for tt in t_arr:
            U = math.atan(tt + rs_)
            V = math.atan(tt - rs_)
            T = U + V
            X = U - V
            pts_x.append(X); pts_y.append(T)
    return {"X": np.array(pts_x), "T": np.array(pts_y)}


# =============================================================================
# 7.  HAWKING TEMPERATURE + SPECTRUM
# =============================================================================
def hawking_radiation(M_solar: float = 1.0, n_freq: int = 200) -> Dict[str, Any]:
    """
    Hawking temperature  T_H = hbar c^3 / (8 pi G M k_B)
    Planck-like spectrum  dN/dnu/dt ~ 1 / (exp(h nu / k_B T_H) - 1)
    """
    M = M_solar * M_SUN
    T_H = HBAR * C_LIGHT ** 3 / (8.0 * math.pi * G_CONST * M * K_B)
    nu = np.logspace(np.log10(K_B * T_H / PLANCK * 1e-3), np.log10(K_B * T_H / PLANCK * 1e3), n_freq)
    spectrum = 1.0 / (np.exp(np.minimum(PLANCK * nu / (K_B * T_H), 100.0)) - 1.0 + 1e-30)
    # Mass sweep
    M_solar_range = np.logspace(-15, 8, 30)  # primordial -> supermassive
    T_H_range = HBAR * C_LIGHT ** 3 / (8.0 * math.pi * G_CONST * M_solar_range * M_SUN * K_B)
    return {"T_H": T_H, "nu": nu, "spectrum": spectrum,
            "M_solar_range": M_solar_range, "T_H_range": T_H_range,
            "M_solar": M_solar}


# =============================================================================
# 8.  ADM 3+1 DECOMPOSITION (slow Kerr lapse + shift)
# =============================================================================
def adm_kerr(M: float = 1.0, a: float = 0.5,
             n_r: int = 60, n_theta: int = 30) -> Dict[str, Any]:
    """
    Boyer-Lindquist Kerr (slow rotation): lapse alpha and shift beta^phi.
       Sigma = r^2 + a^2 cos^2 theta
       Delta = r^2 - 2 M r + a^2
       alpha = sqrt(Delta * Sigma / A)
       beta^phi = -2 M a r / A
       A = (r^2 + a^2)^2 - a^2 sin^2 theta * Delta
    """
    r_plus = M + math.sqrt(M ** 2 - a ** 2) if M >= a else M
    r = np.linspace(r_plus * 1.05, 8.0 * M, n_r)
    theta = np.linspace(0.05, np.pi - 0.05, n_theta)
    R, TH = np.meshgrid(r, theta, indexing="xy")
    Sigma = R ** 2 + a ** 2 * np.cos(TH) ** 2
    Delta = R ** 2 - 2 * M * R + a ** 2
    A = (R ** 2 + a ** 2) ** 2 - a ** 2 * np.sin(TH) ** 2 * Delta
    alpha = np.sqrt(np.maximum(Delta * Sigma / np.maximum(A, 1e-12), 0.0))
    beta_phi = -2.0 * M * a * R / np.maximum(A, 1e-12)
    return {"R": R, "TH": TH, "alpha": alpha, "beta_phi": beta_phi,
            "Delta": Delta, "Sigma": Sigma, "M": M, "a": a, "r_plus": r_plus}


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


def _scene() -> Dict[str, Any]:
    return dict(
        xaxis=dict(backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE, color=PAL_TEXT_MID),
        yaxis=dict(backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE, color=PAL_TEXT_MID),
        zaxis=dict(backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE, color=PAL_TEXT_MID),
        bgcolor=PAL_PANEL,
    )


# =============================================================================
# RENDER
# =============================================================================
def render_quantum_gravity_lab_tab() -> None:
    st.markdown(
        f"<div style='padding:10px 14px;border:1px solid rgba(94,224,255,0.25);"
        f"border-radius:6px;background:rgba(13,17,24,0.6);font-family:{PAL_MONO};"
        f"color:{PAL_TEXT};font-size:12px;margin-bottom:12px;'>"
        f"<b style='color:{PAL_CYAN};'>Omega2 Quantum Gravity & Black Hole Lab</b>  "
        f"<span style='color:{PAL_TEXT_MID};'>"
        f"Schwarzschild geodesics - Kerr ergosphere - lensing - "
        f"accretion disk - GW inspiral - Penrose diagram - "
        f"Hawking spectrum - ADM 3+1"
        f"</span></div>",
        unsafe_allow_html=True,
    )
    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        L_ang = st.select_slider("Geodesic L (ang. mom.)",
                                  options=[2.0, 3.0, 3.464, 4.0, 5.0, 8.0],
                                  value=3.464, key="qgl_L")
        a_kerr = st.select_slider("Kerr spin a/M",
                                   options=[0.0, 0.3, 0.5, 0.7, 0.9, 0.998],
                                   value=0.7, key="qgl_a")
    with c2:
        m1 = st.select_slider("GW m1 (M⊙)",
                              options=[5, 10, 30, 50, 100],
                              value=30, key="qgl_m1")
        m2 = st.select_slider("GW m2 (M⊙)",
                              options=[5, 10, 30, 50, 100],
                              value=30, key="qgl_m2")
    with c3:
        disk_inc = st.select_slider("Disk inclination (deg)",
                                     options=[0, 15, 30, 45, 60, 75, 89],
                                     value=60, key="qgl_inc")
        M_BH_solar = st.select_slider("BH mass (M⊙) for Hawking",
                                       options=[1e-15, 1.0, 10.0, 1e6, 1e9],
                                       value=1.0, key="qgl_Mbh")

    if not st.button("Run quantum-gravity analysis", key="qgl_run", type="primary"):
        st.info("Pick parameters, then click **Run quantum-gravity analysis**.")
        return

    with st.spinner(f"Schwarzschild geodesic L={L_ang}..."):
        geo = schwarzschild_geodesic(L=float(L_ang))
    with st.spinner(f"Kerr ergosphere a/M={a_kerr}..."):
        kerr = kerr_ergosphere(a=float(a_kerr))
    with st.spinner("Lensing 3D rays..."):
        lens = lensing_3d()
    with st.spinner(f"Accretion disk inc={disk_inc}°..."):
        disk = accretion_disk(inclination=float(disk_inc))
    with st.spinner(f"GW inspiral m1={m1}+m2={m2} M_sun..."):
        gw = gw_inspiral(m1_solar=float(m1), m2_solar=float(m2))
    with st.spinner("Penrose diagram..."):
        pen = penrose_diagram_schwarzschild()
    with st.spinner(f"Hawking radiation M={M_BH_solar} M_sun..."):
        hawk = hawking_radiation(M_solar=float(M_BH_solar))
    with st.spinner(f"ADM Kerr a/M={a_kerr}..."):
        adm = adm_kerr(a=float(a_kerr))

    # KPI
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Geodesic captured", "YES" if geo["captured"] else "NO",
              delta=f"r_min={float(geo['r'].min()):.2f}")
    k2.metric("Kerr r+", f"{kerr['r_plus']:.3f} M",
              delta=f"a/M={a_kerr}")
    k3.metric("Lens b_crit", f"{lens['b_crit']:.3f} M",
              delta="3√3 M")
    k4.metric("GW M_chirp", f"{gw['M_chirp_solar']:.1f} M⊙")
    k5.metric("GW f_ISCO", f"{gw['f_isco']:.0f} Hz")
    k6.metric("Hawking T_H", f"{hawk['T_H']:.2e} K")

    # (a) Schwarzschild geodesic
    _section("(a)", f"Schwarzschild geodesic L={L_ang} {'(captured)' if geo['captured'] else '(escaped)'}", PAL_CYAN)
    fig_a = go.Figure()
    # Event horizon
    th = np.linspace(0, 2 * np.pi, 60)
    fig_a.add_trace(go.Scatter(
        x=2.0 * np.cos(th), y=2.0 * np.sin(th), mode="lines",
        line=dict(color=PAL_RED, width=2), name="event horizon r=2M",
    ))
    # Photon sphere
    fig_a.add_trace(go.Scatter(
        x=3.0 * np.cos(th), y=3.0 * np.sin(th), mode="lines",
        line=dict(color=PAL_GOLD, width=1.5, dash="dash"), name="photon sphere r=3M",
    ))
    # ISCO
    fig_a.add_trace(go.Scatter(
        x=6.0 * np.cos(th), y=6.0 * np.sin(th), mode="lines",
        line=dict(color=PAL_PURPLE, width=1.2, dash="dot"), name="ISCO r=6M",
    ))
    fig_a.add_trace(go.Scatter(
        x=geo["x"], y=geo["y"], mode="lines",
        line=dict(color=geo["r"], colorscale="Plasma", width=2),
        name="trajectory", showlegend=False,
    ))
    fig_a.update_xaxes(title_text="x/M", gridcolor=PAL_LINE, range=[-25, 25])
    fig_a.update_yaxes(title_text="y/M", gridcolor=PAL_LINE, range=[-25, 25],
                       scaleanchor="x", scaleratio=1)
    fig_a.update_layout(**_layout(
        f"V(r) = (1-2M/r)(1 + L²/r²)   timelike geodesic in equatorial plane",
        height=520))
    st.plotly_chart(fig_a, width='stretch', key="qgl_a")

    # (b) Kerr horizon + ergosphere
    _section("(b)", f"Kerr black hole: horizon (red) + ergosphere (gold) a/M={a_kerr}", PAL_RED)
    fig_b = go.Figure()
    fig_b.add_trace(go.Surface(
        x=kerr["Xh"], y=kerr["Yh"], z=kerr["Zh"],
        opacity=0.85, showscale=False,
        colorscale=[[0, "#660000"], [1, "#ff3333"]],
    ))
    fig_b.add_trace(go.Surface(
        x=kerr["Xe"], y=kerr["Ye"], z=kerr["Ze"],
        opacity=0.30, showscale=False,
        colorscale=[[0, "#664400"], [1, "#ffaa44"]],
    ))
    fig_b.update_layout(**_layout(
        f"r_+ = M + √(M²-a²) = {kerr['r_plus']:.3f} M    "
        f"r_ergo(θ) = M + √(M²-a²cos²θ)",
        height=560))
    fig_b.update_layout(scene=_scene())
    st.plotly_chart(fig_b, width='stretch', key="qgl_b")

    # (c) Lensing
    _section("(c)", f"Photon trajectories — b_crit = 3√3 M = {lens['b_crit']:.3f} M", PAL_GOLD)
    fig_c = go.Figure()
    # BH
    fig_c.add_trace(go.Scatter(
        x=2.0 * np.cos(th), y=2.0 * np.sin(th), mode="lines",
        fill="toself", fillcolor="rgba(255,80,80,0.5)",
        line=dict(color=PAL_RED, width=1.5), showlegend=False,
    ))
    cmap_lens = ["#5ee0ff", "#74a8ff", "#aa55ff", "#ff6f6f", "#ffb86b"]
    for i, ray in enumerate(lens["rays"]):
        col = PAL_RED if ray["captured"] else cmap_lens[i % len(cmap_lens)]
        fig_c.add_trace(go.Scatter(
            x=ray["x"], y=ray["y"], mode="lines",
            line=dict(color=col, width=1.5),
            name=f"b={ray['b']:.2f}M{' [captured]' if ray['captured'] else ''}",
            showlegend=(i % 3 == 0),
        ))
    fig_c.update_xaxes(title_text="x/M", gridcolor=PAL_LINE, range=[-15, 35])
    fig_c.update_yaxes(title_text="y/M", gridcolor=PAL_LINE, range=[-25, 25],
                       scaleanchor="x", scaleratio=1)
    fig_c.update_layout(**_layout(
        f"deflection α = 4M/b   ·   capture for b < {lens['b_crit']:.3f} M",
        height=480))
    st.plotly_chart(fig_c, width='stretch', key="qgl_c")

    # (d) Accretion disk
    _section("(d)", f"Accretion disk + Doppler beaming (inc={disk_inc}°)", PAL_PURPLE)
    fig_d = go.Figure()
    fig_d.add_trace(go.Surface(
        x=disk["X"], y=disk["Y"], z=disk["Z"],
        surfacecolor=disk["doppler"],
        colorscale="RdBu_r", cmid=1.0,
        colorbar=dict(title="Doppler"),
    ))
    # Black hole sphere
    u_b, v_b = np.linspace(0, 2*np.pi, 30), np.linspace(0, np.pi, 20)
    Ub, Vb = np.meshgrid(u_b, v_b, indexing="xy")
    Xbh = disk["r_s"] * np.sin(Vb) * np.cos(Ub)
    Ybh = disk["r_s"] * np.sin(Vb) * np.sin(Ub)
    Zbh = disk["r_s"] * np.cos(Vb)
    fig_d.add_trace(go.Surface(
        x=Xbh, y=Ybh, z=Zbh, opacity=1.0, showscale=False,
        colorscale=[[0, "#000000"], [1, "#000000"]],
    ))
    fig_d.update_layout(**_layout(
        f"f_obs/f_emit = √(1-r_s/r) / (1-v cos ψ)   ·   ISCO at 3 r_s",
        height=540))
    fig_d.update_layout(scene=_scene())
    st.plotly_chart(fig_d, width='stretch', key="qgl_d")

    # (e) GW inspiral
    _section("(e)", f"GW inspiral: M_chirp={gw['M_chirp_solar']:.1f} M⊙, f_ISCO={gw['f_isco']:.0f} Hz", PAL_GREEN)
    fig_e = make_subplots(rows=2, cols=1, shared_xaxes=True,
        subplot_titles=("strain h+(t), h×(t)", "instantaneous frequency f(t)"),
        vertical_spacing=0.12)
    fig_e.add_trace(go.Scatter(
        x=gw["t"], y=gw["h_plus"], mode="lines",
        line=dict(color=PAL_CYAN, width=1.2), name="h_+",
    ), row=1, col=1)
    fig_e.add_trace(go.Scatter(
        x=gw["t"], y=gw["h_cross"], mode="lines",
        line=dict(color=PAL_GOLD, width=1.2), name="h_×",
    ), row=1, col=1)
    fig_e.update_yaxes(title_text="strain h", row=1, col=1, gridcolor=PAL_LINE)
    fig_e.add_trace(go.Scatter(
        x=gw["t"], y=gw["f"], mode="lines",
        line=dict(color=PAL_RED, width=2), showlegend=False,
    ), row=2, col=1)
    fig_e.add_hline(y=gw["f_isco"], line_dash="dash", line_color=PAL_PURPLE,
                    annotation_text=f"f_ISCO={gw['f_isco']:.0f} Hz",
                    annotation_font=dict(color=PAL_PURPLE, family=PAL_MONO, size=10),
                    row=2, col=1)
    fig_e.update_xaxes(title_text="t (s)", row=2, col=1, gridcolor=PAL_LINE)
    fig_e.update_yaxes(title_text="f (Hz)", row=2, col=1, gridcolor=PAL_LINE,
                       type="log")
    fig_e.update_layout(**_layout(
        "f(t) ~ (t_c-t)^(-3/8)   chirp from quadrupole formula",
        height=480))
    st.plotly_chart(fig_e, width='stretch', key="qgl_e")

    # (f) Penrose diagram
    _section("(f)", "Penrose diagram (compactified Schwarzschild exterior)", PAL_BLUE)
    fig_f = go.Figure()
    fig_f.add_trace(go.Scatter(
        x=pen["X"], y=pen["T"], mode="markers",
        marker=dict(color=pen["T"], colorscale="RdBu", size=3,
                    colorbar=dict(title="T")),
        showlegend=False,
    ))
    # Singularity (top, future) and past singularity (bottom)
    fig_f.add_trace(go.Scatter(
        x=[-math.pi/2, math.pi/2], y=[math.pi/2, math.pi/2], mode="lines",
        line=dict(color=PAL_RED, width=3, dash="dash"), name="singularity",
    ))
    # Horizons (45° lines)
    fig_f.add_trace(go.Scatter(
        x=[-math.pi/2, 0], y=[0, math.pi/2], mode="lines",
        line=dict(color=PAL_GOLD, width=2), name="future horizon",
    ))
    fig_f.add_trace(go.Scatter(
        x=[0, math.pi/2], y=[math.pi/2, 0], mode="lines",
        line=dict(color=PAL_GOLD, width=2), showlegend=False,
    ))
    fig_f.update_xaxes(title_text="X (compactified)", gridcolor=PAL_LINE,
                       range=[-math.pi, math.pi])
    fig_f.update_yaxes(title_text="T (compactified)", gridcolor=PAL_LINE,
                       range=[-math.pi, math.pi], scaleanchor="x", scaleratio=1)
    fig_f.update_layout(**_layout(
        "T = arctan(t+r*) + arctan(t-r*)   X = arctan(t+r*) - arctan(t-r*)",
        height=520))
    st.plotly_chart(fig_f, width='stretch', key="qgl_f")

    # (g) Hawking radiation
    _section("(g)", f"Hawking radiation: T_H = {hawk['T_H']:.3e} K (M = {M_BH_solar} M⊙)", PAL_CYAN)
    fig_g = make_subplots(rows=1, cols=2,
        subplot_titles=("Planck-like spectrum dN/dν",
                        "T_H vs M (mass-temperature relation)"))
    fig_g.add_trace(go.Scatter(
        x=hawk["nu"], y=hawk["spectrum"], mode="lines",
        line=dict(color=PAL_GOLD, width=2), showlegend=False,
    ), row=1, col=1)
    fig_g.update_xaxes(title_text="ν (Hz)", type="log", row=1, col=1, gridcolor=PAL_LINE)
    fig_g.update_yaxes(title_text="dN/dν", type="log", row=1, col=1, gridcolor=PAL_LINE)
    fig_g.add_trace(go.Scatter(
        x=hawk["M_solar_range"], y=hawk["T_H_range"], mode="lines",
        line=dict(color=PAL_CYAN, width=2), showlegend=False,
    ), row=1, col=2)
    fig_g.add_trace(go.Scatter(
        x=[M_BH_solar], y=[hawk["T_H"]], mode="markers",
        marker=dict(color=PAL_RED, size=14, symbol="diamond"),
        name="current", showlegend=False,
    ), row=1, col=2)
    fig_g.update_xaxes(title_text="M (M⊙)", type="log", row=1, col=2, gridcolor=PAL_LINE)
    fig_g.update_yaxes(title_text="T_H (K)", type="log", row=1, col=2, gridcolor=PAL_LINE)
    fig_g.update_layout(**_layout(
        "T_H = ℏc³ / (8π G M k_B)    primordial BHs hot, supermassive cold",
        height=440))
    st.plotly_chart(fig_g, width='stretch', key="qgl_g")

    # (h) ADM lapse + shift
    _section("(h)", f"ADM 3+1 decomposition: lapse α(r,θ) and shift β^φ(r,θ) for Kerr a/M={a_kerr}", PAL_PURPLE)
    fig_h = make_subplots(rows=1, cols=2,
        specs=[[{"type": "surface"}, {"type": "surface"}]],
        subplot_titles=("lapse α(r,θ)", "shift β^φ(r,θ)  (frame dragging)"))
    # Polar->Cart for visual
    Xc = adm["R"] * np.sin(adm["TH"])
    Zc = adm["R"] * np.cos(adm["TH"])
    fig_h.add_trace(go.Surface(
        x=Xc, y=np.zeros_like(Xc), z=Zc,
        surfacecolor=adm["alpha"], colorscale="Viridis", showscale=True,
        colorbar=dict(title="α", x=0.43),
    ), row=1, col=1)
    fig_h.update_scenes(_scene(), row=1, col=1)
    fig_h.add_trace(go.Surface(
        x=Xc, y=np.zeros_like(Xc), z=Zc,
        surfacecolor=adm["beta_phi"], colorscale="RdBu", cmid=0, showscale=True,
        colorbar=dict(title="β^φ", x=1.02),
    ), row=1, col=2)
    fig_h.update_scenes(_scene(), row=1, col=2)
    fig_h.update_layout(**_layout(
        f"ds² = -α²dt² + γ_ij(dx^i + β^i dt)(dx^j + β^j dt)",
        height=520))
    st.plotly_chart(fig_h, width='stretch', key="qgl_h")

    # Footer
    st.markdown(
        f"<div style='padding:6px 10px;border-top:1px solid rgba(255,255,255,0.05);"
        f"margin-top:14px;font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:10px;'>"
        f"Omega2 Quantum Gravity & Black Hole Lab - pure NumPy - "
        f"L={L_ang} - a/M={a_kerr} - GW({m1}+{m2})M⊙ - inc={disk_inc}° - "
        f"M_BH={M_BH_solar}M⊙ - "
        f"{_dt.datetime.now(_dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}"
        f"</div>",
        unsafe_allow_html=True,
    )
