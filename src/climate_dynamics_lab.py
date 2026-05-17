"""
Climate Dynamics & Atmospheric Laboratory — 19th flagship math lab (Omega-3).

Eight research-grade algorithms spanning ocean circulation, ENSO,
atmospheric chaos, paleoclimate, and hurricane thermodynamics.

  1.  STOMMEL TWO-BOX OCEAN  (THC bistability)
        d T / d tau = eta_1 - T (1 + |T - S|)
        d S / d tau = eta_2 - S (eta_3 + |T - S|)
      Two-box thermohaline circulation with multiple equilibria; identifies
      "off" and "on" THC states.

  2.  ENSO  (Zebiak-Cane simplified delay oscillator)
        d h / d t = -h / tau - alpha h(t - delta)
      Delay differential equation reproducing ENSO ~3.5-yr oscillations.

  3.  LORENZ-96 ATMOSPHERIC MODEL
        d X_i / d t = (X_{i+1} - X_{i-2}) X_{i-1} - X_i + F
      40-variable chaotic atmospheric proxy; F=8 gives chaos.

  4.  HADLEY CELL  (Held-Hou)
        u_thermal(phi) = (Omega a / 2) (1 - sin^2 phi / cos^2 phi) sin^2 phi_H
      Compute angular-momentum-conserving thermal-wind profile + ITCZ
      latitude.

  5.  ICE-ALBEDO FEEDBACK  (Budyko-Sellers EBM)
        d T / d t = (1 - alpha(T)) S - epsilon sigma T^4
      Energy-balance with temperature-dependent albedo; bistability +
      Snowball Earth state.

  6.  MILANKOVITCH ORBITAL FORCING
        Eccentricity (100 kyr), obliquity (41 kyr), precession (23 kyr)
      Composite insolation forcing at 65°N; Fourier decomposition
      identifies dominant cycles.

  7.  HURRICANE CARNOT HEAT ENGINE
        v_max^2 = (T_s - T_o)/T_o * (C_k/C_d) (k_0* - k_a)
      Emanuel maximum potential intensity (MPI) for tropical cyclones
      from sea-surface T, outflow T, and humidity disequilibrium.

  8.  JET STREAM ROSSBY WAVES
        omega = U k - beta k / (k^2 + l^2)
      Barotropic Rossby wave dispersion + amplitude pattern; meanders
      around polar jet.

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
# 1.  STOMMEL TWO-BOX OCEAN
# =============================================================================
def stommel_thc(eta1: float = 3.0, eta2: float = 1.0, eta3: float = 0.3,
                T0: float = 1.0, S0: float = 1.0,
                t_max: float = 30.0, dt: float = 0.01) -> Dict[str, Any]:
    """
    Two-box ocean: T = box temperature, S = box salinity (dimensionless).
    Q = T - S = thermohaline density gradient (drives circulation).
    """
    n = int(t_max / dt)
    T = np.zeros(n + 1); S = np.zeros(n + 1); Q = np.zeros(n + 1)
    T[0] = T0; S[0] = S0; Q[0] = T0 - S0
    for k in range(n):
        q = abs(T[k] - S[k])
        dT = eta1 - T[k] * (1.0 + q)
        dS = eta2 - S[k] * (eta3 + q)
        T[k + 1] = T[k] + dt * dT
        S[k + 1] = S[k] + dt * dS
        Q[k + 1] = T[k + 1] - S[k + 1]
    t = np.arange(n + 1) * dt
    # Find equilibria via brute-force scan over Q
    Q_scan = np.linspace(-5, 5, 400)
    # F(Q) = eta1/(1+|Q|) - eta2/(eta3+|Q|) - Q   (steady-state Q)
    F = eta1 / (1.0 + np.abs(Q_scan)) - eta2 / (eta3 + np.abs(Q_scan)) - Q_scan
    return {"t": t, "T": T, "S": S, "Q": Q,
            "Q_scan": Q_scan, "F_scan": F,
            "eta1": eta1, "eta2": eta2, "eta3": eta3}


# =============================================================================
# 2.  ENSO DELAY OSCILLATOR (Suarez-Schopf / Zebiak-Cane simplified)
# =============================================================================
def enso_delay_oscillator(alpha: float = 0.75, tau: float = 7.0,
                           delta: float = 6.0, h0: float = 0.5,
                           t_max: float = 200.0, dt: float = 0.05) -> Dict[str, Any]:
    """dh/dt = h - h^3 - alpha h(t - delta) (cubic-restoring delay equation)."""
    n = int(t_max / dt)
    n_delay = int(delta / dt)
    h = np.zeros(n + n_delay + 1)
    h[:n_delay + 1] = h0
    for k in range(n_delay, n + n_delay):
        h_now = h[k]
        h_past = h[k - n_delay]
        dh = h_now - h_now**3 - alpha * h_past
        h[k + 1] = h_now + dt * dh
    t = np.arange(n + 1) * dt
    out = h[n_delay:n + n_delay + 1]
    # FFT spectrum
    spec = np.abs(np.fft.rfft(out - out.mean()))
    freqs = np.fft.rfftfreq(len(out), d=dt)
    # ENSO period ~ 3.5 years (assuming time in months); peak frequency
    valid = freqs > 0.005
    if valid.sum() > 0:
        peak_freq = freqs[valid][int(np.argmax(spec[valid]))]
        peak_period = 1.0 / peak_freq if peak_freq > 0 else float("inf")
    else:
        peak_period = float("inf")
    return {"t": t, "h": out, "freqs": freqs, "spectrum": spec,
            "peak_period_months": peak_period, "alpha": alpha,
            "delta_months": delta}


# =============================================================================
# 3.  LORENZ-96 (40-variable atmospheric chaos)
# =============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def lorenz96(N: int = 40, F: float = 8.0, t_max: float = 30.0,
             dt: float = 0.01, seed: int = 0) -> Dict[str, Any]:
    """40-variable model; F=8 chaotic, F<1 fixed."""
    rng = np.random.default_rng(seed)
    X = F * np.ones(N) + 0.01 * rng.standard_normal(N)
    n = int(t_max / dt)
    traj = np.zeros((n + 1, N))
    traj[0] = X
    for k in range(n):
        # RK4
        def rhs(x):
            return (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + F
        k1 = rhs(X)
        k2 = rhs(X + 0.5 * dt * k1)
        k3 = rhs(X + 0.5 * dt * k2)
        k4 = rhs(X + dt * k3)
        X = X + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        traj[k + 1] = X
    t = np.arange(n + 1) * dt
    return {"t": t, "traj": traj, "F": F, "N": N}


# =============================================================================
# 4.  HADLEY CELL (Held-Hou)
# =============================================================================
def hadley_cell(Delta_h: float = 1.0 / 3.0, Omega: float = 7.27e-5,
                a: float = 6.371e6, g: float = 9.81, H: float = 1.5e4,
                T0: float = 295.0) -> Dict[str, Any]:
    """
    Held-Hou (1980) angular-momentum-conserving Hadley cell.
      phi_H = sqrt(5/3 Delta_h g H / (Omega^2 a^2))
      u_thermal(phi) = Omega a (sin^2(phi_H) - sin^2(phi)) / cos(phi)
    """
    phi_H = math.sqrt(5.0 / 3.0 * Delta_h * g * H / (Omega ** 2 * a ** 2))
    phi = np.linspace(-math.pi / 2 * 0.95, math.pi / 2 * 0.95, 200)
    cos_phi = np.cos(phi)
    cos_phi[abs(cos_phi) < 1e-3] = 1e-3
    u_thermal = Omega * a * (math.sin(phi_H) ** 2 - np.sin(phi) ** 2) / cos_phi
    # Inside Hadley cell: angular momentum conserving u
    inside = np.abs(phi) < phi_H
    u = np.where(inside, u_thermal, 0.0)
    # Temperature profile
    T = T0 - Delta_h * T0 * (np.sin(phi) ** 2 - 1.0 / 3.0)
    return {"phi": phi, "phi_deg": np.degrees(phi),
            "u": u, "u_thermal": u_thermal, "T": T,
            "phi_H_deg": math.degrees(phi_H),
            "Delta_h": Delta_h, "T0": T0}


# =============================================================================
# 5.  ENERGY BALANCE MODEL  (Budyko-Sellers + ice-albedo feedback)
# =============================================================================
def ice_albedo_ebm(T_init: float = 280.0, S0: float = 1361.0,
                   eps: float = 0.62, sigma: float = 5.67e-8,
                   alpha_ice: float = 0.65, alpha_warm: float = 0.30,
                   T_ice: float = 255.0, T_warm: float = 280.0,
                   t_max: float = 30.0, dt: float = 0.05,
                   C_eff: float = 4e8) -> Dict[str, Any]:
    """
    Zero-D EBM with smoothly transitioning albedo.
      C dT/dt = (1-alpha(T)) S0/4 - eps sigma T^4
    """
    def alpha(T):
        # Linear ramp between T_ice and T_warm
        if T <= T_ice: return alpha_ice
        if T >= T_warm: return alpha_warm
        return alpha_ice + (alpha_warm - alpha_ice) * (T - T_ice) / (T_warm - T_ice)

    n = int(t_max * 365 * 86400 / dt / (365 * 86400 / 100))
    # Use yr scale: 1 step = 0.01 yr
    dt_sec = 365.25 * 86400 * dt
    T = np.zeros(n + 1)
    T[0] = T_init
    for k in range(n):
        a = alpha(T[k])
        Q_in = (1.0 - a) * S0 / 4.0
        Q_out = eps * sigma * T[k] ** 4
        T[k + 1] = T[k] + dt_sec * (Q_in - Q_out) / C_eff
    t = np.arange(n + 1) * dt
    # Equilibria via T scan
    T_scan = np.linspace(220, 320, 300)
    F_scan = []
    for Tk in T_scan:
        a = alpha(Tk)
        Q_in = (1.0 - a) * S0 / 4.0
        Q_out = eps * sigma * Tk ** 4
        F_scan.append(Q_in - Q_out)
    F_scan = np.array(F_scan)
    # Identify equilibria (zero crossings)
    sign_change = np.where(np.diff(np.sign(F_scan)) != 0)[0]
    equilibria = T_scan[sign_change]
    return {"t": t, "T": T, "T_scan": T_scan, "F_scan": F_scan,
            "equilibria": equilibria, "T_init": T_init,
            "T_eq": float(T[-1])}


# =============================================================================
# 6.  MILANKOVITCH FORCING
# =============================================================================
def milankovitch(t_max_kyr: float = 800.0, dt_kyr: float = 0.5) -> Dict[str, Any]:
    """Composite eccentricity (100kyr) + obliquity (41kyr) + precession (23kyr)."""
    t = np.arange(0, t_max_kyr, dt_kyr)
    eccentricity = 0.05 + 0.02 * np.cos(2 * np.pi * t / 100.0) \
                   + 0.01 * np.cos(2 * np.pi * t / 405.0)
    obliquity = 23.5 + 1.3 * np.cos(2 * np.pi * t / 41.0)
    precession = 0.5 * np.cos(2 * np.pi * t / 23.0) \
                 + 0.4 * np.cos(2 * np.pi * t / 19.0)
    # Insolation at 65°N June (proxy)
    S65 = 480.0 + 5.0 * eccentricity * 100 + 4.0 * (obliquity - 23.5) * 5 \
          + 3.0 * precession * eccentricity * 50
    # FFT
    spec_S = np.abs(np.fft.rfft(S65 - S65.mean()))
    freqs = np.fft.rfftfreq(len(t), d=dt_kyr)
    return {"t": t, "eccentricity": eccentricity, "obliquity": obliquity,
            "precession": precession, "insolation": S65,
            "freqs": freqs, "spectrum": spec_S}


# =============================================================================
# 7.  HURRICANE MPI (Emanuel)
# =============================================================================
def hurricane_mpi(SST_C_range: np.ndarray = None,
                  T_outflow_K: float = 200.0, RH: float = 0.80,
                  CkCd: float = 0.7) -> Dict[str, Any]:
    """
    v_max^2 = (T_s - T_o)/T_o * Ck/Cd * (k_0* - k_a)
    where (k_0* - k_a) = L_v (q_s* - RH q_s*) ≈ L_v q_s* (1 - RH).
    """
    if SST_C_range is None:
        SST_C_range = np.linspace(20, 32, 60)
    SST_K = SST_C_range + 273.15
    # Saturation specific humidity (Clausius-Clapeyron approx)
    q_sat = 0.622 * 6.112 * np.exp(17.67 * SST_C_range / (SST_C_range + 243.5)) / 1013.0
    L_v = 2.5e6   # J/kg
    # Effective enthalpy disequilibrium
    delta_k = L_v * q_sat * (1.0 - RH)
    eff = (SST_K - T_outflow_K) / T_outflow_K * CkCd
    v_max_sq = eff * delta_k
    v_max = np.sqrt(np.maximum(v_max_sq, 0.0))
    # Saffir-Simpson categorisation
    cat = np.zeros_like(v_max, dtype=int)
    cat[v_max >= 33] = 1
    cat[v_max >= 43] = 2
    cat[v_max >= 50] = 3
    cat[v_max >= 58] = 4
    cat[v_max >= 70] = 5
    return {"SST_C": SST_C_range, "v_max": v_max,
            "q_sat": q_sat, "delta_k": delta_k,
            "category": cat, "RH": RH, "CkCd": CkCd,
            "T_outflow_K": T_outflow_K}


# =============================================================================
# 8.  JET-STREAM ROSSBY WAVES
# =============================================================================
def rossby_waves(U: float = 25.0, beta: float = 1.6e-11,
                  L_x: float = 4e7, L_y: float = 1e7,
                  n_x: int = 80, n_y: int = 40,
                  m: int = 4) -> Dict[str, Any]:
    """
    Barotropic Rossby waves about a uniform zonal flow U.
      omega = U k - beta k / (k^2 + l^2)
    Streamfunction psi = -U y + amp sin(k x) sin(l y).
    """
    x = np.linspace(0, L_x, n_x)
    y = np.linspace(-L_y / 2, L_y / 2, n_y)
    X, Y = np.meshgrid(x, y, indexing="xy")
    k_wn = 2 * math.pi * m / L_x
    l_wn = math.pi / L_y
    psi = -U * Y + 1.5e7 * np.sin(k_wn * X) * np.sin(l_wn * Y)
    # Wind components: u = -d psi / dy, v = d psi / dx
    u_wind = U - 1.5e7 * np.sin(k_wn * X) * l_wn * np.cos(l_wn * Y)
    v_wind = 1.5e7 * k_wn * np.cos(k_wn * X) * np.sin(l_wn * Y)
    omega = U * k_wn - beta * k_wn / (k_wn**2 + l_wn**2)
    c_phase = omega / k_wn
    # Lat range
    return {"X": X, "Y": Y, "psi": psi, "u_wind": u_wind, "v_wind": v_wind,
            "omega": omega, "c_phase_ms": c_phase,
            "k_wn": k_wn, "l_wn": l_wn, "U": U, "m": m}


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
def render_climate_dynamics_lab_tab() -> None:
    st.markdown(
        f"<div style='padding:10px 14px;border:1px solid rgba(94,224,255,0.25);"
        f"border-radius:6px;background:rgba(13,17,24,0.6);font-family:{PAL_MONO};"
        f"color:{PAL_TEXT};font-size:12px;margin-bottom:12px;'>"
        f"<b style='color:{PAL_CYAN};'>Omega3 Climate Dynamics & Atmospheric Lab</b>  "
        f"<span style='color:{PAL_TEXT_MID};'>"
        f"Stommel THC - ENSO delay - Lorenz-96 - Hadley cell - "
        f"ice-albedo EBM - Milankovitch - hurricane MPI - Rossby waves"
        f"</span></div>",
        unsafe_allow_html=True,
    )
    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        F_lor = st.select_slider("Lorenz-96 forcing F",
                                  options=[0.5, 2.0, 4.0, 8.0, 12.0, 18.0],
                                  value=8.0, key="clim_F")
        sst_RH = st.select_slider("Hurricane RH",
                                   options=[0.60, 0.70, 0.80, 0.90, 0.95],
                                   value=0.80, key="clim_rh")
    with c2:
        eta1_st = st.select_slider("Stommel η₁ (T forcing)",
                                    options=[1.0, 2.0, 3.0, 4.0, 5.0],
                                    value=3.0, key="clim_e1")
        T_init_ebm = st.select_slider("EBM T₀ (K)",
                                       options=[230.0, 250.0, 270.0, 290.0, 310.0],
                                       value=280.0, key="clim_T0")
    with c3:
        enso_alpha = st.select_slider("ENSO feedback α",
                                       options=[0.50, 0.60, 0.75, 0.90, 1.00],
                                       value=0.75, key="clim_a")
        rossby_m = st.select_slider("Rossby zonal wavenumber m",
                                     options=[2, 3, 4, 5, 6, 8],
                                     value=4, key="clim_m")

    if not st.button("Run climate-dynamics analysis", key="clim_run", type="primary"):
        st.info("Pick parameters, then click **Run climate-dynamics analysis**.")
        return

    with st.spinner(f"Stommel THC η₁={eta1_st}..."):
        st_thc = stommel_thc(eta1=float(eta1_st))
    with st.spinner(f"ENSO delay oscillator α={enso_alpha}..."):
        enso = enso_delay_oscillator(alpha=float(enso_alpha))
    with st.spinner(f"Lorenz-96 F={F_lor}..."):
        lor = lorenz96(F=float(F_lor))
    with st.spinner("Hadley cell..."):
        had = hadley_cell()
    with st.spinner(f"EBM T₀={T_init_ebm} K..."):
        ebm = ice_albedo_ebm(T_init=float(T_init_ebm))
    with st.spinner("Milankovitch insolation..."):
        mil = milankovitch()
    with st.spinner(f"Hurricane MPI RH={sst_RH}..."):
        hur = hurricane_mpi(RH=float(sst_RH))
    with st.spinner(f"Rossby waves m={rossby_m}..."):
        ros = rossby_waves(m=int(rossby_m))

    # KPI strip
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("THC Q final", f"{float(st_thc['Q'][-1]):.3f}")
    k2.metric("ENSO period", f"{enso['peak_period_months']:.1f}",
              delta="months")
    k3.metric("Lorenz-96 mean", f"{float(lor['traj'][-1].mean()):.3f}",
              delta=f"F={F_lor}")
    k4.metric("Hadley φ_H", f"{had['phi_H_deg']:.1f}°")
    k5.metric("EBM T_eq", f"{ebm['T_eq']:.1f} K")
    k6.metric("Cat-5 SST",
              f"{float(hur['SST_C'][hur['v_max'] >= 70].min()) if (hur['v_max'] >= 70).any() else float('nan'):.1f}°C")

    # (a) Stommel THC
    _section("(a)", f"Stommel two-box THC (η₁={eta1_st}) — Q = T-S drives circulation", PAL_CYAN)
    fig_a = make_subplots(rows=1, cols=2,
        subplot_titles=("T(t), S(t), Q(t)", "F(Q) equilibrium curve"))
    fig_a.add_trace(go.Scatter(
        x=st_thc["t"], y=st_thc["T"], mode="lines",
        line=dict(color=PAL_RED, width=2), name="T",
    ), row=1, col=1)
    fig_a.add_trace(go.Scatter(
        x=st_thc["t"], y=st_thc["S"], mode="lines",
        line=dict(color=PAL_BLUE, width=2), name="S",
    ), row=1, col=1)
    fig_a.add_trace(go.Scatter(
        x=st_thc["t"], y=st_thc["Q"], mode="lines",
        line=dict(color=PAL_GOLD, width=2.5), name="Q = T-S",
    ), row=1, col=1)
    fig_a.update_xaxes(title_text="τ", row=1, col=1, gridcolor=PAL_LINE)
    fig_a.update_yaxes(title_text="value", row=1, col=1, gridcolor=PAL_LINE)
    fig_a.add_trace(go.Scatter(
        x=st_thc["Q_scan"], y=st_thc["F_scan"], mode="lines",
        line=dict(color=PAL_PURPLE, width=2), showlegend=False,
    ), row=1, col=2)
    fig_a.add_hline(y=0, line_dash="dot", line_color=PAL_TEXT_MID, row=1, col=2)
    fig_a.add_vline(x=float(st_thc["Q"][-1]), line_dash="dash",
                    line_color=PAL_GOLD, row=1, col=2,
                    annotation_text="reached state",
                    annotation_font=dict(color=PAL_GOLD, family=PAL_MONO, size=10))
    fig_a.update_xaxes(title_text="Q", row=1, col=2, gridcolor=PAL_LINE)
    fig_a.update_yaxes(title_text="F(Q)", row=1, col=2, gridcolor=PAL_LINE)
    fig_a.update_layout(**_layout(
        f"dT/dτ = η₁ − T(1+|Q|),  dS/dτ = η₂ − S(η₃+|Q|),  Q = T−S",
        height=440))
    st.plotly_chart(fig_a, width='stretch', key="clim_a")

    # (b) ENSO
    _section("(b)", f"ENSO delay oscillator: peak period {enso['peak_period_months']:.1f} months", PAL_GOLD)
    fig_b = make_subplots(rows=1, cols=2,
        subplot_titles=("h(t) (sea-level / SST anomaly)", "frequency spectrum"))
    fig_b.add_trace(go.Scatter(
        x=enso["t"], y=enso["h"], mode="lines",
        line=dict(color=PAL_GOLD, width=2), showlegend=False,
    ), row=1, col=1)
    fig_b.update_xaxes(title_text="t (months)", row=1, col=1, gridcolor=PAL_LINE)
    fig_b.update_yaxes(title_text="h", row=1, col=1, gridcolor=PAL_LINE)
    fig_b.add_trace(go.Scatter(
        x=enso["freqs"], y=enso["spectrum"], mode="lines",
        line=dict(color=PAL_CYAN, width=2), showlegend=False,
    ), row=1, col=2)
    fig_b.update_xaxes(title_text="frequency (1/month)", row=1, col=2, gridcolor=PAL_LINE)
    fig_b.update_yaxes(title_text="|FFT|", row=1, col=2, gridcolor=PAL_LINE)
    fig_b.update_layout(**_layout(
        f"dh/dt = h − h³ − α·h(t−δ);  observed ENSO ~ 36-72 months",
        height=440))
    st.plotly_chart(fig_b, width='stretch', key="clim_b")

    # (c) Lorenz-96 Hovmoller
    _section("(c)", f"Lorenz-96 atmosphere F={F_lor}: 40 variables × time", PAL_PURPLE)
    fig_c = go.Figure(data=go.Heatmap(
        x=lor["t"], y=np.arange(lor["N"]), z=lor["traj"].T,
        colorscale="RdBu", zmid=0,
        colorbar=dict(title="X_i"),
    ))
    fig_c.update_xaxes(title_text="t", gridcolor=PAL_LINE)
    fig_c.update_yaxes(title_text="variable index", gridcolor=PAL_LINE)
    fig_c.update_layout(**_layout(
        f"dX_i/dt = (X_{{i+1}} − X_{{i-2}}) X_{{i-1}} − X_i + F   F={F_lor}",
        height=440))
    st.plotly_chart(fig_c, width='stretch', key="clim_c")

    # (d) Hadley cell
    _section("(d)", f"Hadley cell (Held-Hou) — φ_H = {had['phi_H_deg']:.1f}°", PAL_RED)
    fig_d = make_subplots(rows=1, cols=2,
        subplot_titles=("zonal wind u(φ)", "T(φ) profile"))
    fig_d.add_trace(go.Scatter(
        x=had["phi_deg"], y=had["u"], mode="lines",
        line=dict(color=PAL_CYAN, width=2.5), showlegend=False,
    ), row=1, col=1)
    fig_d.add_vline(x=had["phi_H_deg"], line_dash="dash", line_color=PAL_GOLD,
                    annotation_text="±φ_H", row=1, col=1,
                    annotation_font=dict(color=PAL_GOLD, family=PAL_MONO, size=10))
    fig_d.add_vline(x=-had["phi_H_deg"], line_dash="dash", line_color=PAL_GOLD,
                    row=1, col=1)
    fig_d.update_xaxes(title_text="latitude (deg)", row=1, col=1, gridcolor=PAL_LINE)
    fig_d.update_yaxes(title_text="u (m/s)", row=1, col=1, gridcolor=PAL_LINE)
    fig_d.add_trace(go.Scatter(
        x=had["phi_deg"], y=had["T"], mode="lines",
        line=dict(color=PAL_RED, width=2.5), showlegend=False,
    ), row=1, col=2)
    fig_d.update_xaxes(title_text="latitude (deg)", row=1, col=2, gridcolor=PAL_LINE)
    fig_d.update_yaxes(title_text="T (K)", row=1, col=2, gridcolor=PAL_LINE)
    fig_d.update_layout(**_layout(
        f"angular-momentum-conserving cell;  ITCZ at φ=0  (Equator)",
        height=440))
    st.plotly_chart(fig_d, width='stretch', key="clim_d")

    # (e) EBM ice-albedo bistability
    _section("(e)", f"Energy-balance EBM with ice-albedo (T₀={T_init_ebm}K → T_eq={ebm['T_eq']:.1f}K)", PAL_BLUE)
    fig_e = make_subplots(rows=1, cols=2,
        subplot_titles=("T(t) trajectory", "F(T) = Q_in − Q_out (equilibria)"))
    fig_e.add_trace(go.Scatter(
        x=ebm["t"], y=ebm["T"], mode="lines",
        line=dict(color=PAL_BLUE, width=2), showlegend=False,
    ), row=1, col=1)
    fig_e.update_xaxes(title_text="t (yr)", row=1, col=1, gridcolor=PAL_LINE)
    fig_e.update_yaxes(title_text="T (K)", row=1, col=1, gridcolor=PAL_LINE)
    fig_e.add_trace(go.Scatter(
        x=ebm["T_scan"], y=ebm["F_scan"], mode="lines",
        line=dict(color=PAL_PURPLE, width=2), showlegend=False,
    ), row=1, col=2)
    fig_e.add_hline(y=0, line_dash="dot", line_color=PAL_TEXT_MID, row=1, col=2)
    for eq in ebm["equilibria"]:
        fig_e.add_vline(x=float(eq), line_dash="dot", line_color=PAL_RED,
                        row=1, col=2,
                        annotation_text=f"T*={float(eq):.0f}K",
                        annotation_font=dict(color=PAL_RED, family=PAL_MONO, size=9))
    fig_e.update_xaxes(title_text="T (K)", row=1, col=2, gridcolor=PAL_LINE)
    fig_e.update_yaxes(title_text="F (W/m²)", row=1, col=2, gridcolor=PAL_LINE)
    fig_e.update_layout(**_layout(
        f"C dT/dt = (1−α(T)) S₀/4 − ε σ T⁴   bistability: Snowball ↔ warm",
        height=440))
    st.plotly_chart(fig_e, width='stretch', key="clim_e")

    # (f) Milankovitch
    _section("(f)", "Milankovitch orbital forcing — eccentricity, obliquity, precession", PAL_GOLD)
    fig_f = make_subplots(rows=2, cols=1, shared_xaxes=True,
        subplot_titles=("orbital parameters", "65°N June insolation + spectrum"),
        vertical_spacing=0.10)
    fig_f.add_trace(go.Scatter(
        x=mil["t"], y=mil["eccentricity"], mode="lines",
        line=dict(color=PAL_RED, width=1.5), name="eccentricity",
    ), row=1, col=1)
    fig_f.add_trace(go.Scatter(
        x=mil["t"], y=(mil["obliquity"] - 22) / 4, mode="lines",
        line=dict(color=PAL_BLUE, width=1.5), name="obliquity (norm)",
    ), row=1, col=1)
    fig_f.add_trace(go.Scatter(
        x=mil["t"], y=mil["precession"], mode="lines",
        line=dict(color=PAL_GREEN, width=1.5), name="precession",
    ), row=1, col=1)
    fig_f.update_yaxes(title_text="value", row=1, col=1, gridcolor=PAL_LINE)
    fig_f.add_trace(go.Scatter(
        x=mil["t"], y=mil["insolation"], mode="lines",
        line=dict(color=PAL_GOLD, width=1.5), showlegend=False,
    ), row=2, col=1)
    fig_f.update_xaxes(title_text="t (kyr ago)", row=2, col=1, gridcolor=PAL_LINE)
    fig_f.update_yaxes(title_text="65°N insol (W/m²)", row=2, col=1, gridcolor=PAL_LINE)
    fig_f.update_layout(**_layout(
        f"dominant cycles: 100kyr (eccentricity), 41kyr (obliquity), 23kyr (precession)",
        height=480))
    st.plotly_chart(fig_f, width='stretch', key="clim_f")

    # (g) Hurricane MPI
    _section("(g)", f"Hurricane Maximum Potential Intensity (RH={sst_RH}, T_o={hur['T_outflow_K']}K)", PAL_RED)
    fig_g = make_subplots(rows=1, cols=2,
        subplot_titles=("v_max(SST) Saffir-Simpson", "category color zones"))
    fig_g.add_trace(go.Scatter(
        x=hur["SST_C"], y=hur["v_max"], mode="lines",
        line=dict(color=PAL_RED, width=2.5), showlegend=False,
    ), row=1, col=1)
    # Saffir-Simpson thresholds
    for v_thr, lab, col in [(33, "Cat 1", PAL_GREEN), (43, "Cat 2", PAL_GOLD),
                             (50, "Cat 3", "#ff9933"),
                             (58, "Cat 4", PAL_RED), (70, "Cat 5", PAL_PURPLE)]:
        fig_g.add_hline(y=v_thr, line_dash="dot", line_color=col, row=1, col=1,
                        annotation_text=lab,
                        annotation_font=dict(color=col, family=PAL_MONO, size=9))
    fig_g.update_xaxes(title_text="SST (°C)", row=1, col=1, gridcolor=PAL_LINE)
    fig_g.update_yaxes(title_text="v_max (m/s)", row=1, col=1, gridcolor=PAL_LINE)
    # Category histogram bands
    for cat_val, col in [(1, PAL_GREEN), (2, PAL_GOLD), (3, "#ff9933"),
                         (4, PAL_RED), (5, PAL_PURPLE)]:
        mask = hur["category"] == cat_val
        if mask.any():
            fig_g.add_trace(go.Bar(
                x=hur["SST_C"][mask], y=hur["v_max"][mask],
                marker=dict(color=col),
                name=f"Cat {cat_val}",
            ), row=1, col=2)
    fig_g.update_xaxes(title_text="SST (°C)", row=1, col=2, gridcolor=PAL_LINE)
    fig_g.update_yaxes(title_text="v_max (m/s)", row=1, col=2, gridcolor=PAL_LINE)
    fig_g.update_layout(**_layout(
        f"v_max² = (T_s−T_o)/T_o · Cₖ/C_d · L_v q_sat (1−RH)   Emanuel MPI",
        height=440))
    st.plotly_chart(fig_g, width='stretch', key="clim_g")

    # (h) Rossby waves
    _section("(h)", f"Jet-stream Rossby waves m={rossby_m}: c_phase={ros['c_phase_ms']:.1f} m/s", PAL_BLUE)
    fig_h = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45],
        specs=[[{"type": "surface"}, {"type": "xy"}]],
        subplot_titles=("streamfunction ψ(x,y)", "wind speed |U|"))
    fig_h.add_trace(go.Surface(
        x=ros["X"] / 1e6, y=ros["Y"] / 1e6, z=ros["psi"] / 1e7,
        colorscale="RdBu", cmid=0, showscale=True,
        colorbar=dict(title="ψ (10⁷)"),
    ), row=1, col=1)
    fig_h.update_scenes(_scene(), row=1, col=1)
    speed = np.sqrt(ros["u_wind"]**2 + ros["v_wind"]**2)
    fig_h.add_trace(go.Heatmap(
        x=ros["X"][0] / 1e6, y=ros["Y"][:, 0] / 1e6, z=speed,
        colorscale="Plasma", colorbar=dict(title="|U| m/s"),
    ), row=1, col=2)
    fig_h.update_xaxes(title_text="x (Mm)", row=1, col=2, gridcolor=PAL_LINE)
    fig_h.update_yaxes(title_text="y (Mm)", row=1, col=2, gridcolor=PAL_LINE)
    fig_h.update_layout(**_layout(
        f"ω = Uk − βk/(k²+l²)   m={rossby_m} zonal wave",
        height=520))
    st.plotly_chart(fig_h, width='stretch', key="clim_h")

    # Footer
    st.markdown(
        f"<div style='padding:6px 10px;border-top:1px solid rgba(255,255,255,0.05);"
        f"margin-top:14px;font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:10px;'>"
        f"Omega3 Climate Dynamics Lab - pure NumPy - "
        f"η₁={eta1_st} - α={enso_alpha} - F={F_lor} - T₀={T_init_ebm}K - "
        f"RH={sst_RH} - m={rossby_m} - "
        f"{_dt.datetime.now(_dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}"
        f"</div>",
        unsafe_allow_html=True,
    )
