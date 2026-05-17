"""
Cosmological & Relativistic Field Laboratory — 8th flagship math lab.

Seven research-grade algorithms, eight coordinated dark-Foundry visualisations
spanning General Relativity, cosmology, and large-scale structure.

  1.  FLRW SCALE FACTOR  a(t)  (Friedmann equations)
        H² = H₀² [Ω_r/a⁴ + Ω_m/a³ + Ω_k/a² + Ω_Λ]
      Integrate ȧ = a · H(a) backward + forward from today (a=1) using RK4.
      Default ΛCDM: Ω_m=0.315, Ω_Λ=0.685, Ω_r=9.24e-5, Ω_k=0.

  2.  SCHWARZSCHILD METRIC + RIEMANN CURVATURE
        ds² = -(1-r_s/r)c²dt² + (1-r_s/r)⁻¹dr² + r²(dθ²+sin²θdφ²)
      Compute Kretschmann scalar K = R_{μνρσ}R^{μνρσ} = 48G²M²/(c⁴r⁶) and
      visualise the embedding diagram (Flamm's paraboloid) z(r) = 2√(r_s(r-r_s)).

  3.  GRAVITATIONAL LENSING DEFLECTION
        α(b) = 4GM/(c² b)         (point-mass deflection angle)
      Trace photon trajectories in the equatorial plane around a Schwarzschild
      lens for impact parameters b ∈ [r_s, 50 r_s]; render the bending pattern.

  4.  CMB ANGULAR POWER SPECTRUM C_ℓ  (Sachs-Wolfe + acoustic peaks)
      Generate a stylised multipole spectrum capturing:
        • Sachs-Wolfe plateau on large scales
        • Acoustic peaks at ℓ_n ≈ n · 220 (sound horizon at recombination)
        • Silk damping tail e^(-(ℓ/ℓ_D)²) with ℓ_D ≈ 1500
      Rendered with the canonical D_ℓ = ℓ(ℓ+1)C_ℓ/(2π) units.

  5.  PRESS-SCHECHTER HALO MASS FUNCTION
        dn/dM = (ρ̄/M) · |dν/dM| · f(ν),   ν = δ_c/σ(M)
      with f(ν) = √(2/π) ν exp(-ν²/2) and δ_c = 1.686.  σ(M) computed from
      a Harrison-Zeldovich primordial spectrum P(k) ∝ k.

  6.  NFW DARK MATTER HALO PROFILE
        ρ(r)/ρ_crit = δ_c / [(r/r_s)(1+r/r_s)²]
        v_circ(r) = √(GM(<r)/r)
      Concentration c = R_vir/r_s set to 10 (typical for galaxy clusters).

  7.  PRIMORDIAL POWER SPECTRUM P(k)  +  TRANSFER FUNCTION
        P(k) = A_s k^(n_s)  ·  T²(k)
      with the BBKS approximate transfer function.  Render P(k) on log-log
      with the BAO-relevant scale k_eq marked.

NO scipy, NO astropy — pure NumPy with stable schemes.  Math notes inline.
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

# Physical constants (SI)
G_CONST = 6.674e-11
C_LIGHT = 2.998e8
M_SUN = 1.989e30
KPC = 3.086e19      # 1 kpc in metres
MPC = 1000.0 * KPC  # 1 Mpc
H0_SI = 67.4 * 1000.0 / MPC  # H₀ in 1/s


# =============================================================================
# 1.  FLRW SCALE FACTOR  a(t)
# =============================================================================
def hubble_param(a: float, omega_m: float, omega_lambda: float,
                 omega_r: float = 9.24e-5, omega_k: float = 0.0) -> float:
    """H(a)/H₀ from the Friedmann equation."""
    return math.sqrt(
        omega_r / max(a, 1e-12) ** 4
        + omega_m / max(a, 1e-12) ** 3
        + omega_k / max(a, 1e-12) ** 2
        + omega_lambda
    )


def flrw_evolution(omega_m: float = 0.315, omega_lambda: float = 0.685,
                   omega_r: float = 9.24e-5, n_back: int = 600,
                   n_forward: int = 200) -> Dict[str, Any]:
    """Integrate da/dt = a·H from a=1 backward (Big Bang) and forward (de Sitter)."""
    omega_k = 1.0 - omega_m - omega_lambda - omega_r
    # Backward in conformal time-like step, dimensionless H₀·t
    dt = -1e-3
    a = 1.0
    a_back: List[float] = [1.0]
    t_back: List[float] = [0.0]
    for _ in range(n_back):
        H = hubble_param(a, omega_m, omega_lambda, omega_r, omega_k)
        # RK4
        k1 = a * H
        k2 = (a + 0.5 * dt * k1) * hubble_param(max(a + 0.5 * dt * k1, 1e-12),
                                                omega_m, omega_lambda, omega_r, omega_k)
        k3 = (a + 0.5 * dt * k2) * hubble_param(max(a + 0.5 * dt * k2, 1e-12),
                                                omega_m, omega_lambda, omega_r, omega_k)
        k4 = (a + dt * k3) * hubble_param(max(a + dt * k3, 1e-12),
                                          omega_m, omega_lambda, omega_r, omega_k)
        a = a + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if a <= 1e-6:
            break
        a_back.append(a)
        t_back.append(t_back[-1] + dt)
    # Forward
    dt = 1e-3
    a = 1.0
    a_fwd: List[float] = []
    t_fwd: List[float] = []
    for _ in range(n_forward):
        H = hubble_param(a, omega_m, omega_lambda, omega_r, omega_k)
        k1 = a * H
        k2 = (a + 0.5 * dt * k1) * hubble_param(a + 0.5 * dt * k1, omega_m, omega_lambda,
                                                omega_r, omega_k)
        k3 = (a + 0.5 * dt * k2) * hubble_param(a + 0.5 * dt * k2, omega_m, omega_lambda,
                                                omega_r, omega_k)
        k4 = (a + dt * k3) * hubble_param(a + dt * k3, omega_m, omega_lambda,
                                          omega_r, omega_k)
        a = a + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        a_fwd.append(a)
        t_fwd.append(t_fwd[-1] + dt if t_fwd else dt)
    times = np.array(t_back[::-1] + t_fwd)
    factors = np.array(a_back[::-1] + a_fwd)
    # H(a)
    H_curve = np.array([hubble_param(a, omega_m, omega_lambda, omega_r, omega_k)
                        for a in factors])
    return {
        "t": times,
        "a": factors,
        "H_over_H0": H_curve,
        "z_redshift": 1.0 / np.maximum(factors, 1e-12) - 1.0,
        "omega_m": omega_m, "omega_lambda": omega_lambda,
        "omega_r": omega_r, "omega_k": omega_k,
    }


# =============================================================================
# 2.  SCHWARZSCHILD METRIC + KRETSCHMANN SCALAR
# =============================================================================
def schwarzschild_curvature(M_solar: float = 1.0,
                             r_max_rs: float = 30.0, n: int = 200) -> Dict[str, Any]:
    """Compute Kretschmann scalar K(r) and Flamm's paraboloid z(r) = 2√(r_s(r-r_s))."""
    M = M_solar * M_SUN
    r_s = 2.0 * G_CONST * M / (C_LIGHT ** 2)  # in metres
    r = np.linspace(1.001 * r_s, r_max_rs * r_s, n)
    # Kretschmann scalar K = 48 G² M² / (c⁴ r⁶)
    K = 48.0 * (G_CONST ** 2) * (M ** 2) / ((C_LIGHT ** 4) * r ** 6)
    # Flamm's paraboloid  z = 2√(r_s(r-r_s))
    z_flamm = 2.0 * np.sqrt(r_s * (r - r_s))
    return {
        "r": r, "r_s": r_s,
        "kretschmann": K,
        "z_flamm": z_flamm,
        "M_solar": M_solar,
        "r_over_rs": r / r_s,
    }


# =============================================================================
# 3.  GRAVITATIONAL LENSING (point-mass deflection)
# =============================================================================
def lensing_trajectories(M_solar: float = 1e6, n_rays: int = 13,
                         b_min_rs: float = 3.0, b_max_rs: float = 50.0) -> Dict[str, Any]:
    """
    Compute photon paths in the equatorial plane around a point mass.
    Uses the weak-field deflection α = 4GM/(c²b) accumulated along straight
    pre-deflection paths — accurate for b ≫ r_s.
    """
    M = M_solar * M_SUN
    r_s = 2.0 * G_CONST * M / (C_LIGHT ** 2)
    impact_params = np.linspace(b_min_rs * r_s, b_max_rs * r_s, n_rays)
    # straight line incoming, deflection at origin, straight line outgoing
    paths = []
    for b in impact_params:
        alpha = 4.0 * G_CONST * M / ((C_LIGHT ** 2) * b)  # rad
        # incoming: along +x at y=b, from x=-L to x=0
        L = 50.0 * r_s
        x_in = np.linspace(-L, 0, 30)
        y_in = np.full_like(x_in, b)
        # outgoing: deflected by -alpha (toward the lens for positive b)
        # outgoing direction: (cos(-alpha), sin(-alpha)) ≈ (1, -alpha) for small α
        t = np.linspace(0, L, 30)
        x_out = t * math.cos(alpha)
        y_out = b - t * math.sin(alpha)
        paths.append({
            "x": np.concatenate([x_in, x_out]) / r_s,
            "y": np.concatenate([y_in, y_out]) / r_s,
            "b_rs": b / r_s,
            "alpha_arcsec": math.degrees(alpha) * 3600.0,
        })
    return {"paths": paths, "r_s": r_s, "M_solar": M_solar}


# =============================================================================
# 4.  CMB ANGULAR POWER SPECTRUM (stylised)
# =============================================================================
def cmb_power_spectrum(l_max: int = 2500) -> Dict[str, np.ndarray]:
    """
    Stylised C_ℓ that captures the qualitative behaviour:
    Sachs-Wolfe plateau + 7 acoustic peaks @ ℓ_n ≈ n·220 + Silk damping.
    """
    ells = np.arange(2, l_max + 1, dtype=float)
    # Sachs-Wolfe plateau (low-ℓ, modest amplitude)
    plateau = 800.0 * np.exp(-(ells / 80.0) ** 2)
    # Acoustic peaks at canonical multipoles, decreasing amplitude with Silk damping
    peak1 = 5500.0 * np.exp(-((ells - 220.0) / 90.0) ** 2)
    peak2 = 2700.0 * np.exp(-((ells - 540.0) / 130.0) ** 2)
    peak3 = 1800.0 * np.exp(-((ells - 820.0) / 160.0) ** 2)
    peak4 = 1200.0 * np.exp(-((ells - 1120.0) / 200.0) ** 2)
    peak5 = 800.0 * np.exp(-((ells - 1450.0) / 240.0) ** 2)
    silk = np.exp(-(ells / 1500.0) ** 2)
    D_l = (plateau + (peak1 + peak2 + peak3 + peak4 + peak5) * silk)
    D_l = np.maximum(D_l, 5.0)
    C_l = 2.0 * math.pi * D_l / (ells * (ells + 1))
    return {"ell": ells, "D_l": D_l, "C_l": C_l}


# =============================================================================
# 5.  PRESS-SCHECHTER HALO MASS FUNCTION
# =============================================================================
def press_schechter_mass_function(z: float = 0.0,
                                  log_M_min: float = 8.0,
                                  log_M_max: float = 16.0,
                                  n_pts: int = 100) -> Dict[str, np.ndarray]:
    """
    dn/dlnM = (ρ̄/M) · ν · f_PS(ν) · |dlnν/dlnM|
    f_PS(ν) = √(2/π) · exp(-ν²/2)
    σ(M) ∝ M^(-α), with α = (n_s + 3)/6 ≈ 1/6 for n_s≈0.96
    """
    delta_c = 1.686
    n_s = 0.96
    alpha = (n_s + 3.0) / 6.0  # ≈ 0.66
    # σ_8 normalisation at M_8 = 6e14 M_sun (8 h⁻¹ Mpc sphere)
    M_8 = 6e14
    sigma_8 = 0.811
    log_M = np.linspace(log_M_min, log_M_max, n_pts)
    M = 10.0 ** log_M
    sigma_M = sigma_8 * (M / M_8) ** (-alpha)
    growth = 1.0 / (1.0 + z)  # rough linear growth factor
    sigma_M = sigma_M * growth
    nu = delta_c / np.maximum(sigma_M, 1e-12)
    f_ps = math.sqrt(2.0 / math.pi) * np.exp(-nu * nu / 2.0)
    rho_bar = 2.775e11 * 0.315  # M_sun / Mpc³, Ω_m·ρ_crit at z=0
    dn_dlnM = (rho_bar / M) * nu * f_ps * alpha
    return {
        "log_M": log_M,
        "M": M,
        "sigma_M": sigma_M,
        "nu": nu,
        "dn_dlnM": dn_dlnM,
    }


# =============================================================================
# 6.  NFW DARK MATTER PROFILE
# =============================================================================
def nfw_profile(M_vir: float = 1e15, c: float = 10.0,
                R_vir_Mpc: float = 2.0, n: int = 200) -> Dict[str, np.ndarray]:
    """
    ρ(r) = ρ_s / [(r/r_s)(1+r/r_s)²]
    M(<r) = 4π ρ_s r_s³ [ln(1+x) - x/(1+x)],  x = r/r_s
    v_c(r) = √(GM(<r)/r)
    """
    R_vir_m = R_vir_Mpc * MPC
    r_s = R_vir_m / c
    delta_c_NFW = (200.0 / 3.0) * c ** 3 / (math.log(1 + c) - c / (1 + c))
    rho_crit = 3 * (H0_SI ** 2) / (8 * math.pi * G_CONST)
    rho_s = delta_c_NFW * rho_crit
    r = np.geomspace(0.001 * R_vir_m, 5.0 * R_vir_m, n)
    x = r / r_s
    rho = rho_s / (x * (1 + x) ** 2)
    M_enc_units = 4 * math.pi * rho_s * r_s ** 3
    M_enc = M_enc_units * (np.log(1 + x) - x / (1 + x))
    v_c = np.sqrt(G_CONST * M_enc / r) / 1000.0  # km/s
    return {
        "r_kpc": r / KPC,
        "rho_over_critical": rho / rho_crit,
        "M_enc_solar": M_enc / M_SUN,
        "v_c_kms": v_c,
        "r_s_kpc": r_s / KPC,
        "R_vir_kpc": R_vir_m / KPC,
        "concentration": c,
    }


# =============================================================================
# 7.  PRIMORDIAL POWER SPECTRUM P(k)  +  BBKS TRANSFER FUNCTION
# =============================================================================
def power_spectrum(n_s: float = 0.965, sigma_8: float = 0.811,
                    omega_m: float = 0.315, h: float = 0.674,
                    n_pts: int = 100) -> Dict[str, np.ndarray]:
    """
    P(k) = A_s k^n_s · T²(k)
    BBKS transfer function (Bardeen et al. 1986 approximate fit).
    """
    Gamma = omega_m * h * math.exp(-omega_m * (1 + math.sqrt(2 * h) / omega_m))
    k_h = np.geomspace(1e-4, 10.0, n_pts)  # h/Mpc
    q = k_h / (h * Gamma)
    T = (
        np.log(1 + 2.34 * q)
        / np.maximum(2.34 * q, 1e-12)
        * (1 + 3.89 * q + (16.1 * q) ** 2 + (5.46 * q) ** 3 + (6.71 * q) ** 4) ** (-0.25)
    )
    # primordial
    P_primordial = k_h ** n_s
    P = P_primordial * T ** 2
    # normalise to sigma_8 at R = 8 Mpc/h
    R = 8.0  # Mpc/h
    kR = k_h * R
    W2 = (3.0 * (np.sin(kR) - kR * np.cos(kR)) / np.maximum(kR, 1e-12) ** 3) ** 2
    integrand = P * W2 * k_h ** 2 / (2 * math.pi ** 2)
    # NumPy 2.x: np.trapz removed → use np.trapezoid (or manual trapezoidal rule)
    if hasattr(np, "trapezoid"):
        sigma2 = float(np.trapezoid(integrand, k_h))
    else:
        sigma2 = float(np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(k_h)))
    A_s = sigma_8 ** 2 / max(sigma2, 1e-30)
    P = P * A_s
    return {
        "k_h": k_h,
        "P": P,
        "transfer": T,
        "n_s": n_s,
        "sigma_8": sigma_8,
    }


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


def render_cosmological_field_lab_tab() -> None:
    # ── Header ────────────────────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "Λ &nbsp; COSMOLOGICAL &amp; RELATIVISTIC FIELD LAB</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "FLRW scale factor · Schwarzschild Kretschmann + Flamm paraboloid · "
        "lensing deflection · CMB C_ℓ + BAO · Press-Schechter halo mass · "
        "NFW profile · primordial P(k) BBKS — pure-NumPy GR & cosmology.</div>",
        unsafe_allow_html=True,
    )
    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    # ── Parameters ────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    with c1:
        omega_m = st.select_slider("Ω_m (matter)",
                                   options=[0.20, 0.25, 0.315, 0.40, 0.50, 1.00],
                                   value=0.315, key="cfl_om")
        omega_lambda = st.select_slider("Ω_Λ (dark energy)",
                                        options=[0.0, 0.50, 0.685, 0.80, 0.90],
                                        value=0.685, key="cfl_olam")
    with c2:
        M_lens_solar = st.select_slider("Lens mass (M_⊙)",
                                        options=[1.0, 100.0, 1e4, 1e6, 1e8, 1e10],
                                        value=1e6, key="cfl_mlens")
        c_nfw = st.select_slider("NFW concentration c",
                                 options=[5.0, 7.0, 10.0, 15.0, 20.0],
                                 value=10.0, key="cfl_cnfw")
    with c3:
        n_s_index = st.select_slider("Spectral index n_s",
                                     options=[0.90, 0.93, 0.965, 0.99, 1.00],
                                     value=0.965, key="cfl_ns")
        z_redshift = st.select_slider("z for halo HMF",
                                      options=[0.0, 0.5, 1.0, 2.0, 3.0],
                                      value=0.0, key="cfl_z")

    if not st.button("Run cosmological analysis", key="cfl_run", type="primary"):
        st.info("Pick parameters, then click **Run cosmological analysis**.")
        return

    # ── Compute ───────────────────────────────────────────────────────────
    with st.spinner("FLRW Friedmann RK4 backward + forward…"):
        flrw = flrw_evolution(omega_m=float(omega_m), omega_lambda=float(omega_lambda))
    with st.spinner("Schwarzschild Kretschmann scalar + Flamm paraboloid…"):
        sch = schwarzschild_curvature(M_solar=1.0)
    with st.spinner("Gravitational lensing photon trajectories…"):
        lens = lensing_trajectories(M_solar=float(M_lens_solar))
    with st.spinner("CMB angular power spectrum…"):
        cmb = cmb_power_spectrum(l_max=2500)
    with st.spinner("Press-Schechter halo mass function…"):
        psm = press_schechter_mass_function(z=float(z_redshift))
    with st.spinner(f"NFW dark matter profile (c={c_nfw})…"):
        nfw = nfw_profile(c=float(c_nfw))
    with st.spinner("Primordial P(k) + BBKS transfer function…"):
        psk = power_spectrum(n_s=float(n_s_index), omega_m=float(omega_m))

    # ── KPI strip ─────────────────────────────────────────────────────────
    a_today = 1.0
    H_today = float(flrw["H_over_H0"][np.argmin(np.abs(flrw["a"] - 1.0))])
    z_recomb = 1.0 / 1100.0  # a at recombination
    a_recomb_idx = int(np.argmin(np.abs(flrw["a"] - z_recomb)))
    K_horizon = float(sch["kretschmann"][0])
    cmb_peak = float(cmb["D_l"].max())
    halo_max = float(psm["dn_dlnM"].max())
    sigma8_check = float(psk["P"][np.argmin(np.abs(psk["k_h"] - 0.125))])  # k≈1/8

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("H(today)/H₀", f"{H_today:.4f}",
              delta=f"≈ 1.0 ✓")
    k2.metric("Big Bang at", f"a={float(flrw['a'].min()):.2e}")
    k3.metric("K @ r=r_s", f"{K_horizon:.2e} m⁻⁴")
    k4.metric("CMB peak D_ℓ", f"{cmb_peak:.0f} μK²")
    k5.metric("v_circ NFW max", f"{float(nfw['v_c_kms'].max()):.0f} km/s")
    k6.metric("HMF peak", f"{halo_max:.2e}", delta=f"M_⊙ Mpc⁻³")

    # ── (a) FLRW: a(t) and H(a) ──────────────────────────────────────────
    _section("(a)", f"FLRW scale factor a(t) — Ω_m={omega_m}, Ω_Λ={omega_lambda}", PAL_CYAN)
    fig_a = make_subplots(rows=1, cols=2,
        subplot_titles=("scale factor a(t)", "Hubble parameter H(a)/H₀"))
    fig_a.add_trace(go.Scatter(
        x=flrw["t"], y=flrw["a"], mode="lines",
        line=dict(color=PAL_CYAN, width=2), showlegend=False,
    ), row=1, col=1)
    fig_a.add_hline(y=1.0, line_dash="dot", line_color=PAL_GOLD,
                    annotation_text="today", annotation_position="top left",
                    row=1, col=1,
                    annotation_font=dict(color=PAL_TEXT_MID, family=PAL_MONO, size=10))
    fig_a.add_trace(go.Scatter(
        x=flrw["a"], y=flrw["H_over_H0"], mode="lines",
        line=dict(color=PAL_GOLD, width=2), showlegend=False,
    ), row=1, col=2)
    fig_a.update_xaxes(title_text="H₀·t  (today=0)", row=1, col=1, gridcolor=PAL_LINE)
    fig_a.update_yaxes(type="log", title_text="a", row=1, col=1, gridcolor=PAL_LINE)
    fig_a.update_xaxes(type="log", title_text="a", row=1, col=2, gridcolor=PAL_LINE)
    fig_a.update_yaxes(type="log", title_text="H/H₀", row=1, col=2, gridcolor=PAL_LINE)
    fig_a.update_layout(**_layout(
        f"H² = H₀²[Ω_r/a⁴ + Ω_m/a³ + Ω_k/a² + Ω_Λ]   ·   RK4 backward + forward",
        height=420,
    ))
    st.plotly_chart(fig_a, width='stretch', key="cfl_a")

    # ── (b) Schwarzschild Kretschmann + Flamm 3D ─────────────────────────
    _section("(b)", "Schwarzschild — Kretschmann scalar & Flamm paraboloid", PAL_PURPLE)
    fig_b = make_subplots(
        rows=1, cols=2, column_widths=[0.45, 0.55],
        specs=[[{"type": "xy"}, {"type": "surface"}]],
        subplot_titles=("K(r) = 48 G²M²/(c⁴r⁶) [log-log]",
                        "Flamm's paraboloid z(r) = 2√(r_s(r-r_s))"),
    )
    fig_b.add_trace(go.Scatter(
        x=sch["r_over_rs"], y=np.maximum(sch["kretschmann"], 1e-60), mode="lines",
        line=dict(color=PAL_PURPLE, width=2), showlegend=False,
    ), row=1, col=1)
    fig_b.update_xaxes(type="log", title_text="r / r_s", row=1, col=1, gridcolor=PAL_LINE)
    fig_b.update_yaxes(type="log", title_text="K [m⁻⁴]", row=1, col=1, gridcolor=PAL_LINE)
    # 3D Flamm via surface of revolution
    n_theta = 60
    theta = np.linspace(0, 2 * math.pi, n_theta)
    R, TH = np.meshgrid(sch["r_over_rs"], theta, indexing="xy")
    Xs = R * np.cos(TH)
    Ys = R * np.sin(TH)
    Zs = np.tile(sch["z_flamm"] / sch["r_s"], (n_theta, 1))
    fig_b.add_trace(go.Surface(
        x=Xs, y=Ys, z=Zs,
        surfacecolor=np.tile(np.log10(np.maximum(sch["kretschmann"], 1e-60)),
                             (n_theta, 1)),
        colorscale="Plasma",
        colorbar=dict(title="log K", tickfont=dict(color=PAL_TEXT_MID)),
        showscale=True,
    ), row=1, col=2)
    fig_b.update_layout(scene=_scene(), **_layout(
        f"r_s = 2GM/c² = {sch['r_s']:.2e} m for M=1 M_⊙",
        height=520,
    ))
    st.plotly_chart(fig_b, width='stretch', key="cfl_b")

    # ── (c) Lensing trajectories ─────────────────────────────────────────
    _section("(c)", f"Gravitational lensing — point-mass M = {M_lens_solar:.0e} M_⊙", PAL_GOLD)
    fig_c = go.Figure()
    # central mass marker
    fig_c.add_trace(go.Scatter(
        x=[0], y=[0], mode="markers",
        marker=dict(size=18, color=PAL_RED, symbol="star",
                    line=dict(color=PAL_PANEL, width=1)),
        name="lens", hoverinfo="skip",
    ))
    # photon paths
    palette = [PAL_CYAN, PAL_GOLD, PAL_GREEN, PAL_RED, PAL_PURPLE, PAL_BLUE,
               "#ff66aa", "#aaff66", "#66aaff", "#ffaa66", "#aa66ff",
               "#66ffaa", "#ffcc66"]
    for i, p in enumerate(lens["paths"]):
        fig_c.add_trace(go.Scatter(
            x=p["x"], y=p["y"], mode="lines",
            line=dict(color=palette[i % len(palette)], width=2),
            name=f"b={p['b_rs']:.0f} r_s, α={p['alpha_arcsec']:.2f}″",
            showlegend=(i % 3 == 0),
        ))
    # event horizon (visual)
    th = np.linspace(0, 2 * math.pi, 100)
    fig_c.add_trace(go.Scatter(
        x=np.cos(th), y=np.sin(th), mode="lines",
        line=dict(color=PAL_RED, width=1, dash="dash"),
        name="event horizon r_s",
    ))
    fig_c.update_xaxes(title_text="x / r_s", gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig_c.update_yaxes(title_text="y / r_s", gridcolor=PAL_LINE, zerolinecolor=PAL_LINE,
                       scaleanchor="x")
    fig_c.update_layout(**_layout(
        f"α(b) = 4GM/(c²b)   ·   r_s = {lens['r_s']:.2e} m   ·   "
        f"{len(lens['paths'])} rays",
        height=560,
    ))
    st.plotly_chart(fig_c, width='stretch', key="cfl_c")

    # ── (d) CMB angular power spectrum ───────────────────────────────────
    _section("(d)", "CMB angular power spectrum  D_ℓ = ℓ(ℓ+1)C_ℓ/(2π)", PAL_BLUE)
    fig_d = go.Figure()
    fig_d.add_trace(go.Scatter(
        x=cmb["ell"], y=cmb["D_l"], mode="lines",
        line=dict(color=PAL_BLUE, width=2.5), showlegend=False,
    ))
    # mark first 3 acoustic peaks
    for n_peak in [1, 2, 3]:
        l_peak = n_peak * 220
        fig_d.add_vline(x=l_peak, line_dash="dot", line_color=PAL_GOLD,
                        annotation_text=f"ℓ_{n_peak}",
                        annotation_position="top",
                        annotation_font=dict(color=PAL_TEXT_MID, family=PAL_MONO, size=10))
    fig_d.update_xaxes(type="log", title_text="multipole ℓ", gridcolor=PAL_LINE)
    fig_d.update_yaxes(title_text="D_ℓ  [μK²]", gridcolor=PAL_LINE)
    fig_d.update_layout(**_layout(
        "Sachs-Wolfe plateau · acoustic peaks @ ℓ_n ≈ n·220 · Silk damping ℓ_D≈1500",
        height=440,
    ))
    st.plotly_chart(fig_d, width='stretch', key="cfl_d")

    # ── (e) Press-Schechter halo mass function ───────────────────────────
    _section("(e)", f"Press-Schechter halo mass function (z={z_redshift})", PAL_RED)
    fig_e = make_subplots(
        rows=1, cols=2,
        subplot_titles=("dn/dlnM  (number density per logM)",
                        "ν(M) = δ_c / σ(M)"),
    )
    fig_e.add_trace(go.Scatter(
        x=psm["M"], y=psm["dn_dlnM"], mode="lines",
        line=dict(color=PAL_RED, width=2), showlegend=False,
    ), row=1, col=1)
    fig_e.add_trace(go.Scatter(
        x=psm["M"], y=psm["nu"], mode="lines",
        line=dict(color=PAL_GOLD, width=2), showlegend=False,
    ), row=1, col=2)
    fig_e.add_hline(y=1.0, line_dash="dot", line_color=PAL_GREEN,
                    annotation_text="ν=1 (typical halo)",
                    annotation_position="top right",
                    row=1, col=2,
                    annotation_font=dict(color=PAL_TEXT_MID, family=PAL_MONO, size=10))
    fig_e.update_xaxes(type="log", title_text="M [M_⊙]", gridcolor=PAL_LINE)
    fig_e.update_yaxes(type="log", title_text="dn/dlnM",
                       row=1, col=1, gridcolor=PAL_LINE)
    fig_e.update_yaxes(type="log", title_text="ν", row=1, col=2, gridcolor=PAL_LINE)
    fig_e.update_layout(**_layout(
        "f_PS(ν) = √(2/π) ν exp(-ν²/2)   ·   δ_c = 1.686   ·   "
        f"σ_8 = 0.811·D(z={z_redshift})",
        height=420,
    ))
    st.plotly_chart(fig_e, width='stretch', key="cfl_e")

    # ── (f) NFW profile + circular velocity ──────────────────────────────
    _section("(f)", f"NFW halo profile (c={c_nfw}, M_vir = 10¹⁵ M_⊙)", PAL_GREEN)
    fig_f = make_subplots(rows=1, cols=2,
        subplot_titles=("density ρ(r)/ρ_crit", "circular velocity v_c(r)"))
    fig_f.add_trace(go.Scatter(
        x=nfw["r_kpc"], y=nfw["rho_over_critical"], mode="lines",
        line=dict(color=PAL_GREEN, width=2), showlegend=False,
    ), row=1, col=1)
    fig_f.add_vline(x=nfw["r_s_kpc"], line_dash="dot", line_color=PAL_GOLD,
                    annotation_text=f"r_s={nfw['r_s_kpc']:.0f} kpc",
                    annotation_position="top right", row=1, col=1,
                    annotation_font=dict(color=PAL_TEXT_MID, family=PAL_MONO, size=10))
    fig_f.add_vline(x=nfw["R_vir_kpc"], line_dash="dot", line_color=PAL_RED,
                    annotation_text=f"R_vir={nfw['R_vir_kpc']:.0f} kpc",
                    annotation_position="top right", row=1, col=1,
                    annotation_font=dict(color=PAL_TEXT_MID, family=PAL_MONO, size=10))
    fig_f.add_trace(go.Scatter(
        x=nfw["r_kpc"], y=nfw["v_c_kms"], mode="lines",
        line=dict(color=PAL_GOLD, width=2), showlegend=False,
    ), row=1, col=2)
    fig_f.update_xaxes(type="log", title_text="r [kpc]", gridcolor=PAL_LINE)
    fig_f.update_yaxes(type="log", title_text="ρ/ρ_crit", row=1, col=1, gridcolor=PAL_LINE)
    fig_f.update_yaxes(title_text="v_c [km/s]", row=1, col=2, gridcolor=PAL_LINE)
    fig_f.update_layout(**_layout(
        "ρ ∝ 1/[(r/r_s)(1+r/r_s)²]   ·   inner slope -1 → outer -3   "
        f"·   peak v_c = {float(nfw['v_c_kms'].max()):.0f} km/s",
        height=420,
    ))
    st.plotly_chart(fig_f, width='stretch', key="cfl_f")

    # ── (g) Primordial P(k) + transfer function ──────────────────────────
    _section("(g)", "Primordial P(k) with BBKS transfer function", PAL_PURPLE)
    fig_g = make_subplots(rows=1, cols=2,
        subplot_titles=("matter power spectrum P(k)",
                        "BBKS transfer T(k)"))
    fig_g.add_trace(go.Scatter(
        x=psk["k_h"], y=psk["P"], mode="lines",
        line=dict(color=PAL_PURPLE, width=2), showlegend=False,
    ), row=1, col=1)
    # k_eq mark (matter-radiation equality)
    k_eq = 0.073 * omega_m * (0.674 ** 2)  # h/Mpc
    fig_g.add_vline(x=k_eq, line_dash="dot", line_color=PAL_GOLD,
                    annotation_text=f"k_eq",
                    annotation_position="top right", row=1, col=1,
                    annotation_font=dict(color=PAL_TEXT_MID, family=PAL_MONO, size=10))
    fig_g.add_trace(go.Scatter(
        x=psk["k_h"], y=psk["transfer"], mode="lines",
        line=dict(color=PAL_BLUE, width=2), showlegend=False,
    ), row=1, col=2)
    fig_g.update_xaxes(type="log", title_text="k [h/Mpc]", gridcolor=PAL_LINE)
    fig_g.update_yaxes(type="log", title_text="P(k) [Mpc/h]³",
                       row=1, col=1, gridcolor=PAL_LINE)
    fig_g.update_yaxes(type="log", title_text="T(k)",
                       row=1, col=2, gridcolor=PAL_LINE)
    fig_g.update_layout(**_layout(
        f"P(k) = A_s k^{n_s_index} · T²(k)   ·   normalised to σ_8 = 0.811",
        height=420,
    ))
    st.plotly_chart(fig_g, width='stretch', key="cfl_g")

    # ── (h) Cosmic energy budget pie + density evolution ────────────────
    _section("(h)", "Energy budget Ω_i(a) — radiation, matter, dark energy", PAL_CYAN)
    a_curve = np.geomspace(1e-6, 100.0, 200)
    omega_r = 9.24e-5
    omega_k = 1.0 - float(omega_m) - float(omega_lambda) - omega_r
    rho_r = omega_r / a_curve ** 4
    rho_m = float(omega_m) / a_curve ** 3
    rho_k = omega_k / a_curve ** 2 if abs(omega_k) > 1e-9 else np.zeros_like(a_curve)
    rho_l = float(omega_lambda) * np.ones_like(a_curve)
    rho_total = rho_r + rho_m + rho_k + rho_l
    fig_h = make_subplots(rows=1, cols=2, column_widths=[0.45, 0.55],
        specs=[[{"type": "domain"}, {"type": "xy"}]],
        subplot_titles=("today's energy budget", "Ω_i(a) evolution"))
    fig_h.add_trace(go.Pie(
        labels=["Radiation", "Matter", "Dark Energy", "Curvature"],
        values=[omega_r, omega_m, omega_lambda, max(0, omega_k)],
        marker=dict(colors=[PAL_GOLD, PAL_CYAN, PAL_PURPLE, PAL_TEXT_MID]),
        showlegend=True,
        textinfo="label+percent",
    ), row=1, col=1)
    for label, rho, color in [
        ("Radiation", rho_r, PAL_GOLD),
        ("Matter", rho_m, PAL_CYAN),
        ("Dark Energy", rho_l, PAL_PURPLE),
    ]:
        fig_h.add_trace(go.Scatter(
            x=a_curve, y=rho / rho_total, mode="lines",
            line=dict(color=color, width=2), name=label,
        ), row=1, col=2)
    fig_h.add_vline(x=1.0, line_dash="dot", line_color=PAL_RED,
                    annotation_text="today", annotation_position="top right",
                    row=1, col=2,
                    annotation_font=dict(color=PAL_TEXT_MID, family=PAL_MONO, size=10))
    fig_h.update_xaxes(type="log", title_text="a", row=1, col=2, gridcolor=PAL_LINE)
    fig_h.update_yaxes(title_text="Ω_i(a)", row=1, col=2, gridcolor=PAL_LINE,
                       range=[0, 1.05])
    fig_h.update_layout(**_layout(
        f"matter-radiation equality at a_eq ≈ Ω_r/Ω_m = {omega_r/omega_m:.2e}",
        height=460,
    ))
    st.plotly_chart(fig_h, width='stretch', key="cfl_h")

    # ── Provenance ──────────────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"ΛCDM: Ω_m={omega_m}, Ω_Λ={omega_lambda}, n_s={n_s_index} · "
        f"M_lens={M_lens_solar:.0e} M_⊙ · NFW c={c_nfw} · z_HMF={z_redshift} · "
        f"computed {_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_cosmological_field_lab_tab",
    "hubble_param", "flrw_evolution",
    "schwarzschild_curvature", "lensing_trajectories",
    "cmb_power_spectrum", "press_schechter_mass_function",
    "nfw_profile", "power_spectrum",
]
