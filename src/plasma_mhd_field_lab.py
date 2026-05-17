"""
Plasma & Magnetohydrodynamic Field Laboratory — 9th flagship math lab (Φ).

Eight research-grade plasma physics algorithms, eight coordinated dark-Foundry
visualisations spanning kinetic theory, ideal/resistive MHD, space plasma physics,
solar–terrestrial coupling, and magnetic reconnection.

  1.  EARTH DIPOLE MAGNETOSPHERE
        B(r,θ) = (μ₀ m / 4π r³) · √(1 + 3 cos²θ)            [Tesla]
      Closed-form dipole field lines L = R_E sin²θ_eq (McIlwain L-shell).
      Renders 3D field-line geometry from south to north pole.

  2.  SOLAR WIND PARKER SPIRAL
        B_φ/B_r = -(Ω_⊙ sin θ)(r - r_⊙) / v_sw
      Heliospheric magnetic field winding from rotating Sun, advected outward
      at v_sw≈400 km/s; spiral angle ψ = arctan(|B_φ|/|B_r|) ≈ 45° at 1 AU.

  3.  RESISTIVE MHD INDUCTION  ∂B/∂t = ∇×(v×B) + η∇²B
      2D incompressible carrier flow with magnetic Reynolds number R_m = vL/η.
      Forward-Euler with central differences (CFL: η Δt ≤ h²/4).

  4.  SWEET–PARKER RECONNECTION
        v_in/v_A = 1/√S,    S = μ₀ L v_A / η         (Lundquist number)
      Computes reconnection rate R_SP = 1/√S, current sheet thickness
      δ = L/√S, and inflow Alfvén Mach number M_A = v_in/v_A.

  5.  VLASOV–POISSON LANDAU DAMPING
        ∂f/∂t + v ∂f/∂x − (E/m) ∂f/∂v = 0,    ∂E/∂x = ρ/ε₀
      1D1V semi-Lagrangian split-step (Cheng-Knorr) on Maxwellian + perturbation
      γ_L ≈ -√(π/8)(ω_p/k³λ_D³) exp[-1/(2k²λ_D²) - 3/2]   (Landau rate).

  6.  ALFVÉN WAVE DISPERSION
        ω = k_∥ v_A,    v_A = B / √(μ₀ ρ)
      Plus magnetosonic fast/slow modes
        ω² = ½ k² (v_A² + c_s²) ± ½ k² √[(v_A² + c_s²)² − 4 v_A² c_s² cos²θ]

  7.  AURORA OVAL (FELDSTEIN OVAL)
        L = 1/cos²Λ → magnetic latitude Λ = arccos(1/√L)
      Plot auroral oval at L = 6 (quiet) and L = 4.5 (active) with K_p forcing,
      colored by precipitation flux Φ ∝ sin(MLT-23h) gaussian.

  8.  MAGNETOPAUSE CHAPMAN–FERRARO STANDOFF
        r_mp/R_E = (2 B_E² / (μ₀ ρ_sw v_sw²))^(1/6)
      Pressure-balance stand-off distance and bow-shock geometry; Mach-cone
      half-angle from solar wind sonic Mach number.

NO scipy, NO PyPlasma — pure NumPy + plotly. Math notes inline.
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

# Physical constants
MU_0 = 4.0 * math.pi * 1e-7      # vacuum permeability  [H/m]
EPS_0 = 8.854e-12                # vacuum permittivity  [F/m]
M_E = 9.109e-31                  # electron mass [kg]
M_P = 1.673e-27                  # proton mass [kg]
Q_E = 1.602e-19                  # elementary charge [C]
K_B = 1.381e-23                  # Boltzmann
R_EARTH = 6.371e6                # m
R_SUN = 6.96e8                   # m
AU = 1.496e11                    # m
B_E_SURFACE = 3.12e-5            # Earth equatorial surface field [T] (≈30 μT)
M_E_DIPOLE = 8.0e22              # Earth magnetic moment [A·m²]
OMEGA_SUN = 2.7e-6               # Sun rotation rate [rad/s] (≈25 day)


# =============================================================================
# 1.  EARTH DIPOLE FIELD LINES
# =============================================================================
def dipole_field_lines(L_shells: Optional[List[float]] = None,
                       n_phi: int = 24, n_arc: int = 80) -> Dict[str, Any]:
    """
    Magnetic dipole field lines  r(θ) = L sin²θ.

    For each L-shell, produce 3D coordinates for n_phi azimuthal copies; field
    magnitude follows  B/B₀ = √(1+3cos²θ) / r³  in earth radii.
    """
    if L_shells is None:
        L_shells = [1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
    theta = np.linspace(np.pi * 0.02, np.pi * 0.98, n_arc)  # avoid poles
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    out: List[Dict[str, Any]] = []
    for L in L_shells:
        r = L * np.sin(theta) ** 2
        for ph in phi:
            x = r * np.sin(theta) * np.cos(ph)
            y = r * np.sin(theta) * np.sin(ph)
            z = r * np.cos(theta)
            B_mag = np.sqrt(1.0 + 3.0 * np.cos(theta) ** 2) / np.maximum(r, 1e-3) ** 3
            out.append({"x": x, "y": y, "z": z, "B": B_mag, "L": float(L)})
    # sphere of Earth
    u = np.linspace(0.0, 2.0 * np.pi, 40)
    v = np.linspace(0.0, np.pi, 30)
    Xe = np.outer(np.cos(u), np.sin(v))
    Ye = np.outer(np.sin(u), np.sin(v))
    Ze = np.outer(np.ones_like(u), np.cos(v))
    return {
        "field_lines": out,
        "earth": (Xe, Ye, Ze),
        "L_shells": L_shells,
    }


# =============================================================================
# 2.  PARKER SPIRAL  B_φ/B_r = -Ω(r-r_⊙)/v_sw
# =============================================================================
def parker_spiral(v_sw_kms: float = 400.0,
                  r_max_AU: float = 5.0, n_streamlines: int = 12) -> Dict[str, Any]:
    """
    Parker spiral heliospheric magnetic field in the equatorial plane.

    φ_B(r) = φ₀ - (Ω/v_sw)(r - r_⊙)        (winding angle of frozen-in B)
    Spiral pitch ψ(r) = arctan|Ω r / v_sw|.
    """
    v_sw = v_sw_kms * 1e3
    r_AU = np.linspace(R_SUN / AU * 1.05, r_max_AU, 600)
    r_m = r_AU * AU
    phi0 = np.linspace(0.0, 2.0 * np.pi, n_streamlines, endpoint=False)
    streams: List[Dict[str, Any]] = []
    for p0 in phi0:
        phi = p0 - (OMEGA_SUN / v_sw) * (r_m - R_SUN)
        streams.append({
            "x_AU": r_AU * np.cos(phi),
            "y_AU": r_AU * np.sin(phi),
            "phi0": float(p0),
        })
    # Pitch angle ψ at sample distances
    ψ = np.degrees(np.arctan(OMEGA_SUN * r_m / v_sw))
    return {
        "streams": streams,
        "r_AU": r_AU,
        "pitch_deg": ψ,
        "v_sw_kms": v_sw_kms,
    }


# =============================================================================
# 3.  RESISTIVE MHD INDUCTION 2D
# =============================================================================
def mhd_induction_2d(N: int = 96, eta: float = 5e-4, n_steps: int = 200,
                     v0: float = 1.0) -> Dict[str, Any]:
    """
    Solve  ∂Bz/∂t + (v·∇)Bz = η ∇²Bz  on a periodic 2D box.

    Carrier flow:  v = (∂ψ/∂y, -∂ψ/∂x) with ψ = sin(2πx) sin(2πy) (Taylor-Green).
    Initial Bz : Gaussian blob at centre.
    Returns frames at start / mid / final and magnetic Reynolds R_m.
    """
    h = 1.0 / N
    x = np.linspace(0.0, 1.0, N, endpoint=False)
    X, Y = np.meshgrid(x, x, indexing="xy")
    psi = np.sin(2.0 * np.pi * X) * np.sin(2.0 * np.pi * Y)
    # central differences for velocity from streamfunction
    vx = (np.roll(psi, -1, axis=0) - np.roll(psi, 1, axis=0)) / (2 * h) * v0
    vy = -(np.roll(psi, -1, axis=1) - np.roll(psi, 1, axis=1)) / (2 * h) * v0
    # Initial Bz
    B = np.exp(-((X - 0.5) ** 2 + (Y - 0.5) ** 2) / (2 * 0.06 ** 2))
    # CFL
    v_max = float(max(np.max(np.abs(vx)), np.max(np.abs(vy)), 1e-9))
    dt = min(0.4 * h / v_max, 0.18 * h * h / max(eta, 1e-12))
    R_m = v0 * 1.0 / max(eta, 1e-12)
    snaps = {"t0": B.copy()}
    for k in range(n_steps):
        Bxp = (np.roll(B, -1, axis=1) - np.roll(B, 1, axis=1)) / (2 * h)
        Byp = (np.roll(B, -1, axis=0) - np.roll(B, 1, axis=0)) / (2 * h)
        # Laplacian (5-point)
        lap = (np.roll(B, -1, axis=0) + np.roll(B, 1, axis=0)
               + np.roll(B, -1, axis=1) + np.roll(B, 1, axis=1) - 4 * B) / (h * h)
        adv = vx * Bxp + vy * Byp
        B = B + dt * (-adv + eta * lap)
        if k == n_steps // 2:
            snaps["t_mid"] = B.copy()
    snaps["t_end"] = B.copy()
    return {
        "X": X, "Y": Y,
        "psi": psi, "vx": vx, "vy": vy,
        "frames": snaps,
        "R_m": float(R_m),
        "dt": float(dt),
        "n_steps": int(n_steps),
    }


# =============================================================================
# 4.  SWEET–PARKER RECONNECTION
# =============================================================================
def sweet_parker_reconnection(L_km: float = 1e4, B_T: float = 1e-3,
                              n_density_m3: float = 1e15,
                              eta_m2_s: Optional[float] = None) -> Dict[str, Any]:
    """
    Sweet-Parker scaling laws.

    v_A = B/√(μ₀ ρ)         Alfvén speed
    S   = μ₀ L v_A / η       Lundquist number
    R   = 1/√S               normalised reconnection rate (v_in/v_A)
    δ   = L / √S             current sheet thickness
    """
    rho = n_density_m3 * M_P
    L = L_km * 1e3
    v_A = B_T / math.sqrt(MU_0 * rho)
    if eta_m2_s is None:
        # Spitzer resistivity at coronal T~10⁶K: η ≈ 5×10⁷ T^(-3/2) ≈ 5×10⁻²
        eta_m2_s = 5e-2
    S = MU_0 * L * v_A / eta_m2_s
    R_rate = 1.0 / math.sqrt(max(S, 1.0))
    delta = L / math.sqrt(max(S, 1.0))
    v_in = R_rate * v_A
    # range plot vs S
    S_range = np.logspace(2, 14, 60)
    R_range = 1.0 / np.sqrt(S_range)
    # Petschek for comparison: R ~ π / (8 ln S)
    R_petschek = np.pi / (8.0 * np.log(np.maximum(S_range, 10.0)))
    return {
        "v_A_kms": v_A * 1e-3,
        "S_lundquist": S,
        "R_rate": R_rate,
        "delta_m": delta,
        "v_in_kms": v_in * 1e-3,
        "S_range": S_range,
        "R_sweet_parker": R_range,
        "R_petschek": R_petschek,
    }


# =============================================================================
# 5.  VLASOV–POISSON  (Landau damping)
# =============================================================================
def vlasov_landau(N_x: int = 128, N_v: int = 128, k_mode: float = 0.5,
                  amp: float = 0.05, n_steps: int = 80) -> Dict[str, Any]:
    """
    Cheng-Knorr split-step semi-Lagrangian for 1D1V Vlasov-Poisson.

    Initial:  f(x,v,0) = (1/√(2π)) e^(-v²/2) [1 + amp·cos(kx)]
    Domain  x ∈ [0, 2π/k],  v ∈ [-6, 6].
    Track ‖E(t)‖∞ to observe Landau damping.
    """
    L = 2.0 * math.pi / k_mode
    x = np.linspace(0.0, L, N_x, endpoint=False)
    v = np.linspace(-6.0, 6.0, N_v)
    dx = x[1] - x[0]
    dv = v[1] - v[0]
    dt = 0.1
    X, V = np.meshgrid(x, v, indexing="xy")  # shape (N_v, N_x)
    f = (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * V * V) \
        * (1.0 + amp * np.cos(k_mode * X))
    # Poisson via FFT
    k_fft = 2.0 * math.pi * np.fft.fftfreq(N_x, d=dx)
    k_fft[0] = 1e-12

    def poisson_E(rho):
        # ∂E/∂x = ρ - 1   (background ions)
        rho_hat = np.fft.fft(rho - 1.0)
        E_hat = rho_hat / (1j * k_fft)
        E_hat[0] = 0.0
        return np.real(np.fft.ifft(E_hat))

    E_norm: List[float] = []
    for n in range(n_steps):
        # 1) advect in x by dt/2 (each v-row shifts by v·dt/2)
        for i, vi in enumerate(v):
            shift = vi * dt * 0.5 / dx
            f[i, :] = _interp_periodic(f[i, :], shift)
        # 2) compute E from ρ = ∫ f dv
        rho = np.sum(f, axis=0) * dv
        E = poisson_E(rho)
        E_norm.append(float(np.max(np.abs(E))))
        # 3) advect in v by dt
        for j in range(N_x):
            shift = E[j] * dt / dv  # semi-Lagrangian: f(v,t+dt)=f(v-a*dt,t); a=-E shift in index = E*dt/dv
            f[:, j] = _interp_clipped(f[:, j], shift)
        # 4) advect in x by dt/2 again
        for i, vi in enumerate(v):
            shift = vi * dt * 0.5 / dx
            f[i, :] = _interp_periodic(f[i, :], shift)
    # Theoretical Landau damping rate
    γ_L = -math.sqrt(math.pi / 8.0) / (k_mode ** 3) \
          * math.exp(-0.5 / max(k_mode, 1e-3) ** 2 - 1.5)
    times = np.arange(n_steps) * dt
    return {
        "x": x, "v": v,
        "f_final": f,
        "E_norm": np.array(E_norm),
        "times": times,
        "k_mode": k_mode,
        "gamma_Landau": γ_L,
    }


def _interp_periodic(arr: np.ndarray, shift: float) -> np.ndarray:
    """Linear periodic shift of 1D array by `shift` cells."""
    n = arr.size
    s_int = int(math.floor(shift))
    s_frac = shift - s_int
    a = np.roll(arr, -s_int)
    b = np.roll(arr, -(s_int + 1))
    return (1.0 - s_frac) * a + s_frac * b


def _interp_clipped(arr: np.ndarray, shift: float) -> np.ndarray:
    """Linear shift on bounded velocity grid (zero-pad)."""
    n = arr.size
    out = np.zeros_like(arr)
    s_int = int(math.floor(shift))
    s_frac = shift - s_int
    for i in range(n):
        j = i + s_int
        j2 = j + 1
        a = arr[j] if 0 <= j < n else 0.0
        b = arr[j2] if 0 <= j2 < n else 0.0
        out[i] = (1.0 - s_frac) * a + s_frac * b
    return out


# =============================================================================
# 6.  ALFVÉN + MAGNETOSONIC DISPERSION
# =============================================================================
def mhd_dispersion(B_T: float = 1e-8, n_density_m3: float = 5e6,
                   T_K: float = 1e5, n_theta: int = 40,
                   n_k: int = 60) -> Dict[str, Any]:
    """
    Compute three MHD wave branches  ω(k, θ)  for B along z.

    v_A² = B² / (μ₀ ρ);      c_s² = γ k_B T / m_p,  γ = 5/3.
    Fast / slow / Alfvén modes:
        ω_A² = k² v_A² cos²θ
        ω_FS² = ½ k² (v_A² + c_s²) ± ½ k² √[(v_A² + c_s²)² − 4 v_A² c_s² cos²θ]
    """
    rho = n_density_m3 * M_P
    v_A = B_T / math.sqrt(MU_0 * rho)
    c_s = math.sqrt(5.0 / 3.0 * K_B * T_K / M_P)
    theta = np.linspace(0.0, np.pi, n_theta)
    k = np.linspace(1e-7, 1e-5, n_k)        # rad/m
    K, TH = np.meshgrid(k, theta, indexing="xy")
    cos2 = np.cos(TH) ** 2
    A2 = v_A * v_A
    C2 = c_s * c_s
    sumv = A2 + C2
    disc = np.sqrt(np.maximum((A2 + C2) ** 2 - 4.0 * A2 * C2 * cos2, 0.0))
    ω_fast = K * np.sqrt(0.5 * (sumv + disc))
    ω_slow = K * np.sqrt(0.5 * np.maximum(sumv - disc, 0.0))
    ω_alf = K * v_A * np.sqrt(np.maximum(cos2, 0.0))
    return {
        "k": k, "theta_deg": np.degrees(theta),
        "omega_fast": ω_fast, "omega_slow": ω_slow,
        "omega_alfven": ω_alf,
        "v_A_kms": v_A * 1e-3, "c_s_kms": c_s * 1e-3,
    }


# =============================================================================
# 7.  AURORAL OVAL (FELDSTEIN OVAL)
# =============================================================================
def auroral_oval(Kp: float = 3.0, n_pts: int = 360) -> Dict[str, Any]:
    """
    Feldstein oval auroral boundaries.

    Equatorial boundary co-latitude (deg):  θ_eq = 19 + 1.0 K_p
    Poleward boundary:                       θ_pol = 13 + 0.5 K_p
    Asymmetric MLT modulation: oval shifted equatorward at midnight.

    Returns north-pole stereographic projection coords + flux estimate.
    """
    mlt = np.linspace(0.0, 24.0, n_pts)
    # Centre offset toward midnight (∝ K_p)
    center_offset = 0.5 + 0.2 * Kp
    # Equator/poleward boundary co-latitudes
    θ_eq = 19.0 + 1.0 * Kp + center_offset * np.cos((mlt - 23.0) * 2.0 * math.pi / 24.0)
    θ_po = 13.0 + 0.5 * Kp + 0.6 * center_offset * np.cos((mlt - 23.0) * 2.0 * math.pi / 24.0)
    # Stereographic from pole
    φ_eq = mlt * 2.0 * math.pi / 24.0
    x_eq = θ_eq * np.cos(φ_eq)
    y_eq = θ_eq * np.sin(φ_eq)
    x_po = θ_po * np.cos(φ_eq)
    y_po = θ_po * np.sin(φ_eq)
    # Precipitation flux: peak at midnight
    flux = np.exp(-((mlt - 23.0 + 24.0) % 24.0 - 0.0) ** 2 / 6.0) * (0.5 + 0.4 * Kp)
    return {
        "mlt_h": mlt, "theta_eq_deg": θ_eq, "theta_pol_deg": θ_po,
        "x_eq": x_eq, "y_eq": y_eq, "x_po": x_po, "y_po": y_po,
        "flux": flux, "Kp": Kp,
    }


# =============================================================================
# 8.  CHAPMAN–FERRARO MAGNETOPAUSE
# =============================================================================
def magnetopause_standoff(v_sw_kms: float = 400.0,
                           n_density_cm3: float = 5.0,
                           B_E_T: float = B_E_SURFACE,
                           n_pts: int = 200) -> Dict[str, Any]:
    """
    Chapman-Ferraro pressure balance.

    P_dyn = ρ v² (ram pressure of solar wind)
    P_B    = B_E²/(2μ₀) at magnetopause (compressed dipole, factor ≈2)
    Stand-off:  r_mp = R_E · (2 B_E² / (μ₀ ρ_sw v_sw²))^(1/6)

    Bow shock (Petrinec-Russell empirical):  r_bs ≈ 1.13 r_mp on dayside.
    Magnetopause shape: Shue '97  r(θ) = r_mp · (2/(1+cos θ))^α with α≈0.58.
    """
    v_sw = v_sw_kms * 1e3
    n = n_density_cm3 * 1e6
    rho_sw = n * M_P
    # 2× from compressed dipole
    r_mp = R_EARTH * ((2.0 * B_E_T ** 2) / (MU_0 * rho_sw * v_sw ** 2)) ** (1.0 / 6.0)
    P_dyn = rho_sw * v_sw ** 2
    # Shue magnetopause shape
    α = 0.58
    θ = np.linspace(0.0, np.pi * 0.95, n_pts)
    r_th = r_mp * (2.0 / (1.0 + np.cos(θ))) ** α
    x_mp = r_th * np.cos(θ) / R_EARTH
    y_mp = r_th * np.sin(θ) / R_EARTH
    # Bow shock at 1.13 × stand-off, larger flare angle
    r_bs = 1.13 * r_mp
    α_bs = 0.78
    r_bs_th = r_bs * (2.0 / (1.0 + np.cos(θ))) ** α_bs
    x_bs = r_bs_th * np.cos(θ) / R_EARTH
    y_bs = r_bs_th * np.sin(θ) / R_EARTH
    # Solar-wind Mach number
    c_s = math.sqrt(5.0 / 3.0 * K_B * 1e5 / M_P)
    M_ms = v_sw / c_s
    return {
        "r_mp_RE": r_mp / R_EARTH,
        "r_bs_RE": r_bs / R_EARTH,
        "P_dyn_nPa": P_dyn * 1e9,
        "x_mp": x_mp, "y_mp": y_mp,
        "x_bs": x_bs, "y_bs": y_bs,
        "Mach_ms": M_ms,
        "v_sw_kms": v_sw_kms,
        "n_density_cm3": n_density_cm3,
    }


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
def render_plasma_mhd_field_lab_tab() -> None:
    st.markdown(
        f"<div style='padding:10px 14px;border:1px solid rgba(94,224,255,0.25);"
        f"border-radius:6px;background:rgba(13,17,24,0.6);font-family:{PAL_MONO};"
        f"color:{PAL_TEXT};font-size:12px;margin-bottom:12px;'>"
        f"<b style='color:{PAL_CYAN};'>Φ Plasma & MHD Field Lab</b>  "
        f"<span style='color:{PAL_TEXT_MID};'>"
        f"Earth dipole · Parker spiral · resistive MHD induction · "
        f"Sweet-Parker reconnection · Vlasov-Poisson Landau · MHD dispersion · "
        f"auroral oval · Chapman-Ferraro magnetopause"
        f"</span></div>",
        unsafe_allow_html=True,
    )
    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    # ── Parameters ────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    with c1:
        v_sw_kms = st.select_slider("Solar wind v_sw (km/s)",
                                    options=[300, 400, 500, 700, 1000],
                                    value=400, key="pml_vsw")
        n_sw_cm3 = st.select_slider("Solar wind n (cm⁻³)",
                                    options=[1.0, 5.0, 10.0, 20.0, 50.0],
                                    value=5.0, key="pml_nsw")
    with c2:
        Kp_index = st.select_slider("K_p geomagnetic index",
                                    options=[0.0, 1.0, 3.0, 5.0, 7.0, 9.0],
                                    value=3.0, key="pml_kp")
        eta_mhd = st.select_slider("Resistivity η (m²/s)",
                                   options=[1e-4, 5e-4, 1e-3, 5e-3, 1e-2],
                                   value=5e-4, key="pml_eta")
    with c3:
        L_recon_km = st.select_slider("Reconnection L (km)",
                                      options=[1e3, 1e4, 1e5, 1e6, 1e7],
                                      value=1e4, key="pml_lr")
        k_landau = st.select_slider("Landau k·λ_D",
                                    options=[0.3, 0.4, 0.5, 0.6, 0.7],
                                    value=0.5, key="pml_kl")

    if not st.button("Run plasma analysis", key="pml_run", type="primary"):
        st.info("Pick parameters, then click **Run plasma analysis**.")
        return

    # ── Compute ───────────────────────────────────────────────────────────
    with st.spinner("Earth dipole field lines…"):
        dip = dipole_field_lines()
    with st.spinner("Parker spiral streamlines…"):
        psp = parker_spiral(v_sw_kms=float(v_sw_kms))
    with st.spinner("Resistive MHD induction (Taylor-Green carrier flow)…"):
        mhd = mhd_induction_2d(eta=float(eta_mhd))
    with st.spinner("Sweet-Parker reconnection scaling…"):
        rec = sweet_parker_reconnection(L_km=float(L_recon_km))
    with st.spinner("Vlasov-Poisson Landau damping…"):
        vlas = vlasov_landau(k_mode=float(k_landau))
    with st.spinner("MHD dispersion (fast/slow/Alfvén)…"):
        disp = mhd_dispersion()
    with st.spinner("Auroral oval (Feldstein)…"):
        aur = auroral_oval(Kp=float(Kp_index))
    with st.spinner("Chapman-Ferraro magnetopause…"):
        mp = magnetopause_standoff(v_sw_kms=float(v_sw_kms),
                                    n_density_cm3=float(n_sw_cm3))

    # ── KPI strip ─────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("v_A (Sweet-Parker)", f"{rec['v_A_kms']:.1f} km/s")
    k2.metric("Lundquist S", f"{rec['S_lundquist']:.2e}")
    k3.metric("Reconnection rate", f"{rec['R_rate']:.2e}")
    k4.metric("Magnetic Reynolds R_m", f"{mhd['R_m']:.1f}")
    k5.metric("Magnetopause r_mp", f"{mp['r_mp_RE']:.1f} R_E")
    k6.metric("Aurora θ_eq", f"{float(aur['theta_eq_deg'].mean()):.1f}°")

    # ── (a) Earth dipole 3D ──────────────────────────────────────────────
    _section("(a)", "Earth dipole magnetosphere — McIlwain L-shells", PAL_CYAN)
    fig_a = go.Figure()
    Xe, Ye, Ze = dip["earth"]
    fig_a.add_trace(go.Surface(
        x=Xe, y=Ye, z=Ze, showscale=False,
        colorscale=[[0, "#1a3050"], [1, "#2c5080"]], opacity=0.9,
    ))
    cmap_field = ["#5ee0ff", "#74a8ff", "#aa55ff", "#ff6f6f", "#ffb86b", "#4ade80"]
    L_to_color = {L: cmap_field[i % len(cmap_field)]
                  for i, L in enumerate(dip["L_shells"])}
    for fl in dip["field_lines"]:
        fig_a.add_trace(go.Scatter3d(
            x=fl["x"], y=fl["y"], z=fl["z"], mode="lines",
            line=dict(color=L_to_color[fl["L"]], width=2),
            showlegend=False, hoverinfo="skip",
        ))
    fig_a.update_layout(**_layout(
        "B(r,θ) = (μ₀m/4πr³)√(1+3cos²θ)   ·   field lines  r(θ) = L sin²θ",
        height=520,
    ))
    fig_a.update_layout(scene=dict(
        xaxis=dict(title="x [R_E]", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        yaxis=dict(title="y [R_E]", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        zaxis=dict(title="z [R_E]", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        bgcolor=PAL_PANEL,
        camera=dict(eye=dict(x=1.6, y=1.6, z=0.8)),
    ))
    st.plotly_chart(fig_a, width='stretch', key="pml_a")

    # ── (b) Parker spiral ────────────────────────────────────────────────
    _section("(b)", f"Parker spiral — heliospheric B (v_sw={v_sw_kms} km/s)", PAL_GOLD)
    fig_b = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45],
        subplot_titles=("Parker spiral streamlines (equatorial plane)",
                        "Spiral pitch angle ψ(r)"))
    for s in psp["streams"]:
        fig_b.add_trace(go.Scatter(
            x=s["x_AU"], y=s["y_AU"], mode="lines",
            line=dict(color=PAL_GOLD, width=1.2),
            opacity=0.7, showlegend=False,
        ), row=1, col=1)
    # Sun
    fig_b.add_trace(go.Scatter(
        x=[0], y=[0], mode="markers",
        marker=dict(color=PAL_RED, size=12, symbol="circle"),
        name="Sun", showlegend=False,
    ), row=1, col=1)
    # Earth orbit
    θ_orb = np.linspace(0, 2 * np.pi, 100)
    fig_b.add_trace(go.Scatter(
        x=np.cos(θ_orb), y=np.sin(θ_orb), mode="lines",
        line=dict(color=PAL_BLUE, width=1, dash="dot"),
        name="Earth orbit", showlegend=False,
    ), row=1, col=1)
    fig_b.update_xaxes(title_text="x [AU]", row=1, col=1, gridcolor=PAL_LINE,
                      scaleanchor="y", scaleratio=1)
    fig_b.update_yaxes(title_text="y [AU]", row=1, col=1, gridcolor=PAL_LINE)
    # Pitch angle
    fig_b.add_trace(go.Scatter(
        x=psp["r_AU"], y=psp["pitch_deg"], mode="lines",
        line=dict(color=PAL_CYAN, width=2), showlegend=False,
    ), row=1, col=2)
    fig_b.add_hline(y=45.0, line_dash="dot", line_color=PAL_PURPLE,
                    annotation_text="45° (1 AU)", row=1, col=2,
                    annotation_font=dict(color=PAL_TEXT_MID, family=PAL_MONO, size=10))
    fig_b.update_xaxes(title_text="r [AU]", type="log", row=1, col=2, gridcolor=PAL_LINE)
    fig_b.update_yaxes(title_text="ψ [deg]", row=1, col=2, gridcolor=PAL_LINE)
    fig_b.update_layout(**_layout(
        "B_φ/B_r = -Ω(r-r_⊙)/v_sw   ·   ψ ≈ arctan(Ωr/v_sw)",
        height=460,
    ))
    st.plotly_chart(fig_b, width='stretch', key="pml_b")

    # ── (c) MHD induction 2D ─────────────────────────────────────────────
    _section("(c)", f"Resistive MHD induction (R_m={mhd['R_m']:.0f}, η={eta_mhd})", PAL_PURPLE)
    fig_c = make_subplots(rows=1, cols=3,
        subplot_titles=("B_z(t=0)", f"B_z(t={mhd['n_steps']//2}·Δt)",
                        f"B_z(t={mhd['n_steps']}·Δt)"))
    fr = mhd["frames"]
    for col, key in enumerate(["t0", "t_mid", "t_end"], start=1):
        fig_c.add_trace(go.Heatmap(
            z=fr[key], colorscale="Viridis", showscale=(col == 3),
            zmin=0.0, zmax=1.0,
        ), row=1, col=col)
    # Overlay streamlines (Taylor-Green)
    skip = 8
    Xs, Ys = mhd["X"][::skip, ::skip], mhd["Y"][::skip, ::skip]
    Vx, Vy = mhd["vx"][::skip, ::skip], mhd["vy"][::skip, ::skip]
    for i in range(Xs.shape[0]):
        for j in range(Xs.shape[1]):
            x0, y0 = Xs[i, j], Ys[i, j]
            dx_, dy_ = Vx[i, j] * 0.04, Vy[i, j] * 0.04
            fig_c.add_trace(go.Scatter(
                x=[x0 * mhd["X"].shape[1], (x0 + dx_) * mhd["X"].shape[1]],
                y=[y0 * mhd["X"].shape[0], (y0 + dy_) * mhd["X"].shape[0]],
                mode="lines", line=dict(color=PAL_CYAN, width=0.8),
                showlegend=False, hoverinfo="skip", opacity=0.4,
            ), row=1, col=2)
    fig_c.update_layout(**_layout(
        "∂Bz/∂t + v·∇Bz = η∇²Bz   ·   Taylor-Green carrier  ψ=sin(2πx)sin(2πy)",
        height=380,
    ))
    st.plotly_chart(fig_c, width='stretch', key="pml_c")

    # ── (d) Sweet-Parker scaling ─────────────────────────────────────────
    _section("(d)", "Sweet-Parker reconnection scaling laws", PAL_RED)
    fig_d = make_subplots(rows=1, cols=2,
        subplot_titles=("Reconnection rate vs Lundquist", "Scaling cartoon"))
    fig_d.add_trace(go.Scatter(
        x=rec["S_range"], y=rec["R_sweet_parker"], mode="lines",
        line=dict(color=PAL_CYAN, width=2), name="Sweet-Parker  1/√S",
    ), row=1, col=1)
    fig_d.add_trace(go.Scatter(
        x=rec["S_range"], y=rec["R_petschek"], mode="lines",
        line=dict(color=PAL_GOLD, width=2, dash="dash"), name="Petschek  π/(8 lnS)",
    ), row=1, col=1)
    fig_d.add_trace(go.Scatter(
        x=[rec["S_lundquist"]], y=[rec["R_rate"]], mode="markers",
        marker=dict(color=PAL_RED, size=12, symbol="diamond"),
        name=f"current run  S={rec['S_lundquist']:.1e}",
    ), row=1, col=1)
    fig_d.update_xaxes(type="log", title_text="Lundquist S = μ₀ L v_A / η",
                      row=1, col=1, gridcolor=PAL_LINE)
    fig_d.update_yaxes(type="log", title_text="R = v_in / v_A",
                      row=1, col=1, gridcolor=PAL_LINE)
    # Cartoon: sketch a current sheet
    fig_d.add_shape(type="rect", x0=-1, x1=1, y0=-0.05, y1=0.05,
                    fillcolor=PAL_RED, line=dict(color=PAL_GOLD), opacity=0.5,
                    row=1, col=2)
    fig_d.add_annotation(x=0, y=0.3, text=f"δ = L/√S = {rec['delta_m']:.1e} m",
                         showarrow=False, font=dict(color=PAL_TEXT, family=PAL_MONO, size=10),
                         row=1, col=2)
    fig_d.add_annotation(x=0, y=-0.3, text=f"v_in/v_A = {rec['R_rate']:.2e}",
                         showarrow=False, font=dict(color=PAL_TEXT, family=PAL_MONO, size=10),
                         row=1, col=2)
    # Inflow arrows
    for y in [-0.5, 0.5]:
        fig_d.add_annotation(x=0, y=y, ax=0, ay=y / 2, axref="x2", ayref="y2",
                             xref="x2", yref="y2", arrowhead=3, arrowcolor=PAL_CYAN,
                             showarrow=True, text="")
    for x in [-1.5, 1.5]:
        fig_d.add_annotation(x=x, y=0, ax=x / 2, ay=0, axref="x2", ayref="y2",
                             xref="x2", yref="y2", arrowhead=3, arrowcolor=PAL_GOLD,
                             showarrow=True, text="")
    fig_d.update_xaxes(visible=False, row=1, col=2, range=[-2, 2])
    fig_d.update_yaxes(visible=False, row=1, col=2, range=[-1, 1])
    fig_d.update_layout(**_layout(
        f"S = μ₀Lv_A/η = {rec['S_lundquist']:.2e}   ·   v_A = {rec['v_A_kms']:.1f} km/s",
        height=420,
    ))
    st.plotly_chart(fig_d, width='stretch', key="pml_d")

    # ── (e) Vlasov-Poisson Landau damping ────────────────────────────────
    _section("(e)", f"Vlasov-Poisson Landau damping (k={k_landau})", PAL_BLUE)
    fig_e = make_subplots(rows=1, cols=2, column_widths=[0.45, 0.55],
        subplot_titles=("‖E(t)‖∞   (semi-log)",
                        "f(x,v) at final time"))
    fig_e.add_trace(go.Scatter(
        x=vlas["times"], y=vlas["E_norm"], mode="lines",
        line=dict(color=PAL_BLUE, width=2), name="‖E‖∞",
    ), row=1, col=1)
    # theory damping
    γ = vlas["gamma_Landau"]
    th = vlas["E_norm"][0] * np.exp(γ * vlas["times"])
    fig_e.add_trace(go.Scatter(
        x=vlas["times"], y=th, mode="lines",
        line=dict(color=PAL_RED, width=1.5, dash="dash"),
        name=f"theory γ={γ:.3e}",
    ), row=1, col=1)
    fig_e.update_xaxes(title_text="t (1/ω_p)", row=1, col=1, gridcolor=PAL_LINE)
    fig_e.update_yaxes(type="log", title_text="‖E‖∞", row=1, col=1, gridcolor=PAL_LINE)
    fig_e.add_trace(go.Heatmap(
        x=vlas["x"], y=vlas["v"], z=vlas["f_final"],
        colorscale="Inferno", colorbar=dict(title="f"),
    ), row=1, col=2)
    fig_e.update_xaxes(title_text="x", row=1, col=2, gridcolor=PAL_LINE)
    fig_e.update_yaxes(title_text="v", row=1, col=2, gridcolor=PAL_LINE)
    fig_e.update_layout(**_layout(
        "Cheng-Knorr split-step  ·  ∂f/∂t + v∂_x f − E∂_v f = 0",
        height=440,
    ))
    st.plotly_chart(fig_e, width='stretch', key="pml_e")

    # ── (f) MHD dispersion 3D surface ────────────────────────────────────
    _section("(f)", "MHD wave dispersion ω(k,θ) — fast / slow / Alfvén", PAL_GREEN)
    fig_f = make_subplots(
        rows=1, cols=3,
        specs=[[{"type": "surface"}, {"type": "surface"}, {"type": "surface"}]],
        subplot_titles=(
            f"Fast magnetosonic  v_A={disp['v_A_kms']:.1f} km/s",
            "Slow magnetosonic",
            f"Alfvén  c_s={disp['c_s_kms']:.1f} km/s",
        ),
    )
    for col, (key, cmap) in enumerate(
        [("omega_fast", "Plasma"),
         ("omega_slow", "Cividis"),
         ("omega_alfven", "Viridis")], start=1):
        fig_f.add_trace(go.Surface(
            x=disp["k"] * 1e6, y=disp["theta_deg"], z=disp[key],
            colorscale=cmap, showscale=False,
        ), row=1, col=col)
        fig_f.update_scenes(dict(
            xaxis=dict(title="k [μm⁻¹]", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
            yaxis=dict(title="θ [deg]", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
            zaxis=dict(title="ω [rad/s]", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
        ), row=1, col=col)
    fig_f.update_layout(**_layout(
        "ω² = ½ k²(v_A²+c_s²) ± ½ k² √[(v_A²+c_s²)²−4v_A²c_s² cos²θ]",
        height=440,
    ))
    st.plotly_chart(fig_f, width='stretch', key="pml_f")

    # ── (g) Auroral oval ─────────────────────────────────────────────────
    _section("(g)", f"Feldstein auroral oval (K_p = {Kp_index})", PAL_PURPLE)
    fig_g = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45],
        subplot_titles=("Auroral oval (north pole stereographic)",
                        "Precipitation flux vs MLT"))
    # Oval contours
    fig_g.add_trace(go.Scatter(
        x=aur["x_eq"], y=aur["y_eq"], mode="lines",
        line=dict(color=PAL_GREEN, width=2), name="equatorial bdy",
    ), row=1, col=1)
    fig_g.add_trace(go.Scatter(
        x=aur["x_po"], y=aur["y_po"], mode="lines",
        line=dict(color=PAL_PURPLE, width=2), name="poleward bdy",
    ), row=1, col=1)
    # fill between
    fig_g.add_trace(go.Scatter(
        x=np.concatenate([aur["x_eq"], aur["x_po"][::-1]]),
        y=np.concatenate([aur["y_eq"], aur["y_po"][::-1]]),
        fill="toself", fillcolor="rgba(170,85,255,0.15)",
        line=dict(width=0), showlegend=False, hoverinfo="skip",
    ), row=1, col=1)
    # MLT labels
    for hr, lab in [(0, "0 MLT"), (6, "06"), (12, "noon"), (18, "18")]:
        ang = hr * 2 * math.pi / 24
        rr = 35
        fig_g.add_annotation(x=rr * math.cos(ang), y=rr * math.sin(ang),
                             text=lab, showarrow=False,
                             font=dict(color=PAL_TEXT_MID, family=PAL_MONO, size=10),
                             row=1, col=1)
    # Geo pole
    fig_g.add_trace(go.Scatter(
        x=[0], y=[0], mode="markers",
        marker=dict(color=PAL_GOLD, size=10, symbol="cross"),
        showlegend=False,
    ), row=1, col=1)
    fig_g.update_xaxes(visible=False, row=1, col=1, range=[-40, 40],
                      scaleanchor="y", scaleratio=1)
    fig_g.update_yaxes(visible=False, row=1, col=1, range=[-40, 40])
    # Flux vs MLT
    fig_g.add_trace(go.Scatter(
        x=aur["mlt_h"], y=aur["flux"], mode="lines",
        line=dict(color=PAL_GOLD, width=2), name="flux",
    ), row=1, col=2)
    fig_g.update_xaxes(title_text="MLT (hours)", row=1, col=2, gridcolor=PAL_LINE)
    fig_g.update_yaxes(title_text="precipitation [a.u.]", row=1, col=2, gridcolor=PAL_LINE)
    fig_g.update_layout(**_layout(
        f"θ_eq = 19+1.0 K_p   ·   θ_pol = 13+0.5 K_p   ·   K_p={Kp_index}",
        height=440,
    ))
    st.plotly_chart(fig_g, width='stretch', key="pml_g")

    # ── (h) Magnetopause / bow shock ─────────────────────────────────────
    _section("(h)", f"Chapman-Ferraro magnetopause + bow shock", PAL_CYAN)
    fig_h = go.Figure()
    # Earth
    θe = np.linspace(0, 2 * np.pi, 60)
    fig_h.add_trace(go.Scatter(
        x=np.cos(θe), y=np.sin(θe), fill="toself",
        fillcolor="rgba(58,148,221,0.7)", line=dict(color=PAL_BLUE, width=1),
        name="Earth", showlegend=False,
    ))
    # Bow shock (mirror for full curve)
    fig_h.add_trace(go.Scatter(
        x=mp["x_bs"], y=mp["y_bs"], mode="lines",
        line=dict(color=PAL_RED, width=2.5), name="bow shock",
    ))
    fig_h.add_trace(go.Scatter(
        x=mp["x_bs"], y=-mp["y_bs"], mode="lines",
        line=dict(color=PAL_RED, width=2.5), showlegend=False,
    ))
    # Magnetopause
    fig_h.add_trace(go.Scatter(
        x=mp["x_mp"], y=mp["y_mp"], mode="lines",
        line=dict(color=PAL_CYAN, width=2.5), name="magnetopause",
    ))
    fig_h.add_trace(go.Scatter(
        x=mp["x_mp"], y=-mp["y_mp"], mode="lines",
        line=dict(color=PAL_CYAN, width=2.5), showlegend=False,
    ))
    # Solar wind arrows
    for y in np.linspace(-15, 15, 9):
        fig_h.add_annotation(
            x=8, y=y, ax=18, ay=y,
            xref="x", yref="y", axref="x", ayref="y",
            arrowhead=3, arrowcolor=PAL_GOLD, showarrow=True, text="",
        )
    # Annotate stand-off
    fig_h.add_annotation(
        x=mp["r_mp_RE"], y=2.5, text=f"r_mp = {mp['r_mp_RE']:.1f} R_E",
        showarrow=True, arrowhead=2, arrowcolor=PAL_CYAN,
        font=dict(color=PAL_CYAN, family=PAL_MONO, size=10), ax=20, ay=-30,
    )
    fig_h.add_annotation(
        x=mp["r_bs_RE"], y=-2.5, text=f"r_bs = {mp['r_bs_RE']:.1f} R_E",
        showarrow=True, arrowhead=2, arrowcolor=PAL_RED,
        font=dict(color=PAL_RED, family=PAL_MONO, size=10), ax=30, ay=30,
    )
    fig_h.update_xaxes(title_text="x [R_E]   (sunward →)", gridcolor=PAL_LINE,
                       range=[-30, 25])
    fig_h.update_yaxes(title_text="y [R_E]", gridcolor=PAL_LINE,
                       range=[-25, 25], scaleanchor="x", scaleratio=1)
    fig_h.update_layout(**_layout(
        f"r_mp/R_E = (2 B_E²/μ₀ρv²)^(1/6)   ·   "
        f"P_dyn = {mp['P_dyn_nPa']:.2f} nPa   ·   M_ms = {mp['Mach_ms']:.1f}",
        height=520,
    ))
    st.plotly_chart(fig_h, width='stretch', key="pml_h")

    # ── Footer ───────────────────────────────────────────────────────────
    st.markdown(
        f"<div style='padding:6px 10px;border-top:1px solid rgba(255,255,255,0.05);"
        f"margin-top:14px;font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:10px;'>"
        f"Φ Plasma & MHD Field Lab  ·  pure NumPy  ·  "
        f"v_sw={v_sw_kms} km/s · n={n_sw_cm3} cm⁻³ · K_p={Kp_index} · "
        f"η={eta_mhd} m²/s · L={L_recon_km:.0e} km  ·  "
        f"{_dt.datetime.now(_dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}"
        f"</div>",
        unsafe_allow_html=True,
    )
