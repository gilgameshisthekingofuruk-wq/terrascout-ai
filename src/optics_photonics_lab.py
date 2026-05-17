"""
Optics & Photonics Laboratory — 21st flagship math lab (Pi-2).

Eight research-grade algorithms spanning classical electromagnetism,
diffraction, Fourier optics, polarization, and photonic-crystal physics.

  1.  MAXWELL FDTD 1D  (Yee scheme)
        d E / d t = -1/eps * d H / d x
        d H / d t = -1/mu  * d E / d x
      1D wave propagation with absorbing boundary; pulse + dielectric slab.

  2.  FRESNEL REFLECTION / REFRACTION
        r_s = (n1 cos t1 - n2 cos t2) / (n1 cos t1 + n2 cos t2)
        r_p = (n2 cos t1 - n1 cos t2) / (n2 cos t1 + n1 cos t2)
      s, p reflectance + transmittance vs incidence angle; Brewster angle
      (r_p = 0) and total internal reflection (n1 > n2).

  3.  DIFFRACTION GRATING + AIRY DISK
        Grating:  sin theta_m = m lambda / d
        Airy:     I(theta) = (2 J_1(x) / x)^2,  x = pi D sin(theta)/lambda
      Multi-slit interference + circular aperture single-slit pattern.

  4.  PHOTONIC CRYSTAL BAND GAP (1D Kronig-Penney optical analog)
        cos(kL) = cos(k1 a) cos(k2 b) - 1/2 (n1/n2 + n2/n1) sin(k1 a) sin(k2 b)
      1D quarter-wave stack reflectivity vs wavelength; identify pass/stop bands.

  5.  OPTICAL FIBER  (step-index, V-number)
        NA = sqrt(n_core^2 - n_clad^2)
        V  = (2 pi a / lambda) NA
      Single-mode below V = 2.405; mode count ~ V^2 / 2 above cutoff.

  6.  JONES POLARIZATION CALCULUS
        Linear:  J = R(theta) [1; 0]
        Quarter wave plate:  J = e^(-i pi/4) [1, 0; 0, i]
        Polarizer chain:     E_out = M_n ... M_2 M_1 E_in
      Compute Stokes parameters S0, S1, S2, S3 + polarization ellipse.

  7.  GAUSSIAN BEAM PROPAGATION
        w(z) = w0 sqrt(1 + (z/z_R)^2),   z_R = pi w0^2 / lambda
        I(r,z) = I_0 (w0/w(z))^2 exp(-2 r^2 / w(z)^2)
      Beam waist evolution + Rayleigh range + Gouy phase.

  8.  HOLOGRAPHY  (off-axis interference)
        I(x,y) = |E_obj + E_ref|^2  =  |E_o|^2 + |E_r|^2 + 2 Re(E_o E_r*)
      Record + reconstruct hologram via FFT; verify spatial-frequency carrier.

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

C_LIGHT = 2.998e8       # m/s
EPS_0 = 8.854e-12       # F/m
MU_0 = 4.0 * math.pi * 1e-7  # H/m


# =============================================================================
# 1.  MAXWELL FDTD 1D (Yee scheme)
# =============================================================================
def fdtd_1d(N: int = 400, n_steps: int = 600, slab_eps: float = 4.0,
            slab_start: int = 200, slab_end: int = 280,
            pulse_center: int = 60, pulse_width: float = 12.0,
            snapshot_every: int = 100) -> Dict[str, Any]:
    """
    1D Yee FDTD with Mur 1st-order absorbing BC.
    Pulse Gaussian source, slab at slab_start..slab_end with epsilon_r = slab_eps.
    """
    dx = 1.0
    dt = 0.5  # CFL: c·dt/dx = 0.5 (c=1 in normalized units)
    eps_r = np.ones(N)
    eps_r[slab_start:slab_end] = slab_eps
    # Source pulse
    E = np.zeros(N + 1)
    H = np.zeros(N)
    snapshots: Dict[int, np.ndarray] = {0: E.copy()}
    # Mur ABC: store boundary values from previous timestep
    E_left_prev = 0.0
    E_right_prev = 0.0
    cmur = (1 - dt) / (1 + dt)  # for c=dx=1
    for k in range(n_steps):
        # H update
        H[:] = H + (dt / dx) * (E[1:] - E[:-1])
        # E update with eps_r factor
        E[1:N] = E[1:N] + (dt / dx) * (H[1:] - H[:-1]) / eps_r[1:N]
        # Source injection (TF/SF-like at pulse_center)
        t = k - 30.0
        E[pulse_center] += math.exp(-(t * t) / (2 * pulse_width * pulse_width))
        # Mur ABC at the boundaries
        E[0] = E_left_prev + cmur * (E[1] - E[0])
        E[N] = E_right_prev + cmur * (E[N - 1] - E[N])
        E_left_prev = E[1]
        E_right_prev = E[N - 1]
        if (k + 1) % snapshot_every == 0:
            snapshots[k + 1] = E.copy()
    snapshots["final"] = E.copy()
    return {"snapshots": snapshots, "eps_r": eps_r,
            "slab_start": slab_start, "slab_end": slab_end,
            "n_steps": n_steps}


# =============================================================================
# 2.  FRESNEL EQUATIONS
# =============================================================================
def fresnel(n1: float = 1.0, n2: float = 1.5,
            n_angles: int = 200) -> Dict[str, Any]:
    """Compute s/p reflectance vs angle of incidence."""
    theta = np.linspace(0.0, np.pi / 2 * 0.999, n_angles)
    sin_t2 = (n1 / n2) * np.sin(theta)
    # Mark TIR region
    tir = np.abs(sin_t2) > 1.0
    cos_t2 = np.sqrt(np.maximum(1.0 - np.minimum(sin_t2, 1.0) ** 2, 0.0))
    cos_t1 = np.cos(theta)
    r_s = (n1 * cos_t1 - n2 * cos_t2) / (n1 * cos_t1 + n2 * cos_t2 + 1e-12)
    r_p = (n2 * cos_t1 - n1 * cos_t2) / (n2 * cos_t1 + n1 * cos_t2 + 1e-12)
    R_s = r_s ** 2
    R_p = r_p ** 2
    # In TIR region, R_s = R_p = 1
    R_s = np.where(tir, 1.0, R_s)
    R_p = np.where(tir, 1.0, R_p)
    T_s = 1.0 - R_s
    T_p = 1.0 - R_p
    # Brewster angle: tan(theta_B) = n2 / n1
    brewster = math.atan(n2 / n1)
    # Critical angle (only if n1 > n2)
    if n1 > n2:
        critical = math.asin(n2 / n1)
    else:
        critical = float("nan")
    return {"theta_deg": np.degrees(theta), "R_s": R_s, "R_p": R_p,
            "T_s": T_s, "T_p": T_p,
            "brewster_deg": math.degrees(brewster),
            "critical_deg": math.degrees(critical) if not math.isnan(critical) else float("nan"),
            "n1": n1, "n2": n2}


# =============================================================================
# 3.  DIFFRACTION GRATING + AIRY DISK
# =============================================================================
def diffraction_grating(N_slits: int = 6, d_um: float = 5.0,
                         lambda_nm: float = 632.8,
                         theta_max_deg: float = 30.0,
                         n_pts: int = 800) -> Dict[str, Any]:
    """N-slit diffraction pattern: I = (sin(N delta/2)/sin(delta/2))^2."""
    lam = lambda_nm * 1e-9
    d = d_um * 1e-6
    theta = np.linspace(-np.radians(theta_max_deg),
                         np.radians(theta_max_deg), n_pts)
    delta = 2 * np.pi * d * np.sin(theta) / lam
    # Avoid 0/0
    half = delta / 2
    I_grating = np.where(np.abs(np.sin(half)) > 1e-9,
                          (np.sin(N_slits * half) / np.sin(half)) ** 2,
                          float(N_slits) ** 2)
    I_grating /= float(N_slits) ** 2
    # Principal maxima orders
    m_max = int(d / lam)
    orders = []
    for m in range(-m_max, m_max + 1):
        sin_t = m * lam / d
        if abs(sin_t) <= 1:
            orders.append((m, math.degrees(math.asin(sin_t))))
    return {"theta_deg": np.degrees(theta), "I": I_grating,
            "orders": orders, "N_slits": N_slits,
            "d_um": d_um, "lambda_nm": lambda_nm}


def airy_disk(D_mm: float = 2.0, lambda_nm: float = 550.0,
              theta_max_arcsec: float = 60.0, n_pts: int = 600) -> Dict[str, Any]:
    """Airy diffraction pattern from circular aperture; J_1 via series."""
    lam = lambda_nm * 1e-9
    D = D_mm * 1e-3
    theta_arcsec = np.linspace(-theta_max_arcsec, theta_max_arcsec, n_pts)
    theta_rad = theta_arcsec * (math.pi / (180 * 3600))
    x = np.pi * D * np.sin(theta_rad) / lam
    # Use scipy-free Bessel J1 via series (safe for x < 30)
    J1 = _bessel_j1(x)
    I = np.where(np.abs(x) > 1e-6, (2.0 * J1 / x) ** 2, 1.0)
    # Rayleigh resolution criterion
    rayleigh_arcsec = 1.22 * lam / D * (180 * 3600 / math.pi)
    return {"theta_arcsec": theta_arcsec, "I": I,
            "rayleigh_arcsec": rayleigh_arcsec,
            "D_mm": D_mm, "lambda_nm": lambda_nm}


def _bessel_j1(x: np.ndarray, n_terms: int = 30) -> np.ndarray:
    """Bessel function of the first kind, order 1, via Maclaurin series."""
    out = np.zeros_like(x, dtype=float)
    half = 0.5 * x
    for k in range(n_terms):
        # term = (-1)^k / (k! (k+1)!) (x/2)^(2k+1)
        sign = (-1.0) ** k
        denom = math.factorial(k) * math.factorial(k + 1)
        out += sign * (half ** (2 * k + 1)) / denom
    return out


# =============================================================================
# 4.  PHOTONIC CRYSTAL  (1D Kronig-Penney transfer matrix)
# =============================================================================
def photonic_crystal_1d(n1: float = 1.45, n2: float = 2.30,
                         d1_nm: float = 95.0, d2_nm: float = 60.0,
                         n_periods: int = 12,
                         lambda_min_nm: float = 400.0,
                         lambda_max_nm: float = 800.0,
                         n_lambda: int = 500) -> Dict[str, Any]:
    """1D quarter-wave stack reflectivity via 2x2 transfer matrix."""
    lam = np.linspace(lambda_min_nm, lambda_max_nm, n_lambda) * 1e-9
    d1 = d1_nm * 1e-9; d2 = d2_nm * 1e-9
    R = np.zeros(n_lambda)
    for i, l in enumerate(lam):
        k0 = 2 * np.pi / l
        delta1 = n1 * k0 * d1
        delta2 = n2 * k0 * d2
        # Transfer matrix per layer (parallel polarization, normal incidence)
        M1 = np.array([[math.cos(delta1), 1j * math.sin(delta1) / n1],
                       [1j * n1 * math.sin(delta1), math.cos(delta1)]], dtype=complex)
        M2 = np.array([[math.cos(delta2), 1j * math.sin(delta2) / n2],
                       [1j * n2 * math.sin(delta2), math.cos(delta2)]], dtype=complex)
        M = np.eye(2, dtype=complex)
        unit = M2 @ M1
        for _ in range(n_periods):
            M = unit @ M
        # Reflection coefficient (substrate n_s = 1, ambient n_0 = 1)
        n0, ns = 1.0, 1.0
        m11, m12, m21, m22 = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
        r = ((n0 * m11 + n0 * ns * m12 - m21 - ns * m22) /
             (n0 * m11 + n0 * ns * m12 + m21 + ns * m22))
        R[i] = float(np.abs(r) ** 2)
    return {"lambda_nm": lam * 1e9, "R": R,
            "n1": n1, "n2": n2, "d1_nm": d1_nm, "d2_nm": d2_nm,
            "n_periods": n_periods}


# =============================================================================
# 5.  OPTICAL FIBER (step index, V-number)
# =============================================================================
def optical_fiber(n_core: float = 1.466, n_clad: float = 1.460,
                  a_um: float = 4.1, lambda_nm: float = 1310.0) -> Dict[str, Any]:
    """Compute NA, V-number, mode count."""
    lam = lambda_nm * 1e-9
    a = a_um * 1e-6
    NA = math.sqrt(max(n_core ** 2 - n_clad ** 2, 0.0))
    V = (2 * math.pi * a / lam) * NA
    single_mode_cutoff = 2.405
    n_modes = max(1, int(V ** 2 / 2)) if V > single_mode_cutoff else 1
    # Acceptance angle
    theta_acc = math.asin(NA) if NA <= 1 else math.pi / 2
    # Sweep V vs wavelength
    lam_sweep = np.linspace(800, 1700, 200) * 1e-9
    V_sweep = (2 * math.pi * a / lam_sweep) * NA
    return {"NA": NA, "V": V, "n_modes": n_modes,
            "single_mode": V <= single_mode_cutoff,
            "theta_acc_deg": math.degrees(theta_acc),
            "lam_sweep_nm": lam_sweep * 1e9, "V_sweep": V_sweep,
            "single_mode_cutoff": single_mode_cutoff,
            "n_core": n_core, "n_clad": n_clad,
            "a_um": a_um, "lambda_nm": lambda_nm}


# =============================================================================
# 6.  JONES POLARIZATION CALCULUS
# =============================================================================
def jones_polarization(input_kind: str = "linear_x", angle_deg: float = 0.0,
                        elements: Optional[List[Tuple[str, float]]] = None) -> Dict[str, Any]:
    """
    Jones calculus: input -> chain of optical elements -> output Stokes.
    elements is a list like [("polarizer", 45), ("qwp", 0), ...]
    """
    if elements is None:
        elements = [("qwp", 0.0)]
    # Initial Jones vector
    if input_kind == "linear_x":
        E = np.array([1.0, 0.0], dtype=complex)
    elif input_kind == "linear_y":
        E = np.array([0.0, 1.0], dtype=complex)
    elif input_kind == "rcp":
        E = (1 / math.sqrt(2)) * np.array([1.0, -1j], dtype=complex)
    elif input_kind == "lcp":
        E = (1 / math.sqrt(2)) * np.array([1.0, 1j], dtype=complex)
    else:
        E = np.array([1.0, 0.0], dtype=complex)
    # Rotate input by angle_deg
    a = math.radians(angle_deg)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    E = R @ E
    # Apply elements
    history = [E.copy()]
    for kind, ang in elements:
        ang_rad = math.radians(ang)
        c, s = math.cos(ang_rad), math.sin(ang_rad)
        Rmat = np.array([[c, -s], [s, c]])
        Rmat_inv = np.array([[c, s], [-s, c]])
        if kind == "polarizer":
            J = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
        elif kind == "qwp":
            # Quarter-wave plate, fast axis along x (canonical form):
            # J = diag(1, e^{i pi/2}) = diag(1, i). With ang=45° this converts
            # linear_x to circular polarization (S3 = -1, LCP).
            J = np.array([[1.0, 0.0], [0.0, 1j]], dtype=complex)
        elif kind == "hwp":
            J = np.array([[1, 0], [0, -1]], dtype=complex)
        else:
            J = np.eye(2, dtype=complex)
        # Rotate frame
        J_rot = Rmat @ J @ Rmat_inv
        E = J_rot @ E
        history.append(E.copy())
    # Final Stokes parameters
    Ex, Ey = E[0], E[1]
    S0 = float(np.abs(Ex) ** 2 + np.abs(Ey) ** 2)
    S1 = float(np.abs(Ex) ** 2 - np.abs(Ey) ** 2)
    S2 = float(2 * np.real(Ex * np.conj(Ey)))
    S3 = float(-2 * np.imag(Ex * np.conj(Ey)))
    # Polarization ellipse
    t = np.linspace(0, 2 * np.pi, 200)
    ex_t = np.real(Ex * np.exp(1j * t))
    ey_t = np.real(Ey * np.exp(1j * t))
    return {"E_out": E, "history": history,
            "S0": S0, "S1": S1, "S2": S2, "S3": S3,
            "DOP": math.sqrt(S1 * S1 + S2 * S2 + S3 * S3) / max(S0, 1e-12),
            "ellipse_x": ex_t, "ellipse_y": ey_t}


# =============================================================================
# 7.  GAUSSIAN BEAM
# =============================================================================
def gaussian_beam(w0_um: float = 50.0, lambda_nm: float = 633.0,
                   z_max_mm: float = 50.0, n_z: int = 200,
                   n_r: int = 100) -> Dict[str, Any]:
    """Gaussian beam waist evolution + intensity field."""
    lam = lambda_nm * 1e-9
    w0 = w0_um * 1e-6
    z_R = math.pi * w0 ** 2 / lam
    z = np.linspace(-z_max_mm * 1e-3, z_max_mm * 1e-3, n_z)
    w_z = w0 * np.sqrt(1.0 + (z / z_R) ** 2)
    # Gouy phase
    psi = np.arctan(z / z_R)
    # 2D intensity I(r, z)
    r = np.linspace(-w0 * 6, w0 * 6, n_r)
    R, Z = np.meshgrid(r, z, indexing="xy")
    W = w0 * np.sqrt(1.0 + (Z / z_R) ** 2)
    I = (w0 / W) ** 2 * np.exp(-2.0 * R * R / (W * W))
    return {"z_mm": z * 1000, "w_z_um": w_z * 1e6,
            "psi_gouy": psi, "z_R_mm": z_R * 1000,
            "R": R, "Z": Z, "I": I,
            "w0_um": w0_um, "lambda_nm": lambda_nm}


# =============================================================================
# 8.  HOLOGRAPHY (off-axis interference)
# =============================================================================
def hologram(N: int = 256, k_carrier: float = 12.0,
             obj_freq: float = 0.05) -> Dict[str, Any]:
    """Off-axis hologram: object beam + tilted reference beam."""
    x = np.linspace(-1, 1, N)
    y = np.linspace(-1, 1, N)
    X, Y = np.meshgrid(x, y, indexing="xy")
    # Object: synthetic complex object (radial chirp)
    E_obj = np.exp(1j * 2 * np.pi * obj_freq * (X * X + Y * Y) * 30) \
            * np.exp(-(X * X + Y * Y) / 0.3)
    # Reference: tilted plane wave
    E_ref = np.exp(1j * 2 * np.pi * k_carrier * X)
    # Hologram intensity
    H_amp = E_obj + E_ref
    H = np.abs(H_amp) ** 2
    # Reconstruct via FFT (off-axis -> 3 spectral peaks)
    spec = np.fft.fftshift(np.fft.fft2(H))
    spec_log = np.log10(np.abs(spec) + 1)
    # Reconstruction: extract +1 order, IFFT
    cy, cx = N // 2, N // 2
    shift = int(k_carrier * N / 2)
    mask = np.zeros_like(spec)
    rad = N // 8
    yi, xi = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    target_y, target_x = cy, cx + shift
    mask[(yi - target_y) ** 2 + (xi - target_x) ** 2 < rad ** 2] = 1.0
    spec_filt = spec * mask
    recon = np.fft.ifft2(np.fft.ifftshift(spec_filt))
    return {"H": H, "spec_log": spec_log, "recon_amp": np.abs(recon),
            "k_carrier": k_carrier, "N": N}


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
def render_optics_photonics_lab_tab() -> None:
    st.markdown(
        f"<div style='padding:10px 14px;border:1px solid rgba(94,224,255,0.25);"
        f"border-radius:6px;background:rgba(13,17,24,0.6);font-family:{PAL_MONO};"
        f"color:{PAL_TEXT};font-size:12px;margin-bottom:12px;'>"
        f"<b style='color:{PAL_CYAN};'>Pi2 Optics & Photonics Lab</b>  "
        f"<span style='color:{PAL_TEXT_MID};'>"
        f"FDTD Maxwell - Fresnel - diffraction grating + Airy - "
        f"photonic crystal - optical fiber - Jones polarization - "
        f"Gaussian beam - holography"
        f"</span></div>",
        unsafe_allow_html=True,
    )
    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        n2_fres = st.select_slider("Fresnel n2 (air n1=1)",
                                    options=[1.0, 1.33, 1.45, 1.5, 1.7, 2.4],
                                    value=1.5, key="opl_n2")
        slits = st.select_slider("Grating # slits",
                                  options=[2, 3, 4, 6, 10, 20],
                                  value=6, key="opl_N")
    with c2:
        lam_nm = st.select_slider("Wavelength (nm)",
                                   options=[400, 532, 633, 700, 800, 1310, 1550],
                                   value=633, key="opl_lam")
        n_periods = st.select_slider("PC periods",
                                      options=[4, 8, 12, 16, 20, 30],
                                      value=12, key="opl_per")
    with c3:
        fiber_a = st.select_slider("Fiber core radius (μm)",
                                    options=[2.0, 4.1, 6.0, 25.0, 50.0],
                                    value=4.1, key="opl_a")
        beam_w0 = st.select_slider("Beam waist w0 (μm)",
                                    options=[10.0, 50.0, 100.0, 200.0, 500.0],
                                    value=50.0, key="opl_w")

    if not st.button("Run optics analysis", key="opl_run", type="primary"):
        st.info("Pick parameters, then click **Run optics analysis**.")
        return

    with st.spinner("FDTD 1D Maxwell propagation..."):
        fdtd = fdtd_1d()
    with st.spinner(f"Fresnel n2={n2_fres}..."):
        fres = fresnel(n2=float(n2_fres))
    with st.spinner(f"Diffraction grating N={slits}..."):
        grat = diffraction_grating(N_slits=int(slits), lambda_nm=float(lam_nm))
    with st.spinner("Airy disk pattern..."):
        airy = airy_disk(lambda_nm=float(lam_nm))
    with st.spinner(f"Photonic crystal {n_periods} periods..."):
        pc = photonic_crystal_1d(n_periods=int(n_periods))
    with st.spinner(f"Optical fiber a={fiber_a}μm..."):
        fib = optical_fiber(a_um=float(fiber_a), lambda_nm=float(lam_nm))
    with st.spinner("Jones polarization (linear → QWP → polarizer)..."):
        jones = jones_polarization(input_kind="linear_x", angle_deg=0.0,
                                    elements=[("qwp", 45.0), ("polarizer", 0.0)])
    with st.spinner(f"Gaussian beam w0={beam_w0}μm..."):
        beam = gaussian_beam(w0_um=float(beam_w0), lambda_nm=float(lam_nm))
    with st.spinner("Holography off-axis..."):
        holo = hologram()

    # KPI
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Brewster", f"{fres['brewster_deg']:.1f}°",
              delta=f"n2={n2_fres}")
    k2.metric("Critical (TIR)",
              f"{fres['critical_deg']:.1f}°" if not math.isnan(fres['critical_deg']) else "n/a")
    k3.metric("Diffraction orders", f"{len(grat['orders'])}")
    k4.metric("Airy resolution", f"{airy['rayleigh_arcsec']:.2f}″")
    k5.metric("Fiber V-number", f"{fib['V']:.2f}",
              delta=f"{'SM' if fib['single_mode'] else f'MM ({fib['n_modes']} modes)'}")
    k6.metric("Rayleigh range z_R", f"{beam['z_R_mm']:.1f} mm")

    # (a) FDTD
    _section("(a)", "Maxwell FDTD 1D — Yee scheme with absorbing BC + dielectric slab", PAL_CYAN)
    fig_a = make_subplots(rows=1, cols=1)
    cmap = ["#5ee0ff", "#74a8ff", "#aa55ff", "#ff6f6f", "#ffb86b", "#4ade80"]
    snap_keys = sorted([k for k in fdtd["snapshots"].keys() if isinstance(k, int)])
    for i, k in enumerate(snap_keys):
        fig_a.add_trace(go.Scatter(
            x=np.arange(len(fdtd["snapshots"][k])),
            y=fdtd["snapshots"][k],
            mode="lines", line=dict(color=cmap[i % len(cmap)], width=1.5),
            name=f"step {k}",
        ))
    # Mark slab
    fig_a.add_vrect(x0=fdtd["slab_start"], x1=fdtd["slab_end"],
                    fillcolor="rgba(255,184,107,0.18)",
                    line=dict(width=0), annotation_text="slab ε_r=4",
                    annotation_font=dict(color=PAL_GOLD, family=PAL_MONO, size=11))
    fig_a.update_xaxes(title_text="position x", gridcolor=PAL_LINE)
    fig_a.update_yaxes(title_text="E_y", gridcolor=PAL_LINE)
    fig_a.update_layout(**_layout(
        "∂E/∂t = -1/ε ∂H/∂x   ∂H/∂t = -1/μ ∂E/∂x   CFL=0.5",
        height=440))
    st.plotly_chart(fig_a, width='stretch', key="opl_a")

    # (b) Fresnel
    _section("(b)", f"Fresnel R/T vs angle (n1={fres['n1']}, n2={fres['n2']})", PAL_GOLD)
    fig_b = go.Figure()
    fig_b.add_trace(go.Scatter(x=fres["theta_deg"], y=fres["R_s"], mode="lines",
        line=dict(color=PAL_CYAN, width=2), name="R_s (perpendicular)"))
    fig_b.add_trace(go.Scatter(x=fres["theta_deg"], y=fres["R_p"], mode="lines",
        line=dict(color=PAL_GOLD, width=2), name="R_p (parallel)"))
    fig_b.add_trace(go.Scatter(x=fres["theta_deg"], y=fres["T_s"], mode="lines",
        line=dict(color=PAL_BLUE, width=1.5, dash="dot"), name="T_s"))
    fig_b.add_trace(go.Scatter(x=fres["theta_deg"], y=fres["T_p"], mode="lines",
        line=dict(color=PAL_RED, width=1.5, dash="dot"), name="T_p"))
    fig_b.add_vline(x=fres["brewster_deg"], line_dash="dash", line_color=PAL_PURPLE,
                    annotation_text=f"θ_B={fres['brewster_deg']:.1f}° (R_p=0)",
                    annotation_font=dict(color=PAL_PURPLE, family=PAL_MONO, size=10))
    if not math.isnan(fres["critical_deg"]):
        fig_b.add_vline(x=fres["critical_deg"], line_dash="dot", line_color=PAL_RED,
                        annotation_text=f"θ_c={fres['critical_deg']:.1f}° (TIR)",
                        annotation_font=dict(color=PAL_RED, family=PAL_MONO, size=10))
    fig_b.update_xaxes(title_text="angle of incidence (deg)", gridcolor=PAL_LINE)
    fig_b.update_yaxes(title_text="R, T", gridcolor=PAL_LINE, range=[0, 1.05])
    fig_b.update_layout(**_layout(
        f"r_s = (n1 cos θ1 - n2 cos θ2)/(n1 cos θ1 + n2 cos θ2)",
        height=440))
    st.plotly_chart(fig_b, width='stretch', key="opl_b")

    # (c) Diffraction grating + Airy
    _section("(c)", f"N-slit diffraction grating (N={slits}) + Airy disk", PAL_PURPLE)
    fig_c = make_subplots(rows=1, cols=2,
        subplot_titles=(f"N-slit pattern (d={grat['d_um']}μm)",
                        f"Airy disk D={airy['D_mm']}mm — Rayleigh {airy['rayleigh_arcsec']:.2f}″"))
    fig_c.add_trace(go.Scatter(x=grat["theta_deg"], y=grat["I"], mode="lines",
        line=dict(color=PAL_PURPLE, width=2), showlegend=False), row=1, col=1)
    for m, ang in grat["orders"]:
        fig_c.add_vline(x=float(ang), line_dash="dot",
                        line_color=PAL_GOLD if m != 0 else PAL_RED,
                        opacity=0.5, row=1, col=1)
    fig_c.update_xaxes(title_text="angle (deg)", row=1, col=1, gridcolor=PAL_LINE)
    fig_c.update_yaxes(title_text="I (norm)", row=1, col=1, gridcolor=PAL_LINE)
    fig_c.add_trace(go.Scatter(x=airy["theta_arcsec"], y=airy["I"], mode="lines",
        line=dict(color=PAL_CYAN, width=2), showlegend=False), row=1, col=2)
    fig_c.add_vline(x=airy["rayleigh_arcsec"], line_dash="dash", line_color=PAL_GOLD,
                    annotation_text="±Rayleigh",
                    annotation_font=dict(color=PAL_GOLD, family=PAL_MONO, size=10),
                    row=1, col=2)
    fig_c.add_vline(x=-airy["rayleigh_arcsec"], line_dash="dash", line_color=PAL_GOLD,
                    row=1, col=2)
    fig_c.update_xaxes(title_text="angle (arcsec)", row=1, col=2, gridcolor=PAL_LINE)
    fig_c.update_yaxes(title_text="I (norm)", type="log", row=1, col=2, gridcolor=PAL_LINE)
    fig_c.update_layout(**_layout(
        "sin θ_m = m λ / d   ·   Airy I(x) = (2 J_1(x)/x)²",
        height=440))
    st.plotly_chart(fig_c, width='stretch', key="opl_c")

    # (d) Photonic crystal
    _section("(d)", f"Photonic crystal: {n_periods}-period DBR reflectivity (n1={pc['n1']}, n2={pc['n2']})", PAL_GREEN)
    fig_d = go.Figure()
    fig_d.add_trace(go.Scatter(
        x=pc["lambda_nm"], y=pc["R"], mode="lines",
        line=dict(color=PAL_GREEN, width=2),
        fill="tozeroy", fillcolor="rgba(74,222,128,0.20)",
        showlegend=False,
    ))
    fig_d.add_hline(y=0.99, line_dash="dot", line_color=PAL_GOLD,
                    annotation_text="R=99% stop band",
                    annotation_font=dict(color=PAL_GOLD, family=PAL_MONO, size=10))
    fig_d.update_xaxes(title_text="wavelength λ (nm)", gridcolor=PAL_LINE)
    fig_d.update_yaxes(title_text="reflectivity R", gridcolor=PAL_LINE, range=[0, 1.05])
    fig_d.update_layout(**_layout(
        f"transfer matrix M = (M_2 M_1)^N   ·   d_1={pc['d1_nm']}nm  d_2={pc['d2_nm']}nm",
        height=440))
    st.plotly_chart(fig_d, width='stretch', key="opl_d")

    # (e) Optical fiber
    _section("(e)", f"Optical fiber V-parameter (NA={fib['NA']:.4f}, V={fib['V']:.2f})", PAL_BLUE)
    fig_e = go.Figure()
    fig_e.add_trace(go.Scatter(
        x=fib["lam_sweep_nm"], y=fib["V_sweep"], mode="lines",
        line=dict(color=PAL_BLUE, width=2),
        showlegend=False,
    ))
    fig_e.add_hline(y=fib["single_mode_cutoff"], line_dash="dash",
                    line_color=PAL_GOLD,
                    annotation_text=f"V_c={fib['single_mode_cutoff']} (SM cutoff)",
                    annotation_font=dict(color=PAL_GOLD, family=PAL_MONO, size=10))
    fig_e.add_vline(x=float(lam_nm), line_dash="dot", line_color=PAL_RED,
                    annotation_text=f"λ={lam_nm}nm",
                    annotation_font=dict(color=PAL_RED, family=PAL_MONO, size=10))
    fig_e.update_xaxes(title_text="wavelength (nm)", gridcolor=PAL_LINE)
    fig_e.update_yaxes(title_text="V-number", gridcolor=PAL_LINE)
    fig_e.update_layout(**_layout(
        f"V = (2π a / λ) NA   ·   single-mode iff V ≤ 2.405",
        height=420))
    st.plotly_chart(fig_e, width='stretch', key="opl_e")

    # (f) Jones polarization (3D Poincaré)
    _section("(f)", f"Jones polarization — DOP={jones['DOP']:.3f}, Stokes (S0,S1,S2,S3) = ({jones['S0']:.2f}, {jones['S1']:.2f}, {jones['S2']:.2f}, {jones['S3']:.2f})", PAL_RED)
    fig_f = make_subplots(rows=1, cols=2, column_widths=[0.5, 0.5],
        specs=[[{"type": "xy"}, {"type": "scene"}]],
        subplot_titles=("polarization ellipse", "Poincaré sphere"))
    fig_f.add_trace(go.Scatter(
        x=jones["ellipse_x"], y=jones["ellipse_y"], mode="lines",
        line=dict(color=PAL_RED, width=2), showlegend=False,
    ), row=1, col=1)
    fig_f.update_xaxes(title_text="E_x", row=1, col=1, gridcolor=PAL_LINE,
                       scaleanchor="y", scaleratio=1)
    fig_f.update_yaxes(title_text="E_y", row=1, col=1, gridcolor=PAL_LINE)
    # Poincaré sphere
    u, v = np.linspace(0, 2 * np.pi, 30), np.linspace(0, np.pi, 20)
    U, V = np.meshgrid(u, v, indexing="xy")
    Xs = np.cos(U) * np.sin(V)
    Ys = np.sin(U) * np.sin(V)
    Zs = np.cos(V)
    fig_f.add_trace(go.Surface(
        x=Xs, y=Ys, z=Zs, opacity=0.18, showscale=False,
        colorscale=[[0, "#1a3050"], [1, "#2c5080"]],
    ), row=1, col=2)
    # Plot Stokes point on unit sphere
    if jones["S0"] > 0:
        sx = jones["S1"] / jones["S0"]
        sy = jones["S2"] / jones["S0"]
        sz = jones["S3"] / jones["S0"]
        fig_f.add_trace(go.Scatter3d(
            x=[0, sx], y=[0, sy], z=[0, sz], mode="lines+markers",
            line=dict(color=PAL_GOLD, width=5),
            marker=dict(color=PAL_GOLD, size=8),
            showlegend=False,
        ), row=1, col=2)
    fig_f.update_scenes(_scene(), row=1, col=2)
    fig_f.update_layout(**_layout(
        "linear_x → QWP@45° → polarizer@0°",
        height=480))
    st.plotly_chart(fig_f, width='stretch', key="opl_f")

    # (g) Gaussian beam
    _section("(g)", f"Gaussian beam: w0={beam_w0}μm, z_R={beam['z_R_mm']:.2f} mm", PAL_CYAN)
    fig_g = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45],
        subplot_titles=("intensity I(r,z)", "waist evolution w(z)"))
    fig_g.add_trace(go.Heatmap(
        x=beam["Z"][0] * 1000, y=beam["R"][:, 0] * 1e6, z=beam["I"],
        colorscale="Inferno", colorbar=dict(title="I/I₀"),
    ), row=1, col=1)
    fig_g.update_xaxes(title_text="z (mm)", row=1, col=1, gridcolor=PAL_LINE)
    fig_g.update_yaxes(title_text="r (μm)", row=1, col=1, gridcolor=PAL_LINE)
    fig_g.add_trace(go.Scatter(
        x=beam["z_mm"], y=beam["w_z_um"], mode="lines",
        line=dict(color=PAL_CYAN, width=2), name="+w(z)",
    ), row=1, col=2)
    fig_g.add_trace(go.Scatter(
        x=beam["z_mm"], y=-beam["w_z_um"], mode="lines",
        line=dict(color=PAL_CYAN, width=2), showlegend=False,
    ), row=1, col=2)
    fig_g.add_vline(x=beam["z_R_mm"], line_dash="dash", line_color=PAL_GOLD,
                    annotation_text="z_R", row=1, col=2,
                    annotation_font=dict(color=PAL_GOLD, family=PAL_MONO, size=10))
    fig_g.add_vline(x=-beam["z_R_mm"], line_dash="dash", line_color=PAL_GOLD,
                    row=1, col=2)
    fig_g.update_xaxes(title_text="z (mm)", row=1, col=2, gridcolor=PAL_LINE)
    fig_g.update_yaxes(title_text="±w(z) (μm)", row=1, col=2, gridcolor=PAL_LINE)
    fig_g.update_layout(**_layout(
        "w(z) = w0 √(1 + (z/z_R)²)   ·   z_R = π w0²/λ",
        height=440))
    st.plotly_chart(fig_g, width='stretch', key="opl_g")

    # (h) Holography
    _section("(h)", f"Off-axis hologram + reconstruction (carrier k={holo['k_carrier']})", PAL_PURPLE)
    fig_h = make_subplots(rows=1, cols=3,
        subplot_titles=("hologram I(x,y)",
                        "spectrum log |F(H)|",
                        "reconstructed amplitude"))
    fig_h.add_trace(go.Heatmap(z=holo["H"], colorscale="Gray", showscale=False),
                    row=1, col=1)
    fig_h.add_trace(go.Heatmap(z=holo["spec_log"], colorscale="Plasma",
                               colorbar=dict(title="log|F|", x=0.66)),
                    row=1, col=2)
    fig_h.add_trace(go.Heatmap(z=holo["recon_amp"], colorscale="Inferno",
                               colorbar=dict(title="|recon|", x=1.02)),
                    row=1, col=3)
    for c in (1, 2, 3):
        fig_h.update_xaxes(visible=False, row=1, col=c)
        fig_h.update_yaxes(visible=False, row=1, col=c, scaleanchor=f"x{c}", scaleratio=1)
    fig_h.update_layout(**_layout(
        "I = |E_obj + E_ref|²;  reconstruct via FFT-mask of +1 carrier order",
        height=420))
    st.plotly_chart(fig_h, width='stretch', key="opl_h")

    # Footer
    st.markdown(
        f"<div style='padding:6px 10px;border-top:1px solid rgba(255,255,255,0.05);"
        f"margin-top:14px;font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:10px;'>"
        f"Pi2 Optics & Photonics Lab - pure NumPy - "
        f"n2={n2_fres} - N={slits} - λ={lam_nm}nm - PC periods={n_periods} - "
        f"fiber a={fiber_a}μm - beam w0={beam_w0}μm - "
        f"{_dt.datetime.now(_dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}"
        f"</div>",
        unsafe_allow_html=True,
    )
