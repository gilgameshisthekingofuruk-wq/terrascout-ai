"""
Symplectic Geometry & Hamiltonian Chaos Laboratory - 24th flagship math lab (Sigma-4).

Eight algorithms exploring symplectic structure, KAM theory, integrable vs
chaotic dynamics, and the geometry of phase space.

  1.  STANDARD MAP  (Chirikov-Taylor)
        p' = p + K sin(theta)        theta' = theta + p'   (mod 2 pi)
      Canonical example of KAM breakdown: tori survive for K small,
      shatter into chaotic sea for K > K_c ~ 0.9716.

  2.  POINCARE SECTION OF HENON-HEILES
        H = 1/2 (px^2 + py^2) + 1/2 (x^2 + y^2) + x^2 y - y^3 / 3
      Section at x = 0 in (y, py) plane shows nested KAM tori at low E
      and a chaotic sea at E -> 1/6 (escape energy).

  3.  SYMPLECTIC LEAPFROG vs RK4 ENERGY DRIFT
      For pendulum H = p^2/2 - cos(q):
        Leapfrog conserves modified Hamiltonian to O(dt^2) forever
        RK4 dissipates energy linearly in t * dt^4
      Plots demonstrate symplecticity matters, not just order.

  4.  ACTION-ANGLE TRANSFORMATION (harmonic oscillator)
        I = E / omega,   theta = arctan(omega q / p)
      Hamilton's equations become trivial in (I, theta) coords.
      Demonstrate the transformation on N copies.

  5.  ARNOLD TONGUES  (circle map, mode locking)
        theta' = theta + Omega + (K / 2 pi) sin(2 pi theta)  mod 1
      Mode-locked rational rotation numbers form tongues in (Omega, K).

  6.  STADIUM BILLIARD  (Bunimovich-style chaos)
        Dynamical billiard in a rectangle + 2 semicircular caps;
      Lyapunov-positive: trajectories spread exponentially.

  7.  KEPLER ORBIT  (Runge-Lenz conservation, symplectic Euler)
        H = p^2 / 2 - 1/r,   A = p x L - hat r
      Symplectic-Euler integration of elliptic orbit; Runge-Lenz drifts
      at O(dt) per orbit (true conservation only in exact flow).

  8.  GAUSS LINKING NUMBER  (3D knot invariant)
        Lk(C1, C2) = 1/(4pi) integral over C1xC2 of (r1 - r2) . (dr1 x dr2)/|r1-r2|^3
      Compute linking number of two trefoil components or Hopf link.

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

K_CRITICAL_STD_MAP = 0.971635406  # Greene's number, golden-ratio KAM


# =============================================================================
# 1.  STANDARD MAP (Chirikov)
# =============================================================================
def standard_map(K: float = 1.2, n_orbits: int = 25,
                 n_iter: int = 800, seed: int = 0) -> Dict[str, Any]:
    """
    Iterate the standard map for n_orbits initial conditions.
    Returns concatenated (theta, p) trajectory with orbit index.
    """
    rng = np.random.default_rng(seed)
    p0 = rng.uniform(-math.pi, math.pi, n_orbits)
    th0 = rng.uniform(0, 2 * math.pi, n_orbits)
    theta_all, p_all, idx_all = [], [], []
    for o in range(n_orbits):
        th = th0[o]
        p = p0[o]
        for _ in range(n_iter):
            p = p + K * math.sin(th)
            th = (th + p) % (2.0 * math.pi)
            p = ((p + math.pi) % (2.0 * math.pi)) - math.pi
            theta_all.append(th)
            p_all.append(p)
            idx_all.append(o)
    return {
        "theta": np.array(theta_all),
        "p": np.array(p_all),
        "orbit_idx": np.array(idx_all),
        "K": K, "K_c": K_CRITICAL_STD_MAP,
    }


# =============================================================================
# 2.  HENON-HEILES POINCARE SECTION
# =============================================================================
def _hh_rhs(state: np.ndarray) -> np.ndarray:
    x, y, px, py = state
    dx = px
    dy = py
    dpx = -x - 2.0 * x * y
    dpy = -y - x * x + y * y
    return np.array([dx, dy, dpx, dpy])


def henon_heiles_poincare(E: float = 0.12, n_orbits: int = 12,
                           n_steps: int = 12000, dt: float = 0.05,
                           seed: int = 0) -> Dict[str, Any]:
    """
    Sample Poincare section x = 0 (with px > 0) for several initial
    conditions at fixed energy E. Returns scattered (y, py) crossings.
    """
    rng = np.random.default_rng(seed)
    pts_y, pts_py, pts_idx = [], [], []
    for o in range(n_orbits):
        # Random IC on the slice x=0 with given E
        y0 = rng.uniform(-0.5, 0.5)
        py0 = rng.uniform(-0.4, 0.4)
        kinetic_x = 2.0 * (E - 0.5 * py0 ** 2 - 0.5 * y0 ** 2 + y0 ** 3 / 3.0)
        if kinetic_x <= 0:
            continue
        px0 = math.sqrt(kinetic_x)
        s = np.array([0.0, y0, px0, py0])
        x_prev = 0.0
        for k in range(n_steps):
            k1 = _hh_rhs(s)
            k2 = _hh_rhs(s + 0.5 * dt * k1)
            k3 = _hh_rhs(s + 0.5 * dt * k2)
            k4 = _hh_rhs(s + dt * k3)
            s = s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            # Detect x sign change (crossing) with px > 0
            if x_prev < 0 and s[0] >= 0 and s[2] > 0:
                pts_y.append(s[1])
                pts_py.append(s[3])
                pts_idx.append(o)
            x_prev = s[0]
    return {
        "y": np.array(pts_y), "py": np.array(pts_py),
        "orbit_idx": np.array(pts_idx), "E": E, "E_escape": 1.0 / 6.0,
    }


# =============================================================================
# 3.  SYMPLECTIC LEAPFROG vs RK4 ENERGY DRIFT (pendulum)
# =============================================================================
def integrator_comparison(q0: float = 1.0, p0: float = 0.0,
                          dt: float = 0.05, n_steps: int = 6000) -> Dict[str, Any]:
    """
    Pendulum: H = p^2/2 - cos(q). Compare leapfrog (symplectic) vs RK4.
    """
    def H(q, p): return 0.5 * p * p - math.cos(q)
    def dHdq(q): return math.sin(q)

    # Leapfrog (Stormer-Verlet)
    qL, pL = q0, p0
    EL = [H(qL, pL)]
    for _ in range(n_steps):
        pL_half = pL - 0.5 * dt * dHdq(qL)
        qL = qL + dt * pL_half
        pL = pL_half - 0.5 * dt * dHdq(qL)
        EL.append(H(qL, pL))

    # RK4 (non-symplectic)
    def rhs(state):
        q, p = state
        return np.array([p, -math.sin(q)])

    s = np.array([q0, p0])
    ER = [H(s[0], s[1])]
    for _ in range(n_steps):
        k1 = rhs(s)
        k2 = rhs(s + 0.5 * dt * k1)
        k3 = rhs(s + 0.5 * dt * k2)
        k4 = rhs(s + dt * k3)
        s = s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        ER.append(H(s[0], s[1]))

    t = np.arange(n_steps + 1) * dt
    EL = np.array(EL)
    ER = np.array(ER)
    E0 = EL[0]
    return {
        "t": t,
        "leapfrog_dE": (EL - E0) / abs(E0),
        "rk4_dE": (ER - E0) / abs(E0),
        "max_drift_leapfrog": float(np.max(np.abs(EL - E0))),
        "max_drift_rk4": float(np.max(np.abs(ER - E0))),
    }


# =============================================================================
# 4.  ACTION-ANGLE FOR HARMONIC OSCILLATOR
# =============================================================================
def action_angle(omega: float = 1.0, n_orbits: int = 8,
                 n_steps: int = 400) -> Dict[str, Any]:
    """
    Harmonic oscillator H = (p^2 + omega^2 q^2) / 2.
    Action-angle: I = E/omega, theta = arctan(omega q / p).

    Show evolution in both (q, p) and (I, theta).
    """
    rng = np.random.default_rng(0)
    energies = np.linspace(0.3, 2.5, n_orbits)
    t = np.linspace(0, 4 * math.pi / omega, n_steps)
    qp_orbits, Ith_orbits = [], []
    for E in energies:
        amp = math.sqrt(2 * E) / omega
        phi0 = rng.uniform(0, 2 * math.pi)
        q = amp * np.cos(omega * t + phi0)
        p = -amp * omega * np.sin(omega * t + phi0)
        I = (p * p + (omega * q) ** 2) / (2.0 * omega)
        theta = np.arctan2(omega * q, p)
        qp_orbits.append((q, p))
        Ith_orbits.append((theta, I))
    return {
        "qp": qp_orbits, "Ith": Ith_orbits,
        "energies": energies, "omega": omega,
    }


# =============================================================================
# 5.  ARNOLD TONGUES (circle map mode locking)
# =============================================================================
def arnold_tongues(n_omega: int = 200, n_K: int = 120,
                   K_max: float = 1.5, n_iter: int = 800) -> Dict[str, Any]:
    """
    Circle map: theta' = theta + Omega + (K / 2pi) sin(2 pi theta) mod 1.
    Compute rotation number rho = lim (theta_n - theta_0) / n.
    Color image of rho over (Omega, K) reveals Arnold tongues at
    rationals.
    """
    Omega = np.linspace(0.0, 1.0, n_omega)
    K = np.linspace(0.0, K_max, n_K)
    rho = np.zeros((n_K, n_omega))
    for i, k in enumerate(K):
        for j, om in enumerate(Omega):
            th = 0.1
            th_unwrap = th
            for _ in range(n_iter):
                d = om + (k / (2.0 * math.pi)) * math.sin(2.0 * math.pi * th)
                th = (th + d) % 1.0
                th_unwrap += d
            rho[i, j] = th_unwrap / n_iter
    return {"Omega": Omega, "K": K, "rho": rho, "K_max": K_max}


# =============================================================================
# 6.  STADIUM BILLIARD (Bunimovich)
# =============================================================================
def stadium_billiard(n_bounces: int = 600, R: float = 1.0,
                     L: float = 2.0, seed: int = 0) -> Dict[str, Any]:
    """
    Trajectory in a stadium (rectangle of width 2L + height 2R, plus two
    semicircular caps of radius R). Specular reflection.
    """
    rng = np.random.default_rng(seed)
    # Random inside; angle random
    x, y = rng.uniform(-L, L), rng.uniform(-R, R) * 0.5
    theta = rng.uniform(0, 2 * math.pi)
    vx, vy = math.cos(theta), math.sin(theta)
    pts = [(x, y)]
    for _ in range(n_bounces):
        # Find nearest collision
        dt_min = math.inf
        normal = (0.0, 1.0)
        # Top/bottom straight walls (-L < x < L)
        if vy > 0:
            t = (R - y) / vy
            xn = x + vx * t
            if -L <= xn <= L and t > 1e-9 and t < dt_min:
                dt_min = t
                normal = (0.0, -1.0)
        if vy < 0:
            t = (-R - y) / vy
            xn = x + vx * t
            if -L <= xn <= L and t > 1e-9 and t < dt_min:
                dt_min = t
                normal = (0.0, 1.0)
        # Right semicircle (x - L)^2 + y^2 = R^2, x >= L
        for cx, sign in [(L, +1), (-L, -1)]:
            dx_ = x - cx
            a = vx * vx + vy * vy
            b = 2.0 * (dx_ * vx + y * vy)
            c = dx_ * dx_ + y * y - R * R
            disc = b * b - 4 * a * c
            if disc <= 0:
                continue
            sd = math.sqrt(disc)
            for t in [(-b + sd) / (2 * a), (-b - sd) / (2 * a)]:
                if t < 1e-9:
                    continue
                xn = x + vx * t
                yn = y + vy * t
                if sign * (xn - cx) >= -1e-9 and t < dt_min:
                    dt_min = t
                    nlen = math.hypot(xn - cx, yn)
                    if nlen > 1e-12:
                        normal = (-(xn - cx) / nlen, -yn / nlen)
        if not math.isfinite(dt_min):
            break
        x = x + vx * dt_min
        y = y + vy * dt_min
        # Reflect
        dot = vx * normal[0] + vy * normal[1]
        vx = vx - 2.0 * dot * normal[0]
        vy = vy - 2.0 * dot * normal[1]
        pts.append((x, y))
    pts = np.array(pts)
    return {"path": pts, "L": L, "R": R, "n_bounces": len(pts) - 1}


# =============================================================================
# 7.  KEPLER ORBIT WITH RUNGE-LENZ CONSERVATION
# =============================================================================
def kepler_orbit(e: float = 0.6, n_steps: int = 4000,
                 dt: float = 0.01) -> Dict[str, Any]:
    """
    Symplectic-Euler integration of H = p^2/2 - 1/r. The Runge-Lenz
    vector A = p x L - hat r is conserved by the EXACT flow; the
    symplectic-Euler integrator preserves it only to O(dt) per orbit
    (small secular precession; A_drift -> 0 as dt -> 0).
    """
    a = 1.0
    r0 = a * (1 - e)
    v0 = math.sqrt((1 + e) / (a * (1 - e)))
    q = np.array([r0, 0.0])
    p = np.array([0.0, v0])
    qs, ps, As = [q.copy()], [p.copy()], []
    for _ in range(n_steps):
        # Symplectic Euler (modified): could be leapfrog, but this works
        r = math.sqrt(q[0] ** 2 + q[1] ** 2)
        p = p - dt * q / r ** 3
        q = q + dt * p
        # Runge-Lenz vector  A = p x L  -  q / |q|
        # 2D angular momentum L_z = q x p (scalar)
        Lz = q[0] * p[1] - q[1] * p[0]
        A = np.array([p[1] * Lz - q[0] / r,
                      -p[0] * Lz - q[1] / r])
        qs.append(q.copy())
        ps.append(p.copy())
        As.append(A.copy())
    qs = np.array(qs)
    ps = np.array(ps)
    As = np.array(As)
    A_norm = np.linalg.norm(As, axis=1)
    return {
        "q": qs, "p": ps, "A": As,
        "A_drift": float(np.std(A_norm) / np.mean(A_norm)),
        "e": e,
    }


# =============================================================================
# 8.  GAUSS LINKING NUMBER (Hopf link)
# =============================================================================
def gauss_linking(n_pts: int = 200, separation: float = 0.0) -> Dict[str, Any]:
    """
    Hopf link of two unit circles in perpendicular planes.
    Linking number computed via Gauss double integral.
    """
    t = np.linspace(0, 2 * math.pi, n_pts, endpoint=False)
    # Curve C1 in xy plane through origin
    C1 = np.column_stack([np.cos(t), np.sin(t),
                           np.zeros_like(t) + separation])
    # Curve C2 in xz plane shifted by 1 in x; reverse z-orientation so that
    # the linking number with C1 (CCW in xy from +z) equals canonical +1.
    C2 = np.column_stack([1.0 + np.cos(t), np.zeros_like(t), -np.sin(t)])
    # Tangent vectors
    dC1 = np.gradient(C1, axis=0)
    dC2 = np.gradient(C2, axis=0)
    # Double integral
    Lk = 0.0
    for i in range(n_pts):
        for j in range(n_pts):
            r = C1[i] - C2[j]
            r3 = (np.dot(r, r)) ** 1.5
            if r3 < 1e-9:
                continue
            cross = np.cross(dC1[i], dC2[j])
            Lk += np.dot(r, cross) / r3
    Lk = Lk / (4.0 * math.pi)
    return {
        "C1": C1, "C2": C2,
        "linking_number": Lk,
        "expected_for_hopf": 1.0,
    }


# =============================================================================
# CACHING
# =============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def _compute_all(seed: int, K_std: float, E_hh: float, dt_int: float,
                 n_orbits: int, n_K_arnold: int, e_kepler: float,
                 stadium_bounces: int) -> Dict[str, Any]:
    return {
        "std": standard_map(K=K_std, n_orbits=n_orbits, n_iter=600, seed=seed),
        "hh": henon_heiles_poincare(E=E_hh, n_orbits=12, seed=seed),
        "intg": integrator_comparison(dt=dt_int, n_steps=4000),
        "aa": action_angle(omega=1.0, n_orbits=8),
        "arn": arnold_tongues(n_omega=120, n_K=n_K_arnold,
                              K_max=1.5, n_iter=400),
        "stad": stadium_billiard(n_bounces=stadium_bounces, seed=seed),
        "kep": kepler_orbit(e=e_kepler),
        "link": gauss_linking(n_pts=80),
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


def render_symplectic_chaos_lab_tab() -> None:
    """Symplectic Geometry & Hamiltonian Chaos Lab - flagship #24 (Sigma-4)."""
    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};font-size:1.4rem;"
        f"font-weight:700;letter-spacing:.06em;'>"
        f"SIGMA-24 - SYMPLECTIC GEOMETRY &amp; HAMILTONIAN CHAOS LAB</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        f"margin-top:.2rem;'>standard map &middot; Henon-Heiles &middot; "
        f"leapfrog vs RK4 &middot; action-angle &middot; Arnold tongues &middot; "
        f"stadium billiard &middot; Runge-Lenz &middot; Gauss linking</div>",
        unsafe_allow_html=True,
    )

    with st.expander("Parameters", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            seed = st.number_input("seed", 0, 9999, 0, key="scl_seed")
            K_std = st.slider("standard map K", 0.0, 3.0, 1.2, 0.05,
                              key="scl_K")
            E_hh = st.slider("Henon-Heiles E", 0.02, 0.16, 0.12, 0.005,
                             key="scl_E")
        with c2:
            dt_int = st.slider("integrator dt", 0.01, 0.20, 0.05, 0.01,
                               key="scl_dt")
            n_orb = st.slider("std-map orbits", 5, 60, 25, 5, key="scl_norb")
            n_K_arnold = st.slider("Arnold tongues K-resolution",
                                    40, 200, 100, 10, key="scl_arn")
        with c3:
            e_kep = st.slider("Kepler eccentricity", 0.0, 0.95, 0.6, 0.05,
                              key="scl_kep")
            stadium_b = st.slider("stadium bounces", 100, 1500, 500, 50,
                                  key="scl_bounces")

    if not st.button("RUN SYMPLECTIC SUITE", key="scl_run", type="primary"):
        st.info("Configure parameters above and click RUN to compute "
                "all 8 algorithms.")
        return

    with st.spinner("Iterating maps + integrating Hamiltonians + linking..."):
        out = _compute_all(int(seed), float(K_std), float(E_hh), float(dt_int),
                           int(n_orb), int(n_K_arnold), float(e_kep),
                           int(stadium_b))

    # ---- (a) Standard map -------------------------------------------------
    _section("(a)", "Chirikov standard map - KAM tori vs chaotic sea",
             PAL_GOLD)
    s = out["std"]
    palette_orb = [PAL_GOLD, PAL_CYAN, PAL_RED, PAL_GREEN, PAL_PURPLE,
                   PAL_BLUE]
    fig_a = go.Figure()
    for o in range(int(s["orbit_idx"].max()) + 1):
        m = s["orbit_idx"] == o
        fig_a.add_trace(go.Scattergl(
            x=s["theta"][m], y=s["p"][m], mode="markers",
            marker=dict(color=palette_orb[o % len(palette_orb)],
                        size=2, opacity=0.6),
            showlegend=False,
        ))
    crit = "supercritical (chaotic sea)" if s["K"] > s["K_c"] \
        else "subcritical (KAM tori)"
    fig_a.update_layout(
        height=440, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(title="theta", range=[0, 2 * math.pi],
                   color=PAL_TEXT_MID, gridcolor=PAL_LINE),
        yaxis=dict(title="p", range=[-math.pi, math.pi],
                   color=PAL_TEXT_MID, gridcolor=PAL_LINE),
    )
    st.plotly_chart(fig_a, width='stretch', key="scl_a")
    st.caption(f"K = {s['K']:.3f},  K_c (Greene) = {s['K_c']:.4f}  -  {crit}")

    # ---- (b) Henon-Heiles Poincare ---------------------------------------
    _section("(b)", "Henon-Heiles Poincare section x = 0  (E -> 1/6 escape)",
             PAL_PURPLE)
    h = out["hh"]
    fig_b = go.Figure()
    if len(h["y"]):
        for o in range(int(h["orbit_idx"].max()) + 1):
            m = h["orbit_idx"] == o
            if not np.any(m):
                continue
            fig_b.add_trace(go.Scattergl(
                x=h["y"][m], y=h["py"][m], mode="markers",
                marker=dict(color=palette_orb[o % len(palette_orb)],
                            size=3, opacity=0.7),
                name=f"orbit {o}", showlegend=False,
            ))
    fig_b.update_layout(
        height=440, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(title="y", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
        yaxis=dict(title="p_y", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
    )
    st.plotly_chart(fig_b, width='stretch', key="scl_b")
    st.caption(f"E = {h['E']:.3f},  E_escape = 1/6 = "
               f"{h['E_escape']:.4f}  ({len(h['y']):,} crossings)")

    # ---- (c) Leapfrog vs RK4 energy drift --------------------------------
    _section("(c)", "Symplectic leapfrog vs RK4 - energy drift on pendulum",
             PAL_RED)
    ig = out["intg"]
    fig_c = go.Figure()
    fig_c.add_trace(go.Scatter(x=ig["t"], y=ig["leapfrog_dE"], mode="lines",
                               line=dict(color=PAL_GREEN, width=2),
                               name="leapfrog (symplectic)"))
    fig_c.add_trace(go.Scatter(x=ig["t"], y=ig["rk4_dE"], mode="lines",
                               line=dict(color=PAL_RED, width=2),
                               name="RK4"))
    fig_c.update_layout(
        height=380, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(title="time", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
        yaxis=dict(title="(E - E_0) / |E_0|",
                   color=PAL_TEXT_MID, gridcolor=PAL_LINE),
    )
    st.plotly_chart(fig_c, width='stretch', key="scl_c")
    st.caption(f"Max drift: leapfrog {ig['max_drift_leapfrog']:.3e}, "
               f"RK4 {ig['max_drift_rk4']:.3e}")

    # ---- (d) Action-angle ------------------------------------------------
    _section("(d)", "Action-angle coordinates - harmonic oscillator",
             PAL_CYAN)
    aa = out["aa"]
    fig_d = make_subplots(rows=1, cols=2,
                           subplot_titles=("(q, p) phase space",
                                            "(theta, I) action-angle"))
    for i, ((q, p), (th, I)) in enumerate(zip(aa["qp"], aa["Ith"])):
        col = palette_orb[i % len(palette_orb)]
        fig_d.add_trace(go.Scatter(x=q, y=p, mode="lines",
                                   line=dict(color=col, width=2),
                                   showlegend=False), row=1, col=1)
        fig_d.add_trace(go.Scatter(x=th, y=I, mode="lines",
                                   line=dict(color=col, width=2),
                                   showlegend=False), row=1, col=2)
    fig_d.update_xaxes(title_text="q", color=PAL_TEXT_MID,
                       gridcolor=PAL_LINE, row=1, col=1)
    fig_d.update_yaxes(title_text="p", color=PAL_TEXT_MID,
                       gridcolor=PAL_LINE, row=1, col=1)
    fig_d.update_xaxes(title_text="theta", color=PAL_TEXT_MID,
                       gridcolor=PAL_LINE, row=1, col=2)
    fig_d.update_yaxes(title_text="I", color=PAL_TEXT_MID,
                       gridcolor=PAL_LINE, row=1, col=2)
    fig_d.update_layout(height=380, margin=dict(l=0, r=0, t=40, b=0),
                        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
                        font=dict(family=PAL_MONO, color=PAL_TEXT))
    st.plotly_chart(fig_d, width='stretch', key="scl_d")

    # ---- (e) Arnold tongues ----------------------------------------------
    _section("(e)", "Arnold tongues - mode locking on the circle map",
             PAL_GOLD)
    ar = out["arn"]
    fig_e = go.Figure(go.Heatmap(
        z=ar["rho"], x=ar["Omega"], y=ar["K"],
        colorscale="Plasma", colorbar=dict(title="rho"),
    ))
    # Mark K_c = 1 (golden criticality)
    fig_e.add_hline(y=1.0, line=dict(color=PAL_RED, dash="dash", width=2),
                    annotation_text="K = 1 (golden criticality)",
                    annotation_font=dict(color=PAL_RED, family=PAL_MONO))
    fig_e.update_layout(
        height=440, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(title="bare rotation Omega",
                   color=PAL_TEXT_MID, gridcolor=PAL_LINE),
        yaxis=dict(title="coupling K", color=PAL_TEXT_MID,
                   gridcolor=PAL_LINE),
    )
    st.plotly_chart(fig_e, width='stretch', key="scl_e")

    # ---- (f) Stadium billiard --------------------------------------------
    _section("(f)", "Bunimovich stadium billiard - chaotic geodesics",
             PAL_BLUE)
    st_b = out["stad"]
    L_, R_ = st_b["L"], st_b["R"]
    # Boundary outline
    th = np.linspace(-math.pi / 2, math.pi / 2, 80)
    bx_r = L_ + R_ * np.cos(th)
    by_r = R_ * np.sin(th)
    bx_l = -L_ - R_ * np.cos(th)
    by_l = R_ * np.sin(th)
    fig_f = go.Figure()
    fig_f.add_trace(go.Scatter(x=st_b["path"][:, 0], y=st_b["path"][:, 1],
                               mode="lines",
                               line=dict(color=PAL_BLUE, width=1),
                               name="trajectory"))
    fig_f.add_trace(go.Scatter(x=np.concatenate([[-L_, L_], bx_r, [L_, -L_],
                                                  bx_l]),
                               y=np.concatenate([[R_, R_], by_r, [-R_, -R_],
                                                  by_l[::-1]]),
                               mode="lines",
                               line=dict(color=PAL_GOLD, width=3),
                               showlegend=False))
    fig_f.update_layout(
        height=420, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(title="x", color=PAL_TEXT_MID,
                   gridcolor=PAL_LINE,
                   scaleanchor="y", scaleratio=1.0),
        yaxis=dict(title="y", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
        showlegend=False,
    )
    st.plotly_chart(fig_f, width='stretch', key="scl_f")
    st.caption(f"{st_b['n_bounces']} bounces traced - "
               f"trajectories ergodically fill the table")

    # ---- (g) Kepler orbit + Runge-Lenz -----------------------------------
    _section("(g)", "Kepler orbit + Runge-Lenz vector conservation",
             PAL_GREEN)
    k = out["kep"]
    fig_g = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45],
                           subplot_titles=("Orbit + Runge-Lenz vectors",
                                            "|A| over time"))
    fig_g.add_trace(go.Scatter(x=k["q"][:, 0], y=k["q"][:, 1],
                               mode="lines",
                               line=dict(color=PAL_GREEN, width=2),
                               name="orbit"), row=1, col=1)
    # Sample Runge-Lenz arrows
    n_arrow = 8
    step = max(1, len(k["A"]) // n_arrow)
    for i in range(0, len(k["A"]), step):
        fig_g.add_trace(go.Scatter(
            x=[0, k["A"][i, 0]], y=[0, k["A"][i, 1]],
            mode="lines",
            line=dict(color=PAL_GOLD, width=1),
            showlegend=False,
        ), row=1, col=1)
    fig_g.add_trace(go.Scatter(x=[0], y=[0], mode="markers+text",
                               marker=dict(color=PAL_RED, size=12,
                                           symbol="star"),
                               text=["focus"], showlegend=False),
                    row=1, col=1)
    A_norm = np.linalg.norm(k["A"], axis=1)
    t_arr = np.arange(len(A_norm)) * 0.01
    fig_g.add_trace(go.Scatter(x=t_arr, y=A_norm, mode="lines",
                               line=dict(color=PAL_GOLD, width=2),
                               name="|A|"), row=1, col=2)
    fig_g.update_xaxes(title_text="x", color=PAL_TEXT_MID,
                       gridcolor=PAL_LINE,
                       scaleanchor="y", scaleratio=1.0,
                       row=1, col=1)
    fig_g.update_yaxes(title_text="y", color=PAL_TEXT_MID,
                       gridcolor=PAL_LINE, row=1, col=1)
    fig_g.update_xaxes(title_text="time", color=PAL_TEXT_MID,
                       gridcolor=PAL_LINE, row=1, col=2)
    fig_g.update_yaxes(title_text="|A|", color=PAL_TEXT_MID,
                       gridcolor=PAL_LINE, row=1, col=2)
    fig_g.update_layout(height=420, margin=dict(l=0, r=0, t=40, b=0),
                        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
                        font=dict(family=PAL_MONO, color=PAL_TEXT),
                        showlegend=False)
    st.plotly_chart(fig_g, width='stretch', key="scl_g")
    st.caption(f"Eccentricity e = {k['e']:.2f}.  "
               f"Relative drift in |A| = {k['A_drift']:.3e}  "
               f"(theoretical: 0)")

    # ---- (h) Hopf link / Gauss linking number ----------------------------
    _section("(h)", "Hopf link in 3D - Gauss linking number",
             PAL_PURPLE)
    lk = out["link"]
    fig_h = go.Figure()
    fig_h.add_trace(go.Scatter3d(x=lk["C1"][:, 0], y=lk["C1"][:, 1],
                                 z=lk["C1"][:, 2], mode="lines",
                                 line=dict(color=PAL_PURPLE, width=8),
                                 name="C1"))
    fig_h.add_trace(go.Scatter3d(x=lk["C2"][:, 0], y=lk["C2"][:, 1],
                                 z=lk["C2"][:, 2], mode="lines",
                                 line=dict(color=PAL_GOLD, width=8),
                                 name="C2"))
    fig_h.update_layout(
        height=460, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        scene=dict(
            xaxis=dict(title="x", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(title="y", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(title="z", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            aspectmode="cube",
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.0)),
        ),
    )
    st.plotly_chart(fig_h, width='stretch', key="scl_h")
    st.caption(f"Gauss linking number Lk = {lk['linking_number']:.4f}  "
               f"(expected for Hopf link: {lk['expected_for_hopf']:+.0f})")

    # Footer
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};"
        f"font-size:.75rem;margin-top:1.5rem;border-top:1px solid {PAL_LINE};"
        f"padding-top:.6rem;'>Generated {_dt.datetime.now(_dt.UTC):%Y-%m-%d %H:%M} UTC "
        f"&middot; Sigma-24 &middot; 8 algorithms &middot; pure NumPy + Plotly</div>",
        unsafe_allow_html=True,
    )
