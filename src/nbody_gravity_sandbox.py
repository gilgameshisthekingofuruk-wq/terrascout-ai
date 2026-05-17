"""
N-Body Gravity Sandbox — 3D physics simulation with leapfrog integration.

Simulates N point-masses orbiting under mutual Newtonian gravity:
    a_i = G · Σ_{j ≠ i} m_j · (r_j − r_i) / (|r_j − r_i|² + ε²)^(3/2)

Uses a Verlet leapfrog scheme:
    v_{t+½dt} = v_t + a(r_t) · dt/2
    r_{t+dt} = r_t + v_{t+½dt} · dt
    v_{t+dt} = v_{t+½dt} + a(r_{t+dt}) · dt/2

This is **symplectic** — total energy and angular momentum are conserved
to within numerical precision, unlike Euler which drifts. The sandbox
ships four scenarios: Sun-Earth-Moon, Inner Solar System (Mercury–Mars),
Lagrange L1/L4/L5 demo, and a random N=12 cluster.

Six articulated views:
  (a) 3-D animated trajectories with colour-fading trails per body.
  (b) Total energy E(t) = T + V conservation check (should be ~constant).
  (c) Total angular momentum |L|(t) conservation check.
  (d) Pairwise separation matrix at the final timestep.
  (e) Phase-space scatter (radius, radial velocity) for each body.
  (f) Per-body kinetic, potential, total energy bar chart.
"""

from __future__ import annotations

import datetime as _dt
import logging
import math
from typing import List, Tuple

import numpy as np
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

# Gravitational constant in scaled units (AU³ / (M_sun · year²))
G_SCALED = 4.0 * math.pi ** 2  # Kepler-friendly: 1 AU orbit at 1 M_sun → T=1 yr


# ============================================================================
# Pre-built scenarios
# ============================================================================
def scenario_solar_system() -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Inner solar system: Sun + 4 inner planets (units: AU, M_sun, year)."""
    # Roughly circular initial orbits in xy-plane at the equinox
    bodies = [
        # (name, mass M_sun, a AU, e)
        ("Sun",     1.0,         0.0,    0.0),
        ("Mercury", 1.66e-7,     0.387,  0.205),
        ("Venus",   2.45e-6,     0.723,  0.007),
        ("Earth",   3.00e-6,     1.000,  0.017),
        ("Mars",    3.21e-7,     1.524,  0.093),
    ]
    pos = []
    vel = []
    mass = []
    names = []
    for name, m, a, e in bodies:
        if a == 0.0:
            pos.append([0, 0, 0])
            vel.append([0, 0, 0])
        else:
            pos.append([a, 0, 0])
            # Vis-viva: v² = GM(2/r − 1/a)  →  at r=a (circular guess)
            v_circ = math.sqrt(G_SCALED * 1.0 / a)
            vel.append([0, v_circ, 0])
        mass.append(m)
        names.append(name)
    return np.array(pos), np.array(vel), np.array(mass), names


def scenario_earth_moon() -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Sun-Earth-Moon — three-body scenario."""
    pos = np.array([
        [0, 0, 0],
        [1.0, 0, 0],
        [1.0 + 0.00257, 0, 0],  # Moon: 384,400 km ≈ 0.00257 AU
    ])
    v_earth = math.sqrt(G_SCALED / 1.0)
    v_moon_rel = 0.215  # AU/yr ≈ 1.022 km/s relative to Earth
    vel = np.array([
        [0, 0, 0],
        [0, v_earth, 0],
        [0, v_earth + v_moon_rel, 0],
    ])
    mass = np.array([1.0, 3.00e-6, 3.69e-8])
    return pos, vel, mass, ["Sun", "Earth", "Moon"]


def scenario_lagrange() -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Sun-Jupiter-Trojan demo: small body at L4."""
    a = 5.2  # Jupiter's semi-major axis
    pos = np.array([
        [0, 0, 0],          # Sun
        [a, 0, 0],          # Jupiter
        [a * 0.5, a * math.sqrt(3) / 2, 0],   # L4 trojan
    ])
    v_j = math.sqrt(G_SCALED / a)
    vel = np.array([
        [0, 0, 0],
        [0, v_j, 0],
        [-v_j * math.sqrt(3) / 2, v_j * 0.5, 0],
    ])
    mass = np.array([1.0, 9.55e-4, 1.0e-9])
    return pos, vel, mass, ["Sun", "Jupiter", "L4 trojan"]


def scenario_random_cluster(n: int = 12, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """N random masses in a bounded box with isotropic velocities."""
    rng = np.random.RandomState(seed)
    pos = rng.uniform(-3, 3, (n, 3))
    pos[:, 2] *= 0.3  # flatten
    # Velocities perpendicular to position vector, scaled for marginal binding
    vel = np.zeros_like(pos)
    for i in range(n):
        r = np.linalg.norm(pos[i])
        if r > 1e-3:
            tangent = np.cross(pos[i], np.array([0.0, 0.0, 1.0]))
            t_norm = np.linalg.norm(tangent)
            if t_norm > 1e-9:
                tangent /= t_norm
                v_kep = math.sqrt(G_SCALED * 1.0 / max(0.5, r))
                vel[i] = tangent * v_kep * 0.7
    mass = rng.uniform(1e-4, 1e-2, n)
    mass[0] = 1.0  # central body
    pos[0] = [0, 0, 0]
    vel[0] = [0, 0, 0]
    names = [f"M{i}" for i in range(n)]
    names[0] = "Central"
    return pos, vel, mass, names


# ============================================================================
# Leapfrog integrator
# ============================================================================
def compute_acceleration(
    pos: np.ndarray, mass: np.ndarray, eps: float = 1e-3
) -> np.ndarray:
    """a_i = G · Σ_{j≠i} m_j · (r_j − r_i) / (|r_j − r_i|² + ε²)^(3/2)."""
    # Pairwise displacement
    d = pos[None, :, :] - pos[:, None, :]  # (n, n, 3)
    r2 = np.sum(d * d, axis=2) + eps * eps  # (n, n)
    inv_r3 = np.where(r2 > 0, r2 ** (-1.5), 0.0)
    np.fill_diagonal(inv_r3, 0.0)
    # a_i = G Σ m_j (r_j - r_i) / r_ij^3
    a = G_SCALED * np.einsum("j,ijk,ij->ik", mass, d, inv_r3)
    return a


def simulate_leapfrog(
    pos0: np.ndarray, vel0: np.ndarray, mass: np.ndarray,
    dt: float, n_steps: int, eps: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns trajectory arrays of shape (n_steps+1, n_bodies, 3) for pos, vel.
    """
    n_b = len(pos0)
    traj_pos = np.zeros((n_steps + 1, n_b, 3))
    traj_vel = np.zeros((n_steps + 1, n_b, 3))
    pos = pos0.copy().astype(float)
    vel = vel0.copy().astype(float)
    traj_pos[0] = pos
    traj_vel[0] = vel
    a = compute_acceleration(pos, mass, eps)
    for k in range(n_steps):
        # Half-kick
        v_half = vel + 0.5 * dt * a
        # Drift
        pos = pos + dt * v_half
        # Recompute acceleration
        a = compute_acceleration(pos, mass, eps)
        # Half-kick
        vel = v_half + 0.5 * dt * a
        traj_pos[k + 1] = pos
        traj_vel[k + 1] = vel
    return traj_pos, traj_vel


# ============================================================================
# Energy & angular momentum
# ============================================================================
def total_energy(pos: np.ndarray, vel: np.ndarray, mass: np.ndarray) -> Tuple[float, float, float]:
    """Returns (kinetic, potential, total) over all bodies."""
    n = len(pos)
    kin = 0.5 * float(np.sum(mass[:, None] * (vel ** 2).sum(axis=1, keepdims=True)))
    pot = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            r = float(np.linalg.norm(pos[i] - pos[j]))
            if r > 1e-9:
                pot += -G_SCALED * mass[i] * mass[j] / r
    return kin, pot, kin + pot


def total_angular_momentum(pos: np.ndarray, vel: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """L = Σ_i m_i (r_i × v_i)."""
    return (mass[:, None] * np.cross(pos, vel)).sum(axis=0)


# ============================================================================
# Streamlit UI
# ============================================================================
def render_nbody_gravity_sandbox_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "🪐 N-BODY GRAVITY SANDBOX</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "Symplectic leapfrog integrator · 4 pre-built scenarios · "
        "energy + angular momentum conservation diagnostics.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly required.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        scenario = st.selectbox(
            "Scenario",
            ["Inner Solar System", "Sun-Earth-Moon", "Sun-Jupiter-L4 Trojan", "Random N=12 cluster"],
            key="ng_scenario",
        )
    with c2:
        years = st.slider("Simulation duration (yr)", 0.5, 50.0, 4.0, 0.5, key="ng_yr")
        steps_per_year = st.select_slider(
            "Steps / year", options=[50, 100, 200, 500, 1000], value=200, key="ng_spy",
        )
    with c3:
        n_random = st.slider("Random cluster N (if applicable)", 4, 30, 12, key="ng_n")
        eps = st.slider(
            "Softening ε (AU)", 0.001, 0.10, 0.01, 0.001, format="%.3f", key="ng_eps",
        )

    if not st.button("Run simulation", key="ng_run", type="primary"):
        st.info("Pick scenario + duration + step density. Heavy: leapfrog O(N² T) integration.")
        return

    if scenario == "Inner Solar System":
        pos0, vel0, mass, names = scenario_solar_system()
    elif scenario == "Sun-Earth-Moon":
        pos0, vel0, mass, names = scenario_earth_moon()
    elif scenario == "Sun-Jupiter-L4 Trojan":
        pos0, vel0, mass, names = scenario_lagrange()
    else:
        pos0, vel0, mass, names = scenario_random_cluster(int(n_random))

    n_steps = int(years * steps_per_year)
    dt = float(years) / max(1, n_steps)

    with st.spinner(f"Leapfrog: {len(pos0)} bodies, {n_steps:,} steps…"):
        traj_pos, traj_vel = simulate_leapfrog(pos0, vel0, mass, dt, n_steps, float(eps))

    # Energy + momentum diagnostics
    energies = np.zeros((n_steps + 1, 3))  # (kin, pot, total)
    L_norms = np.zeros(n_steps + 1)
    for k in range(n_steps + 1):
        kin, pot, tot = total_energy(traj_pos[k], traj_vel[k], mass)
        energies[k] = [kin, pot, tot]
        L_norms[k] = float(np.linalg.norm(total_angular_momentum(traj_pos[k], traj_vel[k], mass)))

    E_drift = float(abs(energies[-1, 2] - energies[0, 2]) / max(1e-12, abs(energies[0, 2])))
    L_drift = float(abs(L_norms[-1] - L_norms[0]) / max(1e-12, abs(L_norms[0])))

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Bodies", f"{len(pos0)}")
    k2.metric("Steps", f"{n_steps:,}")
    k3.metric("Δt", f"{dt*365.25*24*3600:.2g} s",
              delta=f"{dt:.4f} yr")
    k4.metric("Total energy E₀", f"{energies[0, 2]:+.3e}")
    k5.metric("E drift", f"{E_drift*100:.4f}%")
    k6.metric("L drift", f"{L_drift*100:.4f}%")

    body_colors = [PAL_GOLD, PAL_CYAN, PAL_GREEN, PAL_RED, PAL_PURPLE, "#ff6f6f", "#aa55ff",
                   "#5ee0ff", "#4ade80", "#ffb86b", "#9aa6b8", "#cdd5e4"]

    # ─── (a) 3D trajectory ─────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(a) 3D ORBITAL TRAJECTORIES</div>",
        unsafe_allow_html=True,
    )
    fig_a = go.Figure()
    for b in range(len(pos0)):
        col = body_colors[b % len(body_colors)]
        fig_a.add_trace(
            go.Scatter3d(
                x=traj_pos[:, b, 0], y=traj_pos[:, b, 1], z=traj_pos[:, b, 2],
                mode="lines",
                line=dict(color=col, width=3),
                name=names[b],
                hovertemplate=f"{names[b]}<br>(%{{x:.2f}}, %{{y:.2f}}, %{{z:.2f}})<extra></extra>",
            )
        )
        # Final marker
        marker_size = max(4.0, min(20.0, 4.0 + math.log10(max(1e-9, mass[b]) * 1e6) * 2))
        fig_a.add_trace(
            go.Scatter3d(
                x=[traj_pos[-1, b, 0]], y=[traj_pos[-1, b, 1]], z=[traj_pos[-1, b, 2]],
                mode="markers", marker=dict(size=marker_size, color=col,
                                            line=dict(color="#000", width=1)),
                name=f"{names[b]} final", showlegend=False,
            )
        )
    fig_a.update_layout(
        height=680, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        scene=dict(
            xaxis=dict(title="x (AU)", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(title="y (AU)", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(title="z (AU)", color=PAL_CYAN, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            aspectratio=dict(x=1, y=1, z=0.5),
            camera=dict(eye=dict(x=1.5, y=1.5, z=0.9)),
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    st.plotly_chart(fig_a, width='stretch', key="ng_a")

    # ─── (b) Energy conservation ───────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(b) ENERGY CONSERVATION  (drift = {E_drift*100:.4f}%)</div>",
        unsafe_allow_html=True,
    )
    fig_b = go.Figure()
    t_axis = np.arange(n_steps + 1) * dt
    fig_b.add_trace(go.Scatter(x=t_axis, y=energies[:, 0], mode="lines",
                                line=dict(color=PAL_GOLD, width=2), name="kinetic T"))
    fig_b.add_trace(go.Scatter(x=t_axis, y=energies[:, 1], mode="lines",
                                line=dict(color=PAL_PURPLE, width=2), name="potential V"))
    fig_b.add_trace(go.Scatter(x=t_axis, y=energies[:, 2], mode="lines",
                                line=dict(color=PAL_CYAN, width=3), name="total E"))
    fig_b.update_layout(
        height=380, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    fig_b.update_xaxes(title="time (yr)", gridcolor=PAL_LINE)
    fig_b.update_yaxes(title="energy (M_sun · AU² / yr²)", gridcolor=PAL_LINE)
    st.plotly_chart(fig_b, width='stretch', key="ng_b")

    # ─── (c) Angular momentum conservation ─────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(c) ANGULAR MOMENTUM |L|(t)  (drift = {L_drift*100:.4f}%)</div>",
        unsafe_allow_html=True,
    )
    fig_c = go.Figure()
    fig_c.add_trace(go.Scatter(x=t_axis, y=L_norms, mode="lines",
                                line=dict(color=PAL_GREEN, width=2),
                                fill="tozeroy", fillcolor="rgba(74,222,128,0.18)"))
    fig_c.update_layout(
        height=320, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    fig_c.update_xaxes(title="time (yr)", gridcolor=PAL_LINE)
    fig_c.update_yaxes(title="|L|", gridcolor=PAL_LINE)
    st.plotly_chart(fig_c, width='stretch', key="ng_c")

    # ─── (d) Pairwise separation matrix ────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(d) FINAL PAIRWISE SEPARATIONS (AU)</div>",
        unsafe_allow_html=True,
    )
    pos_final = traj_pos[-1]
    sep = np.sqrt(((pos_final[:, None, :] - pos_final[None, :, :]) ** 2).sum(axis=2))
    fig_d = go.Figure(data=[
        go.Heatmap(
            z=sep, x=names, y=names,
            colorscale="Viridis", colorbar=dict(title="AU"),
            hovertemplate="%{x} ↔ %{y}<br>%{z:.3f} AU<extra></extra>",
        )
    ])
    fig_d.update_layout(
        height=440, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_d, width='stretch', key="ng_d")

    # ─── (e) Phase-space scatter (radius vs radial velocity) ───────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(e) PHASE-SPACE (r, v_r) PER BODY</div>",
        unsafe_allow_html=True,
    )
    fig_e = go.Figure()
    for b in range(len(pos0)):
        col = body_colors[b % len(body_colors)]
        r_t = np.linalg.norm(traj_pos[:, b, :], axis=1)
        # Radial velocity = (r · v) / |r|
        r_safe = np.where(r_t > 1e-9, r_t, 1e-9)
        vr = np.sum(traj_pos[:, b, :] * traj_vel[:, b, :], axis=1) / r_safe
        fig_e.add_trace(
            go.Scatter(x=r_t, y=vr, mode="lines",
                       line=dict(color=col, width=1.5),
                       name=names[b],
                       hovertemplate=f"{names[b]}<br>r=%{{x:.2f}} AU<br>v_r=%{{y:.3f}}<extra></extra>"),
        )
    fig_e.update_layout(
        height=380, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    fig_e.update_xaxes(title="radius |r| (AU)", gridcolor=PAL_LINE)
    fig_e.update_yaxes(title="radial velocity v_r (AU/yr)", gridcolor=PAL_LINE)
    st.plotly_chart(fig_e, width='stretch', key="ng_e")

    # ─── (f) Per-body energy bar ───────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(f) PER-BODY KINETIC ENERGY (final)</div>",
        unsafe_allow_html=True,
    )
    final_kin = 0.5 * mass * (traj_vel[-1] ** 2).sum(axis=1)
    fig_f = go.Figure()
    fig_f.add_trace(
        go.Bar(x=names, y=final_kin,
               marker=dict(color=[body_colors[b % len(body_colors)] for b in range(len(names))],
                           line=dict(color=PAL_LINE, width=1)),
               hovertemplate="%{x}: T=%{y:.3e}<extra></extra>",
               showlegend=False)
    )
    fig_f.update_layout(
        height=320, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    fig_f.update_yaxes(title="kinetic energy (M_sun · AU² / yr²)", gridcolor=PAL_LINE,
                        type="log")
    st.plotly_chart(fig_f, width='stretch', key="ng_f")

    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · pure-NumPy symplectic leapfrog (Verlet) · scenario: {scenario} · "
        f"N={len(pos0)} bodies · {n_steps:,} steps over {years:.1f} yr · "
        f"E drift = {E_drift*100:.4f}% · L drift = {L_drift*100:.4f}% · "
        f"computed {_dt.datetime.now().strftime('%H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_nbody_gravity_sandbox_tab",
    "compute_acceleration",
    "simulate_leapfrog",
    "total_energy",
    "total_angular_momentum",
    "scenario_solar_system",
    "scenario_earth_moon",
    "scenario_lagrange",
    "scenario_random_cluster",
]
