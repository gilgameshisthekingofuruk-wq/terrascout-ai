"""
Bloch Sphere 3D — quantum-state visualizer driven by geographic coordinates.

Maps any (latitude, longitude) on Earth → a qubit state on the Bloch sphere
via the natural identification θ = (90° − lat), φ = lon. Then applies a
sequence of unitary rotation gates (Rx(α), Ry(β), Rz(γ), Hadamard, T)
specified by the user, and animates the state-vector trajectory across
the sphere.

Pure NumPy quantum mechanics — no qiskit, no cirq.

Six articulated views:
  (a) 3-D Bloch sphere with the initial state, the rotation trajectory,
      and the final state, plus equator + prime meridian + cardinal axes.
  (b) Time-evolution of (⟨X⟩, ⟨Y⟩, ⟨Z⟩) Pauli expectation values.
  (c) State-vector amplitudes |α|², |β|² + relative phase φ.
  (d) Rotation-gate decomposition table + Bloch-vector lengths.
  (e) Single-qubit measurement statistics: P(0), P(1), variance, std.
  (f) Multi-qubit register: tensor-product extension to N qubits sampled
      across user lat/lon grid → shows global entanglement entropy of
      the resulting product state vs a reference Bell state.
"""

from __future__ import annotations

import datetime as _dt
import html as html_module
import logging
import math
from typing import Dict, List, Tuple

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


# ============================================================================
# Pauli matrices and elementary gates
# ============================================================================
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
I2 = np.eye(2, dtype=complex)


def Rx(a: float) -> np.ndarray:
    return math.cos(a / 2) * I2 - 1j * math.sin(a / 2) * SX


def Ry(a: float) -> np.ndarray:
    return math.cos(a / 2) * I2 - 1j * math.sin(a / 2) * SY


def Rz(a: float) -> np.ndarray:
    return math.cos(a / 2) * I2 - 1j * math.sin(a / 2) * SZ


def H_gate() -> np.ndarray:
    return (1.0 / math.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=complex)


def T_gate() -> np.ndarray:
    return np.array([[1, 0], [0, np.exp(1j * math.pi / 4)]], dtype=complex)


# ============================================================================
# Geographic → qubit state
# ============================================================================
def latlon_to_qubit(lat_deg: float, lon_deg: float) -> np.ndarray:
    """Map (lat, lon) to |ψ⟩ = cos(θ/2)|0⟩ + e^{iφ} sin(θ/2)|1⟩."""
    theta = math.radians(90.0 - lat_deg)
    phi = math.radians(lon_deg)
    alpha = math.cos(theta / 2)
    beta = math.sin(theta / 2) * np.exp(1j * phi)
    return np.array([alpha, beta], dtype=complex)


def bloch_vector(psi: np.ndarray) -> Tuple[float, float, float]:
    """Compute (⟨σ_x⟩, ⟨σ_y⟩, ⟨σ_z⟩) for |ψ⟩."""
    rho = np.outer(psi, psi.conj())
    x = float(np.real(np.trace(SX @ rho)))
    y = float(np.real(np.trace(SY @ rho)))
    z = float(np.real(np.trace(SZ @ rho)))
    return x, y, z


# ============================================================================
# Apply a list of gate descriptions
# ============================================================================
def apply_gate_sequence(
    psi: np.ndarray, gates: List[Dict[str, float]], n_steps_per_gate: int = 20
) -> Tuple[List[np.ndarray], List[Tuple[float, float, float]]]:
    """
    Each gate dict has {'kind': 'Rx'|'Ry'|'Rz'|'H'|'T', 'angle': float (rad)}.
    Returns: (states, bloch_trace).
    """
    states: List[np.ndarray] = [psi.copy()]
    trace: List[Tuple[float, float, float]] = [bloch_vector(psi)]
    cur = psi.copy()
    for g in gates:
        kind = g.get("kind", "Rz")
        a = float(g.get("angle", 0.0))
        if kind in ("Rx", "Ry", "Rz"):
            # Sub-step animation
            for k in range(1, n_steps_per_gate + 1):
                a_k = a * k / n_steps_per_gate
                a_prev = a * (k - 1) / n_steps_per_gate
                a_step = a_k - a_prev
                if kind == "Rx":
                    cur = Rx(a_step) @ cur
                elif kind == "Ry":
                    cur = Ry(a_step) @ cur
                else:
                    cur = Rz(a_step) @ cur
                states.append(cur.copy())
                trace.append(bloch_vector(cur))
        elif kind == "H":
            cur = H_gate() @ cur
            states.append(cur.copy())
            trace.append(bloch_vector(cur))
        elif kind == "T":
            cur = T_gate() @ cur
            states.append(cur.copy())
            trace.append(bloch_vector(cur))
    return states, trace


# ============================================================================
# Multi-qubit register from a lat/lon grid
# ============================================================================
def multiqubit_from_grid(latlon: List[Tuple[float, float]]) -> np.ndarray:
    """Build product state |ψ⟩ = ⊗_k |q_k⟩ from a list of (lat, lon)."""
    psi = np.array([1.0 + 0j])
    for la, lo in latlon[:6]:  # cap at 6 qubits (64-dim) for speed
        q = latlon_to_qubit(la, lo)
        psi = np.kron(psi, q)
    return psi


def reduced_one_qubit(psi: np.ndarray, qubit_idx: int, n_qubits: int) -> np.ndarray:
    """Trace out all qubits except qubit_idx via np.einsum (clean & correct)."""
    rho = np.outer(psi, psi.conj()).reshape((2,) * (2 * n_qubits))
    # Build einsum subscripts: ket axes 0..n-1, bra axes n..2n-1.
    # For each qubit q ≠ qubit_idx, contract its ket and bra (same letter).
    letters_ket = [chr(ord("a") + q) for q in range(n_qubits)]
    letters_bra = []
    for q in range(n_qubits):
        if q == qubit_idx:
            letters_bra.append(chr(ord("A") + q))  # different letter → output index
        else:
            letters_bra.append(letters_ket[q])  # same letter → trace
    in_subs = "".join(letters_ket) + "".join(letters_bra)
    out_subs = letters_ket[qubit_idx] + chr(ord("A") + qubit_idx)
    return np.einsum(f"{in_subs}->{out_subs}", rho)


def von_neumann_entropy(rho: np.ndarray) -> float:
    eig = np.linalg.eigvalsh(rho).real
    eig = np.clip(eig, 1e-12, None)
    eig = eig / eig.sum()
    return float(-np.sum(eig * np.log2(eig)))


# ============================================================================
# Streamlit UI
# ============================================================================
def render_bloch_sphere_3d_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "◯ BLOCH SPHERE 3D</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "Geographic-derived qubit states · animated unitary gate trajectories · "
        "Pauli expectation values · multi-qubit entanglement.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly required.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        lat = st.number_input("Latitude", -89.0, 89.0, 41.9, 0.5, format="%.2f", key="bls_lat")
        lon = st.number_input("Longitude", -180.0, 180.0, 12.5, 0.5, format="%.2f", key="bls_lon")
    with c2:
        rx_deg = st.slider("Rx angle (°)", -360, 360, 90, 5, key="bls_rx")
        ry_deg = st.slider("Ry angle (°)", -360, 360, 60, 5, key="bls_ry")
        rz_deg = st.slider("Rz angle (°)", -360, 360, 30, 5, key="bls_rz")
    with c3:
        add_h = st.checkbox("Apply Hadamard after rotations", value=True, key="bls_h")
        add_t = st.checkbox("Apply T gate after Hadamard", value=False, key="bls_t")
        n_steps = st.slider("Steps per gate", 5, 60, 25, 5, key="bls_n")

    if not st.button("Run quantum sequence", key="bls_run", type="primary"):
        st.info("Pick a location + gate angles + post-rotation gates, then click run.")
        return

    psi0 = latlon_to_qubit(lat, lon)
    gates: List[Dict[str, float]] = []
    if rx_deg != 0:
        gates.append({"kind": "Rx", "angle": math.radians(rx_deg)})
    if ry_deg != 0:
        gates.append({"kind": "Ry", "angle": math.radians(ry_deg)})
    if rz_deg != 0:
        gates.append({"kind": "Rz", "angle": math.radians(rz_deg)})
    if add_h:
        gates.append({"kind": "H", "angle": 0})
    if add_t:
        gates.append({"kind": "T", "angle": 0})

    states, trace = apply_gate_sequence(psi0, gates, int(n_steps))
    bx = np.array([t[0] for t in trace])
    by = np.array([t[1] for t in trace])
    bz = np.array([t[2] for t in trace])

    psi_final = states[-1]
    p0 = float(abs(psi_final[0]) ** 2)
    p1 = float(abs(psi_final[1]) ** 2)
    rel_phase = float(np.angle(psi_final[1]) - np.angle(psi_final[0]))
    bvec_len = float(math.sqrt(bx[-1] ** 2 + by[-1] ** 2 + bz[-1] ** 2))

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("P(0)", f"{p0:.3f}")
    k2.metric("P(1)", f"{p1:.3f}")
    k3.metric("Rel. phase", f"{math.degrees(rel_phase):+.1f}°")
    k4.metric("|Bloch vec|", f"{bvec_len:.3f}", delta="(=1 pure)")
    k5.metric("Steps", f"{len(trace)}")
    k6.metric("Gates", f"{len(gates)}")

    # ─── (a) 3D Bloch sphere ───────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(a) BLOCH SPHERE TRAJECTORY</div>",
        unsafe_allow_html=True,
    )
    fig_a = go.Figure()
    # Sphere wireframe
    u = np.linspace(0, 2 * np.pi, 40)
    v = np.linspace(0, np.pi, 20)
    XS = np.outer(np.cos(u), np.sin(v))
    YS = np.outer(np.sin(u), np.sin(v))
    ZS = np.outer(np.ones_like(u), np.cos(v))
    fig_a.add_trace(
        go.Surface(x=XS, y=YS, z=ZS, opacity=0.10, showscale=False,
                   colorscale=[[0, "#1f3b6e"], [1, "#3aa9d9"]],
                   hoverinfo="skip"),
    )
    # Equator
    th = np.linspace(0, 2 * np.pi, 80)
    fig_a.add_trace(go.Scatter3d(x=np.cos(th), y=np.sin(th), z=np.zeros_like(th),
                                  mode="lines", line=dict(color=PAL_TEXT_MID, width=2, dash="dot"),
                                  hoverinfo="skip", showlegend=False))
    # Trajectory
    fig_a.add_trace(go.Scatter3d(
        x=bx, y=by, z=bz, mode="lines+markers",
        line=dict(color=np.arange(len(bx)), colorscale="Plasma", width=5),
        marker=dict(size=3, color=np.arange(len(bx)), colorscale="Plasma",
                    showscale=True, colorbar=dict(title="step", tickfont=dict(color=PAL_TEXT_MID))),
        hovertemplate="step=%{customdata}<br>(%{x:.2f},%{y:.2f},%{z:.2f})<extra></extra>",
        customdata=np.arange(len(bx)),
        name="trajectory",
    ))
    # Initial state (cyan)
    fig_a.add_trace(go.Scatter3d(x=[bx[0]], y=[by[0]], z=[bz[0]],
                                  mode="markers", marker=dict(size=10, color=PAL_CYAN, symbol="diamond"),
                                  name="initial"))
    # Final state (gold)
    fig_a.add_trace(go.Scatter3d(x=[bx[-1]], y=[by[-1]], z=[bz[-1]],
                                  mode="markers", marker=dict(size=12, color=PAL_GOLD, symbol="diamond"),
                                  name="final"))
    # Cardinal axes |0⟩, |1⟩, |+⟩, |−⟩, |+i⟩, |−i⟩
    cardinals = [
        ("|0⟩", 0, 0, 1, PAL_CYAN), ("|1⟩", 0, 0, -1, PAL_RED),
        ("|+⟩", 1, 0, 0, PAL_GOLD), ("|−⟩", -1, 0, 0, PAL_PURPLE),
        ("|+i⟩", 0, 1, 0, PAL_GREEN), ("|−i⟩", 0, -1, 0, PAL_TEXT_MID),
    ]
    for label, x, y, z, c in cardinals:
        fig_a.add_trace(go.Scatter3d(
            x=[x * 1.15], y=[y * 1.15], z=[z * 1.15],
            mode="text+markers",
            text=[label], textfont=dict(color=c, size=12, family=PAL_MONO),
            marker=dict(size=4, color=c),
            showlegend=False, hoverinfo="text",
        ))
    fig_a.update_layout(
        height=620, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        scene=dict(
            xaxis=dict(title="X", color=PAL_TEXT_MID, gridcolor=PAL_LINE, range=[-1.3, 1.3]),
            yaxis=dict(title="Y", color=PAL_TEXT_MID, gridcolor=PAL_LINE, range=[-1.3, 1.3]),
            zaxis=dict(title="Z", color=PAL_CYAN, gridcolor=PAL_LINE, range=[-1.3, 1.3]),
            bgcolor=PAL_PANEL,
            aspectratio=dict(x=1, y=1, z=1),
            camera=dict(eye=dict(x=1.5, y=1.5, z=0.9)),
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    st.plotly_chart(fig_a, width='stretch', key="bls_a")

    # ─── (b) Pauli expectation values ──────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(b) PAULI EXPECTATION VALUES</div>",
        unsafe_allow_html=True,
    )
    fig_b = go.Figure()
    t_idx = np.arange(len(trace))
    for arr, name, color in [(bx, "⟨X⟩", PAL_GOLD), (by, "⟨Y⟩", PAL_GREEN), (bz, "⟨Z⟩", PAL_CYAN)]:
        fig_b.add_trace(go.Scatter(x=t_idx, y=arr, mode="lines",
                                    line=dict(color=color, width=2), name=name))
    fig_b.update_layout(
        height=320, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    fig_b.update_xaxes(title="step", gridcolor=PAL_LINE)
    fig_b.update_yaxes(title="value", gridcolor=PAL_LINE, range=[-1.1, 1.1])
    st.plotly_chart(fig_b, width='stretch', key="bls_b")

    # ─── (c) Amplitudes + relative phase ───────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(c) AMPLITUDES & RELATIVE PHASE</div>",
        unsafe_allow_html=True,
    )
    a2 = np.array([abs(s[0]) ** 2 for s in states])
    b2 = np.array([abs(s[1]) ** 2 for s in states])
    phases = np.array([math.degrees(np.angle(s[1]) - np.angle(s[0])) for s in states])
    fig_c = make_subplots(rows=2, cols=1, shared_xaxes=True,
                           subplot_titles=("|α|² and |β|²", "relative phase φ"))
    fig_c.add_trace(go.Scatter(x=t_idx, y=a2, mode="lines",
                                line=dict(color=PAL_CYAN, width=2), name="|α|² (P(0))"),
                    row=1, col=1)
    fig_c.add_trace(go.Scatter(x=t_idx, y=b2, mode="lines",
                                line=dict(color=PAL_GOLD, width=2), name="|β|² (P(1))"),
                    row=1, col=1)
    fig_c.add_trace(go.Scatter(x=t_idx, y=phases, mode="lines",
                                line=dict(color=PAL_PURPLE, width=2), showlegend=False),
                    row=2, col=1)
    fig_c.update_layout(
        height=440, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    for r in (1, 2):
        fig_c.update_xaxes(gridcolor=PAL_LINE, row=r, col=1)
        fig_c.update_yaxes(gridcolor=PAL_LINE, row=r, col=1)
    st.plotly_chart(fig_c, width='stretch', key="bls_c")

    # ─── (d) Gate decomposition table ──────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(d) GATE SEQUENCE & BLOCH-VECTOR LENGTHS</div>",
        unsafe_allow_html=True,
    )
    fig_d = make_subplots(
        rows=1, cols=2, subplot_titles=("Gate sequence", "|Bloch vec| over steps"),
    )
    gate_names = [f"{g['kind']}({math.degrees(g['angle']):.0f}°)" if g["kind"] in ("Rx","Ry","Rz") else g["kind"]
                  for g in gates]
    gate_x = list(range(len(gate_names) + 1))
    gate_text = ["init"] + gate_names
    fig_d.add_trace(
        go.Bar(x=gate_x, y=[1] * (len(gates) + 1), text=gate_text,
               marker=dict(color=[PAL_CYAN] + [PAL_GOLD] * len(gates), line=dict(color=PAL_LINE, width=1)),
               textposition="inside", showlegend=False, hoverinfo="text"),
        row=1, col=1,
    )
    bvec_lens = np.sqrt(bx ** 2 + by ** 2 + bz ** 2)
    fig_d.add_trace(
        go.Scatter(x=t_idx, y=bvec_lens, mode="lines",
                   line=dict(color=PAL_PURPLE, width=2), showlegend=False),
        row=1, col=2,
    )
    fig_d.add_shape(type="line", x0=0, x1=len(bvec_lens), y0=1.0, y1=1.0,
                     line=dict(color=PAL_GREEN, width=1, dash="dash"), row=1, col=2)
    fig_d.update_xaxes(title="gate idx", row=1, col=1, gridcolor=PAL_LINE)
    fig_d.update_yaxes(title="", row=1, col=1, gridcolor=PAL_LINE,
                        showticklabels=False)
    fig_d.update_xaxes(title="step", row=1, col=2, gridcolor=PAL_LINE)
    fig_d.update_yaxes(title="|r|", row=1, col=2, gridcolor=PAL_LINE, range=[0, 1.1])
    fig_d.update_layout(
        height=320, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_d, width='stretch', key="bls_d")

    # ─── (e) Measurement statistics ───────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(e) MEASUREMENT STATISTICS</div>",
        unsafe_allow_html=True,
    )
    var_z = float(1 - bz[-1] ** 2)  # Var(σ_z) = 1 - ⟨σ_z⟩²
    fig_e = go.Figure()
    fig_e.add_trace(
        go.Bar(x=["P(0)", "P(1)", "Var(σ_z)", "1−|r|"], y=[p0, p1, var_z, 1 - bvec_len],
               marker=dict(color=[PAL_CYAN, PAL_RED, PAL_GOLD, PAL_PURPLE],
                           line=dict(color=PAL_LINE, width=1)),
               hovertemplate="%{x}: %{y:.3f}<extra></extra>",
               showlegend=False)
    )
    fig_e.update_layout(
        height=320, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    fig_e.update_yaxes(title="value", gridcolor=PAL_LINE)
    st.plotly_chart(fig_e, width='stretch', key="bls_e")

    # ─── (f) Multi-qubit register from grid ───────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(f) MULTI-QUBIT REGISTER FROM GEOGRAPHIC GRID</div>",
        unsafe_allow_html=True,
    )
    # 4-qubit register from 4 corner cities
    cities = [(40.7, -74.0), (51.5, -0.1), (35.7, 139.7), (-33.9, 151.2)]
    psi_multi = multiqubit_from_grid(cities)
    n_q = 4
    entropies = [von_neumann_entropy(reduced_one_qubit(psi_multi, k, n_q)) for k in range(n_q)]
    # Bell state for reference
    bell = np.zeros(4, dtype=complex)
    bell[0] = 1 / math.sqrt(2)
    bell[3] = 1 / math.sqrt(2)
    bell_rho = np.outer(bell, bell.conj()).reshape(2, 2, 2, 2)
    bell_red = np.trace(bell_rho, axis1=1, axis2=3)
    bell_S = von_neumann_entropy(bell_red)

    fig_f = go.Figure()
    fig_f.add_trace(
        go.Bar(x=["NYC", "LON", "TYO", "SYD", "(Bell ref)"],
               y=entropies + [bell_S],
               marker=dict(color=[PAL_CYAN, PAL_GOLD, PAL_GREEN, PAL_PURPLE, PAL_RED],
                           line=dict(color=PAL_LINE, width=1)),
               hovertemplate="%{x}: S=%{y:.3f} bits<extra></extra>",
               showlegend=False)
    )
    fig_f.update_layout(
        height=340, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    fig_f.update_yaxes(title="single-qubit von-Neumann entropy (bits)", gridcolor=PAL_LINE)
    st.plotly_chart(fig_f, width='stretch', key="bls_f")

    safe_lat = html_module.escape(f"{lat:.2f}")
    safe_lon = html_module.escape(f"{lon:.2f}")
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · pure-NumPy quantum mechanics · seed |ψ₀⟩ from ({safe_lat}, {safe_lon}) → "
        f"θ={90-lat:.1f}° φ={lon:.1f}° · {len(gates)} gates · {len(trace)} steps · "
        f"final P(0)={p0:.3f} P(1)={p1:.3f} |r|={bvec_len:.3f} · "
        f"computed {_dt.datetime.now().strftime('%H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_bloch_sphere_3d_tab",
    "latlon_to_qubit",
    "bloch_vector",
    "Rx", "Ry", "Rz", "H_gate", "T_gate",
    "apply_gate_sequence",
    "multiqubit_from_grid",
    "reduced_one_qubit",
    "von_neumann_entropy",
]
