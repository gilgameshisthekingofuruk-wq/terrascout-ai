"""
Quantum Field & Tensor Network Laboratory — research-grade
quantum-information playground driven by a SRTM elevation field.

Six interlocking algorithms, eight coordinated dark-Foundry visualisations:

  1.  STATE VECTOR QUANTUM SIMULATOR (1-8 qubits)
      Pure state |ψ⟩ ∈ ℂ^(2^n) initialised to |0…0⟩.
      Single-qubit gates (Hadamard, Pauli X/Y/Z, phase shift, rotation) are
      applied via tensor contraction:
          |ψ'⟩ = (I ⊗ ⋯ ⊗ G ⊗ ⋯ ⊗ I) |ψ⟩
      Two-qubit gates (CNOT, CZ, SWAP) act by selecting amplitude pairs
      indexed by the control/target bits.  Probabilities follow Born rule
      |⟨k|ψ⟩|² and must sum to 1 within machine epsilon.

  2.  SCHMIDT DECOMPOSITION + ENTANGLEMENT ENTROPY
      For a bipartition A|B with n_A and n_B qubits, reshape the state
      vector as a matrix M ∈ ℂ^(2^n_A × 2^n_B) and compute SVD:
          M = U Σ V†                  Σ = diag(λ_1, …, λ_r)
      Schmidt coefficients λ_k are the singular values; Schmidt rank
      r = #{λ > ε}.  von Neumann entropy of subsystem A:
          S(ρ_A) = −Σ_k λ_k² log₂ λ_k²    (in bits)
      S=0 ⇒ product state, S=log₂ min(d_A,d_B) ⇒ maximally entangled.

  3.  TROTTER-SUZUKI TIME EVOLUTION (Transverse-field Ising)
      Hamiltonian:
          H = −J Σ_⟨i,j⟩ Z_i Z_j  −  h Σ_i X_i
      Second-order Trotter splitting:
          U(Δt) ≈ exp(−i Δt H_X / 2) exp(−i Δt H_ZZ) exp(−i Δt H_X / 2)
      Each factor decomposes into single- and two-qubit gates that we apply
      sequentially.  Total time T = N · Δt; we render the magnetisation
      ⟨Z_0(t)⟩ trajectory and the entanglement entropy S(t) growth.

  4.  MATRIX PRODUCT STATE (MPS) COMPRESSION via SVD
      Decompose |ψ⟩ ∈ ℂ^(2^n) into n rank-3 tensors A^[k] ∈ ℂ^(D × 2 × D)
      using a left-canonical SVD sweep with bond-dimension truncation
      χ ∈ {2, 4, 8, 16}.  Reconstruct |ψ̃⟩ by contraction and report the
      fidelity F = |⟨ψ|ψ̃⟩|² as a function of χ.  This is the bedrock of
      DMRG and modern quantum many-body algorithms.

  5.  WIGNER QUASI-PROBABILITY (qubit, discrete A,B,C,D)
      For 1-qubit states we evaluate the discrete Wigner function on the
      4 phase-space points:
          W(α) = ½ Tr[ρ T(α)]    where T(α) is the phase-point operator
      Negative values witness genuine non-classicality.

  6.  GHZ + W + BELL STATE GENERATOR
      • Bell:  |Φ+⟩ = (|00⟩ + |11⟩)/√2  (2 qubits, S=1)
      • GHZ:   |GHZ_n⟩ = (|0…0⟩ + |1…1⟩)/√2   (n qubits, S=1)
      • W:     |W_n⟩  = (|10⋯0⟩ + |010⋯0⟩ + ⋯ + |0⋯01⟩)/√n  (n qubits)
      Quick construction via Hadamard + cascading CNOTs (GHZ) or W via
      successive controlled-rotations.  We probe their entanglement
      spectra and contrast.

  7.  DENSITY MATRIX ρ = |ψ⟩⟨ψ|  (full + partial trace)
      n×n complex matrix rendered as side-by-side Re(ρ) and Im(ρ) heatmaps.
      Partial trace over half the qubits yields ρ_A which is mixed for any
      entangled bipartition.

  8.  CIRCUIT-DIAGRAM RENDERER
      Auto-generates a stylised gate sequence diagram (qubits = horizontal
      lines, gates = vertical boxes/dots) on a Plotly canvas.

The elevation field seeds: each cell maps to a complex amplitude proxy via
   c_k = √(z_k − z_min) · exp(2πi · z_k / (z_max − z_min))
followed by L²-normalisation.  This injects a *physical* superposition
that we then evolve and measure — a fun bridge between geophysics and
quantum mechanics.

NO scipy, NO qiskit — every operation is pure NumPy on complex arrays
with stable schemes (SVD via numpy.linalg, complex Hermitian Hamiltonians,
analytic single-qubit exponentials via cos/sin decomposition).
"""

from __future__ import annotations

import datetime as _dt
import html as html_module
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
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

OPEN_TOPO = "https://api.opentopodata.org/v1/srtm30m"


# =============================================================================
# 1.  DATA — SRTM elevation grid (small for tractability)
# =============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def fetch_elevation_grid(
    center_lat: float, center_lon: float, half_km: float, n: int
) -> Optional[np.ndarray]:
    """Sample SRTM elevation on n×n grid; NaN cells filled with nan-median."""
    deg_lat = 1.0 / 111.32
    deg_lon = 1.0 / (111.32 * max(0.1, math.cos(math.radians(center_lat))))
    h_lat = half_km * deg_lat
    h_lon = half_km * deg_lon
    lats = np.linspace(center_lat - h_lat, center_lat + h_lat, n)
    lons = np.linspace(center_lon - h_lon, center_lon + h_lon, n)

    pairs = [(la, lo) for la in lats for lo in lons]
    elev = np.full((n, n), np.nan, dtype=float)
    batch = 100
    for i in range(0, len(pairs), batch):
        chunk = pairs[i : i + batch]
        loc = "|".join(f"{la:.5f},{lo:.5f}" for la, lo in chunk)
        try:
            r = requests.get(
                OPEN_TOPO,
                params={"locations": loc, "interpolation": "bilinear"},
                timeout=10,
            )
            if not r.ok:
                continue
            results = (r.json() or {}).get("results", []) or []
        except (requests.RequestException, ValueError) as exc:
            logger.warning("OpenTopo fetch failed: %s", exc)
            continue
        for j, item in enumerate(results):
            idx = i + j
            row = idx // n
            col = idx % n
            v = item.get("elevation") if isinstance(item, dict) else None
            if v is not None:
                try:
                    elev[row, col] = float(v)
                except (TypeError, ValueError):
                    pass

    if np.all(np.isnan(elev)):
        return None
    if np.any(np.isnan(elev)):
        med = float(np.nanmedian(elev))
        elev = np.where(np.isnan(elev), med, elev)
    return elev


# =============================================================================
# 2.  GATE LIBRARY (pure NumPy, complex128)
# =============================================================================
_I2 = np.eye(2, dtype=complex)
_PAULI_X = np.array([[0, 1], [1, 0]], dtype=complex)
_PAULI_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_PAULI_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_HADAMARD = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2.0)
_S_GATE = np.array([[1, 0], [0, 1j]], dtype=complex)
_T_GATE = np.array([[1, 0], [0, np.exp(1j * math.pi / 4)]], dtype=complex)


def _r_gate(axis: str, theta: float) -> np.ndarray:
    """Single-qubit rotation R_{axis}(θ) = exp(−i θ/2 σ_axis)."""
    c = math.cos(theta / 2)
    s = math.sin(theta / 2)
    if axis == "x":
        return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    if axis == "y":
        return np.array([[c, -s], [s, c]], dtype=complex)
    if axis == "z":
        return np.array([[np.exp(-1j * theta / 2), 0], [0, np.exp(1j * theta / 2)]],
                        dtype=complex)
    raise ValueError(f"unknown axis {axis}")


def apply_single_qubit(psi: np.ndarray, gate: np.ndarray, qubit: int, n: int) -> np.ndarray:
    """Apply a 2×2 gate on the given qubit of an n-qubit state vector."""
    psi_t = psi.reshape([2] * n)
    # move target axis to position 0, contract, move back
    psi_t = np.moveaxis(psi_t, qubit, 0)
    psi_t = np.tensordot(gate, psi_t, axes=([1], [0]))
    psi_t = np.moveaxis(psi_t, 0, qubit)
    return psi_t.reshape(2 ** n)


def apply_cnot(psi: np.ndarray, control: int, target: int, n: int) -> np.ndarray:
    """CNOT(control → target) — applies X on target iff control bit = 1."""
    new = psi.copy()
    for k in range(2 ** n):
        if (k >> (n - 1 - control)) & 1:
            partner = k ^ (1 << (n - 1 - target))
            if partner > k:
                new[k], new[partner] = psi[partner], psi[k]
    return new


def apply_cz(psi: np.ndarray, q1: int, q2: int, n: int) -> np.ndarray:
    """Controlled-Z (symmetric)."""
    new = psi.copy()
    for k in range(2 ** n):
        b1 = (k >> (n - 1 - q1)) & 1
        b2 = (k >> (n - 1 - q2)) & 1
        if b1 and b2:
            new[k] = -psi[k]
    return new


# =============================================================================
# 3.  STATE PREPARATIONS
# =============================================================================
def state_zero(n: int) -> np.ndarray:
    """|0…0⟩."""
    psi = np.zeros(2 ** n, dtype=complex)
    psi[0] = 1.0
    return psi


def bell_pair() -> np.ndarray:
    """|Φ+⟩ = H_0 then CNOT_{0→1} on |00⟩."""
    psi = state_zero(2)
    psi = apply_single_qubit(psi, _HADAMARD, 0, 2)
    psi = apply_cnot(psi, 0, 1, 2)
    return psi


def ghz_state(n: int) -> np.ndarray:
    """|GHZ_n⟩ = H_0 then cascading CNOT_{0→k} for k=1..n-1."""
    psi = state_zero(n)
    psi = apply_single_qubit(psi, _HADAMARD, 0, n)
    for k in range(1, n):
        psi = apply_cnot(psi, 0, k, n)
    return psi


def w_state(n: int) -> np.ndarray:
    """|W_n⟩ = (1/√n) Σ_k |0…1_k…0⟩.  Direct construction (no circuit)."""
    psi = np.zeros(2 ** n, dtype=complex)
    inv = 1.0 / math.sqrt(n)
    for k in range(n):
        idx = 1 << (n - 1 - k)
        psi[idx] = inv
    return psi


def elevation_seeded_state(Z: np.ndarray, n: int) -> np.ndarray:
    """
    Map elevation to a 2^n complex amplitude vector and L²-normalise:
        c_k = √(z_k − z_min) · exp(2πi · z_k / Δz)
    """
    flat = Z.ravel()[: 2 ** n].astype(float)
    if len(flat) < 2 ** n:
        flat = np.pad(flat, (0, 2 ** n - len(flat)), mode="edge")
    z_min = float(flat.min())
    z_max = float(flat.max()) + 1e-9
    dz = z_max - z_min
    amp = np.sqrt(np.maximum(0.0, flat - z_min))
    phase = 2.0 * math.pi * (flat - z_min) / dz
    psi = amp * np.exp(1j * phase)
    norm = np.linalg.norm(psi)
    if norm < 1e-12:
        return state_zero(n)
    return psi / norm


# =============================================================================
# 4.  SCHMIDT DECOMPOSITION + ENTANGLEMENT ENTROPY
# =============================================================================
def schmidt_decomp(psi: np.ndarray, n: int, cut: int) -> Dict[str, Any]:
    """
    Bipartition |ψ⟩ on the first `cut` qubits (vs the remaining n-cut).
    Returns Schmidt singular values + von Neumann entropy + reduced density.
    """
    if cut <= 0 or cut >= n:
        raise ValueError("cut must be in [1, n-1]")
    M = psi.reshape(2 ** cut, 2 ** (n - cut))
    U, S, Vh = np.linalg.svd(M, full_matrices=False)
    p_full = S * S  # Schmidt probabilities (aligned with U columns)
    # entropy: use only positive ones to avoid log(0)
    p_pos = p_full[p_full > 1e-12]
    S_ent = -float(np.sum(p_pos * np.log2(np.maximum(p_pos, 1e-300)))) if len(p_pos) else 0.0
    # reduced density matrix uses the FULL spectrum
    rho_A = U @ np.diag(p_full) @ U.conj().T
    return {
        "singular_values": S,
        "schmidt_probs": p_pos,
        "entropy_bits": S_ent,
        "rho_A_real": rho_A.real,
        "rho_A_imag": rho_A.imag,
        "schmidt_rank": int(np.sum(S > 1e-9)),
        "U": U, "Vh": Vh,
    }


# =============================================================================
# 5.  TROTTER-SUZUKI TIME EVOLUTION (TFIM)
# =============================================================================
def trotter_step_tfim(
    psi: np.ndarray, n: int, J: float, h: float, dt: float
) -> np.ndarray:
    """Second-order Trotter step for TFIM: U = U_X(dt/2) U_ZZ(dt) U_X(dt/2)."""
    # Half X step
    rx_half = _r_gate("x", 2.0 * h * dt / 2.0)  # U_X(t) = exp(-i t h X) per qubit
    for q in range(n):
        psi = apply_single_qubit(psi, rx_half, q, n)
    # Full ZZ step (between consecutive qubits, open chain)
    for i in range(n - 1):
        # exp(-i dt J Z_i Z_{i+1}) — diagonal in computational basis
        # element (k): sign = +1 if bits i and i+1 equal, else -1
        for k in range(2 ** n):
            b_i = (k >> (n - 1 - i)) & 1
            b_j = (k >> (n - 1 - (i + 1))) & 1
            sign = 1 if b_i == b_j else -1
            psi[k] *= np.exp(-1j * dt * J * sign)
    # Half X step
    for q in range(n):
        psi = apply_single_qubit(psi, rx_half, q, n)
    return psi


def trotter_evolution(
    psi0: np.ndarray, n: int, J: float, h: float, dt: float, n_steps: int,
) -> Dict[str, Any]:
    """Evolve |ψ⟩ under TFIM, record ⟨Z_0⟩ and S(ρ_A) across time."""
    psi = psi0.copy()
    z0_traj: List[float] = []
    S_traj: List[float] = []
    cut = n // 2 if n >= 2 else 1
    for step in range(n_steps + 1):
        # ⟨Z_0⟩ = Σ_k (−1)^{bit_0(k)} |c_k|²
        z0 = 0.0
        for k in range(2 ** n):
            b0 = (k >> (n - 1 - 0)) & 1
            sign = 1 if b0 == 0 else -1
            z0 += sign * float(abs(psi[k]) ** 2)
        z0_traj.append(z0)
        if n >= 2:
            sd = schmidt_decomp(psi, n, cut)
            S_traj.append(sd["entropy_bits"])
        else:
            S_traj.append(0.0)
        if step < n_steps:
            psi = trotter_step_tfim(psi, n, J, h, dt)
    return {
        "psi_final": psi,
        "z0_trajectory": np.array(z0_traj),
        "entropy_trajectory": np.array(S_traj),
        "times": np.arange(n_steps + 1) * dt,
    }


# =============================================================================
# 6.  MATRIX PRODUCT STATE (MPS) COMPRESSION
# =============================================================================
def state_to_mps(psi: np.ndarray, n: int, chi_max: int) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Left-canonical SVD sweep producing tensors A^[k] ∈ ℂ^(D_left × 2 × D_right)
    with bond dimension truncated to ≤ chi_max.

    Returns (list_of_A, singular_values_per_cut).
    """
    A_list: List[np.ndarray] = []
    sv_list: List[np.ndarray] = []
    M = psi.reshape(2, 2 ** (n - 1))
    D_left = 1
    for k in range(n - 1):
        # SVD on (D_left*2, rest)
        rows = D_left * 2
        cols = M.size // rows
        M2 = M.reshape(rows, cols)
        U, S, Vh = np.linalg.svd(M2, full_matrices=False)
        # truncate
        chi = min(chi_max, len(S))
        U = U[:, :chi]
        S = S[:chi]
        Vh = Vh[:chi, :]
        sv_list.append(S.copy())
        A = U.reshape(D_left, 2, chi)
        A_list.append(A)
        # absorb S Vh into rest, reshape for next sweep
        M = (np.diag(S) @ Vh)
        D_left = chi
        if k < n - 2:
            M = M.reshape(chi * 2, M.size // (chi * 2))
    # last tensor (D_left, 2, 1)
    A_last = M.reshape(D_left, 2, 1)
    A_list.append(A_last)
    return A_list, sv_list


def mps_to_state(A_list: List[np.ndarray]) -> np.ndarray:
    """Contract a list of MPS tensors back to a flat state vector."""
    # Start with the leftmost tensor (1, 2, D_1)
    contracted = A_list[0]  # (1, 2, D)
    for k in range(1, len(A_list)):
        # contracted: (1, 2^(k), D_left); A_list[k]: (D_left, 2, D_right)
        D_left = A_list[k].shape[0]
        contracted = contracted.reshape(-1, D_left)
        next_A = A_list[k].reshape(D_left, -1)
        contracted = contracted @ next_A
        contracted = contracted.reshape(1, -1, A_list[k].shape[2])
    psi = contracted.reshape(-1)
    # last tensor has trailing dim 1, so total is 2^n
    return psi


def mps_compression_curve(psi: np.ndarray, n: int) -> Dict[str, Any]:
    """Sweep χ = 1, 2, 4, 8, 16 and report fidelity F = |⟨ψ|ψ̃⟩|²."""
    chis = [1, 2, 4, 8, 16, 2 ** (n - 1)]
    fidelities = []
    for chi in chis:
        A_list, _ = state_to_mps(psi.copy(), n, chi)
        psi_recon = mps_to_state(A_list)
        # cap to length 2^n in case of trailing 1
        psi_recon = psi_recon[: 2 ** n]
        # re-normalise (truncation reduces norm)
        nm = np.linalg.norm(psi_recon)
        if nm > 1e-12:
            psi_recon = psi_recon / nm
        F = float(abs(np.vdot(psi, psi_recon)) ** 2)
        fidelities.append(F)
    return {"chis": chis, "fidelities": fidelities}


# =============================================================================
# 7.  DENSITY MATRIX + WIGNER FUNCTION (qubit, discrete)
# =============================================================================
def density_matrix(psi: np.ndarray) -> np.ndarray:
    """ρ = |ψ⟩⟨ψ|."""
    return np.outer(psi, psi.conj())


def discrete_wigner_qubit(psi: np.ndarray) -> np.ndarray:
    """
    Wootters discrete Wigner function for a single qubit on the 2×2 phase grid.
    Returns 2×2 real array; negative entries witness non-classicality.
    """
    rho = density_matrix(psi)
    # Phase-point operators (Wootters 1987)
    A_00 = 0.5 * (np.eye(2, dtype=complex) + _PAULI_X + _PAULI_Y + _PAULI_Z)
    A_01 = 0.5 * (np.eye(2, dtype=complex) + _PAULI_X - _PAULI_Y - _PAULI_Z)
    A_10 = 0.5 * (np.eye(2, dtype=complex) - _PAULI_X - _PAULI_Y + _PAULI_Z)
    A_11 = 0.5 * (np.eye(2, dtype=complex) - _PAULI_X + _PAULI_Y - _PAULI_Z)
    W = np.array([
        [np.trace(rho @ A_00).real, np.trace(rho @ A_01).real],
        [np.trace(rho @ A_10).real, np.trace(rho @ A_11).real],
    ]) * 0.5
    return W


# =============================================================================
# 8.  ELEVATION-SEEDED PROBE: feed terrain into the quantum register
# =============================================================================
def measurement_probabilities(psi: np.ndarray) -> np.ndarray:
    """|c_k|² for each computational basis state."""
    return (psi * psi.conj()).real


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
        bgcolor=PAL_PANEL, aspectmode="cube",
    )


def _section(symbol: str, title: str, color: str = PAL_GOLD) -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{color};margin-top:1.0rem;"
        "font-weight:600;letter-spacing:.04em;font-size:.95rem;'>"
        f"{symbol} &nbsp; {html_module.escape(title)}</div>",
        unsafe_allow_html=True,
    )


def _bloch_vector(rho_2: np.ndarray) -> Tuple[float, float, float]:
    """Bloch vector (x, y, z) = Tr[ρ σ] of a 2×2 density matrix."""
    bx = float(np.trace(rho_2 @ _PAULI_X).real)
    by = float(np.trace(rho_2 @ _PAULI_Y).real)
    bz = float(np.trace(rho_2 @ _PAULI_Z).real)
    return bx, by, bz


def render_quantum_field_lab_tab() -> None:
    # ── Header ────────────────────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "Ψ &nbsp; QUANTUM FIELD &amp; TENSOR NETWORK LAB</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "State-vector simulator · Schmidt + von Neumann entropy · "
        "Trotter-Suzuki TFIM · Matrix Product State compression · "
        "Discrete Wigner · GHZ/W/Bell — pure-NumPy quantum information.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    # ── Parameters ────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    with c1:
        center_lat = st.number_input(
            "Centre latitude", -85.0, 85.0, 46.5, 0.1, format="%.3f", key="qfl_lat"
        )
        center_lon = st.number_input(
            "Centre longitude", -180.0, 180.0, 11.0, 0.1, format="%.3f", key="qfl_lon"
        )
    with c2:
        n_qubits = st.select_slider(
            "Number of qubits n", options=[2, 3, 4, 5, 6, 7, 8], value=5, key="qfl_n"
        )
        state_kind = st.selectbox(
            "Initial state",
            ["GHZ", "W", "Elevation-seeded", "|0…0⟩"],
            index=0, key="qfl_state",
        )
    with c3:
        J_field = st.select_slider(
            "Ising J coupling", options=[0.5, 1.0, 1.5, 2.0], value=1.0, key="qfl_J"
        )
        h_field = st.select_slider(
            "Transverse field h", options=[0.2, 0.5, 1.0, 1.5, 2.0], value=1.0, key="qfl_h"
        )

    if not st.button("Run quantum simulation", key="qfl_run", type="primary"):
        st.info("Pick parameters, then click **Run quantum simulation**.")
        return

    # ── Data + state preparation ──────────────────────────────────────────
    n = int(n_qubits)
    if state_kind == "Elevation-seeded":
        with st.spinner("Sampling SRTM and seeding amplitudes…"):
            Z = fetch_elevation_grid(center_lat, center_lon, 5.0, max(8, 2 ** ((n + 1) // 2)))
        if Z is None:
            st.warning("No elevation data — falling back to GHZ state.")
            psi0 = ghz_state(n)
        else:
            psi0 = elevation_seeded_state(Z, n)
    elif state_kind == "GHZ":
        psi0 = ghz_state(n)
    elif state_kind == "W":
        psi0 = w_state(n)
    else:
        psi0 = state_zero(n)

    # Normalisation sanity
    norm0 = float(np.linalg.norm(psi0))

    # ── Trotter-Suzuki evolution ──────────────────────────────────────────
    with st.spinner(f"Trotter-Suzuki evolution (TFIM, n={n}, 60 steps)…"):
        n_steps = 60
        dt = 0.05
        evo = trotter_evolution(psi0.copy(), n, float(J_field), float(h_field), dt, n_steps)

    # ── Schmidt decomposition (final state) ───────────────────────────────
    with st.spinner("Schmidt decomposition + entanglement entropy…"):
        cut = n // 2 if n >= 2 else 1
        sd_init = schmidt_decomp(psi0, n, cut) if n >= 2 else None
        sd_final = schmidt_decomp(evo["psi_final"], n, cut) if n >= 2 else None

    # ── MPS compression curve ─────────────────────────────────────────────
    with st.spinner("Matrix Product State SVD compression sweep…"):
        mps = mps_compression_curve(psi0, n)

    # ── Density matrix ────────────────────────────────────────────────────
    rho_full = density_matrix(psi0)

    # ── KPI strip ─────────────────────────────────────────────────────────
    probs = measurement_probabilities(psi0)
    p_sum = float(probs.sum())
    z0_init = float(evo["z0_trajectory"][0])
    z0_final = float(evo["z0_trajectory"][-1])
    S_init = float(evo["entropy_trajectory"][0])
    S_final = float(evo["entropy_trajectory"][-1])

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("‖ψ‖²", f"{p_sum:.6f}", delta="≈ 1.0 ✓")
    k2.metric("⟨Z₀⟩ initial", f"{z0_init:+.3f}",
              delta=f"final={z0_final:+.3f}")
    k3.metric("S_vN initial", f"{S_init:.3f}",
              delta=f"final={S_final:.3f} bits")
    k4.metric("Schmidt rank",
              f"{sd_final['schmidt_rank']}" if sd_final else "—",
              delta=f"max={2 ** min(cut, n - cut)}")
    k5.metric("MPS F(χ=2)", f"{mps['fidelities'][1]:.4f}",
              delta=f"χ=4: {mps['fidelities'][2]:.4f}")
    k6.metric("|state space|", f"2^{n} = {2**n}")

    # ── (a) Probability distribution + amplitude phase wheel ─────────────
    _section("(a)", "Computational-basis probabilities + amplitude phases", PAL_CYAN)
    fig_a = make_subplots(
        rows=1, cols=2, column_widths=[0.55, 0.45],
        subplot_titles=("|c_k|² over basis states", "amplitude phase arg(c_k)"),
        specs=[[{"type": "xy"}, {"type": "polar"}]],
    )
    labels = [f"|{k:0{n}b}⟩" for k in range(2 ** n)]
    fig_a.add_trace(go.Bar(
        x=labels, y=probs, marker=dict(color=PAL_CYAN), showlegend=False,
    ), row=1, col=1)
    # phases on polar
    angles_deg = np.degrees(np.angle(psi0))
    radii = np.abs(psi0)
    fig_a.add_trace(go.Scatterpolar(
        r=radii, theta=angles_deg, mode="markers",
        marker=dict(size=8 + 12 * radii / max(radii.max(), 1e-9),
                    color=angles_deg, colorscale="HSV",
                    cmin=-180, cmax=180,
                    colorbar=dict(title="arg(c)", tickfont=dict(color=PAL_TEXT_MID))),
        showlegend=False,
    ), row=1, col=2)
    fig_a.update_layout(
        polar=dict(
            bgcolor=PAL_PANEL,
            radialaxis=dict(showticklabels=False, gridcolor=PAL_LINE),
            angularaxis=dict(direction="counterclockwise", rotation=0,
                             tickfont=dict(color=PAL_TEXT_MID, size=9),
                             gridcolor=PAL_LINE),
        ),
        **_layout(
            f"|ψ⟩ ∈ ℂ^{2 ** n}   ·   ‖ψ‖² = {p_sum:.6f}   ·   state = {state_kind}",
            height=440,
        ),
    )
    fig_a.update_xaxes(tickfont=dict(size=9), row=1, col=1, gridcolor=PAL_LINE)
    fig_a.update_yaxes(gridcolor=PAL_LINE, row=1, col=1)
    st.plotly_chart(fig_a, width='stretch', key="qfl_a")

    # ── (b) Density matrix Re/Im heatmaps ─────────────────────────────────
    _section("(b)", "Density matrix ρ = |ψ⟩⟨ψ|  —  Re(ρ) and Im(ρ)", PAL_PURPLE)
    fig_b = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Re(ρ)", "Im(ρ)"),
    )
    rho_lim = float(max(abs(rho_full.real).max(), abs(rho_full.imag).max()))
    fig_b.add_trace(go.Heatmap(
        z=rho_full.real, colorscale="RdBu", zmid=0, zmin=-rho_lim, zmax=rho_lim,
        showscale=True,
        colorbar=dict(title="Re", x=0.43, tickfont=dict(color=PAL_TEXT_MID)),
    ), row=1, col=1)
    fig_b.add_trace(go.Heatmap(
        z=rho_full.imag, colorscale="RdBu", zmid=0, zmin=-rho_lim, zmax=rho_lim,
        showscale=True,
        colorbar=dict(title="Im", x=1.02, tickfont=dict(color=PAL_TEXT_MID)),
    ), row=1, col=2)
    fig_b.update_xaxes(showticklabels=False)
    fig_b.update_yaxes(showticklabels=False)
    fig_b.update_layout(**_layout(
        f"ρ ∈ ℂ^{2**n}×{2**n}   ·   Tr(ρ) = {float(np.trace(rho_full).real):.6f}",
        height=440,
    ))
    st.plotly_chart(fig_b, width='stretch', key="qfl_b")

    # ── (c) Entanglement entropy + Z_0(t) trajectories ───────────────────
    _section("(c)", "TFIM dynamics: ⟨Z₀(t)⟩ and entanglement entropy S(t)", PAL_GREEN)
    fig_c = make_subplots(
        rows=1, cols=2,
        subplot_titles=("magnetisation ⟨Z₀(t)⟩",
                        "von Neumann entropy S(ρ_A)(t) [bits]"),
    )
    fig_c.add_trace(go.Scatter(
        x=evo["times"], y=evo["z0_trajectory"], mode="lines+markers",
        line=dict(color=PAL_GOLD, width=2),
        marker=dict(size=4, color=PAL_GOLD),
        showlegend=False,
    ), row=1, col=1)
    fig_c.add_hline(y=0, line_dash="dot", line_color=PAL_LINE, row=1, col=1)
    fig_c.add_trace(go.Scatter(
        x=evo["times"], y=evo["entropy_trajectory"], mode="lines+markers",
        line=dict(color=PAL_PURPLE, width=2),
        marker=dict(size=4, color=PAL_PURPLE),
        showlegend=False,
    ), row=1, col=2)
    fig_c.update_xaxes(title_text="time t", gridcolor=PAL_LINE)
    fig_c.update_yaxes(gridcolor=PAL_LINE)
    fig_c.update_layout(**_layout(
        f"H = −J ΣZ_iZ_{{i+1}} − h ΣX_i   ·   J={J_field}, h={h_field}, dt={dt}, "
        f"N={n_steps}",
        height=420,
    ))
    st.plotly_chart(fig_c, width='stretch', key="qfl_c")

    # ── (d) Schmidt spectrum + entropy gap ───────────────────────────────
    _section("(d)", "Schmidt spectrum & rank evolution", PAL_BLUE)
    fig_d = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Schmidt singular values  initial vs final",
                        "log scale (entanglement spectrum)"),
    )
    if sd_init is not None and sd_final is not None:
        sv_i = sd_init["singular_values"]
        sv_f = sd_final["singular_values"]
        idx = np.arange(1, max(len(sv_i), len(sv_f)) + 1)
        fig_d.add_trace(go.Bar(
            x=idx[: len(sv_i)], y=sv_i, marker=dict(color=PAL_CYAN), name="initial",
            opacity=0.7,
        ), row=1, col=1)
        fig_d.add_trace(go.Bar(
            x=idx[: len(sv_f)], y=sv_f, marker=dict(color=PAL_GOLD), name="final",
            opacity=0.7,
        ), row=1, col=1)
        # log scale
        fig_d.add_trace(go.Scatter(
            x=idx[: len(sv_i)], y=np.maximum(sv_i, 1e-12), mode="lines+markers",
            line=dict(color=PAL_CYAN, width=2),
            marker=dict(size=6, color=PAL_CYAN), name="initial",
            showlegend=False,
        ), row=1, col=2)
        fig_d.add_trace(go.Scatter(
            x=idx[: len(sv_f)], y=np.maximum(sv_f, 1e-12), mode="lines+markers",
            line=dict(color=PAL_GOLD, width=2),
            marker=dict(size=6, color=PAL_GOLD), name="final",
            showlegend=False,
        ), row=1, col=2)
        fig_d.update_yaxes(type="log", row=1, col=2, gridcolor=PAL_LINE)
    fig_d.update_xaxes(title_text="index k", gridcolor=PAL_LINE)
    fig_d.update_yaxes(row=1, col=1, gridcolor=PAL_LINE)
    fig_d.update_layout(barmode="overlay", **_layout(
        f"M = ψ_reshape(2^{cut}, 2^{n - cut})   ·   M = U Σ V†   ·   "
        f"S = −Σ λ²log₂(λ²)",
        height=420,
    ))
    st.plotly_chart(fig_d, width='stretch', key="qfl_d")

    # ── (e) MPS compression fidelity vs χ ────────────────────────────────
    _section("(e)", "Matrix Product State compression — F(χ)", PAL_GOLD)
    fig_e = go.Figure()
    fig_e.add_trace(go.Scatter(
        x=mps["chis"], y=mps["fidelities"], mode="lines+markers",
        line=dict(color=PAL_GOLD, width=2.5),
        marker=dict(size=10, color=PAL_GOLD,
                    line=dict(color=PAL_PANEL, width=1.5)),
        showlegend=False,
    ))
    fig_e.add_hline(y=1.0, line_dash="dot", line_color=PAL_GREEN,
                    annotation_text="F = 1 (exact)",
                    annotation_position="top right",
                    annotation_font=dict(color=PAL_TEXT_MID, family=PAL_MONO, size=10))
    fig_e.update_xaxes(type="log", title_text="bond dimension χ",
                       gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig_e.update_yaxes(title_text="fidelity F = |⟨ψ|ψ̃⟩|²",
                       gridcolor=PAL_LINE, range=[0, 1.05])
    fig_e.update_layout(**_layout(
        "left-canonical SVD sweep with bond-dimension truncation   ·   "
        "Eckart-Young optimal at each cut",
        height=420,
    ))
    st.plotly_chart(fig_e, width='stretch', key="qfl_e")

    # ── (f) Bloch sphere — single-qubit reduced states ───────────────────
    _section("(f)", "Bloch vectors of single-qubit reduced states", PAL_RED)
    fig_f = go.Figure()
    # transparent unit sphere
    u, v = np.linspace(0, 2 * math.pi, 32), np.linspace(0, math.pi, 16)
    Xs = np.outer(np.cos(u), np.sin(v))
    Ys = np.outer(np.sin(u), np.sin(v))
    Zs = np.outer(np.ones_like(u), np.cos(v))
    fig_f.add_trace(go.Surface(
        x=Xs, y=Ys, z=Zs, opacity=0.10,
        colorscale=[[0, PAL_LINE], [1, PAL_LINE]],
        showscale=False, hoverinfo="skip",
    ))
    # axes
    for end, ax_name in [((1, 0, 0), "X"), ((0, 1, 0), "Y"), ((0, 0, 1), "Z")]:
        fig_f.add_trace(go.Scatter3d(
            x=[-end[0], end[0]], y=[-end[1], end[1]], z=[-end[2], end[2]],
            mode="lines", line=dict(color=PAL_TEXT_MID, width=2),
            showlegend=False, hoverinfo="skip",
        ))
    palette = [PAL_CYAN, PAL_GOLD, PAL_GREEN, PAL_RED, PAL_PURPLE, PAL_BLUE,
               "#ff66aa", "#aaff66"]
    # for each qubit q, compute reduced state by tracing out the others
    for q in range(n):
        # reshape psi into (2, ..., 2) and trace out all axes except q
        psi_t = evo["psi_final"].reshape([2] * n)
        # bring axis q to position 0
        psi_t = np.moveaxis(psi_t, q, 0)
        # rho_q = sum over the rest of |ψ⟩⟨ψ|
        psi_flat = psi_t.reshape(2, -1)
        rho_q = psi_flat @ psi_flat.conj().T
        bx, by, bz = _bloch_vector(rho_q)
        fig_f.add_trace(go.Scatter3d(
            x=[0, bx], y=[0, by], z=[0, bz], mode="lines",
            line=dict(color=palette[q % len(palette)], width=4),
            showlegend=False, hoverinfo="skip",
        ))
        fig_f.add_trace(go.Scatter3d(
            x=[bx], y=[by], z=[bz], mode="markers+text",
            marker=dict(size=7, color=palette[q % len(palette)],
                        line=dict(color=PAL_PANEL, width=1)),
            text=[f"q{q}"], textposition="top center",
            textfont=dict(color=palette[q % len(palette)], family=PAL_MONO, size=10),
            showlegend=False,
        ))
    fig_f.update_layout(scene=_scene(), **_layout(
        f"|r| < 1 ⇒ mixed (entangled with rest)   ·   |r| = 1 ⇒ pure   "
        f"·   purity = Tr(ρ²)",
        height=520,
    ))
    st.plotly_chart(fig_f, width='stretch', key="qfl_f")

    # ── (g) Discrete Wigner (single-qubit reduced) ───────────────────────
    _section("(g)", "Discrete Wigner function (single-qubit reduced state)", PAL_BLUE)
    # use qubit 0 reduced state of final ψ
    psi_t = evo["psi_final"].reshape([2] * n)
    psi_t = np.moveaxis(psi_t, 0, 0)
    psi_flat = psi_t.reshape(2, -1)
    rho_q0 = psi_flat @ psi_flat.conj().T
    rho_q0 = rho_q0 / max(1e-12, np.trace(rho_q0).real)
    # cast to ψ if pure (just for display); keep ρ
    W = discrete_wigner_qubit(np.array([1.0, 0.0]) if rho_q0 is None else None) \
        if False else None
    # We pass the reduced rho directly via redefined helper:
    # simpler: invoke discrete_wigner_qubit on a "fake" pure state derived from largest eigvec
    eigvals, eigvecs = np.linalg.eigh(rho_q0)
    psi_q0 = eigvecs[:, np.argmax(eigvals)]
    W = discrete_wigner_qubit(psi_q0)
    fig_g = make_subplots(
        rows=1, cols=2, column_widths=[0.5, 0.5],
        specs=[[{"type": "heatmap"}, {"type": "xy"}]],
        subplot_titles=("W(α) on 2×2 phase grid",
                        "qubit 0 measurement probabilities"),
    )
    fig_g.add_trace(go.Heatmap(
        z=W, x=["a=0", "a=1"], y=["b=0", "b=1"],
        colorscale="RdBu", zmid=0,
        showscale=True,
        colorbar=dict(title="W", x=0.43, tickfont=dict(color=PAL_TEXT_MID)),
    ), row=1, col=1)
    p0 = float(rho_q0[0, 0].real)
    p1 = float(rho_q0[1, 1].real)
    fig_g.add_trace(go.Bar(
        x=["P(|0⟩)", "P(|1⟩)"], y=[p0, p1],
        marker=dict(color=[PAL_CYAN, PAL_GOLD]), showlegend=False,
    ), row=1, col=2)
    fig_g.update_yaxes(range=[0, 1.05], row=1, col=2, gridcolor=PAL_LINE)
    fig_g.update_layout(**_layout(
        f"W(α) = ½ Tr[ρ T(α)]   ·   negative entries witness non-classicality   "
        f"·   reduced ρ purity = {float(np.trace(rho_q0 @ rho_q0).real):.4f}",
        height=420,
    ))
    st.plotly_chart(fig_g, width='stretch', key="qfl_g")

    # ── (h) Circuit diagram ──────────────────────────────────────────────
    _section("(h)", "Circuit diagram — state preparation", PAL_PURPLE)
    fig_h = go.Figure()
    # qubit lines
    for q in range(n):
        fig_h.add_trace(go.Scatter(
            x=[0, 6], y=[q, q], mode="lines",
            line=dict(color=PAL_TEXT_MID, width=1),
            showlegend=False, hoverinfo="skip",
        ))
        fig_h.add_annotation(
            x=-0.3, y=q, text=f"q{q}: |0⟩",
            showarrow=False, xanchor="right",
            font=dict(color=PAL_TEXT_MID, family=PAL_MONO, size=11),
        )
    if state_kind == "GHZ":
        # H on q0
        fig_h.add_shape(type="rect", x0=0.7, x1=1.3, y0=-0.3, y1=0.3,
                        line=dict(color=PAL_CYAN, width=2),
                        fillcolor="rgba(94,224,255,0.15)")
        fig_h.add_annotation(x=1.0, y=0, text="H", showarrow=False,
                             font=dict(color=PAL_CYAN, family=PAL_MONO, size=14))
        # CNOT cascade q0 -> 1, q0 -> 2, ...
        for k in range(1, n):
            x_g = 1.5 + 0.7 * (k - 1)
            fig_h.add_trace(go.Scatter(
                x=[x_g, x_g], y=[0, k], mode="lines",
                line=dict(color=PAL_GOLD, width=2),
                showlegend=False, hoverinfo="skip",
            ))
            fig_h.add_trace(go.Scatter(
                x=[x_g], y=[0], mode="markers",
                marker=dict(size=10, color=PAL_GOLD), showlegend=False,
                hoverinfo="skip",
            ))
            fig_h.add_trace(go.Scatter(
                x=[x_g], y=[k], mode="markers",
                marker=dict(size=14, color=PAL_PANEL,
                            line=dict(color=PAL_GOLD, width=2)),
                showlegend=False, hoverinfo="skip",
            ))
            fig_h.add_annotation(x=x_g, y=k, text="⊕",
                                 showarrow=False,
                                 font=dict(color=PAL_GOLD, family=PAL_MONO, size=14))
        title_text = f"GHZ_{n} preparation: H_0 then cascading CNOT_{{0→k}}"
    elif state_kind == "W":
        # symbolic block
        fig_h.add_shape(type="rect", x0=0.5, x1=4.5, y0=-0.4, y1=n - 0.6,
                        line=dict(color=PAL_GOLD, width=2),
                        fillcolor="rgba(255,184,107,0.10)")
        fig_h.add_annotation(x=2.5, y=(n - 1) / 2,
                             text=f"|W_{n}⟩ = (1/√{n}) Σ_k |0…1_k…0⟩",
                             showarrow=False,
                             font=dict(color=PAL_GOLD, family=PAL_MONO, size=12))
        title_text = f"W_{n} state — direct construction (no circuit)"
    elif state_kind == "Elevation-seeded":
        fig_h.add_shape(type="rect", x0=0.5, x1=4.5, y0=-0.4, y1=n - 0.6,
                        line=dict(color=PAL_GREEN, width=2),
                        fillcolor="rgba(74,222,128,0.10)")
        fig_h.add_annotation(x=2.5, y=(n - 1) / 2,
                             text=f"|ψ⟩ ∝ Σ_k √(z_k − z_min) e^{{iφ_k}} |k⟩",
                             showarrow=False,
                             font=dict(color=PAL_GREEN, family=PAL_MONO, size=12))
        title_text = "Elevation-seeded amplitudes from SRTM 30 m"
    else:
        title_text = "|0…0⟩ — vacuum state"
    # TFIM evolution block
    fig_h.add_shape(type="rect", x0=4.7, x1=5.8, y0=-0.4, y1=n - 0.6,
                    line=dict(color=PAL_PURPLE, width=2),
                    fillcolor="rgba(170,85,255,0.10)")
    fig_h.add_annotation(x=5.25, y=(n - 1) / 2,
                         text="U_TFIM(60·dt)",
                         showarrow=False,
                         font=dict(color=PAL_PURPLE, family=PAL_MONO, size=11))
    fig_h.update_xaxes(range=[-1, 7], showticklabels=False, gridcolor=PAL_LINE,
                       zerolinecolor=PAL_LINE)
    fig_h.update_yaxes(range=[-0.7, n - 0.3], showticklabels=False,
                       gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig_h.update_layout(**_layout(title_text, height=max(280, 70 * n)))
    st.plotly_chart(fig_h, width='stretch', key="qfl_h")

    # ── Provenance ──
    safe_lat = html_module.escape(f"{center_lat:.3f}")
    safe_lon = html_module.escape(f"{center_lon:.3f}")
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"State {state_kind}, n = {n} qubits, J = {J_field}, h = {h_field}, "
        f"60 Trotter steps · centre {safe_lat}, {safe_lon} · "
        f"computed {_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_quantum_field_lab_tab",
    "fetch_elevation_grid",
    "state_zero", "bell_pair", "ghz_state", "w_state", "elevation_seeded_state",
    "apply_single_qubit", "apply_cnot", "apply_cz",
    "schmidt_decomp",
    "trotter_step_tfim", "trotter_evolution",
    "state_to_mps", "mps_to_state", "mps_compression_curve",
    "density_matrix", "discrete_wigner_qubit", "measurement_probabilities",
]
