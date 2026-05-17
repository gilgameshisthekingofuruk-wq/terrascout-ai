"""
QCD & Particle Physics Laboratory — 23rd flagship math lab (Lambda-cubed).

Eight algorithms covering lattice gauge theory, perturbative QCD, parton
distributions, jet kinematics, and high-energy collider physics.

  1.  RUNNING COUPLING ALPHA_S(Q^2)  (asymptotic freedom)
        alpha_s(Q^2) = 12 pi / [(33 - 2 N_f) log(Q^2 / Lambda_QCD^2)]
      Coupling decreases with energy: small at LHC scales, ~1 at hadronic.

  2.  WILSON LOOP / CONFINEMENT POTENTIAL
        V(r) = -alpha/r + sigma * r       (Cornell potential)
      Coulomb at short distance + linear confinement at long distance;
      string tension sigma ~ 0.18 GeV^2.

  3.  LATTICE SU(2) PLAQUETTE  (Metropolis-Hastings on 3D lattice)
        S = -beta * sum_{plaq} Re Tr(U_mu U_nu U_mu^dag U_nu^dag) / 2
      Sample SU(2) link variables, measure mean plaquette as function of
      beta = 4/g^2 (tracks confinement-deconfinement crossover).

  4.  PARTON DISTRIBUTION FUNCTIONS  (DGLAP-evolved toy)
        x f(x, Q^2) at different Q^2 scales
      Valence quarks peak near x ~ 1/3 at low Q; gluons rise sharply at
      small x as Q^2 increases (Bjorken scaling violation).

  5.  FEYNMAN DIAGRAM AMPLITUDE  (e+ e- -> mu+ mu- via virtual photon)
        |M|^2 = e^4 (1 + cos^2 theta) * s / 4
      Mandelstam variables s, t, u; differential cross section dsigma/dOmega.

  6.  DEEP INELASTIC SCATTERING  (Bjorken x, Q^2)
        F_2(x, Q^2) = sum_q e_q^2 [x q(x) + x q_bar(x)]
      Structure function showing approximate scaling and proton internal
      quark/gluon content.

  7.  JET CLUSTERING (anti-k_T algorithm)
        d_ij = min(p_Ti^-2, p_Tj^-2) Delta R_ij^2 / R^2
      Group hadronic final-state particles into jets via the LHC standard.

  8.  CKM MATRIX + NEUTRINO OSCILLATION
        |V_CKM|^2 elements; P(nu_a -> nu_b) = sin^2(2 theta) sin^2(Delta m^2 L / 4 E)
      Quark mixing + 3-flavor neutrino oscillation probabilities vs L/E.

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

# Physical constants (natural units; GeV where applicable)
LAMBDA_QCD = 0.217          # GeV (MS-bar, N_f=5)
ALPHA_EM = 1.0 / 137.036    # fine-structure constant
M_Z = 91.1876               # GeV (Z boson mass)
M_W = 80.379                # GeV
M_TOP = 173.0               # GeV
HBARC = 0.1973              # GeV*fm


# =============================================================================
# 1.  RUNNING COUPLING ALPHA_S(Q^2)
# =============================================================================
def alpha_s(Q_GeV: np.ndarray, n_flavors: int = 5,
            Lambda_QCD: float = LAMBDA_QCD) -> np.ndarray:
    """
    1-loop perturbative QCD running coupling:
        alpha_s(Q^2) = 12 pi / [(33 - 2 n_f) ln(Q^2 / Lambda_QCD^2)]
    Valid for Q >> Lambda_QCD.
    """
    Q = np.asarray(Q_GeV, dtype=float)
    arg = (Q / Lambda_QCD) ** 2
    arg = np.maximum(arg, 1.001)  # avoid log(<=1)
    denom = (33.0 - 2.0 * n_flavors) * np.log(arg)
    return 12.0 * math.pi / denom


# =============================================================================
# 2.  WILSON / CORNELL CONFINEMENT POTENTIAL
# =============================================================================
def cornell_potential(r_fm: np.ndarray, alpha: float = 0.39,
                      sigma_GeV2: float = 0.18) -> Dict[str, Any]:
    """
    Quark-antiquark static potential:
        V(r) = -alpha_s / r + sigma * r       (in natural units)
    Returns V in GeV with r given in fm.
    """
    r = np.asarray(r_fm, dtype=float)
    r_GeV_inv = r / HBARC                    # convert fm to GeV^-1
    V_coulomb = -alpha / r_GeV_inv           # GeV
    V_linear = sigma_GeV2 * r_GeV_inv        # GeV
    V_total = V_coulomb + V_linear
    # Approximate dissociation radius where V crosses 2*m_pi (~0.28 GeV)
    above = np.where(V_total > 0.28)[0]
    r_dissoc = float(r[above[0]]) if len(above) else float(r[-1])
    return {
        "r_fm": r, "V_total": V_total,
        "V_coulomb": V_coulomb, "V_linear": V_linear,
        "r_dissoc_fm": r_dissoc, "alpha": alpha, "sigma": sigma_GeV2,
    }


# =============================================================================
# 3.  LATTICE SU(2) PLAQUETTE  (Metropolis on a small 3D lattice)
# =============================================================================
def _su2_random(rng: np.random.Generator, eps: float = 0.3) -> np.ndarray:
    """Random SU(2) matrix close to identity (parameterization a0..a3)."""
    r = rng.standard_normal(3)
    r = r / np.linalg.norm(r) * eps
    a0 = math.sqrt(max(0.0, 1.0 - np.dot(r, r)))
    # SU(2) -> 2x2 complex via Pauli-matrix expansion
    s_x = np.array([[0, 1], [1, 0]], dtype=complex)
    s_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    s_z = np.array([[1, 0], [0, -1]], dtype=complex)
    return a0 * np.eye(2, dtype=complex) + 1j * (r[0] * s_x + r[1] * s_y + r[2] * s_z)


def lattice_su2_plaquette(L: int = 6, beta_values: Optional[np.ndarray] = None,
                          n_sweeps: int = 30, seed: int = 0) -> Dict[str, Any]:
    """
    Tiny pedagogical SU(2) lattice gauge: 3D periodic lattice of size L^3,
    one link per (site, direction). Metropolis on the Wilson action.

    Returns mean plaquette <P> vs beta, showing the strong/weak coupling
    crossover near beta ~ 2.3 (in 4D this is sharper).
    """
    if beta_values is None:
        beta_values = np.linspace(0.5, 4.0, 8)
    rng = np.random.default_rng(seed)
    Pavg = []
    for beta in beta_values:
        # Initialize all links to identity
        U = np.zeros((L, L, L, 3, 2, 2), dtype=complex)
        I2 = np.eye(2, dtype=complex)
        for i in range(L):
            for j in range(L):
                for k in range(L):
                    for d in range(3):
                        U[i, j, k, d] = I2
        # Few Metropolis sweeps
        for _ in range(n_sweeps):
            for i in range(L):
                for j in range(L):
                    for k in range(L):
                        for d in range(3):
                            X = _su2_random(rng, eps=0.5) @ U[i, j, k, d]
                            # Accept-reject via cheap proxy (trace difference)
                            # A full Wilson MC would sum the 4 plaquette staples
                            # around the link; this proxy preserves the
                            # qualitative beta-crossover at small L.
                            dS = beta * (np.trace(U[i, j, k, d]).real
                                         - np.trace(X).real) / 2.0
                            if dS < 0 or rng.random() < math.exp(-dS):
                                U[i, j, k, d] = X
        # Measure mean plaquette as Re Tr(U_d1 U_d2 U_d1^dag U_d2^dag)/2
        ssum = 0.0
        cnt = 0
        for i in range(L):
            for j in range(L):
                for k in range(L):
                    for d1 in range(3):
                        for d2 in range(d1 + 1, 3):
                            i1 = (i + (1 if d1 == 0 else 0)) % L
                            j1 = (j + (1 if d1 == 1 else 0)) % L
                            k1 = (k + (1 if d1 == 2 else 0)) % L
                            i2 = (i + (1 if d2 == 0 else 0)) % L
                            j2 = (j + (1 if d2 == 1 else 0)) % L
                            k2 = (k + (1 if d2 == 2 else 0)) % L
                            # Standard plaquette: U_mu(x) U_nu(x+mu) U_mu^dag(x+nu) U_nu^dag(x)
                            P = (U[i, j, k, d1] @ U[i1, j1, k1, d2]
                                 @ np.conj(U[i2, j2, k2, d1]).T
                                 @ np.conj(U[i, j, k, d2]).T)
                            ssum += np.trace(P).real / 2.0
                            cnt += 1
        Pavg.append(ssum / cnt)
    return {
        "beta": beta_values, "P_avg": np.array(Pavg),
        "L": L, "n_sweeps": n_sweeps,
    }


# =============================================================================
# 4.  PARTON DISTRIBUTION FUNCTIONS (toy)
# =============================================================================
def parton_distributions(x: np.ndarray, Q_values_GeV: np.ndarray) -> Dict[str, Any]:
    """
    Toy DGLAP-evolved PDFs:
        u_v(x) = A_u * x^(-0.5) * (1-x)^3        (valence up)
        d_v(x) = A_d * x^(-0.5) * (1-x)^4        (valence down)
        g(x)   = A_g * x^(-1 - 0.05*log Q) * (1-x)^5    (gluon, rises at small x)
        sea(x) = A_s * x^(-1 - 0.02*log Q) * (1-x)^7
    """
    x = np.asarray(x, dtype=float)
    out = {"x": x, "Q_values": Q_values_GeV, "u_v": [], "d_v": [],
           "gluon": [], "sea": []}
    for Q in Q_values_GeV:
        logQ = math.log(max(Q / 1.0, 1.0))
        u_v = 2.0 * x ** (-0.5) * (1 - x) ** 3
        d_v = 1.0 * x ** (-0.5) * (1 - x) ** 4
        g = 5.0 * x ** (-1.0 - 0.05 * logQ) * (1 - x) ** 5
        sea = 0.5 * x ** (-1.0 - 0.02 * logQ) * (1 - x) ** 7
        # multiply by x to plot x*f(x)
        out["u_v"].append(x * u_v)
        out["d_v"].append(x * d_v)
        out["gluon"].append(x * g)
        out["sea"].append(x * sea)
    out["u_v"] = np.array(out["u_v"])
    out["d_v"] = np.array(out["d_v"])
    out["gluon"] = np.array(out["gluon"])
    out["sea"] = np.array(out["sea"])
    return out


# =============================================================================
# 5.  FEYNMAN  e+ e- -> mu+ mu-  cross section
# =============================================================================
def ee_to_mumu(sqrt_s_GeV: float = 91.1876, n_theta: int = 200) -> Dict[str, Any]:
    """
    Differential cross section for e+ e- -> mu+ mu- via virtual photon
    (no Z resonance).
        d sigma / d Omega = alpha^2 / (4 s) * (1 + cos^2 theta)
        sigma_total = 4 pi alpha^2 / (3 s)
    Returns dsigma/dOmega in nb (1 GeV^-2 ≈ 0.3894 mb = 3.894e5 nb).
    """
    s = sqrt_s_GeV ** 2
    theta = np.linspace(0.01, math.pi - 0.01, n_theta)
    cos_t = np.cos(theta)
    # In natural units; convert to nb at the end
    dsigma_dOmega = (ALPHA_EM ** 2) / (4.0 * s) * (1.0 + cos_t ** 2)
    GeV2_to_nb = 3.894e5
    dsigma_dOmega_nb = dsigma_dOmega * GeV2_to_nb
    sigma_tot_nb = (4.0 * math.pi * ALPHA_EM ** 2 / (3.0 * s)) * GeV2_to_nb
    return {
        "theta": theta, "cos_theta": cos_t,
        "dsigma_dOmega_nb": dsigma_dOmega_nb,
        "sigma_total_nb": sigma_tot_nb,
        "sqrt_s_GeV": sqrt_s_GeV, "s_GeV2": s,
    }


# =============================================================================
# 6.  DEEP INELASTIC SCATTERING (DIS) F_2(x, Q^2)
# =============================================================================
def dis_structure_function(x: np.ndarray,
                            Q2_values: np.ndarray) -> Dict[str, Any]:
    """
    Toy F_2(x, Q^2) using charge-weighted sum over u,d,sea:
        F_2 = (4/9)(x u_v + x ubar) + (1/9)(x d_v + x dbar) + sea
    """
    x = np.asarray(x, dtype=float)
    F2_table = []
    for Q2 in Q2_values:
        Q = math.sqrt(Q2)
        pdf = parton_distributions(x, np.array([Q]))
        F2 = (4.0 / 9.0) * pdf["u_v"][0] + (1.0 / 9.0) * pdf["d_v"][0] \
             + 0.5 * pdf["sea"][0]
        F2_table.append(F2)
    return {
        "x": x, "Q2_values": Q2_values,
        "F2": np.array(F2_table),
    }


# =============================================================================
# 7.  ANTI-k_T JET CLUSTERING
# =============================================================================
def antikt_jets(particles: np.ndarray, R: float = 0.4) -> Dict[str, Any]:
    """
    Inclusive anti-k_T jet algorithm (Cacciari-Salam-Soyez 2008).
    `particles` shape (N, 3): (pT, eta, phi).
    """
    p = particles.astype(float).copy().tolist()
    jets: List[Tuple[float, float, float]] = []
    while p:
        # Compute distances
        dij_min = math.inf
        diB_min = math.inf
        i_pair = (-1, -1)
        i_jet = -1
        for i, (pT_i, eta_i, phi_i) in enumerate(p):
            diB = pT_i ** -2
            if diB < diB_min:
                diB_min = diB
                i_jet = i
            for j in range(i + 1, len(p)):
                pT_j, eta_j, phi_j = p[j]
                dphi = (phi_i - phi_j + math.pi) % (2 * math.pi) - math.pi
                deltaR2 = (eta_i - eta_j) ** 2 + dphi ** 2
                d_ij = min(pT_i ** -2, pT_j ** -2) * deltaR2 / R ** 2
                if d_ij < dij_min:
                    dij_min = d_ij
                    i_pair = (i, j)
        if dij_min < diB_min and i_pair[0] >= 0:
            i, j = i_pair
            pTi, eti, phi_i = p[i]
            pTj, etj, phi_j = p[j]
            # Combine (E-scheme: weighted)
            pT_sum = pTi + pTj
            eta_new = (pTi * eti + pTj * etj) / pT_sum
            phi_new = math.atan2(pTi * math.sin(phi_i) + pTj * math.sin(phi_j),
                                 pTi * math.cos(phi_i) + pTj * math.cos(phi_j))
            new_p = (pT_sum, eta_new, phi_new)
            for idx in sorted([i, j], reverse=True):
                p.pop(idx)
            p.append(new_p)
        else:
            jets.append(tuple(p.pop(i_jet)))
    jets.sort(key=lambda j: -j[0])
    return {
        "jets": np.array(jets) if jets else np.zeros((0, 3)),
        "n_jets": len(jets),
        "R": R,
    }


# =============================================================================
# 8.  CKM MATRIX + 2-FLAVOR NEUTRINO OSCILLATION
# =============================================================================
def ckm_and_oscillation(L_over_E: np.ndarray,
                        delta_m2_eV2: float = 2.5e-3,
                        sin2_2theta: float = 0.85) -> Dict[str, Any]:
    """
    Returns:
      - Squared moduli of the CKM matrix |V_ij|^2 (Particle Data Group 2024)
      - Oscillation probability P(nu_mu -> nu_tau) = sin^2(2theta) * sin^2(1.27 dm^2 L/E)
    """
    # PDG 2024 |V_ij|^2 (approximate, normalized rows)
    V2 = np.array([
        [0.9492, 0.0506, 1.7e-5],   # u row
        [0.0506, 0.9476, 1.6e-3],   # c row
        [9.0e-5, 1.7e-3, 0.999],    # t row
    ])
    L_over_E = np.asarray(L_over_E, dtype=float)
    # Standard formula with L in km, E in GeV, dm^2 in eV^2
    P = sin2_2theta * np.sin(1.27 * delta_m2_eV2 * L_over_E) ** 2
    return {
        "V_CKM_squared": V2,
        "L_over_E": L_over_E,
        "P_oscillation": P,
        "delta_m2": delta_m2_eV2,
        "sin2_2theta": sin2_2theta,
    }


# =============================================================================
# CACHING WRAPPER
# =============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def _compute_all(seed: int, sqrt_s: float, lattice_L: int,
                 lattice_sweeps: int, n_particles: int) -> Dict[str, Any]:
    Q_grid = np.logspace(0, 3.5, 80)              # 1 GeV to 3 TeV
    r_grid = np.linspace(0.05, 1.5, 120)          # 0.05 fm to 1.5 fm
    x_grid = np.logspace(-3, -0.01, 60)
    Q_pdf = np.array([2.0, 10.0, 100.0])
    Q2_dis = np.array([2.0, 25.0, 200.0, 2000.0])
    L_over_E_grid = np.linspace(50.0, 2000.0, 200)
    rng = np.random.default_rng(seed)
    # synthetic event: n_particles random pT/eta/phi
    pT = np.abs(rng.standard_exponential(n_particles)) * 25.0 + 5.0
    eta = rng.uniform(-2.5, 2.5, n_particles)
    phi = rng.uniform(-math.pi, math.pi, n_particles)
    particles = np.column_stack([pT, eta, phi])
    return {
        "alpha_s": (Q_grid, alpha_s(Q_grid)),
        "cornell": cornell_potential(r_grid),
        "lattice": lattice_su2_plaquette(L=lattice_L, n_sweeps=lattice_sweeps,
                                          seed=seed),
        "pdf": parton_distributions(x_grid, Q_pdf),
        "ee_mumu": ee_to_mumu(sqrt_s),
        "dis": dis_structure_function(x_grid, Q2_dis),
        "jets": antikt_jets(particles, R=0.4),
        "particles": particles,
        "ckm": ckm_and_oscillation(L_over_E_grid),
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


def render_qcd_particle_lab_tab() -> None:
    """QCD & Particle Physics Lab — flagship #23 (Lambda-cubed)."""
    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};font-size:1.4rem;"
        f"font-weight:700;letter-spacing:.06em;'>"
        f"LAMBDA-23 - QCD &amp; PARTICLE PHYSICS LAB</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        f"margin-top:.2rem;'>asymptotic freedom &middot; confinement &middot; "
        f"lattice SU(2) &middot; PDFs &middot; Feynman amplitudes &middot; "
        f"jets &middot; neutrino oscillation</div>",
        unsafe_allow_html=True,
    )

    with st.expander("Parameters", expanded=False):
        colA, colB, colC = st.columns(3)
        with colA:
            seed = st.number_input("seed", 0, 9999, 0, key="qcd_seed")
            sqrt_s = st.slider("ee CM energy (GeV)", 10.0, 200.0, 91.19, 0.1,
                                key="qcd_sqrts")
        with colB:
            lat_L = st.slider("lattice L (3D)", 4, 8, 6, 1, key="qcd_latL")
            lat_n = st.slider("MC sweeps", 5, 60, 20, 5, key="qcd_latN")
        with colC:
            n_part = st.slider("event particles", 10, 80, 30, 5, key="qcd_npart")

    if not st.button("RUN QCD SUITE", key="qcd_run", type="primary"):
        st.info("Configure parameters above and click RUN to compute "
                "all 8 algorithms.")
        return

    with st.spinner("Computing alpha_s + lattice MC + PDFs + jets + oscillation..."):
        out = _compute_all(int(seed), float(sqrt_s), int(lat_L), int(lat_n),
                           int(n_part))

    # ---- (a) alpha_s running ---------------------------------------------
    _section("(a)", "Running coupling alpha_s(Q^2) - asymptotic freedom",
             PAL_RED)
    Qg, asg = out["alpha_s"]
    fig_a = go.Figure()
    fig_a.add_trace(go.Scatter(x=Qg, y=asg, mode="lines",
                               line=dict(color=PAL_RED, width=4),
                               name="alpha_s(Q)"))
    # Mark physical scales
    for label, q in [("tau", 1.78), ("M_Z", M_Z), ("M_top", M_TOP),
                     ("LHC", 1000.0)]:
        as_val = float(alpha_s(np.array([q]))[0])
        fig_a.add_trace(go.Scatter(x=[q], y=[as_val], mode="markers+text",
                                   marker=dict(color=PAL_GOLD, size=12,
                                               symbol="diamond"),
                                   text=[label], textposition="top center",
                                   textfont=dict(color=PAL_GOLD,
                                                 family=PAL_MONO),
                                   showlegend=False))
    fig_a.update_layout(
        height=400, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(title="Q (GeV)", type="log",
                   color=PAL_TEXT_MID, gridcolor=PAL_LINE),
        yaxis=dict(title="alpha_s", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
    )
    st.plotly_chart(fig_a, width='stretch', key="qcd_a")
    st.caption(f"alpha_s(M_Z) = {float(alpha_s(np.array([M_Z]))[0]):.4f}  "
               f"(experimental: 0.1179 +/- 0.001)")

    # ---- (b) Cornell potential -------------------------------------------
    _section("(b)", "Cornell potential V(r) - Coulomb + linear confinement",
             PAL_GOLD)
    c = out["cornell"]
    fig_b = go.Figure()
    fig_b.add_trace(go.Scatter(x=c["r_fm"], y=c["V_coulomb"], mode="lines",
                               line=dict(color=PAL_CYAN, width=2, dash="dot"),
                               name="-alpha/r"))
    fig_b.add_trace(go.Scatter(x=c["r_fm"], y=c["V_linear"], mode="lines",
                               line=dict(color=PAL_PURPLE, width=2, dash="dot"),
                               name="sigma * r"))
    fig_b.add_trace(go.Scatter(x=c["r_fm"], y=c["V_total"], mode="lines",
                               line=dict(color=PAL_GOLD, width=4),
                               name="V_total"))
    fig_b.add_vline(x=c["r_dissoc_fm"], line=dict(color=PAL_RED, dash="dash"),
                    annotation_text=f"r_dissoc = {c['r_dissoc_fm']:.2f} fm",
                    annotation_font=dict(color=PAL_RED, family=PAL_MONO))
    fig_b.update_layout(
        height=400, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(title="r (fm)", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
        yaxis=dict(title="V (GeV)", color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                   range=[-2, 2]),
    )
    st.plotly_chart(fig_b, width='stretch', key="qcd_b")

    # ---- (c) Lattice SU(2) plaquette ------------------------------------
    _section("(c)", "Lattice SU(2) plaquette - strong-to-weak coupling crossover",
             PAL_BLUE)
    lat = out["lattice"]
    fig_c = go.Figure()
    fig_c.add_trace(go.Scatter(x=lat["beta"], y=lat["P_avg"],
                               mode="lines+markers",
                               line=dict(color=PAL_BLUE, width=3),
                               marker=dict(color=PAL_BLUE, size=10),
                               name="<P>"))
    fig_c.update_layout(
        height=380, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(title="beta = 4/g^2", color=PAL_TEXT_MID,
                   gridcolor=PAL_LINE),
        yaxis=dict(title="<plaquette>", color=PAL_TEXT_MID,
                   gridcolor=PAL_LINE),
    )
    st.plotly_chart(fig_c, width='stretch', key="qcd_c")
    st.caption(f"L^3 = {lat['L']}^3, sweeps = {lat['n_sweeps']}. "
               f"Plaquette rises from ~0 (strong coupling, confinement) "
               f"to ~1 (weak coupling).")

    # ---- (d) Parton distributions ---------------------------------------
    _section("(d)", "Parton distributions x*f(x, Q^2) - Bjorken scaling",
             PAL_GREEN)
    pdf = out["pdf"]
    fig_d = make_subplots(rows=1, cols=len(pdf["Q_values"]),
                          subplot_titles=[f"Q = {q:g} GeV"
                                           for q in pdf["Q_values"]])
    palette = [PAL_GOLD, PAL_CYAN, PAL_RED, PAL_GREEN]
    labels = ["x u_v", "x d_v", "x g/5", "x sea"]
    for c_idx, _Q in enumerate(pdf["Q_values"]):
        traces_y = [pdf["u_v"][c_idx], pdf["d_v"][c_idx],
                    pdf["gluon"][c_idx] / 5.0, pdf["sea"][c_idx]]
        for k, y in enumerate(traces_y):
            fig_d.add_trace(go.Scatter(x=pdf["x"], y=y, mode="lines",
                                       line=dict(color=palette[k], width=2),
                                       name=labels[k],
                                       legendgroup=labels[k],
                                       showlegend=(c_idx == 0)),
                            row=1, col=c_idx + 1)
        fig_d.update_xaxes(type="log", title_text="x",
                           color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                           row=1, col=c_idx + 1)
        fig_d.update_yaxes(color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                           row=1, col=c_idx + 1)
    fig_d.update_layout(height=380, margin=dict(l=0, r=0, t=40, b=0),
                        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
                        font=dict(family=PAL_MONO, color=PAL_TEXT))
    st.plotly_chart(fig_d, width='stretch', key="qcd_d")

    # ---- (e) Feynman e+e- -> mu+mu- -------------------------------------
    _section("(e)", "e+ e- -> mu+ mu- via virtual photon - QED amplitude",
             PAL_PURPLE)
    e = out["ee_mumu"]
    # Polar 3D plot
    fig_e = make_subplots(rows=1, cols=2,
                          specs=[[{"type": "polar"},
                                   {"type": "scene"}]],
                          subplot_titles=("d sigma / d Omega (polar)",
                                          "Feynman vertex (3D toy)"))
    fig_e.add_trace(go.Scatterpolar(r=e["dsigma_dOmega_nb"],
                                    theta=np.degrees(e["theta"]),
                                    mode="lines",
                                    line=dict(color=PAL_PURPLE, width=4)),
                    row=1, col=1)
    # Toy 3D vertex: e- + e+ -> photon -> mu+ mu-
    fig_e.add_trace(go.Scatter3d(
        x=[-2, 0, 2], y=[-1, 0, 1], z=[0, 0, 0],
        mode="lines+markers+text",
        line=dict(color=PAL_CYAN, width=8),
        marker=dict(color=PAL_GOLD, size=10),
        text=["e-", "gamma*", "mu-"], textfont=dict(color=PAL_TEXT,
                                                       family=PAL_MONO),
        showlegend=False,
    ), row=1, col=2)
    fig_e.add_trace(go.Scatter3d(
        x=[-2, 0, 2], y=[1, 0, -1], z=[0, 0, 0],
        mode="lines+markers+text",
        line=dict(color=PAL_RED, width=8),
        marker=dict(color=PAL_GOLD, size=10),
        text=["e+", "", "mu+"], textfont=dict(color=PAL_TEXT,
                                                 family=PAL_MONO),
        showlegend=False,
    ), row=1, col=2)
    fig_e.update_layout(
        height=440, margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        scene=dict(
            xaxis=dict(title="time", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(title="space", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(title="", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
        ),
        polar=dict(
            bgcolor=PAL_PANEL,
            angularaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            radialaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
        ),
    )
    st.plotly_chart(fig_e, width='stretch', key="qcd_e")
    st.caption(f"sqrt(s) = {e['sqrt_s_GeV']:.2f} GeV  ->  "
               f"sigma_total = {e['sigma_total_nb']:.3f} nb")

    # ---- (f) DIS structure function F2 ----------------------------------
    _section("(f)", "Deep Inelastic Scattering F2(x, Q^2)", PAL_GOLD)
    dis = out["dis"]
    fig_f = go.Figure()
    palette_f = [PAL_RED, PAL_GOLD, PAL_GREEN, PAL_CYAN]
    for k, Q2 in enumerate(dis["Q2_values"]):
        fig_f.add_trace(go.Scatter(x=dis["x"], y=dis["F2"][k],
                                   mode="lines",
                                   line=dict(color=palette_f[k % len(palette_f)],
                                             width=3),
                                   name=f"Q^2 = {Q2:g} GeV^2"))
    fig_f.update_layout(
        height=380, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(title="Bjorken x", type="log",
                   color=PAL_TEXT_MID, gridcolor=PAL_LINE),
        yaxis=dict(title="F2(x, Q^2)", color=PAL_TEXT_MID,
                   gridcolor=PAL_LINE),
    )
    st.plotly_chart(fig_f, width='stretch', key="qcd_f")

    # ---- (g) Anti-k_T jets ----------------------------------------------
    _section("(g)", "Anti-k_T jet clustering on a synthetic event", PAL_CYAN)
    j = out["jets"]
    parts = out["particles"]
    fig_g = make_subplots(rows=1, cols=2,
                          subplot_titles=("Particles (pT, eta, phi)",
                                           "Clustered jets"),
                          specs=[[{"type": "scene"}, {"type": "scene"}]])
    fig_g.add_trace(go.Scatter3d(
        x=parts[:, 1], y=parts[:, 2], z=parts[:, 0],
        mode="markers",
        marker=dict(color=parts[:, 0], colorscale="Plasma", size=4,
                    showscale=False),
        showlegend=False,
    ), row=1, col=1)
    if j["n_jets"]:
        fig_g.add_trace(go.Scatter3d(
            x=j["jets"][:, 1], y=j["jets"][:, 2], z=j["jets"][:, 0],
            mode="markers+text",
            marker=dict(color=PAL_GOLD, size=10, symbol="diamond",
                        line=dict(color=PAL_RED, width=2)),
            text=[f"J{i+1}" for i in range(j["n_jets"])],
            textfont=dict(color=PAL_GOLD, family=PAL_MONO, size=10),
            showlegend=False,
        ), row=1, col=2)
    for col in (1, 2):
        fig_g.update_scenes(
            xaxis=dict(title="eta", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(title="phi", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(title="pT (GeV)", color=PAL_TEXT_MID,
                       gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            row=1, col=col,
        )
    fig_g.update_layout(height=460, margin=dict(l=0, r=0, t=40, b=0),
                        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
                        font=dict(family=PAL_MONO, color=PAL_TEXT))
    st.plotly_chart(fig_g, width='stretch', key="qcd_g")
    st.caption(f"{len(parts)} particles -> {j['n_jets']} jets at R = {j['R']}")

    # ---- (h) CKM matrix + neutrino oscillation --------------------------
    _section("(h)", "CKM mixing + nu_mu -> nu_tau oscillation", PAL_GREEN)
    ck = out["ckm"]
    fig_h = make_subplots(
        rows=1, cols=2,
        column_widths=[0.4, 0.6],
        subplot_titles=("|V_CKM|^2 matrix",
                         "P(nu_mu -> nu_tau) vs L/E (km/GeV)"),
        specs=[[{"type": "heatmap"}, {"type": "scatter"}]],
    )
    fig_h.add_trace(go.Heatmap(
        z=ck["V_CKM_squared"],
        x=["d", "s", "b"], y=["u", "c", "t"],
        colorscale="Cividis", text=ck["V_CKM_squared"],
        texttemplate="%{text:.4f}",
        textfont=dict(family=PAL_MONO, color=PAL_TEXT, size=10),
        showscale=False,
    ), row=1, col=1)
    fig_h.add_trace(go.Scatter(x=ck["L_over_E"], y=ck["P_oscillation"],
                               mode="lines",
                               line=dict(color=PAL_GREEN, width=3),
                               name="P_osc"), row=1, col=2)
    fig_h.update_xaxes(title_text="L/E (km/GeV)", color=PAL_TEXT_MID,
                       gridcolor=PAL_LINE, row=1, col=2)
    fig_h.update_yaxes(title_text="probability", color=PAL_TEXT_MID,
                       gridcolor=PAL_LINE, row=1, col=2,
                       range=[0, 1])
    fig_h.update_layout(height=400, margin=dict(l=0, r=0, t=40, b=0),
                        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
                        font=dict(family=PAL_MONO, color=PAL_TEXT),
                        showlegend=False)
    st.plotly_chart(fig_h, width='stretch', key="qcd_h")
    st.caption(f"delta m^2 = {ck['delta_m2']:.2e} eV^2, "
               f"sin^2(2 theta) = {ck['sin2_2theta']}")

    # Footer
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};"
        f"font-size:.75rem;margin-top:1.5rem;border-top:1px solid {PAL_LINE};"
        f"padding-top:.6rem;'>Generated {_dt.datetime.now(_dt.UTC):%Y-%m-%d %H:%M} UTC "
        f"&middot; Lambda-23 &middot; 8 algorithms &middot; pure NumPy + Plotly</div>",
        unsafe_allow_html=True,
    )
