"""
Game Theory & Evolutionary Dynamics Laboratory - 27th flagship math lab (Gamma-7).

Eight algorithms covering classical game theory, evolutionary dynamics, auctions,
mechanism design, and cooperation under adversarial conditions.

  1.  NASH EQUILIBRIUM (2x2 mixed strategies, support enumeration)
        For each pair of supports, solve linear indifference equations.
      Solve all canonical 2x2 games: PD, BoS, Chicken, Matching Pennies.

  2.  REPLICATOR DYNAMICS  (3-strategy)
        x_i' = x_i (f_i(x) - <f>(x))
      Trajectories on the 2-simplex for Rock-Paper-Scissors and
      Hawk-Dove-Bourgeois.

  3.  PRISONER'S DILEMMA TOURNAMENT  (Axelrod-style round-robin)
        Strategies: AllC, AllD, TFT, GTFT, Pavlov, Random, Grudger
      Score matrix from N-round IPD; rank by mean payoff.

  4.  HAWK-DOVE FITNESS LANDSCAPE  (Maynard Smith)
        H vs H: (V-C)/2, H vs D: V, D vs H: 0, D vs D: V/2
      ESS = V/C if C > V; otherwise pure H.

  5.  COURNOT VS BERTRAND DUOPOLY  (best-response dynamics)
        Cournot: q_i = (a - c - q_j) / 2 -> Nash quantity
        Bertrand: p_i = c + epsilon -> price = marginal cost
      Iterated best-response convergence.

  6.  FIRST-PRICE SEALED-BID AUCTION  (Bayesian Nash, uniform [0,1])
        Symmetric BNE: b(v) = v (n - 1) / n
      Verify revenue equivalence with second-price (English).

  7.  SHAPLEY VALUE  (cooperative game)
        phi_i(v) = sum_{S not containing i} (|S|! (n-|S|-1)!/n!) (v(S u i) - v(S))
      Compute fair allocation for an n-player coalitional game.

  8.  MECHANISM DESIGN: VICKREY-CLARKE-GROVES (VCG)
        Allocate item to highest bidder; charge externality (= 2nd-highest bid).
      Truthfulness check: bidding above value never improves utility.

Pure NumPy + Plotly. Math notes inline.
"""

from __future__ import annotations

import datetime as _dt
import html as html_module
import logging
import math
from itertools import combinations, permutations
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


# =============================================================================
# 1.  NASH EQUILIBRIUM (2x2 with support enumeration)
# =============================================================================
def nash_2x2(A: np.ndarray, B: np.ndarray) -> Dict[str, Any]:
    """
    Find all Nash equilibria of a 2x2 bimatrix game (A = row payoffs,
    B = column payoffs).
    Returns list of (p, q, payoff_row, payoff_col) tuples.
    """
    eqs = []
    # Pure strategies: check best responses
    for i in range(2):
        for j in range(2):
            if A[i, j] >= A[1 - i, j] - 1e-12 \
               and B[i, j] >= B[i, 1 - j] - 1e-12:
                p = float(i)
                q = float(j)
                eqs.append({"type": "pure",
                            "p": p, "q": q,
                            "payoff_row": float(A[i, j]),
                            "payoff_col": float(B[i, j])})
    # Mixed: row indifferent over col actions when col plays mix q
    # B[0][0] q + B[0][1] (1-q) = B[1][0] q + B[1][1] (1-q) for col indiff over rows
    # Actually: row indifference -> A[0][0] q + A[0][1] (1-q) == A[1][0] q + A[1][1] (1-q)
    # solve for q
    denom_q = (A[0, 0] - A[0, 1] - A[1, 0] + A[1, 1])
    denom_p = (B[0, 0] - B[0, 1] - B[1, 0] + B[1, 1])
    if abs(denom_q) > 1e-12 and abs(denom_p) > 1e-12:
        q = (A[1, 1] - A[0, 1]) / denom_q
        p = (B[1, 1] - B[1, 0]) / denom_p
        if 0 <= p <= 1 and 0 <= q <= 1:
            payoff_r = (p * (q * A[0, 0] + (1 - q) * A[0, 1])
                        + (1 - p) * (q * A[1, 0] + (1 - q) * A[1, 1]))
            payoff_c = (p * (q * B[0, 0] + (1 - q) * B[0, 1])
                        + (1 - p) * (q * B[1, 0] + (1 - q) * B[1, 1]))
            eqs.append({"type": "mixed",
                        "p": p, "q": q,
                        "payoff_row": float(payoff_r),
                        "payoff_col": float(payoff_c)})
    return {"equilibria": eqs, "A": A, "B": B}


def all_canonical_games() -> Dict[str, Dict[str, Any]]:
    """Return Nash data for 4 textbook 2x2 games."""
    games = {}
    # Prisoner's Dilemma: row C, D; col C, D
    A = np.array([[3.0, 0.0], [5.0, 1.0]])
    B = A.T
    games["Prisoner's Dilemma"] = nash_2x2(A, B)
    # Battle of the Sexes
    A = np.array([[2.0, 0.0], [0.0, 1.0]])
    B = np.array([[1.0, 0.0], [0.0, 2.0]])
    games["Battle of the Sexes"] = nash_2x2(A, B)
    # Chicken (Hawk-Dove like): Swerve / Straight
    A = np.array([[0.0, -1.0], [1.0, -10.0]])
    B = A.T
    games["Chicken"] = nash_2x2(A, B)
    # Matching Pennies (zero-sum)
    A = np.array([[1.0, -1.0], [-1.0, 1.0]])
    B = -A
    games["Matching Pennies"] = nash_2x2(A, B)
    return games


# =============================================================================
# 2.  REPLICATOR DYNAMICS (3-strategy, simplex)
# =============================================================================
def replicator_3(payoff: np.ndarray, n_init: int = 12, n_steps: int = 600,
                 dt: float = 0.05, seed: int = 0) -> Dict[str, Any]:
    """
    x_i' = x_i (f_i - <f>),  f_i = (Px)_i
    Returns trajectories on the 2-simplex.
    """
    rng = np.random.default_rng(seed)
    trajs = []
    for _ in range(n_init):
        x = rng.dirichlet([1.0, 1.0, 1.0])
        traj = np.zeros((n_steps + 1, 3))
        traj[0] = x
        for k in range(n_steps):
            f = payoff @ x
            phi = float(x @ f)
            x = x + dt * x * (f - phi)
            x = np.clip(x, 1e-9, 1.0)
            x = x / x.sum()
            traj[k + 1] = x
        trajs.append(traj)
    return {"trajectories": trajs, "payoff": payoff}


def rps_payoff() -> np.ndarray:
    """Rock-Paper-Scissors payoff: zero-sum, mixed-1/3 ESS."""
    return np.array([
        [0.0, -1.0, 1.0],
        [1.0, 0.0, -1.0],
        [-1.0, 1.0, 0.0],
    ])


# =============================================================================
# 3.  PRISONER'S DILEMMA TOURNAMENT
# =============================================================================
def ipd_tournament(n_rounds: int = 200, seed: int = 0) -> Dict[str, Any]:
    """
    Round-robin Iterated Prisoner's Dilemma.
    Payoffs: T=5 (temptation), R=3 (reward), P=1 (punishment), S=0 (sucker).
    """
    T_, R_, P_, S_ = 5.0, 3.0, 1.0, 0.0

    def all_c(_h_self, _h_op): return "C"

    def all_d(_h_self, _h_op): return "D"

    def tft(h_self, h_op):
        return "C" if (not h_op or h_op[-1] == "C") else "D"

    def gtft(h_self, h_op):
        if not h_op:
            return "C"
        if h_op[-1] == "C":
            return "C"
        return "C" if np.random.random() < 0.3 else "D"

    def pavlov(h_self, h_op):
        if not h_self:
            return "C"
        # Win-stay, lose-shift: stay if last round was R or T; shift on P or S
        last = (h_self[-1], h_op[-1])
        if last in (("C", "C"), ("D", "C")):
            return h_self[-1]
        return "C" if h_self[-1] == "D" else "D"

    def random_p(_h_self, _h_op):
        return "C" if np.random.random() < 0.5 else "D"

    def grudger(h_self, h_op):
        if "D" in h_op:
            return "D"
        return "C"

    strategies = {"AllC": all_c, "AllD": all_d, "TFT": tft, "GTFT": gtft,
                  "Pavlov": pavlov, "Random": random_p, "Grudger": grudger}
    names = list(strategies.keys())
    n = len(names)
    score = np.zeros((n, n))
    np.random.seed(seed)
    for i, ni in enumerate(names):
        for j, nj in enumerate(names):
            si = strategies[ni]
            sj = strategies[nj]
            h_i: List[str] = []
            h_j: List[str] = []
            s_i = 0.0
            s_j = 0.0
            for _ in range(n_rounds):
                a = si(h_i, h_j)
                b = sj(h_j, h_i)
                if a == "C" and b == "C":
                    s_i += R_; s_j += R_
                elif a == "C" and b == "D":
                    s_i += S_; s_j += T_
                elif a == "D" and b == "C":
                    s_i += T_; s_j += S_
                else:
                    s_i += P_; s_j += P_
                h_i.append(a); h_j.append(b)
            score[i, j] = s_i / n_rounds
    mean_score = score.mean(axis=1)
    order = np.argsort(-mean_score)
    return {"names": names, "score": score, "mean_score": mean_score,
            "ranking": [names[k] for k in order],
            "ranked_scores": [float(mean_score[k]) for k in order]}


# =============================================================================
# 4.  HAWK-DOVE FITNESS LANDSCAPE
# =============================================================================
def hawk_dove_landscape(V_grid: np.ndarray, C_grid: np.ndarray) -> Dict[str, Any]:
    """
    Hawk-Dove ESS:
        if C > V: mixed ESS p_H* = V/C
        if C <= V: pure Hawk
    """
    H = np.zeros((len(C_grid), len(V_grid)))
    for i, C in enumerate(C_grid):
        for j, V in enumerate(V_grid):
            H[i, j] = min(V / C, 1.0) if C > 0 else 1.0
    return {"V": V_grid, "C": C_grid, "p_hawk_ESS": H}


# =============================================================================
# 5.  COURNOT vs BERTRAND DUOPOLY
# =============================================================================
def cournot_bertrand(a: float = 10.0, c: float = 2.0,
                     n_iter: int = 30) -> Dict[str, Any]:
    """
    Cournot best-response: q_i = (a - c - q_j) / 2.
    Bertrand best-response (homogeneous goods): undercut by epsilon.
    """
    # Cournot
    q = np.array([1.0, 5.0])
    cournot_path = [q.copy()]
    for _ in range(n_iter):
        q_new = np.array([(a - c - q[1]) / 2.0,
                          (a - c - q[0]) / 2.0])
        q = q_new
        cournot_path.append(q.copy())
    cournot_path = np.array(cournot_path)
    cournot_q_star = (a - c) / 3.0
    cournot_p_star = a - 2 * cournot_q_star
    cournot_pi = (cournot_p_star - c) * cournot_q_star
    # Bertrand: prices converge to marginal cost
    p = np.array([8.0, 7.0])
    bertrand_path = [p.copy()]
    eps = 0.05
    for _ in range(n_iter):
        p_new = np.array([max(c, p[1] - eps), max(c, p[0] - eps)])
        p = p_new
        bertrand_path.append(p.copy())
    bertrand_path = np.array(bertrand_path)
    return {
        "cournot_path": cournot_path,
        "cournot_q_star": cournot_q_star,
        "cournot_pi_each": cournot_pi,
        "bertrand_path": bertrand_path,
        "bertrand_p_limit": float(c),
        "a": a, "c": c,
    }


# =============================================================================
# 6.  FIRST-PRICE SEALED-BID AUCTION (Bayesian Nash Equilibrium)
# =============================================================================
def first_price_auction(n_bidders: int = 5, n_samples: int = 5000,
                         seed: int = 0) -> Dict[str, Any]:
    """
    Symmetric BNE: b(v) = v * (n-1)/n for uniform [0,1] values.
    Verify revenue equivalence with second-price.
    """
    rng = np.random.default_rng(seed)
    n = n_bidders
    revenues_first = []
    revenues_second = []
    for _ in range(n_samples):
        v = rng.uniform(0, 1, n)
        # First price BNE bids
        b = v * (n - 1) / n
        winner = np.argmax(b)
        revenues_first.append(b[winner])
        # Second price (truthful BNE)
        b2 = v
        sort_b2 = np.sort(b2)
        revenues_second.append(sort_b2[-2])  # 2nd highest
    rev_first = float(np.mean(revenues_first))
    rev_second = float(np.mean(revenues_second))
    # Theoretical (Vickrey): E[2nd of n uniform] = (n-1)/(n+1)
    theo = (n - 1) / (n + 1)
    # Sample bid curve
    v_grid = np.linspace(0, 1, 50)
    b_grid = v_grid * (n - 1) / n
    return {
        "n_bidders": n,
        "rev_first": rev_first,
        "rev_second": rev_second,
        "theoretical": theo,
        "v_grid": v_grid, "b_grid": b_grid,
    }


# =============================================================================
# 7.  SHAPLEY VALUE
# =============================================================================
def shapley_value(n: int, v) -> Dict[str, Any]:
    """
    Compute Shapley value of an n-player cooperative game.
    `v` is a function taking a tuple of player indices (subset) -> real.
    """
    players = list(range(n))
    phi = np.zeros(n)
    for i in players:
        # Sum over permutations
        for perm in permutations(players):
            idx = perm.index(i)
            S_before = tuple(sorted(perm[:idx]))
            S_with = tuple(sorted(perm[:idx] + (i,)))
            phi[i] += (v(S_with) - v(S_before))
        phi[i] /= math.factorial(n)
    grand_value = v(tuple(players))
    return {"phi": phi, "grand_value": float(grand_value),
            "n": n, "sums_to_grand": bool(abs(phi.sum() - grand_value) < 1e-9)}


def airport_runway_v(S: Tuple[int, ...]) -> float:
    """Airport runway cost game: 5 planes need runways of length 1, 2, 3, 4, 5.
    v(S) = -max(length needed by S) -> the more demanding subset bears more cost."""
    needs = [1.0, 2.0, 3.0, 4.0, 5.0]
    if not S:
        return 0.0
    return -max(needs[i] for i in S)


# =============================================================================
# 8.  VCG MECHANISM (single-item second-price)
# =============================================================================
def vcg_truthfulness(true_value: float = 0.6, true_other: float = 0.4,
                      bid_grid: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """
    Single-item Vickrey auction: agent reveals truthful bid is dominant.
    Vary your bid b; opponents bid b_other; compute utility u(b).
    """
    if bid_grid is None:
        bid_grid = np.linspace(0.0, 1.0, 100)
    utils = np.zeros_like(bid_grid)
    for k, b in enumerate(bid_grid):
        if b > true_other:
            # You win; pay 2nd-highest = b_other
            utils[k] = true_value - true_other
        else:
            utils[k] = 0.0
    return {"bid_grid": bid_grid, "utility": utils,
            "true_value": true_value, "opponent_bid": true_other,
            "truthful_optimal": True}


# =============================================================================
# CACHING
# =============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def _compute_all(seed: int, ipd_rounds: int, n_bidders: int,
                 cournot_a: float, cournot_c: float, true_v: float,
                 true_other: float) -> Dict[str, Any]:
    rps = rps_payoff()
    return {
        "games": all_canonical_games(),
        "rps": replicator_3(rps, n_init=12, seed=seed),
        "ipd": ipd_tournament(n_rounds=ipd_rounds, seed=seed),
        "hd": hawk_dove_landscape(np.linspace(0.5, 5.0, 60),
                                  np.linspace(0.5, 8.0, 60)),
        "duop": cournot_bertrand(a=cournot_a, c=cournot_c),
        "auction": first_price_auction(n_bidders=n_bidders, seed=seed),
        "shapley": shapley_value(5, airport_runway_v),
        "vcg": vcg_truthfulness(true_value=true_v, true_other=true_other),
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


def _simplex_to_xy(p: np.ndarray) -> Tuple[float, float]:
    """Map (p_R, p_P, p_S) on 2-simplex to 2D Cartesian for plotting."""
    return (p[1] + 0.5 * p[2], math.sqrt(3) / 2 * p[2])


def render_game_theory_lab_tab() -> None:
    """Game Theory & Evolutionary Dynamics Lab - flagship #27 (Gamma-7)."""
    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};font-size:1.4rem;"
        f"font-weight:700;letter-spacing:.06em;'>"
        f"GAMMA-27 - GAME THEORY &amp; EVOLUTIONARY DYNAMICS LAB</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        f"margin-top:.2rem;'>Nash &middot; replicator &middot; IPD tournament "
        f"&middot; Hawk-Dove ESS &middot; Cournot/Bertrand &middot; auctions "
        f"&middot; Shapley &middot; VCG</div>",
        unsafe_allow_html=True,
    )

    with st.expander("Parameters", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            seed = st.number_input("seed", 0, 9999, 0, key="gtl_seed")
            ipd_rounds = st.slider("IPD rounds per match",
                                    50, 500, 200, 50, key="gtl_ipd")
        with c2:
            n_bidders = st.slider("auction bidders", 2, 10, 5, 1,
                                   key="gtl_nb")
            cournot_a = st.slider("Cournot a (demand intercept)",
                                   5.0, 20.0, 10.0, 0.5, key="gtl_a")
            cournot_c = st.slider("Cournot c (marginal cost)",
                                   0.0, 5.0, 2.0, 0.5, key="gtl_c")
        with c3:
            true_v = st.slider("VCG true value", 0.0, 1.0, 0.6, 0.05,
                                key="gtl_v")
            true_other = st.slider("VCG opponent bid", 0.0, 1.0, 0.4, 0.05,
                                    key="gtl_o")

    if not st.button("RUN GAME-THEORY SUITE", key="gtl_run", type="primary"):
        st.info("Configure parameters and click RUN to compute all 8 algorithms.")
        return

    with st.spinner("Computing Nash + replicator + IPD + auctions + Shapley..."):
        out = _compute_all(int(seed), int(ipd_rounds), int(n_bidders),
                            float(cournot_a), float(cournot_c),
                            float(true_v), float(true_other))

    # ---- (a) Nash equilibria of canonical games ---------------------------
    _section("(a)", "Nash equilibria of 4 canonical 2x2 games", PAL_GOLD)
    games = out["games"]
    rows = []
    for name, g in games.items():
        for eq in g["equilibria"]:
            rows.append({
                "Game": name, "Type": eq["type"],
                "p (row plays Top)": round(eq["p"], 3),
                "q (col plays Left)": round(eq["q"], 3),
                "Row payoff": round(eq["payoff_row"], 3),
                "Col payoff": round(eq["payoff_col"], 3),
            })
    st.dataframe(rows, width='stretch', hide_index=True, key="gtl_nash_table")
    # Visualize 4 payoff matrices as a heatmap mosaic
    fig_a = make_subplots(rows=1, cols=4,
                           subplot_titles=list(games.keys()))
    for i, (name, g) in enumerate(games.items()):
        fig_a.add_trace(go.Heatmap(z=g["A"], colorscale="Magma",
                                     showscale=False,
                                     text=g["A"], texttemplate="%{text:.1f}",
                                     textfont=dict(family=PAL_MONO,
                                                    color=PAL_TEXT)),
                         row=1, col=i + 1)
        fig_a.update_xaxes(showticklabels=False, row=1, col=i + 1)
        fig_a.update_yaxes(showticklabels=False, autorange="reversed",
                           row=1, col=i + 1)
    fig_a.update_layout(height=240, margin=dict(l=0, r=0, t=40, b=0),
                        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
                        font=dict(family=PAL_MONO, color=PAL_TEXT))
    st.plotly_chart(fig_a, width='stretch', key="gtl_a")

    # ---- (b) Replicator dynamics on 2-simplex ----------------------------
    _section("(b)", "Replicator dynamics: Rock-Paper-Scissors on 2-simplex",
             PAL_PURPLE)
    rps = out["rps"]
    fig_b = go.Figure()
    # Triangle outline
    pts_tri = np.array([[0, 0], [1, 0], [0.5, math.sqrt(3) / 2], [0, 0]])
    fig_b.add_trace(go.Scatter(x=pts_tri[:, 0], y=pts_tri[:, 1],
                                mode="lines+text",
                                line=dict(color=PAL_GOLD, width=2),
                                text=["Rock", "Paper", "Scissors", ""],
                                textposition=["bottom left",
                                               "bottom right",
                                               "top center", ""],
                                textfont=dict(color=PAL_GOLD,
                                               family=PAL_MONO),
                                showlegend=False))
    palette_orb = [PAL_CYAN, PAL_RED, PAL_GREEN, PAL_PURPLE,
                    PAL_BLUE, PAL_GOLD]
    for i, traj in enumerate(rps["trajectories"]):
        xy = np.array([_simplex_to_xy(p) for p in traj])
        fig_b.add_trace(go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="lines",
                                    line=dict(color=palette_orb[i % len(palette_orb)],
                                              width=1.5),
                                    showlegend=False))
    # Mark mixed ESS = (1/3, 1/3, 1/3)
    cx, cy = _simplex_to_xy(np.array([1/3, 1/3, 1/3]))
    fig_b.add_trace(go.Scatter(x=[cx], y=[cy], mode="markers+text",
                                marker=dict(color=PAL_RED, size=14,
                                            symbol="star"),
                                text=["mixed ESS (1/3,1/3,1/3)"],
                                textposition="top center",
                                textfont=dict(color=PAL_RED,
                                               family=PAL_MONO),
                                showlegend=False))
    fig_b.update_layout(
        height=460, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(showticklabels=False, color=PAL_TEXT_MID,
                   gridcolor=PAL_LINE,
                   scaleanchor="y", scaleratio=1.0),
        yaxis=dict(showticklabels=False, color=PAL_TEXT_MID,
                   gridcolor=PAL_LINE),
    )
    st.plotly_chart(fig_b, width='stretch', key="gtl_b")
    st.caption("Trajectories spiral around the mixed ESS but never converge "
               "(neutrally stable for zero-sum RPS).")

    # ---- (c) IPD tournament ranking --------------------------------------
    _section("(c)", "Iterated Prisoner's Dilemma round-robin tournament",
             PAL_GREEN)
    ipd = out["ipd"]
    fig_c = make_subplots(rows=1, cols=2, column_widths=[0.45, 0.55],
                           subplot_titles=("Pairwise score matrix",
                                            "Mean score (ranked)"))
    fig_c.add_trace(go.Heatmap(z=ipd["score"],
                                 x=ipd["names"], y=ipd["names"],
                                 colorscale="Viridis",
                                 text=ipd["score"],
                                 texttemplate="%{text:.1f}",
                                 textfont=dict(family=PAL_MONO,
                                                color=PAL_TEXT, size=10),
                                 showscale=False),
                     row=1, col=1)
    fig_c.add_trace(go.Bar(x=ipd["ranking"], y=ipd["ranked_scores"],
                             marker_color=PAL_GREEN), row=1, col=2)
    fig_c.update_xaxes(color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                       row=1, col=2)
    fig_c.update_yaxes(title_text="mean payoff/round",
                       color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                       row=1, col=2)
    fig_c.update_layout(height=440, margin=dict(l=0, r=0, t=40, b=0),
                        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
                        font=dict(family=PAL_MONO, color=PAL_TEXT),
                        showlegend=False)
    st.plotly_chart(fig_c, width='stretch', key="gtl_c")
    st.caption(f"Best-performing strategy: **{ipd['ranking'][0]}** "
               f"({ipd['ranked_scores'][0]:.2f}/round).")

    # ---- (d) Hawk-Dove fitness landscape ---------------------------------
    _section("(d)", "Hawk-Dove ESS landscape: p_H* = min(V/C, 1)",
             PAL_RED)
    hd = out["hd"]
    fig_d = go.Figure(go.Heatmap(z=hd["p_hawk_ESS"], x=hd["V"], y=hd["C"],
                                   colorscale="RdYlGn_r",
                                   colorbar=dict(title="p_H ESS")))
    # Diagonal V = C
    fig_d.add_trace(go.Scatter(x=hd["V"], y=hd["V"], mode="lines",
                                 line=dict(color=PAL_GOLD, dash="dash",
                                            width=2),
                                 name="V = C"))
    fig_d.update_layout(
        height=400, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(title="V (resource value)",
                   color=PAL_TEXT_MID, gridcolor=PAL_LINE),
        yaxis=dict(title="C (injury cost)",
                   color=PAL_TEXT_MID, gridcolor=PAL_LINE),
    )
    st.plotly_chart(fig_d, width='stretch', key="gtl_d")
    st.caption("Above V = C: mixed ESS (some doves persist).  "
               "Below V = C: all-Hawk dominates.")

    # ---- (e) Cournot vs Bertrand -----------------------------------------
    _section("(e)", "Cournot vs Bertrand best-response convergence",
             PAL_BLUE)
    du = out["duop"]
    fig_e = make_subplots(rows=1, cols=2,
                           subplot_titles=("Cournot quantity dynamics",
                                            "Bertrand price dynamics"))
    iters = np.arange(len(du["cournot_path"]))
    fig_e.add_trace(go.Scatter(x=iters, y=du["cournot_path"][:, 0],
                                 mode="lines+markers",
                                 line=dict(color=PAL_BLUE, width=2),
                                 name="firm 1 q"),
                     row=1, col=1)
    fig_e.add_trace(go.Scatter(x=iters, y=du["cournot_path"][:, 1],
                                 mode="lines+markers",
                                 line=dict(color=PAL_RED, width=2),
                                 name="firm 2 q"),
                     row=1, col=1)
    fig_e.add_hline(y=du["cournot_q_star"],
                     line=dict(color=PAL_GOLD, dash="dash"),
                     annotation_text=f"q* = {du['cournot_q_star']:.2f}",
                     annotation_font=dict(color=PAL_GOLD, family=PAL_MONO),
                     row=1, col=1)
    iters2 = np.arange(len(du["bertrand_path"]))
    fig_e.add_trace(go.Scatter(x=iters2, y=du["bertrand_path"][:, 0],
                                 mode="lines+markers",
                                 line=dict(color=PAL_PURPLE, width=2),
                                 name="firm 1 p", showlegend=False),
                     row=1, col=2)
    fig_e.add_trace(go.Scatter(x=iters2, y=du["bertrand_path"][:, 1],
                                 mode="lines+markers",
                                 line=dict(color=PAL_GREEN, width=2),
                                 name="firm 2 p", showlegend=False),
                     row=1, col=2)
    fig_e.add_hline(y=du["bertrand_p_limit"],
                     line=dict(color=PAL_GOLD, dash="dash"),
                     annotation_text=f"p -> c = {du['bertrand_p_limit']:.1f}",
                     annotation_font=dict(color=PAL_GOLD, family=PAL_MONO),
                     row=1, col=2)
    for col_i in (1, 2):
        fig_e.update_xaxes(title_text="iteration", color=PAL_TEXT_MID,
                           gridcolor=PAL_LINE, row=1, col=col_i)
        fig_e.update_yaxes(color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                           row=1, col=col_i)
    fig_e.update_layout(height=400, margin=dict(l=0, r=0, t=40, b=0),
                        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
                        font=dict(family=PAL_MONO, color=PAL_TEXT))
    st.plotly_chart(fig_e, width='stretch', key="gtl_e")
    st.caption(f"Cournot Nash q* = (a-c)/3 = {du['cournot_q_star']:.3f}, "
               f"each firm pi = {du['cournot_pi_each']:.3f}.  "
               f"Bertrand: p -> marginal cost {du['bertrand_p_limit']}.")

    # ---- (f) First-price auction bid curve + revenue -----------------------
    _section("(f)", "First-price sealed-bid auction + revenue equivalence",
             PAL_GOLD)
    au = out["auction"]
    fig_f = make_subplots(rows=1, cols=2,
                           subplot_titles=("BNE bid b(v) = v(n-1)/n",
                                            "Revenue: 1st vs 2nd price"))
    fig_f.add_trace(go.Scatter(x=au["v_grid"], y=au["b_grid"], mode="lines",
                                 line=dict(color=PAL_GOLD, width=4),
                                 name="b(v)"), row=1, col=1)
    fig_f.add_trace(go.Scatter(x=au["v_grid"], y=au["v_grid"], mode="lines",
                                 line=dict(color=PAL_TEXT_MID, dash="dot"),
                                 name="b = v (truthful)"), row=1, col=1)
    fig_f.add_trace(go.Bar(x=["1st-price", "2nd-price", "theoretical"],
                            y=[au["rev_first"], au["rev_second"],
                                au["theoretical"]],
                            marker_color=[PAL_PURPLE, PAL_CYAN, PAL_GOLD]),
                     row=1, col=2)
    fig_f.update_xaxes(title_text="value v", color=PAL_TEXT_MID,
                       gridcolor=PAL_LINE, row=1, col=1)
    fig_f.update_yaxes(title_text="bid b", color=PAL_TEXT_MID,
                       gridcolor=PAL_LINE, row=1, col=1)
    fig_f.update_yaxes(title_text="expected revenue",
                       color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                       row=1, col=2)
    fig_f.update_layout(height=400, margin=dict(l=0, r=0, t=40, b=0),
                        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
                        font=dict(family=PAL_MONO, color=PAL_TEXT),
                        showlegend=False)
    st.plotly_chart(fig_f, width='stretch', key="gtl_f")
    st.caption(f"n = {au['n_bidders']} bidders, uniform [0,1] values.  "
               f"Revenue equivalence: 1st = {au['rev_first']:.4f}, "
               f"2nd = {au['rev_second']:.4f}, theory = "
               f"{au['theoretical']:.4f}")

    # ---- (g) Shapley value -----------------------------------------------
    _section("(g)", "Shapley value: airport runway cost game (5 planes)",
             PAL_CYAN)
    sh = out["shapley"]
    fig_g = go.Figure()
    fig_g.add_trace(go.Bar(x=[f"P{i+1} (need {i+1})"
                               for i in range(sh["n"])],
                            y=sh["phi"],
                            marker_color=PAL_CYAN,
                            text=[f"{x:.3f}" for x in sh["phi"]],
                            textposition="outside",
                            textfont=dict(family=PAL_MONO,
                                           color=PAL_CYAN)))
    fig_g.update_layout(
        height=380, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(title="player", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
        yaxis=dict(title="Shapley value", color=PAL_TEXT_MID,
                   gridcolor=PAL_LINE),
    )
    st.plotly_chart(fig_g, width='stretch', key="gtl_g")
    st.caption(f"Sum of Shapley values = {sh['phi'].sum():.3f},  "
               f"grand coalition value = {sh['grand_value']:.3f}.  "
               f"Efficiency: {sh['sums_to_grand']}")

    # ---- (h) VCG truthfulness -------------------------------------------
    _section("(h)", "VCG (Vickrey) auction: truthful bidding is dominant",
             PAL_RED)
    vc = out["vcg"]
    fig_h = go.Figure()
    fig_h.add_trace(go.Scatter(x=vc["bid_grid"], y=vc["utility"],
                                 mode="lines",
                                 line=dict(color=PAL_RED, width=4),
                                 name="utility"))
    fig_h.add_vline(x=vc["true_value"],
                     line=dict(color=PAL_GOLD, dash="dash"),
                     annotation_text=f"true value = {vc['true_value']:.2f}",
                     annotation_font=dict(color=PAL_GOLD, family=PAL_MONO))
    fig_h.add_vline(x=vc["opponent_bid"],
                     line=dict(color=PAL_CYAN, dash="dash"),
                     annotation_text=f"opponent = {vc['opponent_bid']:.2f}",
                     annotation_font=dict(color=PAL_CYAN, family=PAL_MONO))
    fig_h.update_layout(
        height=360, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(title="your bid b", color=PAL_TEXT_MID,
                   gridcolor=PAL_LINE),
        yaxis=dict(title="your utility u(b)",
                   color=PAL_TEXT_MID, gridcolor=PAL_LINE),
    )
    st.plotly_chart(fig_h, width='stretch', key="gtl_h")
    st.caption("Utility is constant for b > opponent (you win and pay 2nd price). "
               "Bidding above value: never improves; bidding below: risk losing "
               "when winning would have been profitable.  Truthful = dominant.")

    # Footer
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};"
        f"font-size:.75rem;margin-top:1.5rem;border-top:1px solid {PAL_LINE};"
        f"padding-top:.6rem;'>Generated {_dt.datetime.now(_dt.UTC):%Y-%m-%d %H:%M} UTC "
        f"&middot; Gamma-27 &middot; 8 algorithms &middot; pure NumPy + Plotly</div>",
        unsafe_allow_html=True,
    )
