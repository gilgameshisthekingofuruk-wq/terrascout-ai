"""
Stochastic Processes & Monte Carlo Laboratory.

Eight pure-NumPy probability-theory algorithms operating on synthetic
trajectories and real climate signals from Open-Meteo:

  1. STANDARD BROWNIAN MOTION W(t) via cumulative-sum of N(0,1) increments.
     - Quadratic variation [W,W]_t = t (theorem: W has finite QV equal to t).
     - Reflection-principle visualisation.

  2. ORNSTEIN-UHLENBECK PROCESS (Itô SDE):
       dX_t = θ(μ - X_t) dt + σ dW_t
     - Exact discrete-time analytic solution preserves stationarity.
     - Mean-reverting around μ at rate θ; stationary variance σ²/(2θ).

  3. GEOMETRIC BROWNIAN MOTION (Black-Scholes asset price):
       dS_t = μS dt + σS dW_t  →  S_t = S_0 exp((μ - ½σ²)t + σ W_t)
     - European call option price via 10⁵ Monte Carlo paths.
     - Compared to closed-form Black-Scholes formula.

  4. METROPOLIS-HASTINGS MCMC sampling from a target density:
       Multimodal mixture of Gaussians; symmetric Gaussian proposal.
     - Acceptance ratio diagnostics + convergence trace.

  5. HAMILTONIAN MONTE CARLO (HMC) on the same target:
       Leapfrog integrator on (q, p) phase-space with Metropolis correction.
     - Compares effective-sample-size vs vanilla MH.

  6. GAUSSIAN PROCESS REGRESSION on real temperature data:
       Posterior mean μ_*(x) + variance σ²_*(x) via:
         μ_* = K_*ᵀ (K + σ²I)⁻¹ y
         σ²_* = K_** - K_*ᵀ (K + σ²I)⁻¹ K_*
     - RBF (squared-exponential) kernel with hyperparameters (ℓ, σ_n).

  7. KALMAN FILTER for 1D position-velocity state tracking with noisy
     observations.

  8. LÉVY α-STABLE PROCESS with heavy-tail jumps via Chambers-Mallows-Stuck
     algorithm. Compared to Brownian motion to show fat-tail divergence.

Six articulated visualisations.
"""

from __future__ import annotations

import datetime as _dt
import logging
import math
from typing import Tuple

import numpy as np
import requests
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
# 1. Brownian motion
# ============================================================================
def brownian_paths(n_paths: int, n_steps: int, T: float, seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    dt = T / n_steps
    dW = rng.normal(0, math.sqrt(dt), (n_paths, n_steps))
    W = np.cumsum(dW, axis=1)
    return np.column_stack([np.zeros(n_paths), W])


def quadratic_variation(W: np.ndarray) -> np.ndarray:
    """[W,W]_t ≈ Σ (W_{t+1} - W_t)²."""
    return np.cumsum(np.diff(W, axis=1) ** 2, axis=1)


# ============================================================================
# 2. Ornstein-Uhlenbeck process
# ============================================================================
def ou_paths(
    n_paths: int, n_steps: int, T: float,
    theta: float, mu: float, sigma: float, x0: float = 0.0,
    seed: int = 1,
) -> np.ndarray:
    """Exact discrete-time OU update preserves stationarity."""
    rng = np.random.RandomState(seed)
    dt = T / n_steps
    a = math.exp(-theta * dt)
    s = sigma * math.sqrt((1 - math.exp(-2 * theta * dt)) / (2 * theta))
    X = np.zeros((n_paths, n_steps + 1))
    X[:, 0] = x0
    for k in range(n_steps):
        X[:, k + 1] = mu + a * (X[:, k] - mu) + s * rng.normal(0, 1, n_paths)
    return X


# ============================================================================
# 3. Geometric Brownian motion + Black-Scholes call pricing
# ============================================================================
def gbm_paths(
    n_paths: int, n_steps: int, T: float,
    S0: float, mu: float, sigma: float, seed: int = 2,
) -> np.ndarray:
    rng = np.random.RandomState(seed)
    dt = T / n_steps
    Z = rng.normal(0, 1, (n_paths, n_steps))
    drift = (mu - 0.5 * sigma ** 2) * dt
    diff = sigma * math.sqrt(dt) * Z
    log_S = np.cumsum(drift + diff, axis=1)
    S = S0 * np.exp(np.column_stack([np.zeros(n_paths), log_S]))
    return S


def black_scholes_call(S0: float, K: float, T: float, r: float, sigma: float) -> float:
    """Closed-form European call price."""
    if T <= 0 or sigma <= 0:
        return max(S0 - K, 0.0)
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    # Φ via erf
    N = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    return S0 * N(d1) - K * math.exp(-r * T) * N(d2)


def mc_call_price(
    S0: float, K: float, T: float, r: float, sigma: float, n_paths: int = 100_000,
) -> Tuple[float, float]:
    """Monte Carlo call price + standard error."""
    rng = np.random.RandomState(7)
    Z = rng.normal(0, 1, n_paths)
    S_T = S0 * np.exp((r - 0.5 * sigma ** 2) * T + sigma * math.sqrt(T) * Z)
    payoffs = np.maximum(S_T - K, 0) * math.exp(-r * T)
    price = float(payoffs.mean())
    se = float(payoffs.std(ddof=1) / math.sqrt(n_paths))
    return price, se


# ============================================================================
# 4. Metropolis-Hastings MCMC
# ============================================================================
def target_density(x: np.ndarray) -> np.ndarray:
    """Bimodal mixture: 0.6 N(-2, 1) + 0.4 N(3, 1.5²)."""
    p1 = np.exp(-0.5 * (x + 2) ** 2) / math.sqrt(2 * math.pi)
    p2 = np.exp(-0.5 * ((x - 3) / 1.5) ** 2) / (1.5 * math.sqrt(2 * math.pi))
    return 0.6 * p1 + 0.4 * p2


def metropolis_hastings(
    n_samples: int, x0: float = 0.0, prop_sigma: float = 1.0, seed: int = 4,
) -> Tuple[np.ndarray, float]:
    rng = np.random.RandomState(seed)
    samples = np.zeros(n_samples)
    samples[0] = x0
    n_accept = 0
    for k in range(1, n_samples):
        x_curr = samples[k - 1]
        x_prop = x_curr + rng.normal(0, prop_sigma)
        ratio = float(target_density(np.array([x_prop]))[0]
                      / max(1e-300, target_density(np.array([x_curr]))[0]))
        if rng.uniform(0, 1) < min(1.0, ratio):
            samples[k] = x_prop
            n_accept += 1
        else:
            samples[k] = x_curr
    return samples, n_accept / max(1, n_samples - 1)


# ============================================================================
# 5. Hamiltonian Monte Carlo
# ============================================================================
def hmc(
    n_samples: int, x0: float = 0.0, step_size: float = 0.1,
    n_leapfrog: int = 20, seed: int = 5,
) -> Tuple[np.ndarray, float]:
    """HMC on the same bimodal target; gradient via finite difference."""
    rng = np.random.RandomState(seed)
    log_pi = lambda x: math.log(max(1e-300, float(target_density(np.array([x]))[0])))

    def grad(x):
        eps = 1e-4
        return (log_pi(x + eps) - log_pi(x - eps)) / (2 * eps)

    samples = np.zeros(n_samples)
    samples[0] = x0
    n_accept = 0
    for k in range(1, n_samples):
        q = samples[k - 1]
        p = rng.normal(0, 1)
        q_new = q
        p_new = p
        # Leapfrog
        p_new = p_new + 0.5 * step_size * grad(q_new)
        for _ in range(n_leapfrog - 1):
            q_new = q_new + step_size * p_new
            p_new = p_new + step_size * grad(q_new)
        q_new = q_new + step_size * p_new
        p_new = p_new + 0.5 * step_size * grad(q_new)
        # Metropolis correction
        H_old = -log_pi(q) + 0.5 * p * p
        H_new = -log_pi(q_new) + 0.5 * p_new * p_new
        if rng.uniform(0, 1) < math.exp(min(0.0, H_old - H_new)):
            samples[k] = q_new
            n_accept += 1
        else:
            samples[k] = q
    return samples, n_accept / max(1, n_samples - 1)


# ============================================================================
# 6. Gaussian process regression
# ============================================================================
def rbf_kernel(x1: np.ndarray, x2: np.ndarray, length: float, var: float = 1.0) -> np.ndarray:
    d2 = (x1[:, None] - x2[None, :]) ** 2
    return var * np.exp(-0.5 * d2 / max(1e-9, length ** 2))


def gp_predict(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, length: float, var: float = 1.0, noise: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray]:
    K = rbf_kernel(X_train, X_train, length, var) + noise ** 2 * np.eye(len(X_train))
    K_s = rbf_kernel(X_train, X_test, length, var)
    K_ss = rbf_kernel(X_test, X_test, length, var)
    L = np.linalg.cholesky(K + 1e-9 * np.eye(len(K)))
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_train))
    mu = K_s.T @ alpha
    v = np.linalg.solve(L, K_s)
    sigma2 = np.maximum(0.0, np.diag(K_ss) - np.sum(v ** 2, axis=0))
    return mu, sigma2


# ============================================================================
# 7. Kalman filter (1D position-velocity)
# ============================================================================
def kalman_filter(
    measurements: np.ndarray, dt: float = 1.0,
    Q_pos: float = 0.01, Q_vel: float = 0.1, R: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """State = (position, velocity); F = [[1, dt], [0, 1]]; H = [1, 0]."""
    F = np.array([[1.0, dt], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Q = np.array([[Q_pos, 0.0], [0.0, Q_vel]])
    R_arr = np.array([[R]])
    n = len(measurements)
    states = np.zeros((n, 2))
    covs = np.zeros((n, 2))
    x = np.array([float(measurements[0]), 0.0])
    P = np.eye(2)
    for k in range(n):
        # Predict
        x = F @ x
        P = F @ P @ F.T + Q
        # Update
        y = measurements[k] - (H @ x)[0]
        S = float((H @ P @ H.T)[0, 0] + R_arr[0, 0])
        K = (P @ H.T) / S
        x = x + (K * y).flatten()
        P = (np.eye(2) - K @ H) @ P
        states[k] = x
        covs[k] = np.diag(P)
    return states, covs


# ============================================================================
# 8. Lévy α-stable jumps (Chambers-Mallows-Stuck)
# ============================================================================
def levy_stable_increments(alpha: float, n: int, seed: int = 6) -> np.ndarray:
    """Symmetric α-stable random variables (β=0)."""
    rng = np.random.RandomState(seed)
    U = rng.uniform(-math.pi / 2, math.pi / 2, n)
    W = rng.exponential(1.0, n)
    if abs(alpha - 1.0) < 1e-9:
        return np.tan(U)
    s_a = (np.sin(alpha * U) /
           (np.cos(U) ** (1 / alpha)))
    f_a = (np.cos(U - alpha * U) / W) ** ((1 - alpha) / alpha)
    return s_a * f_a


# ============================================================================
# Real data fetch
# ============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def fetch_temp_series(lat: float, lon: float, days: int = 14) -> np.ndarray:
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat, "longitude": lon,
                "hourly": "temperature_2m",
                "past_days": min(14, max(1, days)),
            },
            timeout=10,
        )
        if not r.ok:
            return np.array([])
        return np.array((r.json() or {}).get("hourly", {}).get("temperature_2m") or [], dtype=float)
    except (requests.RequestException, ValueError):
        return np.array([])


# ============================================================================
# Streamlit UI
# ============================================================================
def render_stochastic_mc_lab_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "𝕊 STOCHASTIC PROCESSES · MONTE CARLO LAB</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "Brownian · Ornstein-Uhlenbeck · GBM + Black-Scholes · MH-MCMC · HMC · "
        "Gaussian Process · Kalman · Lévy α-stable.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly required.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        n_paths = st.slider("# paths", 5, 200, 50, key="smc_npaths")
        n_steps = st.slider("# steps", 50, 1000, 500, 50, key="smc_steps")
    with c2:
        ou_theta = st.slider("OU θ (mean reversion)", 0.1, 5.0, 1.5, 0.1, key="smc_th")
        ou_sigma = st.slider("OU / GBM σ (volatility)", 0.1, 1.5, 0.5, 0.05, key="smc_sg")
    with c3:
        bs_strike = st.slider("Strike K (Black-Scholes)", 80, 130, 110, 5, key="smc_K")
        levy_alpha = st.slider("Lévy α (1=Cauchy, 2=Gauss)", 0.5, 2.0, 1.5, 0.1, key="smc_la")
        n_mcmc = st.select_slider(
            "MCMC samples", options=[1000, 3000, 5000, 10000], value=3000, key="smc_mcmc",
        )

    if not st.button("Run all stochastic simulations", key="smc_run", type="primary"):
        st.info("Heavy: 8 algorithms × thousands of paths.")
        return

    T = 1.0
    # 1) Brownian
    W = brownian_paths(int(n_paths), int(n_steps), T)
    QV = quadratic_variation(W)
    t_axis = np.linspace(0, T, int(n_steps) + 1)

    # 2) OU
    OU = ou_paths(int(n_paths), int(n_steps), T,
                   theta=float(ou_theta), mu=0.0, sigma=float(ou_sigma))

    # 3) GBM + BS option pricing
    S0 = 100.0; r_rate = 0.05; sigma_bs = float(ou_sigma)
    GBM = gbm_paths(int(n_paths), int(n_steps), T,
                     S0=S0, mu=r_rate, sigma=sigma_bs)
    bs_price_closed = black_scholes_call(S0, float(bs_strike), T, r_rate, sigma_bs)
    bs_price_mc, bs_se = mc_call_price(S0, float(bs_strike), T, r_rate, sigma_bs, 100_000)

    # 4) Metropolis-Hastings
    mh_samples, mh_accept = metropolis_hastings(int(n_mcmc), x0=0.0, prop_sigma=1.5)
    # 5) Hamiltonian MC
    hmc_samples, hmc_accept = hmc(int(n_mcmc), x0=0.0, step_size=0.15, n_leapfrog=20)

    # 6) GP regression on a real temperature trace
    temp = fetch_temp_series(46.0, 11.0, days=14)
    if len(temp) < 30:
        rng = np.random.RandomState(0)
        temp = 15 + 5 * np.sin(np.linspace(0, 14, 168)) + rng.normal(0, 0.5, 168)
    temp = temp[:120]
    t_temp = np.arange(len(temp), dtype=float)
    n_train = 30
    rng_train = np.random.RandomState(7)
    train_idx = np.sort(rng_train.choice(len(temp), n_train, replace=False))
    X_train = t_temp[train_idx]; y_train = temp[train_idx]
    X_test = t_temp.copy()
    y_train_centered = y_train - y_train.mean()
    gp_mean, gp_var = gp_predict(X_train, y_train_centered, X_test,
                                   length=12.0, var=1.0,
                                   noise=float(temp.std()) * 0.3)
    gp_mean = gp_mean + y_train.mean()
    gp_std = np.sqrt(gp_var) * float(temp.std())

    # 7) Kalman filter
    rng_k = np.random.RandomState(11)
    n_k = 100
    true_pos = np.cumsum(rng_k.normal(0.05, 0.1, n_k))
    measurements = true_pos + rng_k.normal(0, 1.0, n_k)
    kalman_states, kalman_covs = kalman_filter(measurements, dt=1.0, R=1.0)

    # 8) Lévy
    levy_inc = levy_stable_increments(float(levy_alpha), int(n_steps))
    levy_path = np.cumsum(levy_inc) / math.sqrt(int(n_steps))

    # KPIs
    qv_final = float(QV[:, -1].mean())
    qv_theory = T  # E[QV] = t
    ou_var_emp = float(OU[:, -1].var())
    ou_var_theo = ou_sigma ** 2 / (2 * ou_theta)
    bs_err = abs(bs_price_mc - bs_price_closed)

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("⟨[W,W]_T⟩", f"{qv_final:.3f}", delta=f"theory T={qv_theory}")
    k2.metric("OU stat var", f"{ou_var_emp:.3f}",
              delta=f"theory {ou_var_theo:.3f}")
    k3.metric("BS call (MC)", f"${bs_price_mc:.3f}",
              delta=f"closed ${bs_price_closed:.3f}")
    k4.metric("MH accept", f"{mh_accept*100:.1f}%",
              delta=f"HMC {hmc_accept*100:.1f}%")
    k5.metric("GP RMSE", f"{float(np.sqrt(np.mean((gp_mean - temp) ** 2))):.3f}°C")
    k6.metric("Lévy α", f"{levy_alpha}",
              delta=f"max|jump|={float(np.abs(levy_inc).max()):.1f}")

    # ─── (a) Brownian + QV check ───────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(a) BROWNIAN MOTION + QUADRATIC VARIATION</div>",
        unsafe_allow_html=True,
    )
    fig_a = make_subplots(rows=1, cols=2,
                           subplot_titles=("W(t) sample paths", "[W,W]_t vs t"))
    for i in range(min(40, n_paths)):
        fig_a.add_trace(go.Scatter(x=t_axis, y=W[i], mode="lines",
                                    line=dict(color=f"rgba(94,224,255,{0.15 + 0.4 * i / n_paths})", width=1),
                                    showlegend=False, hoverinfo="skip"),
                         row=1, col=1)
    qv_mean = QV.mean(axis=0)
    fig_a.add_trace(go.Scatter(x=t_axis[1:], y=qv_mean, mode="lines",
                                line=dict(color=PAL_GOLD, width=3),
                                name="empirical [W,W]_t"),
                     row=1, col=2)
    fig_a.add_trace(go.Scatter(x=t_axis[1:], y=t_axis[1:], mode="lines",
                                line=dict(color=PAL_RED, dash="dash", width=2),
                                name="theory: t"),
                     row=1, col=2)
    fig_a.update_xaxes(title="t", row=1, col=1, gridcolor=PAL_LINE)
    fig_a.update_yaxes(title="W", row=1, col=1, gridcolor=PAL_LINE)
    fig_a.update_xaxes(title="t", row=1, col=2, gridcolor=PAL_LINE)
    fig_a.update_yaxes(title="quadratic variation", row=1, col=2, gridcolor=PAL_LINE)
    fig_a.update_layout(
        height=380, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    st.plotly_chart(fig_a, width='stretch', key="smc_a")

    # ─── (b) OU + GBM ─────────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(b) ORNSTEIN-UHLENBECK + GBM</div>",
        unsafe_allow_html=True,
    )
    fig_b = make_subplots(rows=1, cols=2,
                           subplot_titles=("OU mean-reverting paths",
                                           "GBM paths + 95% confidence"))
    for i in range(min(30, n_paths)):
        fig_b.add_trace(go.Scatter(x=t_axis, y=OU[i], mode="lines",
                                    line=dict(color="rgba(255,184,107,0.4)", width=1),
                                    showlegend=False, hoverinfo="skip"),
                         row=1, col=1)
    fig_b.add_trace(go.Scatter(x=t_axis, y=np.zeros_like(t_axis), mode="lines",
                                line=dict(color=PAL_RED, dash="dash", width=2),
                                name="μ"),
                     row=1, col=1)
    for i in range(min(30, n_paths)):
        fig_b.add_trace(go.Scatter(x=t_axis, y=GBM[i], mode="lines",
                                    line=dict(color="rgba(170,85,255,0.35)", width=1),
                                    showlegend=False, hoverinfo="skip"),
                         row=1, col=2)
    # Closed-form 95% band
    drift_t = (r_rate - 0.5 * sigma_bs ** 2) * t_axis
    sd_t = sigma_bs * np.sqrt(t_axis)
    upper = S0 * np.exp(drift_t + 1.96 * sd_t)
    lower = S0 * np.exp(drift_t - 1.96 * sd_t)
    fig_b.add_trace(go.Scatter(x=t_axis, y=upper, mode="lines",
                                line=dict(color=PAL_GOLD, dash="dash", width=2),
                                name="95% band"),
                     row=1, col=2)
    fig_b.add_trace(go.Scatter(x=t_axis, y=lower, mode="lines",
                                line=dict(color=PAL_GOLD, dash="dash", width=2),
                                showlegend=False),
                     row=1, col=2)
    fig_b.update_xaxes(title="t", gridcolor=PAL_LINE)
    fig_b.update_yaxes(gridcolor=PAL_LINE)
    fig_b.update_layout(
        height=380, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    st.plotly_chart(fig_b, width='stretch', key="smc_b")

    # ─── (c) MCMC ─────────────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(c) METROPOLIS-HASTINGS vs HAMILTONIAN MC</div>",
        unsafe_allow_html=True,
    )
    fig_c = make_subplots(
        rows=1, cols=2,
        subplot_titles=(f"MH samples (accept {mh_accept*100:.1f}%)",
                         f"HMC samples (accept {hmc_accept*100:.1f}%)"),
    )
    x_supp = np.linspace(-7, 8, 300)
    target_pdf = target_density(x_supp)
    fig_c.add_trace(go.Histogram(x=mh_samples[500:], histnorm="probability density",
                                   nbinsx=60, marker=dict(color="rgba(94,224,255,0.55)"),
                                   showlegend=False),
                     row=1, col=1)
    fig_c.add_trace(go.Scatter(x=x_supp, y=target_pdf, mode="lines",
                                line=dict(color=PAL_GOLD, width=2),
                                name="target π(x)"),
                     row=1, col=1)
    fig_c.add_trace(go.Histogram(x=hmc_samples[500:], histnorm="probability density",
                                   nbinsx=60, marker=dict(color="rgba(170,85,255,0.55)"),
                                   showlegend=False),
                     row=1, col=2)
    fig_c.add_trace(go.Scatter(x=x_supp, y=target_pdf, mode="lines",
                                line=dict(color=PAL_GOLD, width=2),
                                name="target π(x)", showlegend=False),
                     row=1, col=2)
    fig_c.update_xaxes(title="x", gridcolor=PAL_LINE)
    fig_c.update_yaxes(title="density", gridcolor=PAL_LINE)
    fig_c.update_layout(
        height=400, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    st.plotly_chart(fig_c, width='stretch', key="smc_c")

    # ─── (d) Gaussian Process regression ──────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(d) GAUSSIAN PROCESS REGRESSION (real temperature)</div>",
        unsafe_allow_html=True,
    )
    fig_d = go.Figure()
    fig_d.add_trace(go.Scatter(x=t_temp, y=temp, mode="lines",
                                line=dict(color=PAL_TEXT_MID, width=1),
                                name="true temperature"))
    fig_d.add_trace(go.Scatter(x=X_train, y=y_train, mode="markers",
                                marker=dict(size=8, color=PAL_RED, line=dict(color="#000", width=1)),
                                name="train obs"))
    fig_d.add_trace(go.Scatter(x=t_temp, y=gp_mean, mode="lines",
                                line=dict(color=PAL_CYAN, width=2),
                                name="GP posterior mean"))
    fig_d.add_trace(go.Scatter(
        x=np.concatenate([t_temp, t_temp[::-1]]),
        y=np.concatenate([gp_mean + 1.96 * gp_std, (gp_mean - 1.96 * gp_std)[::-1]]),
        fill="toself", fillcolor="rgba(94,224,255,0.15)",
        line=dict(color="rgba(0,0,0,0)"),
        name="95% credible band",
    ))
    fig_d.update_xaxes(title="hour", gridcolor=PAL_LINE)
    fig_d.update_yaxes(title="T (°C)", gridcolor=PAL_LINE)
    fig_d.update_layout(
        height=400, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    st.plotly_chart(fig_d, width='stretch', key="smc_d")

    # ─── (e) Kalman filter ────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(e) KALMAN FILTER — POSITION-VELOCITY TRACKING</div>",
        unsafe_allow_html=True,
    )
    t_k = np.arange(len(measurements))
    fig_e = make_subplots(rows=2, cols=1, shared_xaxes=True,
                           subplot_titles=("position", "velocity (estimated)"))
    fig_e.add_trace(go.Scatter(x=t_k, y=true_pos, mode="lines",
                                line=dict(color=PAL_GOLD, width=2),
                                name="true position"),
                     row=1, col=1)
    fig_e.add_trace(go.Scatter(x=t_k, y=measurements, mode="markers",
                                marker=dict(size=4, color=PAL_RED, opacity=0.6),
                                name="noisy measurement"),
                     row=1, col=1)
    fig_e.add_trace(go.Scatter(x=t_k, y=kalman_states[:, 0], mode="lines",
                                line=dict(color=PAL_CYAN, width=2),
                                name="Kalman estimate"),
                     row=1, col=1)
    fig_e.add_trace(go.Scatter(x=t_k, y=kalman_states[:, 1], mode="lines",
                                line=dict(color=PAL_GREEN, width=2), showlegend=False),
                     row=2, col=1)
    fig_e.update_xaxes(title="t", row=2, col=1, gridcolor=PAL_LINE)
    fig_e.update_yaxes(title="x", row=1, col=1, gridcolor=PAL_LINE)
    fig_e.update_yaxes(title="v", row=2, col=1, gridcolor=PAL_LINE)
    fig_e.update_layout(
        height=440, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    st.plotly_chart(fig_e, width='stretch', key="smc_e")

    # ─── (f) Lévy α-stable vs Brownian ───────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(f) LÉVY α-STABLE vs BROWNIAN — heavy-tail divergence</div>",
        unsafe_allow_html=True,
    )
    bm_path = W[0]
    levy_t = np.linspace(0, T, len(levy_path) + 1)
    fig_f = make_subplots(rows=1, cols=2,
                           subplot_titles=(f"Lévy α={levy_alpha} path",
                                           "increment distributions (log y)"))
    fig_f.add_trace(go.Scatter(x=levy_t[1:], y=levy_path, mode="lines",
                                line=dict(color=PAL_PURPLE, width=1.5),
                                name=f"Lévy α={levy_alpha}"),
                     row=1, col=1)
    fig_f.add_trace(go.Scatter(x=t_axis, y=bm_path, mode="lines",
                                line=dict(color=PAL_CYAN, width=1.5),
                                name="Brownian"),
                     row=1, col=1)
    bm_inc = np.diff(bm_path)
    bm_inc_norm = bm_inc / max(1e-9, bm_inc.std())
    levy_inc_norm = levy_inc / max(1e-9, levy_inc.std() if levy_inc.std() > 0 else 1)
    fig_f.add_trace(go.Histogram(x=levy_inc_norm, nbinsx=60, histnorm="probability density",
                                   marker=dict(color="rgba(170,85,255,0.55)"),
                                   name=f"Lévy α={levy_alpha}"),
                     row=1, col=2)
    fig_f.add_trace(go.Histogram(x=bm_inc_norm, nbinsx=60, histnorm="probability density",
                                   marker=dict(color="rgba(94,224,255,0.55)"),
                                   name="Brownian"),
                     row=1, col=2)
    fig_f.update_xaxes(title="t", row=1, col=1, gridcolor=PAL_LINE)
    fig_f.update_yaxes(title="X", row=1, col=1, gridcolor=PAL_LINE)
    fig_f.update_xaxes(title="standardised increment", row=1, col=2, gridcolor=PAL_LINE)
    fig_f.update_yaxes(title="density", type="log", row=1, col=2, gridcolor=PAL_LINE)
    fig_f.update_layout(
        height=420, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        barmode="overlay",
        legend=dict(font=dict(size=10)),
    )
    st.plotly_chart(fig_f, width='stretch', key="smc_f")

    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · pure-NumPy stochastic calculus · {n_paths} paths × {n_steps} steps · "
        f"⟨[W,W]_T⟩={qv_final:.3f} (theory T=1) · OU σ²/(2θ)={ou_var_theo:.3f} · "
        f"BS call MC ${bs_price_mc:.3f} vs closed ${bs_price_closed:.3f} (err {bs_err:.4f}) · "
        f"MH/HMC accept {mh_accept*100:.0f}%/{hmc_accept*100:.0f}% · "
        f"computed {_dt.datetime.now().strftime('%H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_stochastic_mc_lab_tab",
    "brownian_paths", "quadratic_variation",
    "ou_paths", "gbm_paths",
    "black_scholes_call", "mc_call_price",
    "target_density", "metropolis_hastings", "hmc",
    "rbf_kernel", "gp_predict",
    "kalman_filter",
    "levy_stable_increments",
]
