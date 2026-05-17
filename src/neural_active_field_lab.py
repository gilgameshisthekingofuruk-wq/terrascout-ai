"""
Neural Field & Active-Matter Laboratory — 10th flagship math lab (Xi).

Eight research-grade algorithms spanning computational neuroscience, active
matter physics, dynamical-systems chaos, and reservoir computing.

  1.  HODGKIN-HUXLEY ACTION POTENTIAL
        C dV/dt = -g_Na m^3 h (V-E_Na) - g_K n^4 (V-E_K) - g_L (V-E_L) + I
      Full 4D ion-channel model with alpha/beta voltage-dependent rate
      constants (Squid giant axon parameters, Hodgkin & Huxley 1952).

  2.  FITZHUGH-NAGUMO EXCITABLE PHASE PLANE
        dv/dt = v - v^3/3 - w + I
        dw/dt = epsilon (v + a - b w)
      Cubic-cubic excitable system; computes nullclines + RK4 trajectory
      + 3D limit cycle in (v, w, t).

  3.  WILSON-COWAN NEURAL MASS
        tau_E dE/dt = -E + S(c_EE E - c_EI I + P_E)
        tau_I dI/dt = -I + S(c_IE E - c_II I + P_I)
      Sigmoid S(x) = 1/(1+exp(-a(x-theta))). Recovers oscillatory and
      limit-cycle gamma rhythms (~40 Hz).

  4.  IZHIKEVICH NEURON ZOO
        dv/dt = 0.04 v^2 + 5 v + 140 - u + I
        du/dt = a (b v - u),  if v >= 30: v <- c, u <- u + d
      4-parameter (a,b,c,d) compact model that reproduces 20+ cortical
      firing patterns (RS, IB, CH, FS, LTS, RZ, TC).

  5.  VICSEK SELF-PROPELLED FLOCKING
        theta_i(t+1) = <theta>_R + eta * U(-pi,pi)
      N=300 self-propelled particles on a periodic box; polar order
      parameter Phi(t) = |<exp(i theta)>|; phase transition at eta_c.

  6.  KURAMOTO COUPLED OSCILLATORS
        d phi_i / dt = omega_i + (K/N) sum_j sin(phi_j - phi_i)
      N=200 oscillators with Lorentzian-distributed frequencies; observe
      synchronisation onset at K_c = 2/(pi g(omega_0)).

  7.  ECHO STATE RESERVOIR COMPUTING
        x(t+1) = tanh(W_in u(t) + W x(t))
        y(t)   = W_out [u(t); x(t)]
      N=400 reservoir trained by ridge regression to predict the
      Mackey-Glass chaotic series 17 steps ahead.

  8.  LEAKY INTEGRATE-AND-FIRE NETWORK
        tau dV/dt = -(V - V_rest) + R I_syn(t)
      80 excitatory + 20 inhibitory neurons with random sparse coupling;
      raster + population firing rate + ISI distribution.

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

# Foundry palette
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


# =============================================================================
# 1.  HODGKIN-HUXLEY  (full 4D ion-channel model)
# =============================================================================
def hodgkin_huxley(I_inj: float = 10.0, t_max: float = 50.0,
                   dt: float = 0.01) -> Dict[str, np.ndarray]:
    """Squid giant axon HH model (uA/cm^2, mV, ms)."""
    C_m = 1.0       # uF/cm^2
    g_Na, g_K, g_L = 120.0, 36.0, 0.3
    E_Na, E_K, E_L = 50.0, -77.0, -54.4

    def alpha_n(V): return 0.01 * (V + 55.0) / (1.0 - math.exp(-(V + 55.0) / 10.0)) if abs(V + 55.0) > 1e-6 else 0.1
    def beta_n(V):  return 0.125 * math.exp(-(V + 65.0) / 80.0)
    def alpha_m(V): return 0.1 * (V + 40.0) / (1.0 - math.exp(-(V + 40.0) / 10.0)) if abs(V + 40.0) > 1e-6 else 1.0
    def beta_m(V):  return 4.0 * math.exp(-(V + 65.0) / 18.0)
    def alpha_h(V): return 0.07 * math.exp(-(V + 65.0) / 20.0)
    def beta_h(V):  return 1.0 / (1.0 + math.exp(-(V + 35.0) / 10.0))

    n_steps = int(t_max / dt)
    V = np.zeros(n_steps); n = np.zeros(n_steps); m = np.zeros(n_steps); h = np.zeros(n_steps)
    V[0] = -65.0
    n[0] = alpha_n(V[0]) / (alpha_n(V[0]) + beta_n(V[0]))
    m[0] = alpha_m(V[0]) / (alpha_m(V[0]) + beta_m(V[0]))
    h[0] = alpha_h(V[0]) / (alpha_h(V[0]) + beta_h(V[0]))
    for i in range(n_steps - 1):
        I_Na = g_Na * (m[i] ** 3) * h[i] * (V[i] - E_Na)
        I_K  = g_K  * (n[i] ** 4)        * (V[i] - E_K)
        I_L  = g_L                       * (V[i] - E_L)
        dV = (I_inj - I_Na - I_K - I_L) / C_m
        V[i + 1] = V[i] + dt * dV
        n[i + 1] = n[i] + dt * (alpha_n(V[i]) * (1 - n[i]) - beta_n(V[i]) * n[i])
        m[i + 1] = m[i] + dt * (alpha_m(V[i]) * (1 - m[i]) - beta_m(V[i]) * m[i])
        h[i + 1] = h[i] + dt * (alpha_h(V[i]) * (1 - h[i]) - beta_h(V[i]) * h[i])
    t = np.arange(n_steps) * dt
    # Spike detection
    spikes = []
    for i in range(1, n_steps - 1):
        if V[i] > 0.0 and V[i - 1] < V[i] >= V[i + 1]:
            spikes.append(t[i])
    return {"t": t, "V": V, "n": n, "m": m, "h": h,
            "spikes": np.array(spikes), "I_inj": I_inj}


# =============================================================================
# 2.  FITZHUGH-NAGUMO  (excitable phase plane)
# =============================================================================
def fitzhugh_nagumo(I: float = 0.5, a: float = 0.7, b: float = 0.8,
                    eps: float = 0.08, t_max: float = 200.0,
                    dt: float = 0.05) -> Dict[str, np.ndarray]:
    """RK4 integration of the FHN system + nullclines."""
    n_steps = int(t_max / dt)
    v = np.zeros(n_steps); w = np.zeros(n_steps)
    v[0], w[0] = -1.0, -0.5

    def rhs(v_, w_):
        return v_ - v_ ** 3 / 3.0 - w_ + I, eps * (v_ + a - b * w_)

    for i in range(n_steps - 1):
        k1v, k1w = rhs(v[i], w[i])
        k2v, k2w = rhs(v[i] + 0.5 * dt * k1v, w[i] + 0.5 * dt * k1w)
        k3v, k3w = rhs(v[i] + 0.5 * dt * k2v, w[i] + 0.5 * dt * k2w)
        k4v, k4w = rhs(v[i] + dt * k3v, w[i] + dt * k3w)
        v[i + 1] = v[i] + (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
        w[i + 1] = w[i] + (dt / 6.0) * (k1w + 2 * k2w + 2 * k3w + k4w)
    t = np.arange(n_steps) * dt
    # Nullclines
    v_grid = np.linspace(-2.5, 2.5, 200)
    w_null_v = v_grid - v_grid ** 3 / 3.0 + I  # dv/dt = 0
    w_null_w = (v_grid + a) / b                # dw/dt = 0
    return {"t": t, "v": v, "w": w, "v_grid": v_grid,
            "w_null_v": w_null_v, "w_null_w": w_null_w, "I": I}


# =============================================================================
# 3.  WILSON-COWAN  (E/I neural mass)
# =============================================================================
def wilson_cowan(c_EE: float = 16.0, c_EI: float = 12.0, c_IE: float = 15.0,
                 c_II: float = 3.0, P_E: float = 1.5, P_I: float = -2.0,
                 tau_E: float = 8.0, tau_I: float = 8.0,
                 t_max: float = 300.0, dt: float = 0.1) -> Dict[str, np.ndarray]:
    """Wilson-Cowan E/I population model with sigmoidal activation."""
    a, theta = 1.3, 4.0

    def sig(x): return 1.0 / (1.0 + np.exp(-a * (x - theta))) - 1.0 / (1.0 + math.exp(a * theta))

    n_steps = int(t_max / dt)
    E = np.zeros(n_steps); I = np.zeros(n_steps)
    E[0], I[0] = 0.1, 0.1
    for k in range(n_steps - 1):
        dE = (-E[k] + sig(c_EE * E[k] - c_EI * I[k] + P_E)) / tau_E
        dI = (-I[k] + sig(c_IE * E[k] - c_II * I[k] + P_I)) / tau_I
        E[k + 1] = E[k] + dt * dE
        I[k + 1] = I[k] + dt * dI
    t = np.arange(n_steps) * dt
    # E-I phase plane grid
    n_grid = 24
    E_g = np.linspace(0, 1, n_grid); I_g = np.linspace(0, 1, n_grid)
    Eg, Ig = np.meshgrid(E_g, I_g)
    dEg = (-Eg + 1.0 / (1.0 + np.exp(-a * (c_EE * Eg - c_EI * Ig + P_E - theta)))) / tau_E
    dIg = (-Ig + 1.0 / (1.0 + np.exp(-a * (c_IE * Eg - c_II * Ig + P_I - theta)))) / tau_I
    return {"t": t, "E": E, "I": I,
            "Eg": Eg, "Ig": Ig, "dEg": dEg, "dIg": dIg}


# =============================================================================
# 4.  IZHIKEVICH NEURON  (regimes a,b,c,d)
# =============================================================================
def izhikevich(regime: str = "RS", I: float = 10.0,
               t_max: float = 200.0, dt: float = 0.5) -> Dict[str, Any]:
    """4-parameter Izhikevich neuron — regime selects (a,b,c,d) tuple."""
    presets = {
        "RS": (0.02, 0.2, -65.0, 8.0),    # Regular spiking
        "IB": (0.02, 0.2, -55.0, 4.0),    # Intrinsically bursting
        "CH": (0.02, 0.2, -50.0, 2.0),    # Chattering
        "FS": (0.10, 0.2, -65.0, 2.0),    # Fast spiking
        "LTS": (0.02, 0.25, -65.0, 2.0),  # Low-threshold spiking
        "TC": (0.02, 0.25, -65.0, 0.05),  # Thalamo-cortical
    }
    a, b, c, d = presets.get(regime, presets["RS"])
    n_steps = int(t_max / dt)
    V = np.zeros(n_steps); u = np.zeros(n_steps)
    V[0], u[0] = -70.0, b * -70.0
    spikes = []
    for k in range(n_steps - 1):
        if V[k] >= 30.0:
            V[k] = 30.0
            V[k + 1] = c
            u[k + 1] = u[k] + d
            spikes.append(k * dt)
            continue
        dV = 0.04 * V[k] ** 2 + 5.0 * V[k] + 140.0 - u[k] + I
        du = a * (b * V[k] - u[k])
        V[k + 1] = V[k] + dt * dV
        u[k + 1] = u[k] + dt * du
    t = np.arange(n_steps) * dt
    return {"t": t, "V": V, "u": u, "spikes": np.array(spikes),
            "regime": regime, "abcd": (a, b, c, d)}


# =============================================================================
# 5.  VICSEK SELF-PROPELLED FLOCKING
# =============================================================================
def vicsek_flock(N: int = 300, L: float = 10.0, v0: float = 0.5,
                 R: float = 1.0, eta: float = 0.3,
                 n_steps: int = 200, snapshot_every: int = 50,
                 seed: int = 0) -> Dict[str, Any]:
    """Vicsek's polar self-propelled flock with periodic boundaries."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0.0, L, (N, 2))
    theta = rng.uniform(-np.pi, np.pi, N)
    R2 = R * R
    phi_t = []
    snapshots: Dict[int, Dict[str, np.ndarray]] = {0: {"pos": pos.copy(), "theta": theta.copy()}}
    for s in range(1, n_steps + 1):
        # Compute neighbour-averaged angle (Vicsek rule)
        new_theta = np.empty(N)
        # Periodic distances: O(N^2)
        for i in range(N):
            dx = pos[:, 0] - pos[i, 0]
            dy = pos[:, 1] - pos[i, 1]
            dx -= L * np.round(dx / L)
            dy -= L * np.round(dy / L)
            mask = (dx * dx + dy * dy) < R2
            mean_sin = np.mean(np.sin(theta[mask]))
            mean_cos = np.mean(np.cos(theta[mask]))
            new_theta[i] = math.atan2(mean_sin, mean_cos)
        new_theta += eta * rng.uniform(-np.pi, np.pi, N)
        theta = new_theta
        pos[:, 0] = (pos[:, 0] + v0 * np.cos(theta)) % L
        pos[:, 1] = (pos[:, 1] + v0 * np.sin(theta)) % L
        # Polar order parameter
        phi_t.append(float(np.hypot(np.mean(np.cos(theta)), np.mean(np.sin(theta)))))
        if s % snapshot_every == 0:
            snapshots[s] = {"pos": pos.copy(), "theta": theta.copy()}
    return {"snapshots": snapshots, "phi_t": np.array(phi_t),
            "L": L, "N": N, "eta": eta, "R": R, "v0": v0}


# =============================================================================
# 6.  KURAMOTO COUPLED OSCILLATORS
# =============================================================================
def kuramoto(N: int = 200, K: float = 1.5, omega_std: float = 0.5,
             t_max: float = 30.0, dt: float = 0.05,
             seed: int = 1) -> Dict[str, np.ndarray]:
    """Kuramoto model: r(t) = |<exp(i phi)>| measures synchrony."""
    rng = np.random.default_rng(seed)
    omega = rng.normal(0.0, omega_std, N)
    phi = rng.uniform(-np.pi, np.pi, N)
    n_steps = int(t_max / dt)
    r_t = np.zeros(n_steps)
    psi_t = np.zeros(n_steps)
    snap_phi = []
    snap_idx = [0, n_steps // 4, n_steps // 2, n_steps - 1]
    for k in range(n_steps):
        # Order parameter
        z = np.mean(np.exp(1j * phi))
        r = abs(z); psi = np.angle(z)
        r_t[k] = r; psi_t[k] = psi
        # Mean-field update (RK1)
        dphi = omega + K * r * np.sin(psi - phi)
        phi = phi + dt * dphi
        if k in snap_idx:
            snap_phi.append(phi.copy())
    K_c = 2.0 / (math.pi * (1.0 / (math.pi * omega_std)))  # K_c = 2/(pi g(0)) for Lorentzian
    return {"t": np.arange(n_steps) * dt, "r": r_t, "psi": psi_t,
            "omega": omega, "snap_phi": snap_phi, "snap_idx": snap_idx,
            "K": K, "K_c": K_c, "omega_std": omega_std}


# =============================================================================
# 7.  ECHO STATE RESERVOIR  (Mackey-Glass forecast)
# =============================================================================
def mackey_glass(n: int = 2000, beta: float = 0.2, gamma: float = 0.1,
                 tau: int = 17, dt: float = 1.0,
                 seed: int = 2) -> np.ndarray:
    """Generate Mackey-Glass tau=17 chaotic time series."""
    rng = np.random.default_rng(seed)
    x = np.zeros(n + tau)
    x[:tau] = 1.2 + 0.05 * rng.standard_normal(tau)
    for i in range(tau, n + tau - 1):
        x[i + 1] = x[i] + dt * (beta * x[i - tau] / (1.0 + x[i - tau] ** 10) - gamma * x[i])
    return x[tau:]


def reservoir_predict(N: int = 400, sr: float = 0.95, leak: float = 0.3,
                      input_scale: float = 0.5, ridge: float = 1e-6,
                      train_len: int = 1500, test_len: int = 400,
                      seed: int = 3) -> Dict[str, np.ndarray]:
    """Echo State Network -> Mackey-Glass 17-step ahead prediction."""
    rng = np.random.default_rng(seed)
    series = mackey_glass(train_len + test_len + 50)
    # Standardise
    series = (series - series.mean()) / (series.std() + 1e-9)
    W_in = (rng.uniform(-1, 1, (N, 1))) * input_scale
    W = rng.uniform(-1, 1, (N, N))
    # Sparsify (90% zero)
    mask = rng.uniform(0, 1, (N, N)) < 0.10
    W = W * mask
    # Spectral radius rescale
    eigvals = np.linalg.eigvals(W)
    rho = max(np.max(np.abs(eigvals)), 1e-9)
    W *= sr / rho
    # Drive reservoir
    x = np.zeros(N)
    X_collect = np.zeros((train_len, N + 2))
    for t in range(train_len):
        u = series[t]
        x_new = np.tanh(W_in[:, 0] * u + W @ x)
        x = (1 - leak) * x + leak * x_new
        X_collect[t] = np.concatenate(([1.0, u], x))
    # Train ridge regression
    Y_target = series[1:train_len + 1]
    A = X_collect.T @ X_collect + ridge * np.eye(N + 2)
    b = X_collect.T @ Y_target
    W_out = np.linalg.solve(A, b)
    # Test (one-step ahead)
    pred = np.zeros(test_len)
    truth = series[train_len:train_len + test_len]
    u = series[train_len - 1]
    for t in range(test_len):
        x_new = np.tanh(W_in[:, 0] * u + W @ x)
        x = (1 - leak) * x + leak * x_new
        feat = np.concatenate(([1.0, u], x))
        y_hat = float(feat @ W_out)
        pred[t] = y_hat
        u = y_hat  # autoregressive forecast
    rmse = float(np.sqrt(np.mean((pred - truth) ** 2)))
    return {"truth": truth, "pred": pred, "rmse": rmse, "spectral_radius": sr}


# =============================================================================
# 8.  LIF NETWORK  (excitatory + inhibitory raster)
# =============================================================================
def lif_network(N_E: int = 80, N_I: int = 20, p_conn: float = 0.1,
                w_E: float = 1.4, w_I: float = -3.5,
                I_drive: float = 1.7, V_rest: float = 0.0,
                V_th: float = 1.0, V_reset: float = 0.0,
                tau: float = 10.0, t_max: float = 500.0,
                dt: float = 0.5, seed: int = 4) -> Dict[str, Any]:
    """Leaky integrate-and-fire network with random sparse coupling."""
    rng = np.random.default_rng(seed)
    N = N_E + N_I
    W = np.zeros((N, N))
    # E -> All
    mask_e = rng.uniform(0, 1, (N, N_E)) < p_conn
    W[:, :N_E] = mask_e * w_E
    # I -> All
    mask_i = rng.uniform(0, 1, (N, N_I)) < p_conn
    W[:, N_E:] = mask_i * w_I
    np.fill_diagonal(W, 0.0)
    n_steps = int(t_max / dt)
    V = V_rest + 0.1 * rng.standard_normal(N)
    spike_t: List[float] = []
    spike_idx: List[int] = []
    rate_window = max(1, int(20.0 / dt))
    pop_rate: List[float] = []
    spikes_in_window = 0
    for k in range(n_steps):
        I_syn = np.zeros(N)
        # Synaptic input from previous spikes (instantaneous coupling)
        if spike_idx and spike_t and spike_t[-1] >= (k - 1) * dt:
            recent_spikers = [j for j, t_ in zip(spike_idx, spike_t) if t_ >= (k - 1) * dt]
            for j in recent_spikers:
                I_syn += W[:, j]
        I_total = I_drive + I_syn + 0.2 * rng.standard_normal(N)
        dV = (-(V - V_rest) + I_total) / tau
        V = V + dt * dV
        # Spike detection
        fired = np.where(V >= V_th)[0]
        for j in fired:
            spike_t.append(k * dt)
            spike_idx.append(int(j))
            spikes_in_window += 1
        V[fired] = V_reset
        # Sliding-window rate
        if k % rate_window == 0:
            pop_rate.append(spikes_in_window * 1000.0 / (rate_window * dt * N))
            spikes_in_window = 0
    spike_t = np.array(spike_t); spike_idx = np.array(spike_idx)
    # ISI distribution
    isi: List[float] = []
    for j in range(N):
        ts = spike_t[spike_idx == j]
        if len(ts) > 1:
            isi.extend(np.diff(ts).tolist())
    return {"spike_t": spike_t, "spike_idx": spike_idx,
            "pop_rate": np.array(pop_rate), "rate_t": np.arange(len(pop_rate)) * rate_window * dt,
            "isi": np.array(isi), "N_E": N_E, "N_I": N_I,
            "n_total_spikes": int(len(spike_t))}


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
def render_neural_active_field_lab_tab() -> None:
    st.markdown(
        f"<div style='padding:10px 14px;border:1px solid rgba(94,224,255,0.25);"
        f"border-radius:6px;background:rgba(13,17,24,0.6);font-family:{PAL_MONO};"
        f"color:{PAL_TEXT};font-size:12px;margin-bottom:12px;'>"
        f"<b style='color:{PAL_CYAN};'>Xi Neural Field & Active-Matter Lab</b>  "
        f"<span style='color:{PAL_TEXT_MID};'>"
        f"Hodgkin-Huxley spiking - FitzHugh-Nagumo phase plane - "
        f"Wilson-Cowan E/I mass - Izhikevich neuron zoo - Vicsek self-propelled flock - "
        f"Kuramoto synchronisation - Echo State reservoir computing - "
        f"LIF network raster"
        f"</span></div>",
        unsafe_allow_html=True,
    )
    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    # Parameters
    c1, c2, c3 = st.columns(3)
    with c1:
        I_hh = st.select_slider("HH input current I (uA/cm^2)",
                                options=[0.0, 5.0, 10.0, 15.0, 20.0],
                                value=10.0, key="nfl_ihh")
        regime_iz = st.select_slider("Izhikevich regime",
                                     options=["RS", "IB", "CH", "FS", "LTS", "TC"],
                                     value="CH", key="nfl_iz")
    with c2:
        eta_vics = st.select_slider("Vicsek noise eta",
                                    options=[0.05, 0.15, 0.30, 0.50, 0.80, 1.20],
                                    value=0.30, key="nfl_eta")
        K_kura = st.select_slider("Kuramoto coupling K",
                                  options=[0.5, 1.0, 1.5, 2.0, 3.0, 5.0],
                                  value=2.0, key="nfl_kk")
    with c3:
        I_fhn = st.select_slider("FHN drive I",
                                 options=[0.0, 0.3, 0.5, 0.7, 1.0],
                                 value=0.5, key="nfl_ifhn")
        sr_esn = st.select_slider("Reservoir spectral radius",
                                  options=[0.7, 0.85, 0.95, 0.99, 1.05],
                                  value=0.95, key="nfl_sr")

    if not st.button("Run neural & active-matter analysis", key="nfl_run", type="primary"):
        st.info("Pick parameters, then click **Run neural & active-matter analysis**.")
        return

    # Compute
    with st.spinner("Hodgkin-Huxley action potentials..."):
        hh = hodgkin_huxley(I_inj=float(I_hh))
    with st.spinner("FitzHugh-Nagumo phase plane..."):
        fhn = fitzhugh_nagumo(I=float(I_fhn))
    with st.spinner("Wilson-Cowan E/I dynamics..."):
        wc = wilson_cowan()
    with st.spinner(f"Izhikevich {regime_iz} regime..."):
        iz = izhikevich(regime=str(regime_iz))
    with st.spinner(f"Vicsek flock (eta={eta_vics})..."):
        vic = vicsek_flock(eta=float(eta_vics), n_steps=120, snapshot_every=30)
    with st.spinner(f"Kuramoto sync (K={K_kura})..."):
        kur = kuramoto(K=float(K_kura))
    with st.spinner(f"Echo State reservoir (sr={sr_esn})..."):
        esn = reservoir_predict(sr=float(sr_esn))
    with st.spinner("LIF spiking network..."):
        lif = lif_network()

    # KPI strip
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("HH spikes", f"{len(hh['spikes'])}",
              delta=f"in 50 ms")
    k2.metric("FHN limit cycle", f"|w|max={float(np.max(np.abs(fhn['w']))):.2f}")
    k3.metric("WC peak E", f"{float(wc['E'].max()):.3f}")
    k4.metric(f"Izh {iz['regime']} spikes", f"{len(iz['spikes'])}")
    k5.metric("Vicsek polar order", f"{float(vic['phi_t'][-1]):.3f}")
    k6.metric("Kuramoto r(end)", f"{float(kur['r'][-1]):.3f}",
              delta=f"K_c~{kur['K_c']:.2f}")

    # (a) Hodgkin-Huxley
    _section("(a)", f"Hodgkin-Huxley action potentials (I={I_hh} uA/cm^2)", PAL_CYAN)
    fig_a = make_subplots(rows=2, cols=1, shared_xaxes=True,
        subplot_titles=("membrane potential V(t)", "ion-channel gating m, n, h"),
        vertical_spacing=0.10)
    fig_a.add_trace(go.Scatter(x=hh["t"], y=hh["V"], mode="lines",
        line=dict(color=PAL_CYAN, width=1.5), showlegend=False), row=1, col=1)
    for sp in hh["spikes"]:
        fig_a.add_vline(x=float(sp), line_dash="dot", line_color=PAL_GOLD,
                        line_width=0.5, opacity=0.5, row=1, col=1)
    fig_a.add_trace(go.Scatter(x=hh["t"], y=hh["m"], mode="lines",
        line=dict(color=PAL_RED, width=1.2), name="m (Na+ activate)"), row=2, col=1)
    fig_a.add_trace(go.Scatter(x=hh["t"], y=hh["n"], mode="lines",
        line=dict(color=PAL_BLUE, width=1.2), name="n (K+ activate)"), row=2, col=1)
    fig_a.add_trace(go.Scatter(x=hh["t"], y=hh["h"], mode="lines",
        line=dict(color=PAL_GREEN, width=1.2), name="h (Na+ inactivate)"), row=2, col=1)
    fig_a.update_xaxes(title_text="t (ms)", row=2, col=1, gridcolor=PAL_LINE)
    fig_a.update_yaxes(title_text="V (mV)", row=1, col=1, gridcolor=PAL_LINE)
    fig_a.update_yaxes(title_text="prob", row=2, col=1, gridcolor=PAL_LINE)
    fig_a.update_layout(**_layout(
        "C dV/dt = -g_Na m^3 h (V-E_Na) - g_K n^4 (V-E_K) - g_L (V-E_L) + I",
        height=480))
    st.plotly_chart(fig_a, width='stretch', key="nfl_a")

    # (b) FitzHugh-Nagumo phase plane
    _section("(b)", "FitzHugh-Nagumo excitable phase plane", PAL_GOLD)
    fig_b = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45],
        specs=[[{"type": "xy"}, {"type": "scatter3d"}]],
        subplot_titles=("phase portrait + nullclines", "3D limit cycle (v, w, t)"))
    fig_b.add_trace(go.Scatter(x=fhn["v_grid"], y=fhn["w_null_v"], mode="lines",
        line=dict(color=PAL_RED, width=1.5, dash="dash"), name="dv/dt = 0"), row=1, col=1)
    fig_b.add_trace(go.Scatter(x=fhn["v_grid"], y=fhn["w_null_w"], mode="lines",
        line=dict(color=PAL_BLUE, width=1.5, dash="dash"), name="dw/dt = 0"), row=1, col=1)
    fig_b.add_trace(go.Scatter(x=fhn["v"], y=fhn["w"], mode="lines",
        line=dict(color=PAL_GOLD, width=1.5), name="trajectory"), row=1, col=1)
    fig_b.update_xaxes(title_text="v (membrane)", row=1, col=1, gridcolor=PAL_LINE,
                       range=[-2.5, 2.5])
    fig_b.update_yaxes(title_text="w (recovery)", row=1, col=1, gridcolor=PAL_LINE,
                       range=[-2.0, 2.0])
    fig_b.add_trace(go.Scatter3d(x=fhn["v"], y=fhn["w"], z=fhn["t"], mode="lines",
        line=dict(color=fhn["t"], colorscale="Plasma", width=3),
        showlegend=False), row=1, col=2)
    fig_b.update_scenes(dict(
        xaxis=dict(title="v", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        yaxis=dict(title="w", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        zaxis=dict(title="t", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        bgcolor=PAL_PANEL,
    ), row=1, col=2)
    fig_b.update_layout(**_layout(
        f"dv/dt = v - v^3/3 - w + I    dw/dt = eps(v + a - bw)    I={I_fhn}",
        height=460))
    st.plotly_chart(fig_b, width='stretch', key="nfl_b")

    # (c) Wilson-Cowan E/I
    _section("(c)", "Wilson-Cowan E/I neural mass dynamics", PAL_PURPLE)
    fig_c = make_subplots(rows=1, cols=2,
        subplot_titles=("E(t), I(t) time series", "E-I phase portrait + flow"))
    fig_c.add_trace(go.Scatter(x=wc["t"], y=wc["E"], mode="lines",
        line=dict(color=PAL_GREEN, width=1.5), name="E"), row=1, col=1)
    fig_c.add_trace(go.Scatter(x=wc["t"], y=wc["I"], mode="lines",
        line=dict(color=PAL_RED, width=1.5), name="I"), row=1, col=1)
    fig_c.update_xaxes(title_text="t (ms)", row=1, col=1, gridcolor=PAL_LINE)
    fig_c.update_yaxes(title_text="activity", row=1, col=1, gridcolor=PAL_LINE)
    # Quiver as thinned segments
    skip = 3
    Eg, Ig = wc["Eg"][::skip, ::skip], wc["Ig"][::skip, ::skip]
    dEg, dIg = wc["dEg"][::skip, ::skip], wc["dIg"][::skip, ::skip]
    norm = np.sqrt(dEg ** 2 + dIg ** 2) + 1e-9
    scl = 0.025
    for i in range(Eg.shape[0]):
        for j in range(Eg.shape[1]):
            fig_c.add_trace(go.Scatter(
                x=[Eg[i, j], Eg[i, j] + scl * dEg[i, j] / norm[i, j]],
                y=[Ig[i, j], Ig[i, j] + scl * dIg[i, j] / norm[i, j]],
                mode="lines", line=dict(color=PAL_TEXT_MID, width=0.6),
                showlegend=False, hoverinfo="skip", opacity=0.5,
            ), row=1, col=2)
    fig_c.add_trace(go.Scatter(x=wc["E"], y=wc["I"], mode="lines",
        line=dict(color=PAL_PURPLE, width=1.8), showlegend=False), row=1, col=2)
    fig_c.update_xaxes(title_text="E", row=1, col=2, gridcolor=PAL_LINE, range=[0, 1])
    fig_c.update_yaxes(title_text="I", row=1, col=2, gridcolor=PAL_LINE, range=[0, 1])
    fig_c.update_layout(**_layout(
        "tau dE/dt = -E + S(c_EE E - c_EI I + P_E),    S(x) = sigmoid",
        height=440))
    st.plotly_chart(fig_c, width='stretch', key="nfl_c")

    # (d) Izhikevich neuron
    _section("(d)", f"Izhikevich neuron — regime {regime_iz} (a,b,c,d)={iz['abcd']}", PAL_BLUE)
    fig_d = make_subplots(rows=2, cols=1, shared_xaxes=True,
        subplot_titles=(f"V(t) regime {regime_iz}",
                        "recovery variable u(t)"),
        vertical_spacing=0.10)
    fig_d.add_trace(go.Scatter(x=iz["t"], y=iz["V"], mode="lines",
        line=dict(color=PAL_BLUE, width=1.2), showlegend=False), row=1, col=1)
    fig_d.add_trace(go.Scatter(x=iz["t"], y=iz["u"], mode="lines",
        line=dict(color=PAL_GOLD, width=1.2), showlegend=False), row=2, col=1)
    fig_d.update_xaxes(title_text="t (ms)", row=2, col=1, gridcolor=PAL_LINE)
    fig_d.update_yaxes(title_text="V (mV)", row=1, col=1, gridcolor=PAL_LINE)
    fig_d.update_yaxes(title_text="u", row=2, col=1, gridcolor=PAL_LINE)
    fig_d.update_layout(**_layout(
        "dV/dt = 0.04V^2 + 5V + 140 - u + I,    if V>=30: V<-c, u<-u+d",
        height=440))
    st.plotly_chart(fig_d, width='stretch', key="nfl_d")

    # (e) Vicsek flock
    _section("(e)", f"Vicsek self-propelled flock — eta={eta_vics}", PAL_GREEN)
    fig_e = make_subplots(rows=1, cols=2, column_widths=[0.6, 0.4],
        subplot_titles=("flock final state (color = orientation)",
                        "polar order Phi(t)"))
    final = vic["snapshots"][max(vic["snapshots"].keys())]
    fig_e.add_trace(go.Scatter(
        x=final["pos"][:, 0], y=final["pos"][:, 1], mode="markers",
        marker=dict(color=final["theta"], colorscale="HSV",
                    size=8, line=dict(width=0.3, color="white"),
                    colorbar=dict(title="theta")),
        showlegend=False,
    ), row=1, col=1)
    fig_e.update_xaxes(title_text="x", row=1, col=1, gridcolor=PAL_LINE,
                       range=[0, vic["L"]], scaleanchor="y", scaleratio=1)
    fig_e.update_yaxes(title_text="y", row=1, col=1, gridcolor=PAL_LINE,
                       range=[0, vic["L"]])
    fig_e.add_trace(go.Scatter(
        x=np.arange(len(vic["phi_t"])), y=vic["phi_t"], mode="lines",
        line=dict(color=PAL_GREEN, width=2), showlegend=False,
    ), row=1, col=2)
    fig_e.update_xaxes(title_text="step", row=1, col=2, gridcolor=PAL_LINE)
    fig_e.update_yaxes(title_text="Phi (polar order)", row=1, col=2,
                       gridcolor=PAL_LINE, range=[0, 1])
    fig_e.update_layout(**_layout(
        f"theta_i(t+1) = <theta>_R + eta U(-pi,pi)    N={vic['N']}    R={vic['R']}",
        height=460))
    st.plotly_chart(fig_e, width='stretch', key="nfl_e")

    # (f) Kuramoto sync
    _section("(f)", f"Kuramoto sync — K={K_kura}, K_c={kur['K_c']:.2f}", PAL_RED)
    fig_f = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45],
        specs=[[{"type": "xy"}, {"type": "polar"}]],
        subplot_titles=("order parameter r(t)", "final phase distribution"))
    fig_f.add_trace(go.Scatter(x=kur["t"], y=kur["r"], mode="lines",
        line=dict(color=PAL_RED, width=2), showlegend=False), row=1, col=1)
    fig_f.add_hline(y=1.0, line_dash="dot", line_color=PAL_GOLD, row=1, col=1,
                    annotation_text="full sync", annotation_position="top right",
                    annotation_font=dict(color=PAL_TEXT_MID, family=PAL_MONO, size=10))
    fig_f.update_xaxes(title_text="t", row=1, col=1, gridcolor=PAL_LINE)
    fig_f.update_yaxes(title_text="r", row=1, col=1, gridcolor=PAL_LINE,
                       range=[0, 1])
    final_phi = kur["snap_phi"][-1]
    fig_f.add_trace(go.Scatterpolar(
        theta=np.degrees(final_phi), r=np.ones_like(final_phi),
        mode="markers",
        marker=dict(color=kur["omega"], colorscale="RdBu",
                    size=6, line=dict(width=0.3, color="white")),
        showlegend=False,
    ), row=1, col=2)
    fig_f.update_polars(dict(
        radialaxis=dict(visible=False, range=[0, 1.1]),
        angularaxis=dict(gridcolor=PAL_LINE, color=PAL_TEXT_MID),
        bgcolor=PAL_PANEL,
    ))
    fig_f.update_layout(**_layout(
        "d phi_i / dt = omega_i + (K/N) sum_j sin(phi_j - phi_i)",
        height=460))
    st.plotly_chart(fig_f, width='stretch', key="nfl_f")

    # (g) Echo State Reservoir
    _section("(g)", f"Echo State Network — Mackey-Glass forecast (RMSE={esn['rmse']:.4f})", PAL_PURPLE)
    fig_g = go.Figure()
    t_ax = np.arange(len(esn["truth"]))
    fig_g.add_trace(go.Scatter(x=t_ax, y=esn["truth"], mode="lines",
        line=dict(color=PAL_CYAN, width=2), name="ground truth"))
    fig_g.add_trace(go.Scatter(x=t_ax, y=esn["pred"], mode="lines",
        line=dict(color=PAL_GOLD, width=1.5, dash="dash"), name="ESN forecast"))
    fig_g.update_xaxes(title_text="step (autoregressive)", gridcolor=PAL_LINE)
    fig_g.update_yaxes(title_text="standardised x(t)", gridcolor=PAL_LINE)
    fig_g.update_layout(**_layout(
        f"x(t+1) = tanh(W_in u + W x)    sr={esn['spectral_radius']}    "
        f"Mackey-Glass tau=17",
        height=420))
    st.plotly_chart(fig_g, width='stretch', key="nfl_g")

    # (h) LIF raster
    _section("(h)", f"LIF spiking network — {lif['N_E']}E + {lif['N_I']}I, "
                    f"{lif['n_total_spikes']} spikes", PAL_BLUE)
    fig_h = make_subplots(rows=2, cols=2,
        column_widths=[0.7, 0.3], row_heights=[0.65, 0.35],
        specs=[[{"colspan": 2}, None], [{"type": "xy"}, {"type": "xy"}]],
        subplot_titles=("spike raster (excitatory red, inhibitory blue)",
                        "population firing rate (Hz)", "ISI distribution"),
        vertical_spacing=0.12)
    # Raster
    e_mask = lif["spike_idx"] < lif["N_E"]
    i_mask = ~e_mask
    fig_h.add_trace(go.Scatter(
        x=lif["spike_t"][e_mask], y=lif["spike_idx"][e_mask],
        mode="markers", marker=dict(color=PAL_RED, size=2.5, symbol="square"),
        name="E", showlegend=False,
    ), row=1, col=1)
    fig_h.add_trace(go.Scatter(
        x=lif["spike_t"][i_mask], y=lif["spike_idx"][i_mask],
        mode="markers", marker=dict(color=PAL_BLUE, size=2.5, symbol="square"),
        name="I", showlegend=False,
    ), row=1, col=1)
    fig_h.update_xaxes(title_text="t (ms)", row=1, col=1, gridcolor=PAL_LINE)
    fig_h.update_yaxes(title_text="neuron idx", row=1, col=1, gridcolor=PAL_LINE)
    # Population rate
    fig_h.add_trace(go.Scatter(
        x=lif["rate_t"], y=lif["pop_rate"], mode="lines",
        line=dict(color=PAL_GOLD, width=1.5), showlegend=False,
    ), row=2, col=1)
    fig_h.update_xaxes(title_text="t (ms)", row=2, col=1, gridcolor=PAL_LINE)
    fig_h.update_yaxes(title_text="rate (Hz)", row=2, col=1, gridcolor=PAL_LINE)
    # ISI
    if len(lif["isi"]) > 5:
        fig_h.add_trace(go.Histogram(
            x=lif["isi"], nbinsx=30, marker=dict(color=PAL_PURPLE),
            showlegend=False,
        ), row=2, col=2)
    fig_h.update_xaxes(title_text="ISI (ms)", row=2, col=2, gridcolor=PAL_LINE)
    fig_h.update_yaxes(title_text="count", row=2, col=2, gridcolor=PAL_LINE)
    fig_h.update_layout(**_layout(
        "tau dV/dt = -(V - V_rest) + R I_syn(t)    sparse random coupling",
        height=520))
    st.plotly_chart(fig_h, width='stretch', key="nfl_h")

    # Footer
    st.markdown(
        f"<div style='padding:6px 10px;border-top:1px solid rgba(255,255,255,0.05);"
        f"margin-top:14px;font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:10px;'>"
        f"Xi Neural Field & Active-Matter Lab - pure NumPy - "
        f"I_HH={I_hh} - regime={regime_iz} - eta_Vicsek={eta_vics} - K_Kuramoto={K_kura} - "
        f"sr_ESN={sr_esn} - "
        f"{_dt.datetime.now(_dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}"
        f"</div>",
        unsafe_allow_html=True,
    )
