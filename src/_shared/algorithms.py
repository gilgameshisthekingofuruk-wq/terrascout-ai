"""Canonical implementations of frequently duplicated numerical helpers.

Identified by Agent B16 as the 14 most-duplicated primitives across the
TerraScout AI lab modules. Centralising them here lets every lab page
share a single tested implementation.

All functions are NumPy-only (no SciPy required) so they can run in the
constrained Streamlit Cloud environment.

Public API
----------
    union_find_h0(field, threshold=None)
    chol_solve(K, y, jitter=1e-6)
    metropolis_hastings(log_post, x0, n_samples, proposal_scale=0.5,
                        rng=None, burn_in=0, thin=1)
    hmc_leapfrog(grad_log_post, q0, n_samples, step_size=0.05,
                 n_leapfrog=20, mass=None, rng=None)
    ou_exact_step(x, theta, mu, sigma, dt, rng=None)
    kalman_filter_smoother(z, A, H, Q, R, x0=None, P0=None)
    sinkhorn(p, q, C, eps=0.05, n_iter=100, tol=1e-9)
    welch_psd(x, n_seg=256, overlap=0.5, fs=1.0, window="hann")
    fft2_radial(Z, n_bins=64)
    christoffel(g, dx=1.0, dy=1.0)
    geodesic_rk4(p0, v0, christoffel_field, n_steps=200, dt=0.01,
                 dx=1.0, dy=1.0)
    gauss_mean_monge(Z, dx=1.0, dy=1.0)
    schwarzschild_lensing(M, b, G=6.6743e-11, c=2.99792458e8)
    soft_threshold(z, gamma)
    proximal_l1(z, gamma)

All routines are deterministic when an explicit ``rng`` (numpy Generator)
is supplied where applicable.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Union-Find / persistent homology H0
# ---------------------------------------------------------------------------
def union_find_h0(
    field: np.ndarray,
    threshold: Optional[float] = None,
) -> Tuple[np.ndarray, list]:
    """Compute 0-dimensional persistent homology of a 2D scalar field.

    Sublevel-set filtration: pixels are added in ascending value order and
    connected to already-active 4-neighbours. Each merger of two components
    "kills" the higher-birth component and records a (birth, death) pair.

    Parameters
    ----------
    field : (H, W) ndarray
        Real-valued 2D scalar field.
    threshold : float, optional
        Optional upper-bound; pixels with value > threshold are ignored.

    Returns
    -------
    labels : (H, W) int ndarray
        Final component label for each pixel (-1 = inactive).
    pairs : list[(birth, death)]
        Persistence pairs. The longest-lived component has death=+inf.
    """
    field = np.asarray(field, dtype=float)
    H, W = field.shape
    n = H * W
    flat = field.ravel()

    order = np.argsort(flat, kind="mergesort")
    if threshold is not None:
        order = order[flat[order] <= threshold]

    parent = -np.ones(n, dtype=np.int64)
    birth = np.full(n, np.inf)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs: list = []

    for idx in order:
        y, x = divmod(int(idx), W)
        parent[idx] = idx
        birth[idx] = flat[idx]
        my_root = idx

        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W:
                nb = ny * W + nx
                if parent[nb] != -1:
                    r1 = find(my_root)
                    r2 = find(nb)
                    if r1 != r2:
                        # Elder rule: keep older (smaller-birth) root alive
                        if birth[r1] <= birth[r2]:
                            parent[r2] = r1
                            pairs.append((float(birth[r2]), float(flat[idx])))
                            my_root = r1
                        else:
                            parent[r1] = r2
                            pairs.append((float(birth[r1]), float(flat[idx])))
                            my_root = r2

    labels = -np.ones(n, dtype=np.int64)
    for i in range(n):
        if parent[i] != -1:
            labels[i] = find(i)
    # Add the surviving component(s) with infinite death
    survivors = set(int(labels[i]) for i in range(n) if labels[i] != -1)
    for r in survivors:
        pairs.append((float(birth[r]), float("inf")))

    # Deduplicate while preserving order (the survivor entry is unique
    # per remaining root). Survivor pairs are appended last.
    return labels.reshape(H, W), pairs


# ---------------------------------------------------------------------------
# 2. Cholesky solve with jitter
# ---------------------------------------------------------------------------
def chol_solve(
    K: np.ndarray,
    y: np.ndarray,
    jitter: float = 1e-6,
    max_tries: int = 6,
) -> np.ndarray:
    """Solve K x = y using Cholesky with adaptive jitter for stability.

    Increases the jitter exponentially until decomposition succeeds.
    """
    K = np.asarray(K, dtype=float)
    y = np.asarray(y, dtype=float)
    n = K.shape[0]
    cur = jitter
    for _ in range(max_tries):
        try:
            L = np.linalg.cholesky(K + cur * np.eye(n))
            z = np.linalg.solve(L, y)
            x = np.linalg.solve(L.T, z)
            return x
        except np.linalg.LinAlgError:
            cur *= 10.0
    # Fallback to least-squares pseudoinverse
    return np.linalg.lstsq(K + cur * np.eye(n), y, rcond=None)[0]


# ---------------------------------------------------------------------------
# 3. Metropolis-Hastings MCMC
# ---------------------------------------------------------------------------
def metropolis_hastings(
    log_post: Callable[[np.ndarray], float],
    x0: np.ndarray,
    n_samples: int,
    proposal_scale: float = 0.5,
    rng: Optional[np.random.Generator] = None,
    burn_in: int = 0,
    thin: int = 1,
) -> Tuple[np.ndarray, float]:
    """Random-walk Metropolis-Hastings.

    Returns
    -------
    samples : (n_kept, d) ndarray
    accept_rate : float
    """
    rng = rng or np.random.default_rng()
    x = np.asarray(x0, dtype=float).copy()
    d = x.size
    total = burn_in + n_samples * thin
    out = np.empty((n_samples, d))
    cur_lp = float(log_post(x))
    accepted = 0
    kept = 0
    for t in range(total):
        prop = x + rng.normal(scale=proposal_scale, size=d)
        new_lp = float(log_post(prop))
        if np.log(rng.random()) < new_lp - cur_lp:
            x = prop
            cur_lp = new_lp
            accepted += 1
        if t >= burn_in and (t - burn_in) % thin == 0 and kept < n_samples:
            out[kept] = x
            kept += 1
    return out, accepted / max(total, 1)


# ---------------------------------------------------------------------------
# 4. Hamiltonian Monte Carlo (leapfrog)
# ---------------------------------------------------------------------------
def hmc_leapfrog(
    log_post: Callable[[np.ndarray], float],
    grad_log_post: Callable[[np.ndarray], np.ndarray],
    q0: np.ndarray,
    n_samples: int,
    step_size: float = 0.05,
    n_leapfrog: int = 20,
    mass: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, float]:
    """Hamiltonian Monte Carlo with the standard leapfrog integrator."""
    rng = rng or np.random.default_rng()
    q = np.asarray(q0, dtype=float).copy()
    d = q.size
    if mass is None:
        mass = np.ones(d)
    inv_mass = 1.0 / mass
    out = np.empty((n_samples, d))
    accepted = 0
    cur_lp = float(log_post(q))
    for i in range(n_samples):
        p = rng.normal(size=d) * np.sqrt(mass)
        cur_K = 0.5 * np.sum(p * p * inv_mass)

        q_new = q.copy()
        p_new = p.copy()
        # Half-step momentum
        p_new = p_new + 0.5 * step_size * grad_log_post(q_new)
        for _ in range(n_leapfrog - 1):
            q_new = q_new + step_size * p_new * inv_mass
            p_new = p_new + step_size * grad_log_post(q_new)
        q_new = q_new + step_size * p_new * inv_mass
        p_new = p_new + 0.5 * step_size * grad_log_post(q_new)

        new_lp = float(log_post(q_new))
        new_K = 0.5 * np.sum(p_new * p_new * inv_mass)

        log_alpha = (new_lp - new_K) - (cur_lp - cur_K)
        if np.log(rng.random()) < log_alpha:
            q, cur_lp = q_new, new_lp
            accepted += 1
        out[i] = q
    return out, accepted / max(n_samples, 1)


# ---------------------------------------------------------------------------
# 5. Ornstein-Uhlenbeck exact step
# ---------------------------------------------------------------------------
def ou_exact_step(
    x: np.ndarray | float,
    theta: float,
    mu: float,
    sigma: float,
    dt: float,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray | float:
    """Exact discretisation of dX = theta*(mu - X) dt + sigma dW.

    The transition is Gaussian with
        E[X_{t+dt} | X_t] = mu + (X_t - mu) * exp(-theta dt)
        Var = sigma^2 / (2 theta) * (1 - exp(-2 theta dt))
    """
    rng = rng or np.random.default_rng()
    decay = np.exp(-theta * dt)
    mean = mu + (x - mu) * decay
    if theta > 0:
        var = (sigma ** 2) / (2.0 * theta) * (1.0 - np.exp(-2.0 * theta * dt))
    else:
        var = (sigma ** 2) * dt  # Brownian limit
    eps = rng.standard_normal(size=np.shape(x))
    return mean + np.sqrt(np.maximum(var, 0.0)) * eps


# ---------------------------------------------------------------------------
# 6. Kalman filter + RTS smoother
# ---------------------------------------------------------------------------
def kalman_filter_smoother(
    z: np.ndarray,
    A: np.ndarray,
    H: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    x0: Optional[np.ndarray] = None,
    P0: Optional[np.ndarray] = None,
) -> dict:
    """Linear-Gaussian Kalman filter followed by the RTS smoother.

    Parameters
    ----------
    z : (T, m) measurements
    A : (n, n) state transition
    H : (m, n) observation
    Q : (n, n) process noise covariance
    R : (m, m) observation noise covariance

    Returns
    -------
    dict with keys ``x_filt``, ``P_filt``, ``x_smooth``, ``P_smooth``.
    """
    z = np.atleast_2d(np.asarray(z, dtype=float))
    if z.ndim == 1:
        z = z[:, None]
    T = z.shape[0]
    n = A.shape[0]
    if x0 is None:
        x0 = np.zeros(n)
    if P0 is None:
        P0 = np.eye(n)

    x_pred = np.zeros((T, n))
    P_pred = np.zeros((T, n, n))
    x_filt = np.zeros((T, n))
    P_filt = np.zeros((T, n, n))

    x = x0.copy()
    P = P0.copy()
    I = np.eye(n)
    for t in range(T):
        # Predict
        x = A @ x
        P = A @ P @ A.T + Q
        x_pred[t] = x
        P_pred[t] = P
        # Update
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        innov = z[t] - H @ x
        x = x + K @ innov
        P = (I - K @ H) @ P
        x_filt[t] = x
        P_filt[t] = P

    # RTS backward pass
    x_smooth = x_filt.copy()
    P_smooth = P_filt.copy()
    for t in range(T - 2, -1, -1):
        C = P_filt[t] @ A.T @ np.linalg.inv(P_pred[t + 1])
        x_smooth[t] = x_filt[t] + C @ (x_smooth[t + 1] - x_pred[t + 1])
        P_smooth[t] = P_filt[t] + C @ (P_smooth[t + 1] - P_pred[t + 1]) @ C.T

    return {
        "x_filt": x_filt,
        "P_filt": P_filt,
        "x_smooth": x_smooth,
        "P_smooth": P_smooth,
    }


# ---------------------------------------------------------------------------
# 7. Sinkhorn entropic OT
# ---------------------------------------------------------------------------
def sinkhorn(
    p: np.ndarray,
    q: np.ndarray,
    C: np.ndarray,
    eps: float = 0.05,
    n_iter: int = 100,
    tol: float = 1e-9,
) -> Tuple[np.ndarray, float]:
    """Entropic-regularised optimal transport via Sinkhorn iterations.

    Returns the transport plan ``T`` (shape m x n) and the cost <T, C>.
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    C = np.asarray(C, dtype=float)
    K = np.exp(-C / eps)
    u = np.ones_like(p)
    v = np.ones_like(q)
    for _ in range(n_iter):
        u_new = p / (K @ v + 1e-300)
        v_new = q / (K.T @ u_new + 1e-300)
        if (
            np.linalg.norm(u_new - u) < tol
            and np.linalg.norm(v_new - v) < tol
        ):
            u, v = u_new, v_new
            break
        u, v = u_new, v_new
    T = np.diag(u) @ K @ np.diag(v)
    cost = float(np.sum(T * C))
    return T, cost


# ---------------------------------------------------------------------------
# 8. Welch PSD
# ---------------------------------------------------------------------------
def welch_psd(
    x: np.ndarray,
    n_seg: int = 256,
    overlap: float = 0.5,
    fs: float = 1.0,
    window: str = "hann",
) -> Tuple[np.ndarray, np.ndarray]:
    """Welch's averaged-periodogram power spectral density estimate."""
    x = np.asarray(x, dtype=float).ravel()
    N = x.size
    n_seg = min(n_seg, N)
    step = max(int(n_seg * (1 - overlap)), 1)

    if window == "hann":
        w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_seg) / max(n_seg - 1, 1))
    elif window == "hamming":
        w = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(n_seg) / max(n_seg - 1, 1))
    else:
        w = np.ones(n_seg)
    U = np.sum(w * w)

    segs = []
    start = 0
    while start + n_seg <= N:
        seg = x[start:start + n_seg] * w
        F = np.fft.rfft(seg)
        segs.append((F.conj() * F).real)
        start += step
    if not segs:
        F = np.fft.rfft(x * w[: x.size])
        segs.append((F.conj() * F).real)
    Pxx = np.mean(segs, axis=0) / (fs * U)
    # Single-sided scaling
    Pxx[1:-1] *= 2
    f = np.fft.rfftfreq(n_seg, d=1.0 / fs)
    return f, Pxx


# ---------------------------------------------------------------------------
# 9. Radial-averaged 2D FFT
# ---------------------------------------------------------------------------
def fft2_radial(Z: np.ndarray, n_bins: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """Radially averaged power spectrum of a 2D field."""
    Z = np.asarray(Z, dtype=float)
    F = np.fft.fftshift(np.fft.fft2(Z))
    P = (F.conj() * F).real
    H, W = Z.shape
    cy, cx = H / 2.0, W / 2.0
    y, x = np.indices((H, W))
    r = np.hypot(y - cy, x - cx)
    r_max = r.max()
    bins = np.linspace(0, r_max, n_bins + 1)
    inds = np.digitize(r.ravel(), bins) - 1
    inds = np.clip(inds, 0, n_bins - 1)
    radial = np.zeros(n_bins)
    counts = np.zeros(n_bins)
    np.add.at(radial, inds, P.ravel())
    np.add.at(counts, inds, 1.0)
    radial = radial / np.maximum(counts, 1.0)
    centers = 0.5 * (bins[1:] + bins[:-1])
    return centers, radial


# ---------------------------------------------------------------------------
# 10. Christoffel symbols on a 2D height field metric
# ---------------------------------------------------------------------------
def christoffel(
    g: np.ndarray,
    dx: float = 1.0,
    dy: float = 1.0,
) -> np.ndarray:
    """Compute Christoffel symbols Gamma^k_{ij}(x, y) for a metric g(x, y).

    Parameters
    ----------
    g : (H, W, 2, 2) ndarray
        Metric tensor at each grid point.

    Returns
    -------
    Gamma : (H, W, 2, 2, 2) ndarray
        ``Gamma[..., k, i, j]`` is Gamma^k_{ij}.
    """
    g = np.asarray(g, dtype=float)
    H, W, _, _ = g.shape
    g_inv = np.linalg.inv(g)

    # Partial derivatives of g_{ij} w.r.t. x (axis=1) and y (axis=0)
    dg = np.zeros((H, W, 2, 2, 2))  # last axis: derivative direction (0=y,1=x)
    dg[..., 0] = np.gradient(g, dy, axis=0)
    dg[..., 1] = np.gradient(g, dx, axis=1)

    Gamma = np.zeros((H, W, 2, 2, 2))
    for k in range(2):
        for i in range(2):
            for j in range(2):
                acc = np.zeros((H, W))
                for l in range(2):
                    acc += g_inv[..., k, l] * (
                        dg[..., l, i, j] + dg[..., l, j, i] - dg[..., i, j, l]
                    )
                Gamma[..., k, i, j] = 0.5 * acc
    return Gamma


# ---------------------------------------------------------------------------
# 11. Geodesic integrator (RK4)
# ---------------------------------------------------------------------------
def geodesic_rk4(
    p0: np.ndarray,
    v0: np.ndarray,
    christoffel_field: np.ndarray,
    n_steps: int = 200,
    dt: float = 0.01,
    dx: float = 1.0,
    dy: float = 1.0,
) -> np.ndarray:
    """Integrate the geodesic equation on a 2D grid using RK4.

    The geodesic ODE is  d^2 x^k / dt^2 = -Gamma^k_{ij} v^i v^j.
    """
    p0 = np.asarray(p0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    H, W = christoffel_field.shape[:2]

    def gamma_at(p: np.ndarray) -> np.ndarray:
        ix = int(np.clip(round(p[1] / dx), 0, W - 1))
        iy = int(np.clip(round(p[0] / dy), 0, H - 1))
        return christoffel_field[iy, ix]

    def accel(p: np.ndarray, v: np.ndarray) -> np.ndarray:
        G = gamma_at(p)
        a = np.zeros(2)
        for k in range(2):
            for i in range(2):
                for j in range(2):
                    a[k] -= G[k, i, j] * v[i] * v[j]
        return a

    traj = np.zeros((n_steps + 1, 2))
    traj[0] = p0
    p, v = p0.copy(), v0.copy()
    for s in range(n_steps):
        k1v = accel(p, v)
        k1p = v
        k2v = accel(p + 0.5 * dt * k1p, v + 0.5 * dt * k1v)
        k2p = v + 0.5 * dt * k1v
        k3v = accel(p + 0.5 * dt * k2p, v + 0.5 * dt * k2v)
        k3p = v + 0.5 * dt * k2v
        k4v = accel(p + dt * k3p, v + dt * k3v)
        k4p = v + dt * k3v
        p = p + (dt / 6.0) * (k1p + 2 * k2p + 2 * k3p + k4p)
        v = v + (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
        traj[s + 1] = p
    return traj


# ---------------------------------------------------------------------------
# 12. Monge curvatures (Gaussian + Mean) on a height field
# ---------------------------------------------------------------------------
def gauss_mean_monge(
    Z: np.ndarray,
    dx: float = 1.0,
    dy: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Gaussian (K) and Mean (H) curvatures of a Monge surface z = Z(x, y)."""
    Z = np.asarray(Z, dtype=float)
    fy, fx = np.gradient(Z, dy, dx)
    fyy, fyx = np.gradient(fy, dy, dx)
    fxy, fxx = np.gradient(fx, dy, dx)
    denom = (1.0 + fx * fx + fy * fy)
    K = (fxx * fyy - fxy * fyx) / (denom ** 2)
    Hm = ((1 + fx * fx) * fyy - 2 * fx * fy * fxy + (1 + fy * fy) * fxx) / (
        2.0 * denom ** 1.5
    )
    return K, Hm


# ---------------------------------------------------------------------------
# 13. Schwarzschild point-mass gravitational lensing
# ---------------------------------------------------------------------------
def schwarzschild_lensing(
    M: float,
    b: np.ndarray | float,
    G: float = 6.6743e-11,
    c: float = 2.99792458e8,
) -> np.ndarray | float:
    """Weak-field deflection angle alpha = 4 G M / (c^2 b).

    Parameters
    ----------
    M : float
        Lens mass (kg).
    b : float or ndarray
        Impact parameter(s) (m).

    Returns
    -------
    alpha : float or ndarray
        Deflection angle(s) in radians.
    """
    return 4.0 * G * M / (c ** 2 * np.asarray(b, dtype=float))


# ---------------------------------------------------------------------------
# 14. Soft-thresholding / proximal L1
# ---------------------------------------------------------------------------
def soft_threshold(z: np.ndarray | float, gamma: float) -> np.ndarray:
    """Element-wise soft-thresholding: sign(z) * max(|z| - gamma, 0)."""
    z = np.asarray(z, dtype=float)
    return np.sign(z) * np.maximum(np.abs(z) - gamma, 0.0)


def proximal_l1(z: np.ndarray | float, gamma: float) -> np.ndarray:
    """Proximal operator of gamma * ||.||_1, i.e. soft-thresholding."""
    return soft_threshold(z, gamma)


__all__ = [
    "union_find_h0",
    "chol_solve",
    "metropolis_hastings",
    "hmc_leapfrog",
    "ou_exact_step",
    "kalman_filter_smoother",
    "sinkhorn",
    "welch_psd",
    "fft2_radial",
    "christoffel",
    "geodesic_rk4",
    "gauss_mean_monge",
    "schwarzschild_lensing",
    "soft_threshold",
    "proximal_l1",
]
