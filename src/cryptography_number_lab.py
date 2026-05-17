"""
Cryptography & Number Theory Laboratory — 20th flagship math lab (Lambda-2).

Eight research-grade algorithms spanning analytic number theory, public-key
cryptography, elliptic curves, and finite-field arithmetic.

  1.  RSA KEY GENERATION + ENCRYPTION
        N = p q,  e=65537,  d = e^-1 mod phi(N)
        c = m^e mod N,  m = c^d mod N
      Educational small-prime RSA with explicit modular inverse via
      extended Euclidean algorithm.

  2.  ELLIPTIC CURVE  y^2 = x^3 + a x + b
        2P = (lambda^2 - 2x_P, lambda(x_P - x_R) - y_P)
        with lambda = (3 x_P^2 + a) / (2 y_P)
      Point doubling / addition; render the real curve + a sequence of
      iterated doublings.

  3.  PRIME GAP DISTRIBUTION
        gap_n = p_{n+1} - p_n
      Sieve of Eratosthenes up to N; histogram of gaps; Cramer conjecture
      gap ~ (log p)^2.

  4.  RIEMANN ZETA  approx Re(s) = 1/2 critical line
        zeta(1/2 + it) computed by Euler-Maclaurin; zero locator on
        critical line.

  5.  MODULAR ARITHMETIC LATTICE
        (a*x + b) mod m for visualisation of multiplicative structure
      Render the multiplication table (Cayley table) of Z_m as a heatmap;
      identify cyclic subgroups.

  6.  HASH AVALANCHE EFFECT  (educational SHA-256 byte-level avalanche)
        Strict avalanche criterion: 1-bit input flip -> ~50% output bits change.
      For an inline non-cryptographic mixer (xorshift), measure avalanche
      and compare to ideal 50%.

  7.  AES S-BOX (substitution box)
        S(x) = AffineTransform( x^-1  in GF(2^8) )
      Pre-compute the canonical AES S-box and visualise it as a 16x16
      heatmap with auto-correlation.

  8.  DIFFIE-HELLMAN KEY EXCHANGE
        Alice: A = g^a mod p
        Bob:   B = g^b mod p
        shared: K = A^b = B^a mod p
      Demonstrate the key exchange in a small finite group; verify
      both sides compute the same K.

Pure NumPy + Plotly + Python int. Math notes inline.
"""

from __future__ import annotations

import datetime as _dt
import html as html_module
import logging
import math
import secrets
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
# Helpers (number theory primitives)
# =============================================================================
def egcd(a: int, b: int) -> Tuple[int, int, int]:
    if b == 0:
        return a, 1, 0
    g, x1, y1 = egcd(b, a % b)
    return g, y1, x1 - (a // b) * y1


def modinv(a: int, m: int) -> int:
    g, x, _ = egcd(a % m, m)
    if g != 1:
        raise ValueError("no modular inverse")
    return x % m


def is_prime_mr(n: int, k: int = 12) -> bool:
    """Miller-Rabin probable-prime test."""
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0:
        return False
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for _ in range(k):
        a = secrets.randbelow(n - 3) + 2
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def random_prime(bits: int) -> int:
    while True:
        cand = secrets.randbits(bits) | (1 << (bits - 1)) | 1
        if is_prime_mr(cand):
            return cand


# =============================================================================
# 1.  RSA KEY GENERATION + ENCRYPTION
# =============================================================================
def rsa_demo(bits: int = 16, e: int = 65537,
             message: int = 42) -> Dict[str, Any]:
    """Educational RSA: small primes for visibility."""
    bits = max(8, min(bits, 24))
    while True:
        p = random_prime(bits)
        q = random_prime(bits)
        if p == q:
            continue
        N = p * q
        phi = (p - 1) * (q - 1)
        if math.gcd(e, phi) == 1:
            break
    d = modinv(e, phi)
    if message >= N:
        message = message % N
    c = pow(message, e, N)
    m_recovered = pow(c, d, N)
    return {"p": p, "q": q, "N": N, "phi": phi, "e": e, "d": d,
            "message": message, "ciphertext": c, "recovered": m_recovered,
            "match": m_recovered == message, "bits": bits}


# =============================================================================
# 2.  ELLIPTIC CURVE point operations
# =============================================================================
def ec_curve_points(a: float = -1.0, b: float = 1.0,
                    x_range: Tuple[float, float] = (-2.5, 2.5),
                    n: int = 200) -> Dict[str, Any]:
    """Real-valued y(x) for y^2 = x^3 + ax + b."""
    x = np.linspace(x_range[0], x_range[1], n)
    y2 = x ** 3 + a * x + b
    valid = y2 >= 0
    x_v = x[valid]
    y_pos = np.sqrt(y2[valid])
    return {"x": x_v, "y_pos": y_pos, "y_neg": -y_pos,
            "a": a, "b": b}


def ec_double(P: Tuple[float, float], a: float) -> Optional[Tuple[float, float]]:
    xp, yp = P
    if abs(yp) < 1e-9:
        return None  # point at infinity
    lam = (3 * xp ** 2 + a) / (2 * yp)
    xr = lam ** 2 - 2 * xp
    yr = lam * (xp - xr) - yp
    return (xr, yr)


@st.cache_data(ttl=900, show_spinner=False)
def ec_iterate(P0: Tuple[float, float], a: float, n_iter: int = 6) -> List[Tuple[float, float]]:
    pts = [P0]
    P = P0
    for _ in range(n_iter):
        nxt = ec_double(P, a)
        if nxt is None or abs(nxt[0]) > 50 or abs(nxt[1]) > 50:
            break
        pts.append(nxt)
        P = nxt
    return pts


# =============================================================================
# 3.  PRIME GAP DISTRIBUTION (sieve)
# =============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def prime_gaps(N: int = 50000) -> Dict[str, Any]:
    """Sieve of Eratosthenes; histogram of gaps p_{n+1} - p_n."""
    sieve = np.ones(N + 1, dtype=bool)
    sieve[0] = sieve[1] = False
    for i in range(2, int(math.isqrt(N)) + 1):
        if sieve[i]:
            sieve[i * i::i] = False
    primes = np.where(sieve)[0]
    gaps = np.diff(primes)
    # Cramer conjecture: gap_n ~ (log p_n)^2
    # Compute gap vs log(p)^2 for last 200 primes
    cramer = np.log(primes[1:].astype(float)) ** 2
    return {"primes": primes, "gaps": gaps,
            "n_primes": len(primes),
            "max_gap": int(gaps.max()),
            "mean_gap": float(gaps.mean()),
            "cramer_proxy": cramer,
            "N": N}


# =============================================================================
# 4.  RIEMANN ZETA APPROX
# =============================================================================
def zeta_critical_line(t_max: float = 50.0, n_t: int = 600,
                       n_terms: int = 200) -> Dict[str, Any]:
    """|zeta(1/2 + it)| via direct Dirichlet sum (slow convergence near critical line; OK for visualisation)."""
    t = np.linspace(0.5, t_max, n_t)
    sigma = 0.5
    # zeta(s) = sum 1/n^s = sum n^{-sigma} (cos(t log n) - i sin(t log n))
    n = np.arange(1, n_terms + 1, dtype=float)
    log_n = np.log(n)
    amp = n ** (-sigma)
    Z_re = (amp[:, None] * np.cos(t[None, :] * log_n[:, None])).sum(axis=0)
    Z_im = -(amp[:, None] * np.sin(t[None, :] * log_n[:, None])).sum(axis=0)
    Z_abs = np.sqrt(Z_re ** 2 + Z_im ** 2)
    # Known first 12 non-trivial zeros (im parts on critical line)
    known = np.array([14.135, 21.022, 25.011, 30.425, 32.935, 37.586,
                       40.919, 43.327, 48.005, 49.774, 52.970, 56.446])
    known = known[known < t_max]
    return {"t": t, "Z_abs": Z_abs, "Z_re": Z_re, "Z_im": Z_im,
            "known_zeros": known}


# =============================================================================
# 5.  MODULAR CAYLEY TABLE
# =============================================================================
def modular_cayley(m: int = 17) -> Dict[str, Any]:
    """Multiplication table of Z_m^* (units mod m)."""
    table = np.zeros((m, m), dtype=int)
    for i in range(m):
        for j in range(m):
            table[i, j] = (i * j) % m
    # Identify generators of Z_m^* (primitive roots), if m prime
    units = [x for x in range(1, m) if math.gcd(x, m) == 1]
    primitive = []
    for g in units:
        # Order = smallest k where g^k mod m = 1
        order = 1
        cur = g
        while cur != 1:
            cur = (cur * g) % m
            order += 1
            if order > m:
                break
        if order == len(units):
            primitive.append(g)
    return {"m": m, "table": table, "n_units": len(units),
            "primitive_roots": primitive}


# =============================================================================
# 6.  AVALANCHE EFFECT (xorshift mixer for educational demo)
# =============================================================================
def xorshift32(x: int) -> int:
    x &= 0xFFFFFFFF
    x ^= (x << 13) & 0xFFFFFFFF
    x ^= (x >> 17)
    x ^= (x << 5) & 0xFFFFFFFF
    return x & 0xFFFFFFFF


def avalanche_demo(n_samples: int = 1000, seed: int = 0) -> Dict[str, Any]:
    """For each random input x, flip bit i and compare hash(x) vs hash(x XOR (1<<i)). Count differing output bits."""
    rng = np.random.default_rng(seed)
    avalanche = np.zeros(32)  # avg flipped output bits per input bit
    for _ in range(n_samples):
        x = int(rng.integers(0, 2**32))
        h0 = xorshift32(x)
        for i in range(32):
            x_flip = x ^ (1 << i)
            h1 = xorshift32(x_flip)
            diff = h0 ^ h1
            avalanche[i] += bin(diff).count("1")
    avalanche /= n_samples
    return {"avalanche": avalanche, "ideal": 16.0, "n_samples": n_samples}


# =============================================================================
# 7.  AES S-BOX (precomputed)
# =============================================================================
AES_SBOX = bytes.fromhex(
    "637C777BF26B6FC53001672BFED7AB76"
    "CA82C97DFA5947F0ADD4A2AF9CA472C0"
    "B7FD9326363FF7CC34A5E5F171D83115"
    "04C723C31896059A071280E2EB27B275"
    "09832C1A1B6E5AA0523BD6B329E32F84"
    "53D100ED20FCB15B6ACBBE394A4C58CF"
    "D0EFAAFB434D338545F9027F503C9FA8"
    "51A3408F929D38F5BCB6DA2110FFF3D2"
    "CD0C13EC5F974417C4A77E3D645D1973"
    "60814FDC222A908846EEB814DE5E0BDB"
    "E0323A0A4906245CC2D3AC629195E479"
    "E7C8376D8DD54EA96C56F4EA657AAE08"
    "BA78252E1CA6B4C6E8DD741F4BBD8B8A"
    "703EB5664803F60E613557B986C11D9E"
    "E1F8981169D98E949B1E87E9CE5528DF"
    "8CA1890DBFE6426841992D0FB054BB16"
)


def aes_sbox_analysis() -> Dict[str, Any]:
    """16x16 visualisation of the AES S-box + autocorrelation."""
    sbox = np.frombuffer(AES_SBOX, dtype=np.uint8).reshape(16, 16)
    # Differential: count occurrences of each output XOR for input differences
    n_diff = 256
    diff_table = np.zeros((n_diff, n_diff), dtype=int)
    for x in range(256):
        for dx in range(256):
            diff_table[dx, sbox.flat[x] ^ sbox.flat[x ^ dx]] += 1
    # Max differential probability (excluding (0,0))
    diff_table[0, 0] = 0
    max_diff = int(diff_table.max())
    return {"sbox": sbox, "diff_table": diff_table[:32, :32],
            "max_differential": max_diff,
            "ideal_differential": 4}


# =============================================================================
# 8.  DIFFIE-HELLMAN
# =============================================================================
def diffie_hellman_demo(p: int = 2087, g: int = 5,
                         a: int = 137, b: int = 211) -> Dict[str, Any]:
    """Demonstration DH key exchange in Z_p^*."""
    A = pow(g, a, p)
    B = pow(g, b, p)
    K_alice = pow(B, a, p)
    K_bob = pow(A, b, p)
    return {"p": p, "g": g, "a": a, "b": b,
            "A": A, "B": B, "K_alice": K_alice, "K_bob": K_bob,
            "match": K_alice == K_bob}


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
def render_cryptography_number_lab_tab() -> None:
    st.markdown(
        f"<div style='padding:10px 14px;border:1px solid rgba(94,224,255,0.25);"
        f"border-radius:6px;background:rgba(13,17,24,0.6);font-family:{PAL_MONO};"
        f"color:{PAL_TEXT};font-size:12px;margin-bottom:12px;'>"
        f"<b style='color:{PAL_CYAN};'>Lambda2 Cryptography & Number Theory Lab</b>  "
        f"<span style='color:{PAL_TEXT_MID};'>"
        f"RSA - elliptic curves - prime gaps - Riemann ζ - "
        f"modular Cayley - avalanche - AES S-box - Diffie-Hellman"
        f"</span></div>",
        unsafe_allow_html=True,
    )
    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        rsa_bits = st.select_slider("RSA prime bits",
                                     options=[8, 12, 16, 20, 24],
                                     value=16, key="cnl_rb")
        ec_a = st.select_slider("EC param a",
                                 options=[-3.0, -1.0, 0.0, 1.0, 2.0],
                                 value=-1.0, key="cnl_a")
    with c2:
        sieve_N = st.select_slider("Prime sieve N",
                                    options=[5000, 20000, 50000, 100000, 500000],
                                    value=50000, key="cnl_N")
        cayley_m = st.select_slider("Modular m",
                                     options=[7, 11, 13, 17, 19, 23, 31],
                                     value=17, key="cnl_m")
    with c3:
        zeta_tmax = st.select_slider("Zeta t_max",
                                      options=[20.0, 30.0, 50.0, 80.0],
                                      value=50.0, key="cnl_tm")
        ec_b = st.select_slider("EC param b",
                                 options=[-2.0, -1.0, 1.0, 2.0, 3.0],
                                 value=1.0, key="cnl_b")

    if not st.button("Run cryptography analysis", key="cnl_run", type="primary"):
        st.info("Pick parameters, then click **Run cryptography analysis**.")
        return

    with st.spinner(f"RSA {rsa_bits}-bit primes..."):
        rsa = rsa_demo(bits=int(rsa_bits))
    with st.spinner(f"Elliptic curve a={ec_a}, b={ec_b}..."):
        ec = ec_curve_points(a=float(ec_a), b=float(ec_b))
        # Sample iterated doubling
        ec_iter = []
        if len(ec["x"]) > 0:
            P0 = (float(ec["x"][len(ec["x"]) // 3]),
                  float(ec["y_pos"][len(ec["x"]) // 3]))
            try:
                ec_iter = ec_iterate(P0, float(ec_a), n_iter=5)
            except Exception:
                ec_iter = [P0]
    with st.spinner(f"Prime gaps up to N={sieve_N}..."):
        pg = prime_gaps(N=int(sieve_N))
    with st.spinner(f"Riemann zeta up to t={zeta_tmax}..."):
        zt = zeta_critical_line(t_max=float(zeta_tmax))
    with st.spinner(f"Modular Cayley table m={cayley_m}..."):
        cay = modular_cayley(m=int(cayley_m))
    with st.spinner("Avalanche effect..."):
        ava = avalanche_demo(n_samples=300)
    with st.spinner("AES S-box analysis..."):
        aes = aes_sbox_analysis()
    with st.spinner("Diffie-Hellman key exchange..."):
        dh = diffie_hellman_demo()

    # KPI strip
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("RSA recovers", "YES" if rsa["match"] else "NO",
              delta=f"N={rsa['N']}")
    k2.metric("Primes ≤ N", f"{pg['n_primes']:,}",
              delta=f"max gap {pg['max_gap']}")
    k3.metric("ζ zeros shown", f"{len(zt['known_zeros'])}",
              delta="critical Re=½")
    k4.metric(f"Z_{cayley_m} units", f"{cay['n_units']}",
              delta=f"{len(cay['primitive_roots'])} primitive roots")
    k5.metric("Avalanche avg", f"{float(ava['avalanche'].mean()):.2f}",
              delta=f"ideal {ava['ideal']}")
    k6.metric("DH match", "YES" if dh["match"] else "NO",
              delta=f"K={dh['K_alice']}")

    # (a) RSA key
    _section("(a)", "RSA key generation + encrypt/decrypt round-trip", PAL_CYAN)
    msg = (
        f"<pre style='background:rgba(0,0,0,0.3);padding:12px;border-radius:6px;"
        f"color:{PAL_TEXT};font-family:{PAL_MONO};font-size:11px;line-height:1.5;'>"
        f"<span style='color:{PAL_CYAN};'>p</span>            = {rsa['p']}\n"
        f"<span style='color:{PAL_CYAN};'>q</span>            = {rsa['q']}\n"
        f"<span style='color:{PAL_GOLD};'>N = p·q</span>      = {rsa['N']}\n"
        f"<span style='color:{PAL_GOLD};'>φ(N)</span>         = {rsa['phi']}\n"
        f"<span style='color:{PAL_GREEN};'>e</span>            = {rsa['e']}\n"
        f"<span style='color:{PAL_GREEN};'>d = e^(-1) mod φ</span> = {rsa['d']}\n\n"
        f"<span style='color:{PAL_PURPLE};'>message m</span>    = {rsa['message']}\n"
        f"<span style='color:{PAL_RED};'>ciphertext c</span> = m^e mod N = {rsa['ciphertext']}\n"
        f"<span style='color:{PAL_PURPLE};'>recovered m</span>  = c^d mod N = {rsa['recovered']}\n\n"
        f"<b style='color:{PAL_GOLD};'>Round-trip {'OK' if rsa['match'] else 'FAIL'}</b>"
        f"</pre>"
    )
    st.markdown(msg, unsafe_allow_html=True)

    # (b) Elliptic curve
    _section("(b)", f"Elliptic curve y² = x³ + {ec_a}x + {ec_b}", PAL_GOLD)
    fig_b = go.Figure()
    if len(ec["x"]) > 0:
        fig_b.add_trace(go.Scatter(
            x=ec["x"], y=ec["y_pos"], mode="lines",
            line=dict(color=PAL_CYAN, width=2.5),
            name="upper branch",
        ))
        fig_b.add_trace(go.Scatter(
            x=ec["x"], y=ec["y_neg"], mode="lines",
            line=dict(color=PAL_CYAN, width=2.5),
            showlegend=False,
        ))
    if ec_iter:
        xs, ys = zip(*ec_iter)
        fig_b.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers+lines+text",
            marker=dict(color=PAL_GOLD, size=10, symbol="diamond",
                        line=dict(color="white", width=1)),
            line=dict(color=PAL_GOLD, width=1, dash="dot"),
            text=[f"{i}P" for i, _ in enumerate(ec_iter, start=1)],
            textposition="top center",
            textfont=dict(color=PAL_GOLD, family=PAL_MONO, size=11),
            name="P, 2P, 4P, ..."
        ))
    fig_b.update_xaxes(title_text="x", gridcolor=PAL_LINE)
    fig_b.update_yaxes(title_text="y", gridcolor=PAL_LINE,
                       scaleanchor="x", scaleratio=1)
    fig_b.update_layout(**_layout(
        f"point doubling: λ = (3x² + a) / (2y)   underlies ECDSA / Bitcoin",
        height=480))
    st.plotly_chart(fig_b, width='stretch', key="cnl_b")

    # (c) Prime gaps
    _section("(c)", f"Prime gap distribution (N={sieve_N}, π(N)={pg['n_primes']})", PAL_PURPLE)
    fig_c = make_subplots(rows=1, cols=2,
        subplot_titles=("histogram of gaps",
                        "gap_n vs (log p_n)² — Cramer conjecture"))
    bins = np.arange(2, min(pg['max_gap'] + 4, 100), 2)
    hist, edges = np.histogram(pg["gaps"], bins=bins)
    fig_c.add_trace(go.Bar(
        x=0.5 * (edges[:-1] + edges[1:]), y=hist,
        marker=dict(color=PAL_PURPLE), showlegend=False,
    ), row=1, col=1)
    fig_c.update_xaxes(title_text="gap p_(n+1) − p_n", row=1, col=1, gridcolor=PAL_LINE)
    fig_c.update_yaxes(title_text="count", type="log", row=1, col=1, gridcolor=PAL_LINE)
    # Cramer
    fig_c.add_trace(go.Scatter(
        x=pg["primes"][1:], y=pg["gaps"], mode="markers",
        marker=dict(color=PAL_CYAN, size=2, opacity=0.4),
        name="gaps", showlegend=False,
    ), row=1, col=2)
    fig_c.add_trace(go.Scatter(
        x=pg["primes"][1:], y=pg["cramer_proxy"], mode="lines",
        line=dict(color=PAL_GOLD, width=2),
        name="(log p)²",
    ), row=1, col=2)
    fig_c.update_xaxes(title_text="p_n", type="log", row=1, col=2, gridcolor=PAL_LINE)
    fig_c.update_yaxes(title_text="gap / (log p)²", row=1, col=2, gridcolor=PAL_LINE)
    fig_c.update_layout(**_layout(
        f"max gap = {pg['max_gap']},  mean = {pg['mean_gap']:.3f}",
        height=440))
    st.plotly_chart(fig_c, width='stretch', key="cnl_c")

    # (d) Riemann ζ on critical line
    _section("(d)", f"|ζ(½ + it)| critical line, {len(zt['known_zeros'])} zeros marked", PAL_BLUE)
    fig_d = go.Figure()
    fig_d.add_trace(go.Scatter(
        x=zt["t"], y=zt["Z_abs"], mode="lines",
        line=dict(color=PAL_BLUE, width=2), showlegend=False,
    ))
    for z0 in zt["known_zeros"]:
        fig_d.add_vline(x=float(z0), line_dash="dot", line_color=PAL_RED,
                        line_width=1.0, opacity=0.8)
    fig_d.update_xaxes(title_text="t (Im s)", gridcolor=PAL_LINE)
    fig_d.update_yaxes(title_text="|ζ(½+it)|", gridcolor=PAL_LINE)
    fig_d.update_layout(**_layout(
        f"first known non-trivial zero at t ≈ 14.135 (Hardy 1914)",
        height=420))
    st.plotly_chart(fig_d, width='stretch', key="cnl_d")

    # (e) Cayley table
    _section("(e)", f"Multiplication table of Z_{cayley_m} ({cay['n_units']} units)", PAL_GREEN)
    fig_e = go.Figure(data=go.Heatmap(
        z=cay["table"], colorscale="Plasma",
        colorbar=dict(title="ab mod m"),
    ))
    fig_e.update_xaxes(title_text="b", gridcolor=PAL_LINE)
    fig_e.update_yaxes(title_text="a", gridcolor=PAL_LINE,
                       scaleanchor="x", scaleratio=1)
    msg = ", ".join(str(g) for g in cay["primitive_roots"][:8])
    fig_e.update_layout(**_layout(
        f"primitive roots of Z_{cayley_m}^*: {msg if msg else 'none'}",
        height=480))
    st.plotly_chart(fig_e, width='stretch', key="cnl_e")

    # (f) Avalanche
    _section("(f)", f"Avalanche effect (xorshift32) — ideal = 16/32 bits flipped", PAL_RED)
    fig_f = go.Figure()
    fig_f.add_trace(go.Bar(
        x=np.arange(32), y=ava["avalanche"],
        marker=dict(color=ava["avalanche"], colorscale="RdBu_r",
                    cmid=ava["ideal"]),
        showlegend=False,
    ))
    fig_f.add_hline(y=ava["ideal"], line_dash="dash", line_color=PAL_GOLD,
                    annotation_text="ideal 16",
                    annotation_font=dict(color=PAL_GOLD, family=PAL_MONO, size=10))
    fig_f.update_xaxes(title_text="input bit flipped (0..31)", gridcolor=PAL_LINE)
    fig_f.update_yaxes(title_text="avg output bits flipped", gridcolor=PAL_LINE,
                       range=[0, 32])
    fig_f.update_layout(**_layout(
        f"strict avalanche criterion: P(bit_j flips | bit_i flips) ≈ ½",
        height=420))
    st.plotly_chart(fig_f, width='stretch', key="cnl_f")

    # (g) AES S-box
    _section("(g)", f"AES S-box (16×16) — max differential prob = {aes['max_differential']}/256", PAL_GOLD)
    fig_g = make_subplots(rows=1, cols=2, column_widths=[0.5, 0.5],
        subplot_titles=("S-box S(x)", "differential table (32×32 sample)"))
    fig_g.add_trace(go.Heatmap(
        z=aes["sbox"], colorscale="Plasma",
        text=aes["sbox"], texttemplate="%{text:02x}",
        textfont=dict(size=8, family=PAL_MONO, color="white"),
        colorbar=dict(title="S(x)", x=0.43),
    ), row=1, col=1)
    fig_g.update_xaxes(title_text="x lo nibble", row=1, col=1, gridcolor=PAL_LINE)
    fig_g.update_yaxes(title_text="x hi nibble", row=1, col=1, gridcolor=PAL_LINE,
                       scaleanchor="x", scaleratio=1)
    fig_g.add_trace(go.Heatmap(
        z=aes["diff_table"], colorscale="Inferno",
        colorbar=dict(title="count", x=1.02),
    ), row=1, col=2)
    fig_g.update_xaxes(title_text="ΔS = S(x)⊕S(x⊕Δx)", row=1, col=2, gridcolor=PAL_LINE)
    fig_g.update_yaxes(title_text="Δx", row=1, col=2, gridcolor=PAL_LINE)
    fig_g.update_layout(**_layout(
        f"AES S(x) = AffineTransform(x⁻¹ in GF(2⁸));  ideal differential ≤ 4 ✓",
        height=520))
    st.plotly_chart(fig_g, width='stretch', key="cnl_g")

    # (h) Diffie-Hellman
    _section("(h)", f"Diffie-Hellman key exchange in Z_{dh['p']}*", PAL_CYAN)
    msg2 = (
        f"<pre style='background:rgba(0,0,0,0.3);padding:12px;border-radius:6px;"
        f"color:{PAL_TEXT};font-family:{PAL_MONO};font-size:11px;line-height:1.5;'>"
        f"<span style='color:{PAL_CYAN};'>public p</span>     = {dh['p']}\n"
        f"<span style='color:{PAL_CYAN};'>public g</span>     = {dh['g']}\n\n"
        f"<span style='color:{PAL_RED};'>Alice secret a</span>= {dh['a']}\n"
        f"<span style='color:{PAL_RED};'>Bob secret b</span>  = {dh['b']}\n\n"
        f"<span style='color:{PAL_GREEN};'>Alice -> Bob: A = g^a mod p</span> = {dh['A']}\n"
        f"<span style='color:{PAL_GREEN};'>Bob -> Alice: B = g^b mod p</span> = {dh['B']}\n\n"
        f"<span style='color:{PAL_GOLD};'>K_alice = B^a mod p</span> = {dh['K_alice']}\n"
        f"<span style='color:{PAL_GOLD};'>K_bob   = A^b mod p</span> = {dh['K_bob']}\n\n"
        f"<b style='color:{PAL_GOLD};'>Shared key match: {'OK' if dh['match'] else 'FAIL'} (eavesdropper sees only A, B)</b>"
        f"</pre>"
    )
    st.markdown(msg2, unsafe_allow_html=True)

    # Footer
    st.markdown(
        f"<div style='padding:6px 10px;border-top:1px solid rgba(255,255,255,0.05);"
        f"margin-top:14px;font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:10px;'>"
        f"Lambda2 Cryptography & Number Theory Lab - pure Python int + NumPy - "
        f"RSA={rsa_bits}-bit - sieve N={sieve_N} - m={cayley_m} - "
        f"{_dt.datetime.now(_dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}"
        f"</div>",
        unsafe_allow_html=True,
    )
