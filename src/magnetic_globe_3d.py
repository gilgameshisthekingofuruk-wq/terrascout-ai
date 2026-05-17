"""
Magnetic Globe 3D — geomagnetic field visualization on a real Earth sphere.

Computes Earth's magnetic field at any (lat, lon, altitude) using a
simplified IGRF-style spherical-harmonic dipole + quadrupole expansion
(degree ≤ 4). Renders three articulated views:

  1. 3-D rotating Earth globe with field-line ribbons starting from a
     user grid of seed points and integrated by RK4 along the field
     direction. Each ribbon is colour-mapped by total intensity.

  2. World maps of declination D, inclination I, total intensity F as
     contour plots (lat × lon).

  3. Polar dipole-tilt schematic + magnetic-equator vs geographic-equator
     overlay.

The expansion implemented uses the dominant Gauss coefficients (g₁⁰, g₁¹,
h₁¹, g₂⁰, g₂¹, h₂¹, g₂², h₂², g₃⁰, …) from the IGRF-13 epoch 2020 model.
Intensities are accurate to ~5% globally for educational purposes; for
operational-grade work, swap in the full IGRF-13 / WMM-2025 coefficients.
"""

from __future__ import annotations

import datetime as _dt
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

# IGRF-13 epoch 2020 dominant Gauss coefficients (nT)
# Truncated to degree 4 for rendering speed; geometry is preserved.
GAUSS_G = {
    (1, 0): -29404.8, (1, 1): -1450.9,
    (2, 0): -2499.6,  (2, 1):  2982.0,  (2, 2): 1677.0,
    (3, 0):  1363.2,  (3, 1): -2381.2,  (3, 2): 1236.2,  (3, 3):   525.7,
    (4, 0):   903.0,  (4, 1):   809.5,  (4, 2):  86.3,   (4, 3):  -309.4,  (4, 4): 48.0,
}
GAUSS_H = {
    (1, 0): 0.0,      (1, 1):  4652.5,
    (2, 0): 0.0,      (2, 1): -2991.6,  (2, 2): -734.6,
    (3, 0): 0.0,      (3, 1):   -82.1,  (3, 2):  241.9,  (3, 3):  -543.4,
    (4, 0): 0.0,      (4, 1):   281.9,  (4, 2): -158.4,  (4, 3):   199.7,  (4, 4): -349.7,
}
EARTH_R = 6371.2  # km, IGRF reference radius


# ============================================================================
# Schmidt semi-normalized associated Legendre functions P_n^m(cos θ)
# ============================================================================
def _schmidt_legendre(n_max: int, theta_rad: float) -> Dict[Tuple[int, int], Tuple[float, float]]:
    """
    Compute Schmidt semi-normalized P_n^m(cos θ) and dP/dθ recursively.
    Returns dict (n, m) → (P, dP/dθ).
    """
    cos_t = math.cos(theta_rad)
    sin_t = math.sin(theta_rad)
    P: Dict[Tuple[int, int], float] = {}
    dP: Dict[Tuple[int, int], float] = {}

    # Base cases
    P[(0, 0)] = 1.0
    dP[(0, 0)] = 0.0
    if n_max >= 1:
        P[(1, 0)] = cos_t
        dP[(1, 0)] = -sin_t
        P[(1, 1)] = sin_t
        dP[(1, 1)] = cos_t

    for n in range(2, n_max + 1):
        for m in range(0, n + 1):
            if m == n:
                # Sectoral: P_n^n = sin θ · P_{n-1}^{n-1} · √((2n−1)/(2n)) for Schmidt
                k = math.sqrt((2 * n - 1) / (2 * n)) if n >= 1 else 1.0
                P[(n, n)] = k * sin_t * P[(n - 1, n - 1)]
                dP[(n, n)] = k * (cos_t * P[(n - 1, n - 1)] + sin_t * dP[(n - 1, n - 1)])
            else:
                # Recurrence (Schmidt): P_n^m = ((2n−1) cos θ P_{n−1}^m − √((n−1)²−m²) P_{n−2}^m) / √(n²−m²)
                norm = math.sqrt(n * n - m * m)
                p_nm1 = P.get((n - 1, m), 0.0)
                p_nm2 = P.get((n - 2, m), 0.0)
                dp_nm1 = dP.get((n - 1, m), 0.0)
                dp_nm2 = dP.get((n - 2, m), 0.0)
                term1 = (2 * n - 1) * cos_t * p_nm1
                term1_d = (2 * n - 1) * (-sin_t * p_nm1 + cos_t * dp_nm1)
                if (n - 1) ** 2 >= m * m:
                    sqrt_term = math.sqrt((n - 1) ** 2 - m * m)
                    term2 = sqrt_term * p_nm2
                    term2_d = sqrt_term * dp_nm2
                else:
                    term2 = term2_d = 0.0
                if norm > 0:
                    P[(n, m)] = (term1 - term2) / norm
                    dP[(n, m)] = (term1_d - term2_d) / norm
                else:
                    P[(n, m)] = 0.0
                    dP[(n, m)] = 0.0

    return {k: (P[k], dP[k]) for k in P}


# ============================================================================
# Magnetic field at a geocentric (r [km], θ [colat rad], φ [lon rad])
# ============================================================================
def magnetic_field(
    lat_deg: float, lon_deg: float, alt_km: float = 0.0
) -> Dict[str, float]:
    """
    Compute B field components in local NED frame:
        X = north, Y = east, Z = down  (all in nT)
    Plus derived quantities D (declination), I (inclination), F (intensity), H (horizontal).
    """
    r = EARTH_R + alt_km
    theta = math.radians(90.0 - lat_deg)  # geocentric colatitude
    phi = math.radians(lon_deg)
    sin_t = max(1e-9, math.sin(theta))

    n_max = 4
    leg = _schmidt_legendre(n_max, theta)

    # B in spherical (Br, Btheta, Bphi)
    Br = 0.0
    Bt = 0.0
    Bp = 0.0
    a_over_r = EARTH_R / r
    for n in range(1, n_max + 1):
        a_n = a_over_r ** (n + 2)
        for m in range(0, n + 1):
            g = GAUSS_G.get((n, m), 0.0)
            h = GAUSS_H.get((n, m), 0.0) if m > 0 else 0.0
            cos_mphi = math.cos(m * phi)
            sin_mphi = math.sin(m * phi)
            P, dP = leg.get((n, m), (0.0, 0.0))

            # Br: ∂V/∂r → +(n+1)·a^(n+2)·(g cos + h sin)·P
            Br += (n + 1) * a_n * (g * cos_mphi + h * sin_mphi) * P
            # Btheta: −(1/r)∂V/∂θ → −a^(n+2)·(g cos + h sin)·dP
            Bt += -a_n * (g * cos_mphi + h * sin_mphi) * dP
            # Bphi: −1/(r sin θ)∂V/∂φ → +(m/sin θ)·a^(n+2)·(g sin − h cos)·P
            Bp += (m / sin_t) * a_n * (g * sin_mphi - h * cos_mphi) * P

    # Convert spherical (Br, Btheta, Bphi) → local NED
    # X (north) = -Btheta
    # Y (east)  = +Bphi
    # Z (down)  = -Br
    X = -Bt
    Y = Bp
    Z = -Br

    H = math.hypot(X, Y)
    F = math.sqrt(X * X + Y * Y + Z * Z)
    D = math.degrees(math.atan2(Y, X)) if H > 0 else 0.0  # declination
    I = math.degrees(math.atan2(Z, H)) if H > 0 else (90.0 if Z > 0 else -90.0)

    return {"X": X, "Y": Y, "Z": Z, "H": H, "F": F, "D": D, "I": I,
            "Br": Br, "Btheta": Bt, "Bphi": Bp}


@st.cache_data(ttl=900, show_spinner=False)
def field_grid(
    n_lat: int = 18, n_lon: int = 36, alt_km: float = 0.0
) -> Dict[str, np.ndarray]:
    """Sample magnetic-field intensity, declination, inclination on a global grid."""
    lats = np.linspace(-89.0, 89.0, n_lat)
    lons = np.linspace(-180.0, 180.0, n_lon)
    F = np.zeros((n_lat, n_lon))
    D = np.zeros((n_lat, n_lon))
    I = np.zeros((n_lat, n_lon))
    for i, la in enumerate(lats):
        for j, lo in enumerate(lons):
            b = magnetic_field(la, lo, alt_km)
            F[i, j] = b["F"]
            D[i, j] = b["D"]
            I[i, j] = b["I"]
    return {"lats": lats, "lons": lons, "F": F, "D": D, "I": I}


# ============================================================================
# RK4 field-line integrator
# ============================================================================
def _b_unit_at(lat: float, lon: float, alt: float) -> Tuple[float, float, float]:
    """Return unit vector of B in local-NED frame at given point."""
    b = magnetic_field(lat, lon, alt)
    norm = max(1e-9, b["F"])
    return b["X"] / norm, b["Y"] / norm, b["Z"] / norm


def trace_field_line(
    seed_lat: float, seed_lon: float, seed_alt: float,
    n_steps: int = 80, step_km: float = 80.0, direction: int = +1
) -> List[Tuple[float, float, float]]:
    """
    Integrate a field line starting from (lat, lon, alt) using RK4 in NED.

    direction = +1 → follow B forward; −1 → backward (from N to S pole etc).
    Returns list of (lat, lon, alt) points.
    """
    pts: List[Tuple[float, float, float]] = [(seed_lat, seed_lon, seed_alt)]
    lat, lon, alt = seed_lat, seed_lon, seed_alt

    for _ in range(n_steps):
        # RK4
        def deriv(la, lo, al):
            X, Y, Z = _b_unit_at(la, lo, al)
            # Convert NED step to geographic deltas
            # 1 km north → 1/(111.32) degrees lat
            # 1 km east  → 1/(111.32 · cos(lat)) degrees lon
            # Z is downward → −altitude
            d_lat = X / 111.32
            d_lon = Y / (111.32 * max(0.05, math.cos(math.radians(la))))
            d_alt = -Z
            return d_lat * direction, d_lon * direction, d_alt * direction

        k1 = deriv(lat, lon, alt)
        k2 = deriv(lat + 0.5 * step_km * k1[0],
                   lon + 0.5 * step_km * k1[1],
                   alt + 0.5 * step_km * k1[2])
        k3 = deriv(lat + 0.5 * step_km * k2[0],
                   lon + 0.5 * step_km * k2[1],
                   alt + 0.5 * step_km * k2[2])
        k4 = deriv(lat + step_km * k3[0],
                   lon + step_km * k3[1],
                   alt + step_km * k3[2])

        lat += step_km * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6
        lon += step_km * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6
        alt += step_km * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]) / 6

        # Stop conditions
        if alt < -50.0:  # entered Earth's interior
            break
        if alt > 60_000.0:  # left near-Earth space
            break
        if abs(lat) > 89.5:
            break
        # Wrap longitude
        lon = ((lon + 180) % 360) - 180

        pts.append((lat, lon, alt))

    return pts


def latlonalt_to_xyz(
    lat: float, lon: float, alt: float, scale: float = 1.0
) -> Tuple[float, float, float]:
    """Convert lat/lon/alt(km) to Cartesian on a unit-sphere(scaled) Earth."""
    r = (EARTH_R + alt) / EARTH_R * scale
    lat_r = math.radians(lat)
    lon_r = math.radians(lon)
    x = r * math.cos(lat_r) * math.cos(lon_r)
    y = r * math.cos(lat_r) * math.sin(lon_r)
    z = r * math.sin(lat_r)
    return x, y, z


# ============================================================================
# Streamlit UI
# ============================================================================
def render_magnetic_globe_3d_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "⚡ MAGNETIC GLOBE 3D</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "IGRF-13 dominant-coefficient expansion · degree ≤ 4 · "
        "RK4 field-line integration · global D / I / F maps.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly required.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        n_lat = st.slider("Map lat resolution", 9, 36, 18, key="mag_nlat")
        n_lon = st.slider("Map lon resolution", 18, 72, 36, key="mag_nlon")
    with c2:
        alt_km = st.slider("Altitude (km)", 0.0, 1000.0, 0.0, 50.0, key="mag_alt")
        n_seeds = st.slider("Field-line seeds", 4, 24, 12, key="mag_seeds")
    with c3:
        n_steps = st.slider("Integration steps", 30, 200, 100, 10, key="mag_steps")
        step_km = st.slider("Step size (km)", 30.0, 300.0, 100.0, 10.0, key="mag_step")

    if not st.button("Compute global field + lines", key="mag_run", type="primary"):
        st.info("Heavy: spherical-harmonic expansion across grid + RK4 integration of field lines.")
        return

    with st.spinner(f"Computing global field on {n_lat}×{n_lon} grid…"):
        grid = field_grid(int(n_lat), int(n_lon), float(alt_km))

    F = grid["F"]
    D = grid["D"]
    I = grid["I"]
    lats = grid["lats"]
    lons = grid["lons"]

    # Field-line seeds: equally spaced around equator at altitude
    seed_lons = np.linspace(-180, 180, int(n_seeds), endpoint=False)
    seed_lats = [10.0] * len(seed_lons)  # near equator for clearer dipole shape

    field_lines: List[List[Tuple[float, float, float]]] = []
    with st.spinner(f"Integrating {n_seeds * 2} field lines (RK4)…"):
        for la, lo in zip(seed_lats, seed_lons):
            f_fwd = trace_field_line(la, lo, float(alt_km), int(n_steps), float(step_km), +1)
            f_bwd = trace_field_line(la, lo, float(alt_km), int(n_steps), float(step_km), -1)
            field_lines.append(list(reversed(f_bwd)) + f_fwd[1:])

    # KPIs
    F_max = float(F.max())
    F_min = float(F.min())
    F_eq_min = float(F[len(F) // 2 - 2 : len(F) // 2 + 2].min())
    D_max = float(np.abs(D).max())
    I_at_pole = float(I[-1, len(F) // 2])
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("F max (poles)", f"{F_max:,.0f} nT")
    k2.metric("F min", f"{F_min:,.0f} nT", delta="SAA proxy")
    k3.metric("F equatorial min", f"{F_eq_min:,.0f} nT")
    k4.metric("|D| max", f"{D_max:.1f}°")
    k5.metric("I at N pole row", f"{I_at_pole:+.1f}°")
    k6.metric("Field lines", f"{len(field_lines)}")

    # ─── (a) 3D Earth + field lines ────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(a) 3D EARTH WITH FIELD LINES</div>",
        unsafe_allow_html=True,
    )
    fig_a = go.Figure()
    # Earth sphere — surface coloured by total intensity
    LON, LAT = np.meshgrid(lons, lats)
    XS = np.cos(np.radians(LAT)) * np.cos(np.radians(LON))
    YS = np.cos(np.radians(LAT)) * np.sin(np.radians(LON))
    ZS = np.sin(np.radians(LAT))
    fig_a.add_trace(
        go.Surface(
            x=XS, y=YS, z=ZS, surfacecolor=F,
            colorscale=[
                [0.0, "#1f3b6e"], [0.3, "#3aa9d9"], [0.55, "#5ee0ff"],
                [0.75, "#ffb86b"], [1.0, "#ff6f6f"],
            ],
            showscale=True,
            colorbar=dict(title="F (nT)", tickfont=dict(color=PAL_TEXT_MID)),
            opacity=0.92,
            lighting=dict(ambient=0.6, diffuse=0.6, specular=0.18, roughness=0.7),
        )
    )
    # Field lines
    for ln in field_lines:
        if len(ln) < 2:
            continue
        xs = []
        ys = []
        zs = []
        for la, lo, al in ln:
            x, y, z = latlonalt_to_xyz(la, lo, al)
            xs.append(x); ys.append(y); zs.append(z)
        fig_a.add_trace(
            go.Scatter3d(
                x=xs, y=ys, z=zs, mode="lines",
                line=dict(color=PAL_GOLD, width=3),
                hoverinfo="skip", showlegend=False,
            )
        )
    # Magnetic poles (approximate from grid extrema of |I|)
    mag_n_idx = np.unravel_index(np.argmax(I), I.shape)
    mag_s_idx = np.unravel_index(np.argmin(I), I.shape)
    for idx, label, color in [(mag_n_idx, "N", PAL_RED), (mag_s_idx, "S", PAL_CYAN)]:
        la = lats[idx[0]]; lo = lons[idx[1]]
        x, y, z = latlonalt_to_xyz(la, lo, alt_km)
        fig_a.add_trace(
            go.Scatter3d(
                x=[x * 1.05], y=[y * 1.05], z=[z * 1.05],
                mode="markers+text", text=[f"M-{label}"],
                marker=dict(size=8, color=color, line=dict(color="#000", width=1)),
                textfont=dict(color=color, size=13, family=PAL_MONO),
                showlegend=False, hoverinfo="text",
            )
        )

    fig_a.update_layout(
        height=680, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            bgcolor=PAL_PANEL,
            aspectratio=dict(x=1, y=1, z=1),
            camera=dict(eye=dict(x=1.7, y=1.7, z=0.9)),
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_a, width='stretch', key="mag_a")

    # ─── (b) Global D / I / F maps ─────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(b) GLOBAL DECLINATION · INCLINATION · INTENSITY MAPS</div>",
        unsafe_allow_html=True,
    )
    fig_b = make_subplots(
        rows=1, cols=3,
        subplot_titles=("Declination D (°)", "Inclination I (°)", "Total intensity F (nT)"),
    )
    fig_b.add_trace(
        go.Contour(
            z=D, x=lons, y=lats,
            colorscale="RdBu", zmid=0, contours=dict(showlabels=True),
            colorbar=dict(title="D°", x=0.30),
        ),
        row=1, col=1,
    )
    fig_b.add_trace(
        go.Contour(
            z=I, x=lons, y=lats,
            colorscale="RdBu", zmid=0, contours=dict(showlabels=True),
            colorbar=dict(title="I°", x=0.66),
        ),
        row=1, col=2,
    )
    fig_b.add_trace(
        go.Contour(
            z=F, x=lons, y=lats,
            colorscale="Viridis", contours=dict(showlabels=True),
            colorbar=dict(title="nT"),
        ),
        row=1, col=3,
    )
    fig_b.update_layout(
        height=440, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    for col in (1, 2, 3):
        fig_b.update_xaxes(title="lon", row=1, col=col, gridcolor=PAL_LINE)
        fig_b.update_yaxes(title="lat", row=1, col=col, gridcolor=PAL_LINE)
    st.plotly_chart(fig_b, width='stretch', key="mag_b")

    # ─── (c) Magnetic-equator vs geographic-equator ────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(c) MAGNETIC EQUATOR (I=0) vs GEOGRAPHIC EQUATOR</div>",
        unsafe_allow_html=True,
    )
    fig_c = go.Figure()
    fig_c.add_trace(
        go.Contour(
            z=I, x=lons, y=lats,
            colorscale="RdBu", zmid=0,
            contours=dict(start=-90, end=90, size=15, showlabels=True),
            colorbar=dict(title="I°"),
        )
    )
    # Highlight magnetic equator (I=0 contour) explicitly
    fig_c.add_trace(
        go.Contour(
            z=I, x=lons, y=lats,
            showscale=False, line=dict(color=PAL_GOLD, width=4),
            contours=dict(start=0, end=0, size=1, coloring="lines"),
            name="magnetic equator",
        )
    )
    fig_c.add_shape(
        type="line", x0=-180, x1=180, y0=0, y1=0,
        line=dict(color=PAL_CYAN, width=2, dash="dash"),
    )
    fig_c.update_layout(
        height=440, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    fig_c.update_xaxes(title="lon", gridcolor=PAL_LINE)
    fig_c.update_yaxes(title="lat", gridcolor=PAL_LINE)
    st.plotly_chart(fig_c, width='stretch', key="mag_c")

    # Provenance
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · IGRF-13 epoch 2020 dominant Gauss coefficients (degree ≤ 4) · "
        f"Schmidt semi-normalized P_n^m · RK4 field-line integration · "
        f"grid {n_lat}×{n_lon} · {n_seeds} seeds × 2 directions · "
        f"alt {alt_km:.0f} km · "
        f"computed {_dt.datetime.now().strftime('%H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_magnetic_globe_3d_tab",
    "magnetic_field",
    "field_grid",
    "trace_field_line",
    "latlonalt_to_xyz",
]
