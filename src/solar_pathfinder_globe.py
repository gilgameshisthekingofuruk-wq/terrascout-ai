"""
Solar Pathfinder Globe — 3D sun-path dome with shadow casting on terrain.

For any point on Earth, computes:

  1. Sun position (azimuth A, altitude h) for every hour of every day of
     the user-chosen year, using the NOAA-style solar geometry formula:
         decl δ  = 23.45° · sin(360°·(284 + N) / 365)
         hour ω  = 15° · (solar_time − 12)
         sin h   = sin φ sin δ + cos φ cos δ cos ω
         cos A   = (sin δ cos φ − cos δ sin φ cos ω) / cos h
       (with sign correction for afternoon)

  2. Renders an interactive 3-D dome where each hour-of-day arc is a
     coloured ribbon over the year (red→amber→cyan with hour). Solstices
     are highlighted as bold paths.

  3. Casts directional shadows from the SRTM terrain surface for any user-
     chosen instant: for each terrain cell the shadow length is computed
     from the local surface and the sun's altitude/azimuth, then visualised
     on a 3-D terrain surface tinted by hill-shade.

  4. Computes daily sunshine hours (sun above 0°), solar noon altitude,
     and a polar stereographic projection of the entire year's sky path.

All free public data: SRTM 30 m elevation, NOAA-style closed-form solar
geometry. No external solar libs required.
"""

from __future__ import annotations

import datetime as _dt
import html as html_module
import logging
import math
from typing import Dict, Optional, Tuple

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

OPEN_TOPO = "https://api.opentopodata.org/v1/srtm30m"


# ============================================================================
# Closed-form solar geometry (NOAA simplified)
# ============================================================================
def solar_position(
    lat: float, lon: float, dt_utc: _dt.datetime
) -> Tuple[float, float]:
    """
    Returns (azimuth_deg, altitude_deg).
    Azimuth measured clockwise from north (0 = N, 90 = E, 180 = S, 270 = W).
    """
    day_of_year = dt_utc.timetuple().tm_yday
    decl = math.radians(23.45 * math.sin(math.radians(360.0 * (284 + day_of_year) / 365.0)))
    # Equation of time (minutes) — Spencer 1971 short form
    B = math.radians((day_of_year - 1) * 360.0 / 365.0)
    EoT = 229.18 * (
        0.000075
        + 0.001868 * math.cos(B)
        - 0.032077 * math.sin(B)
        - 0.014615 * math.cos(2 * B)
        - 0.04089 * math.sin(2 * B)
    )
    # Solar time (hours) at the longitude
    utc_hours = dt_utc.hour + dt_utc.minute / 60.0 + dt_utc.second / 3600.0
    solar_time = utc_hours + (4.0 * lon) / 60.0 + EoT / 60.0
    hour_angle = math.radians(15.0 * (solar_time - 12.0))

    phi = math.radians(lat)
    sin_h = math.sin(phi) * math.sin(decl) + math.cos(phi) * math.cos(decl) * math.cos(hour_angle)
    sin_h = max(-1.0, min(1.0, sin_h))
    h = math.asin(sin_h)
    cos_h = math.cos(h)
    if abs(cos_h) < 1e-9:
        return 180.0, math.degrees(h)
    cos_A = (math.sin(decl) * math.cos(phi) - math.cos(decl) * math.sin(phi) * math.cos(hour_angle)) / cos_h
    cos_A = max(-1.0, min(1.0, cos_A))
    A = math.acos(cos_A)
    if hour_angle > 0:  # afternoon
        A = 2 * math.pi - A
    return float(math.degrees(A) % 360.0), float(math.degrees(h))


def daily_arcs(lat: float, lon: float, year: int, day_step: int = 7
) -> Dict[str, np.ndarray]:
    """Sample sun positions every 15 min across days at day_step interval."""
    days = list(range(1, 366, day_step))
    hours_grid = np.arange(0.0, 24.0, 0.25)  # 96 samples, true 15-min step
    arr_az = np.zeros((len(days), len(hours_grid)))
    arr_el = np.zeros((len(days), len(hours_grid)))
    for di, dy in enumerate(days):
        base = _dt.datetime(year, 1, 1) + _dt.timedelta(days=dy - 1)
        for hi, h in enumerate(hours_grid):
            t = base + _dt.timedelta(hours=float(h))
            az, el = solar_position(lat, lon, t)
            arr_az[di, hi] = az
            arr_el[di, hi] = el
    return {"days": np.array(days), "hours": hours_grid, "az": arr_az, "el": arr_el}


# ============================================================================
# Daylight stats
# ============================================================================
def daylight_minutes(lat: float, lon: float, year: int) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (day_of_year, daylight_minutes per day)."""
    days = np.arange(1, 366)
    day_min = np.zeros(len(days))
    for i, d in enumerate(days):
        # Sample every 5 min and count above-horizon time
        base = _dt.datetime(year, 1, 1) + _dt.timedelta(days=int(d) - 1)
        cnt = 0
        for h in np.arange(0, 24, 5.0 / 60.0):
            t = base + _dt.timedelta(hours=float(h))
            _, el = solar_position(lat, lon, t)
            if el > 0:
                cnt += 1
        day_min[i] = cnt * 5.0  # 5-minute samples
    return days, day_min


def solar_noon_altitude(lat: float, lon: float, year: int) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (day_of_year, noon altitude in deg)."""
    days = np.arange(1, 366)
    alt = np.zeros(len(days))
    for i, d in enumerate(days):
        base = _dt.datetime(year, 1, 1) + _dt.timedelta(days=int(d) - 1)
        # Find altitude at local solar noon: hour ≈ 12 - lon/15 (UTC)
        utc_noon_hour = 12.0 - lon / 15.0
        utc_noon_hour = utc_noon_hour % 24
        t = base + _dt.timedelta(hours=float(utc_noon_hour))
        _, el = solar_position(lat, lon, t)
        alt[i] = el
    return days, alt


# ============================================================================
# SRTM elevation grid + shadow casting
# ============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def fetch_terrain(
    center_lat: float, center_lon: float, half_km: float, n: int
) -> Optional[np.ndarray]:
    deg_lat = 1.0 / 111.32
    deg_lon = 1.0 / (111.32 * max(0.1, math.cos(math.radians(center_lat))))
    lats = np.linspace(center_lat - half_km * deg_lat, center_lat + half_km * deg_lat, n)
    lons = np.linspace(center_lon - half_km * deg_lon, center_lon + half_km * deg_lon, n)
    pairs = [(la, lo) for la in lats for lo in lons]
    elev = np.full((n, n), np.nan, dtype=float)
    for i in range(0, len(pairs), 100):
        chunk = pairs[i : i + 100]
        loc = "|".join(f"{la:.5f},{lo:.5f}" for la, lo in chunk)
        try:
            r = requests.get(OPEN_TOPO, params={"locations": loc}, timeout=10)
            if not r.ok:
                continue
            results = (r.json() or {}).get("results") or []
        except (requests.RequestException, ValueError) as exc:
            logger.warning("OpenTopo: %s", exc)
            continue
        for j, item in enumerate(results):
            idx = i + j
            row, col = idx // n, idx % n
            v = item.get("elevation") if isinstance(item, dict) else None
            if v is not None:
                elev[row, col] = float(v)
    if np.all(np.isnan(elev)):
        return None
    if np.isnan(elev).any():
        elev[np.isnan(elev)] = float(np.nanmedian(elev))
    return elev


def hillshade_with_shadow(
    Z: np.ndarray, lat: float, sun_az_deg: float, sun_alt_deg: float,
    cell_size_m: float, max_shadow_steps: int = 60,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (hillshade [0,1], in_shadow_mask).

    Cast a ray from each cell toward the sun; if any upstream cell along
    the ray exceeds the height needed to block the sun, mark cell as shadowed.
    """
    n = Z.shape[0]
    # Hillshade — Lambert
    fx = np.gradient(Z, cell_size_m, axis=1)
    fy = np.gradient(Z, cell_size_m, axis=0)
    slope = np.arctan(np.hypot(fx, fy))
    aspect = np.arctan2(fy, -fx)
    aspect = np.where(aspect < 0, aspect + 2 * math.pi, aspect)
    zenith = math.radians(90.0 - sun_alt_deg)
    az_math = math.radians((360.0 - sun_az_deg + 90.0) % 360)
    hs = (
        math.cos(zenith) * np.cos(slope)
        + math.sin(zenith) * np.sin(slope) * np.cos(az_math - aspect)
    )
    hs = np.clip(hs, 0.0, 1.0)

    # Shadow mask: ray-march toward sun
    shadow = np.zeros_like(Z, dtype=bool)
    if sun_alt_deg <= 0:
        shadow[:] = True
        return hs, shadow

    # Step direction in grid cells
    az_rad = math.radians(sun_az_deg)
    dx_dir = math.sin(az_rad)  # column step per unit ground distance
    dy_dir = -math.cos(az_rad)  # row step (positive south, but image rows grow downward)
    tan_alt = math.tan(math.radians(sun_alt_deg))

    for r in range(n):
        for c in range(n):
            base_z = Z[r, c]
            for step in range(1, max_shadow_steps):
                rr = r + dy_dir * step
                cc = c + dx_dir * step
                if rr < 0 or rr >= n or cc < 0 or cc >= n:
                    break
                # bilinear sample
                r0, c0 = int(rr), int(cc)
                fr, fc = rr - r0, cc - c0
                r1 = min(r0 + 1, n - 1)
                c1 = min(c0 + 1, n - 1)
                z_sample = (
                    Z[r0, c0] * (1 - fr) * (1 - fc)
                    + Z[r1, c0] * fr * (1 - fc)
                    + Z[r0, c1] * (1 - fr) * fc
                    + Z[r1, c1] * fr * fc
                )
                # Required elevation at distance step·cell to block: base_z + step·cell·tan(alt)
                ground_dist = step * cell_size_m
                blocking_z = base_z + ground_dist * tan_alt
                if z_sample > blocking_z:
                    shadow[r, c] = True
                    break
    return hs, shadow


# ============================================================================
# Streamlit UI
# ============================================================================
def render_solar_pathfinder_globe_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "☀ SOLAR PATHFINDER GLOBE</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "3-D sun-path dome over a year · daylight curve · solstice highlights · "
        "ray-traced terrain shadows.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly required.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        center_lat = st.number_input(
            "Latitude", -85.0, 85.0, 46.0, 0.1, format="%.3f", key="spg_lat"
        )
        center_lon = st.number_input(
            "Longitude", -180.0, 180.0, 11.0, 0.1, format="%.3f", key="spg_lon"
        )
    with c2:
        year = st.slider("Year", 1990, 2030, 2026, key="spg_year")
        day_step = st.select_slider(
            "Sky-arc day step", options=[3, 5, 7, 10, 14], value=7, key="spg_step"
        )
        half_km = st.slider("Terrain half-side (km)", 1.0, 8.0, 3.0, 0.5, key="spg_half")
    with c3:
        n = st.select_slider("Terrain grid n×n", options=[15, 19, 23, 27], value=19, key="spg_n")
        # Day-of-year slider keeps snapshot independent of the year choice;
        # avoids StreamlitAPIException when year changes after a date is cached.
        snap_doy = st.slider(
            "Shadow snapshot — day of year",
            1, 365, 172, key="spg_snap_doy",
            help="172 = summer solstice (≈ Jun 21); 355 = winter solstice (≈ Dec 21)",
        )
        snap_date = _dt.date(int(year), 1, 1) + _dt.timedelta(days=int(snap_doy) - 1)
        snap_hour = st.slider("Hour (local solar)", 0, 23, 12, key="spg_snap_h")

    if not st.button("Compute solar paths + shadows", key="spg_run", type="primary"):
        st.info("Heavy: ~52 days × 96 hours sun positions + 365-day daylight curve + ray-traced shadows.")
        return

    # ── Sun-path arcs across the year ──────────────────────────────────
    with st.spinner("Computing yearly sun arcs…"):
        arcs = daily_arcs(center_lat, center_lon, int(year), int(day_step))

    # ── Daylight + noon altitude curves ────────────────────────────────
    with st.spinner("Daylight minutes per day (5-min sampling)…"):
        days_dl, dl_min = daylight_minutes(center_lat, center_lon, int(year))
    with st.spinner("Solar-noon altitude per day…"):
        days_no, alt_no = solar_noon_altitude(center_lat, center_lon, int(year))

    # ── Terrain + shadow ───────────────────────────────────────────────
    with st.spinner(f"Sampling SRTM terrain {n}×{n}…"):
        Z = fetch_terrain(center_lat, center_lon, half_km, int(n))
    if Z is None:
        st.error("Terrain fetch failed.")
        return
    cell_m = (2 * half_km * 1000) / max(1, n - 1)
    snap_dt = _dt.datetime.combine(snap_date, _dt.time(int(snap_hour), 0))
    az_snap, el_snap = solar_position(center_lat, center_lon, snap_dt)
    with st.spinner(f"Ray-tracing shadows at sun {az_snap:.0f}°@{el_snap:.0f}°…"):
        hs, shadow = hillshade_with_shadow(
            Z, center_lat, az_snap, max(0.1, el_snap), cell_m
        )

    # KPIs
    longest = float(np.max(dl_min))
    shortest = float(np.min(dl_min))
    longest_day = int(days_dl[np.argmax(dl_min)])
    shortest_day = int(days_dl[np.argmin(dl_min)])
    max_alt = float(np.max(alt_no))
    min_alt = float(np.min(alt_no))
    shadow_pct = float(shadow.mean() * 100)

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Longest day", f"{longest:.0f} min", delta=f"DOY {longest_day}")
    k2.metric("Shortest day", f"{shortest:.0f} min", delta=f"DOY {shortest_day}")
    k3.metric("Max noon alt", f"{max_alt:.1f}°")
    k4.metric("Min noon alt", f"{min_alt:.1f}°")
    k5.metric("Sun snap", f"{az_snap:.0f}° @ {el_snap:+.1f}°")
    k6.metric("Shadowed area", f"{shadow_pct:.1f} %")

    # ─── (a) 3-D Sun-path dome ────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(a) 3D SUN-PATH DOME (yearly arcs)</div>",
        unsafe_allow_html=True,
    )
    fig_a = go.Figure()
    # Convert (azimuth, elevation) → unit hemisphere (x, y, z)
    for di in range(arcs["az"].shape[0]):
        az = arcs["az"][di]
        el = arcs["el"][di]
        valid = el >= 0
        if valid.sum() < 2:
            continue
        az_rad = np.radians(az[valid])
        el_rad = np.radians(el[valid])
        x = np.sin(az_rad) * np.cos(el_rad)
        y = np.cos(az_rad) * np.cos(el_rad)
        z = np.sin(el_rad)
        # colour by day-of-year (cool at solstices)
        doy = arcs["days"][di]
        # peak summer ~ DOY 172, peak winter ~ DOY 355
        season = math.cos(2 * math.pi * (doy - 172) / 365.0)  # +1 summer, -1 winter
        # Map to red(summer) → cyan(winter)
        red = int(255 * max(0, season))
        green = int(180 * max(0.1, 1 - abs(season)))
        blue = int(255 * max(0, -season))
        col = f"rgb({red},{green},{blue})"
        is_solstice = doy in (172, 355) or doy in (1, 80, 264)
        fig_a.add_trace(
            go.Scatter3d(
                x=x, y=y, z=z, mode="lines",
                line=dict(color=col, width=4 if is_solstice else 2),
                name=f"DOY {doy}",
                hovertemplate=f"DOY {doy}<br>az %{{customdata[0]:.0f}}° el %{{customdata[1]:.0f}}°<extra></extra>",
                customdata=np.column_stack([az[valid], el[valid]]),
                showlegend=False,
            )
        )
    # Hour-of-day rings (every hour, across all days)
    for hi in range(0, 96, 4):  # every hour
        az_ring = arcs["az"][:, hi]
        el_ring = arcs["el"][:, hi]
        valid = el_ring >= 0
        if valid.sum() < 2:
            continue
        az_rad = np.radians(az_ring[valid])
        el_rad = np.radians(el_ring[valid])
        x = np.sin(az_rad) * np.cos(el_rad)
        y = np.cos(az_rad) * np.cos(el_rad)
        z = np.sin(el_rad)
        fig_a.add_trace(
            go.Scatter3d(
                x=x, y=y, z=z, mode="lines",
                line=dict(color="rgba(220,230,245,0.20)", width=1, dash="dot"),
                hoverinfo="skip", showlegend=False,
            )
        )
    # Horizon ring + cardinal points
    th = np.linspace(0, 2 * np.pi, 64)
    fig_a.add_trace(
        go.Scatter3d(
            x=np.sin(th), y=np.cos(th), z=np.zeros_like(th),
            mode="lines", line=dict(color=PAL_TEXT_MID, width=2),
            hoverinfo="skip", showlegend=False,
        )
    )
    cardinal = [("N", 0, 1, 0), ("E", 1, 0, 0), ("S", 0, -1, 0), ("W", -1, 0, 0)]
    fig_a.add_trace(
        go.Scatter3d(
            x=[c[1] * 1.05 for c in cardinal],
            y=[c[2] * 1.05 for c in cardinal],
            z=[c[3] * 1.05 for c in cardinal],
            mode="text", text=[c[0] for c in cardinal],
            textfont=dict(color=PAL_GOLD, size=14, family=PAL_MONO),
            hoverinfo="skip", showlegend=False,
        )
    )
    fig_a.update_layout(
        height=620, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        scene=dict(
            xaxis=dict(title="E↔W", color=PAL_TEXT_MID, gridcolor=PAL_LINE, range=[-1.1, 1.1]),
            yaxis=dict(title="S↔N", color=PAL_TEXT_MID, gridcolor=PAL_LINE, range=[-1.1, 1.1]),
            zaxis=dict(title="zenith", color=PAL_CYAN, gridcolor=PAL_LINE, range=[0, 1.1]),
            bgcolor=PAL_PANEL,
            aspectratio=dict(x=1, y=1, z=0.7),
            camera=dict(eye=dict(x=1.3, y=1.3, z=0.9)),
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_a, width='stretch', key="spg_a")

    # ─── (b) Polar stereographic + daylight curve ───────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(b) POLAR SKY MAP + ANNUAL DAYLIGHT CURVE</div>",
        unsafe_allow_html=True,
    )
    fig_b = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "polar"}, {"type": "xy"}]],
        subplot_titles=("Sky polar map (radius = 90° − altitude)", "Daylight minutes & noon altitude"),
        column_widths=[0.45, 0.55],
    )
    for di in range(arcs["az"].shape[0]):
        az = arcs["az"][di]
        el = arcs["el"][di]
        valid = el >= 0
        if valid.sum() < 2:
            continue
        r = 90.0 - el[valid]
        doy = int(arcs["days"][di])
        season = math.cos(2 * math.pi * (doy - 172) / 365.0)
        red = int(255 * max(0, season))
        green = int(180 * max(0.1, 1 - abs(season)))
        blue = int(255 * max(0, -season))
        fig_b.add_trace(
            go.Scatterpolar(
                r=r, theta=az[valid], mode="lines",
                line=dict(color=f"rgb({red},{green},{blue})", width=1.4),
                showlegend=False, hoverinfo="skip",
            ),
            row=1, col=1,
        )
    fig_b.add_trace(
        go.Scatter(
            x=days_dl, y=dl_min,
            mode="lines",
            line=dict(color=PAL_GOLD, width=2),
            fill="tozeroy",
            fillcolor="rgba(255,184,107,0.18)",
            name="daylight (min)",
            hovertemplate="DOY %{x}<br>%{y:.0f} min<extra></extra>",
        ),
        row=1, col=2,
    )
    fig_b.add_trace(
        go.Scatter(
            x=days_no, y=alt_no * 10,  # scaled for joint axis
            mode="lines",
            line=dict(color=PAL_CYAN, width=2, dash="dot"),
            name="noon alt × 10 (deg)",
            hovertemplate="DOY %{x}<br>noon alt %{customdata:.1f}°<extra></extra>",
            customdata=alt_no,
        ),
        row=1, col=2,
    )
    fig_b.update_layout(
        height=460, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        polar=dict(
            bgcolor=PAL_PANEL,
            angularaxis=dict(direction="clockwise", rotation=90,
                             gridcolor=PAL_LINE, color=PAL_TEXT_MID),
            radialaxis=dict(
                gridcolor=PAL_LINE, color=PAL_TEXT_MID,
                range=[0, 90], tickvals=[0, 30, 60, 90],
                ticktext=["zenith", "60°", "30°", "horizon"],
            ),
        ),
        legend=dict(font=dict(size=10), x=0.55, y=0.98),
    )
    fig_b.update_xaxes(title="day of year", row=1, col=2, gridcolor=PAL_LINE)
    fig_b.update_yaxes(title="minutes / 10°", row=1, col=2, gridcolor=PAL_LINE)
    st.plotly_chart(fig_b, width='stretch', key="spg_b")

    # ─── (c) 3D terrain with shadows for the chosen instant ────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(c) RAY-TRACED TERRAIN SHADOWS — {snap_date} {snap_hour:02d}:00</div>",
        unsafe_allow_html=True,
    )
    # Terrain surface tinted by hillshade with shadows darkening
    light = hs.copy()
    light[shadow] *= 0.25  # heavy darken
    fig_c = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "surface"}, {"type": "heatmap"}]],
        subplot_titles=(f"Terrain w/ shadow (sun {az_snap:.0f}°@{el_snap:+.0f}°)", "2-D shadow mask"),
        column_widths=[0.6, 0.4],
    )
    fig_c.add_trace(
        go.Surface(
            z=Z, surfacecolor=light,
            colorscale=[
                [0.0, "#0d1118"],
                [0.4, "#3a4a5e"],
                [0.7, "#a08864"],
                [1.0, "#fff4d6"],
            ],
            showscale=True, colorbar=dict(title="lit", x=0.55),
            lighting=dict(ambient=0.4, diffuse=0.8, specular=0.15, roughness=0.7),
        ),
        row=1, col=1,
    )
    fig_c.add_trace(
        go.Heatmap(
            z=shadow.astype(int),
            colorscale=[[0, "#fff4d6"], [1, "#1f1622"]],
            showscale=True,
            colorbar=dict(title="shadow", tickvals=[0, 1], ticktext=["lit", "dark"]),
        ),
        row=1, col=2,
    )
    fig_c.update_layout(
        height=560, margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        scene=dict(
            xaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(color=PAL_CYAN, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            camera=dict(eye=dict(x=1.5, y=1.5, z=0.8)),
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_c, width='stretch', key="spg_c")

    # Provenance
    safe_lat = html_module.escape(f"{center_lat:.3f}")
    safe_lon = html_module.escape(f"{center_lon:.3f}")
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · NOAA-style closed-form solar geometry + SRTM 30 m · "
        f"centre {safe_lat}, {safe_lon} · year {year} · "
        f"sun snapshot {az_snap:.0f}°@{el_snap:+.1f}° · "
        f"shadowed area {shadow_pct:.1f}% · cell {cell_m:.0f} m · "
        f"computed {_dt.datetime.now().strftime('%H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_solar_pathfinder_globe_tab",
    "solar_position",
    "daily_arcs",
    "daylight_minutes",
    "solar_noon_altitude",
    "fetch_terrain",
    "hillshade_with_shadow",
]
