"""
lab_base — canonical palette + Plotly layout/scene helpers + section/KPI cards
shared by every *_lab*.py module so the visual idiom stays consistent.

Exports:
    PAL_MONO, PAL_PANEL, PAL_LINE, PAL_CYAN, PAL_GOLD,
    PAL_GREEN, PAL_RED, PAL_PURPLE, PAL_TEXT, PAL_TEXT_MID
    HAS_PLOTLY (bool)
    lab_layout(...)           -> dict for go.Figure.update_layout(**...)
    lab_scene(...)            -> dict for the `scene=` argument
    lab_section_card(...)     -> renders a panel-styled st.markdown card
    lab_section_header(...)   -> renders a colored section header line
    lab_kpi_card(...)         -> renders a single KPI tile
"""

from __future__ import annotations

from typing import Optional

import html as _html

import streamlit as st

# --------------------------------------------------------------------------
# Plotly guard (every lab module must work even when plotly is not installed)
# --------------------------------------------------------------------------
try:
    import plotly.graph_objects as go  # noqa: F401
    from plotly.subplots import make_subplots  # noqa: F401

    HAS_PLOTLY = True
except ImportError:
    go = None  # type: ignore
    make_subplots = None  # type: ignore
    HAS_PLOTLY = False

# --------------------------------------------------------------------------
# Canonical palette (hex / rgba) — keep in sync across all *_lab* modules
# --------------------------------------------------------------------------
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


# --------------------------------------------------------------------------
# Plotly layout / scene helpers
# --------------------------------------------------------------------------
def lab_layout(
    height: int = 620,
    *,
    margin_l: int = 0,
    margin_r: int = 0,
    margin_t: int = 10,
    margin_b: int = 0,
    show_legend: bool = True,
    legend_size: int = 10,
) -> dict:
    """Canonical kwargs for ``fig.update_layout(**lab_layout())``."""
    layout = {
        "height": height,
        "margin": dict(l=margin_l, r=margin_r, t=margin_t, b=margin_b),
        "paper_bgcolor": PAL_PANEL,
        "plot_bgcolor": PAL_PANEL,
        "font": dict(family=PAL_MONO, color=PAL_TEXT),
    }
    if show_legend:
        layout["legend"] = dict(font=dict(size=legend_size))
    else:
        layout["showlegend"] = False
    return layout


def lab_scene(
    *,
    x_title: str = "x",
    y_title: str = "y",
    z_title: str = "z",
    z_color: str = PAL_CYAN,
    aspect: tuple = (1, 1, 1),
    eye: tuple = (1.6, 1.6, 0.9),
) -> dict:
    """Canonical ``scene=`` dict for 3-D Plotly figures."""
    return dict(
        xaxis=dict(title=x_title, color=PAL_TEXT_MID, gridcolor=PAL_LINE),
        yaxis=dict(title=y_title, color=PAL_TEXT_MID, gridcolor=PAL_LINE),
        zaxis=dict(title=z_title, color=z_color, gridcolor=PAL_LINE),
        bgcolor=PAL_PANEL,
        aspectratio=dict(x=aspect[0], y=aspect[1], z=aspect[2]),
        camera=dict(eye=dict(x=eye[0], y=eye[1], z=eye[2])),
    )


# --------------------------------------------------------------------------
# Streamlit card / header / KPI helpers (all XSS-safe via html.escape)
# --------------------------------------------------------------------------
def lab_section_card(
    title: str,
    body: str,
    *,
    accent: str = PAL_CYAN,
    margin_top: str = "1rem",
) -> None:
    """Panel-styled card with a colored title and body text."""
    safe_title = _html.escape(str(title))
    safe_body = _html.escape(str(body))
    st.markdown(
        f"<div style='font-family:{PAL_MONO};background:{PAL_PANEL};"
        f"border:1px solid {PAL_LINE};border-left:3px solid {accent};"
        f"padding:.75rem 1rem;margin-top:{margin_top};border-radius:4px;'>"
        f"<div style='color:{accent};font-weight:600;letter-spacing:.04em;"
        f"margin-bottom:.35rem;'>{safe_title}</div>"
        f"<div style='color:{PAL_TEXT};font-size:.9rem;line-height:1.45;'>"
        f"{safe_body}</div></div>",
        unsafe_allow_html=True,
    )


def lab_section_header(
    label: str,
    *,
    color: str = PAL_GOLD,
    margin_top: str = "1rem",
) -> None:
    """Single-line section header in the canonical mono font."""
    safe = _html.escape(str(label))
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{color};"
        f"margin-top:{margin_top};font-weight:600;letter-spacing:.04em;'>"
        f"{safe}</div>",
        unsafe_allow_html=True,
    )


def lab_kpi_card(
    label: str,
    value: str,
    *,
    accent: str = PAL_CYAN,
    sub: Optional[str] = None,
) -> None:
    """Compact KPI tile: small label, big value, optional sub-line."""
    safe_label = _html.escape(str(label))
    safe_value = _html.escape(str(value))
    sub_html = ""
    if sub is not None:
        sub_html = (
            f"<div style='color:{PAL_TEXT_MID};font-size:.72rem;"
            f"margin-top:.2rem;'>{_html.escape(str(sub))}</div>"
        )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};background:{PAL_PANEL};"
        f"border:1px solid {PAL_LINE};border-top:2px solid {accent};"
        f"padding:.6rem .8rem;border-radius:4px;'>"
        f"<div style='color:{PAL_TEXT_MID};font-size:.7rem;"
        f"text-transform:uppercase;letter-spacing:.08em;'>{safe_label}</div>"
        f"<div style='color:{accent};font-size:1.4rem;font-weight:700;"
        f"margin-top:.15rem;'>{safe_value}</div>"
        f"{sub_html}</div>",
        unsafe_allow_html=True,
    )
