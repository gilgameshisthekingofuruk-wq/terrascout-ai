"""
Auto Analyzer — runs many analytical modules in parallel on a single target
zone and aggregates their findings into a unified Palantir-style report.

Each "task" is a callable that takes (lat, lon) and returns a dict.  All tasks
run in a thread pool with a per-task timeout and individual error handling so
a single failure does not kill the batch.

Default tasks (selected from the existing TerraScout module set):
    • data_hub aggregator       — domain scores, SWOT, recommendations
    • monte_carlo_engine        — uncertainty propagation
    • threat_radar              — multi-domain threat scoring
    • correlation_intelligence  — cross-domain correlations
    • predictive_engine         — forward forecasts
    • strategic_synthesis       — narrative synthesis
    • omniscient_engine         — fusion algorithms
    • apex_data_sources         — climate projections, volcanoes, soil moisture, UV/pollen
    • next_gen_data_sources     — NASA POWER / NOAA / FIRMS / WHO / HDI
    • global_events_api         — GDELT / GDACS / USGS / EONET / WHO RSS / ReliefWeb
"""

import html as html_module
import json
import logging
import time
import traceback
from concurrent.futures import (
    ThreadPoolExecutor,
    as_completed,
    TimeoutError as FutTimeout,
)
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Tuple

import streamlit as st

logger = logging.getLogger(__name__)

PAL_MONO = "'JetBrains Mono','Fira Code',Consolas,monospace"
PAL_BG = "#06080d"
PAL_PANEL = "#0d1118"
PAL_LINE = "rgba(220,230,245,0.08)"
PAL_LINE_2 = "rgba(220,230,245,0.16)"
PAL_CYAN = "#5ee0ff"
PAL_GOLD = "#ffb86b"
PAL_TEXT = "#e6ecf3"
PAL_TEXT_MID = "#9aa6b8"
PAL_TEXT_DIM = "#5d6776"
PAL_GREEN = "#4ade80"
PAL_RED = "#ff4d5e"
PAL_AMBER = "#ff9f1a"


def _esc(s):
    return html_module.escape(str(s)) if s is not None else "—"


# ---------------------------------------------------------------------------
# Task wrappers — each returns (label, fn(lat, lon) -> dict)
# Wrapped in try/import so missing optional deps don't break the registry.
# ---------------------------------------------------------------------------
def _task_data_hub(lat, lon):
    from src.data_hub import get_hub_data

    hub = get_hub_data(lat, lon)
    return {
        "overall_score": hub.get("overall_score"),
        "overall_label": hub.get("overall_label"),
        "scores": hub.get("scores", {}),
        "confidence": hub.get("confidence"),
        "swot_strengths_n": len((hub.get("swot") or {}).get("strengths", [])),
        "swot_threats_n": len((hub.get("swot") or {}).get("threats", [])),
        "recommendations_n": len(hub.get("recommendations", []) or []),
    }


def _task_monte_carlo(lat, lon):
    from src.monte_carlo_engine import monte_carlo_risk_simulation, generate_mc_summary
    from src.data_hub import get_hub_data

    hub = get_hub_data(lat, lon)
    confidence = hub.get("confidence", 0.5)
    if isinstance(confidence, dict):
        confidence = confidence.get("overall", 0.5) or 0.5
    res = monte_carlo_risk_simulation(
        hub.get("scores", {}), confidence, n_iterations=2000
    )
    summary = generate_mc_summary(res) if res else {}
    out = {"summary": summary}
    if isinstance(res, dict):
        # Slim down — keep just statistics, not raw distribution
        for k in (
            "overall_score",
            "mean",
            "median",
            "p05",
            "p95",
            "risk_level",
            "domain_stats",
            "convergence",
        ):
            if k in res:
                out[k] = res[k]
    return out


def _task_threat_radar(lat, lon):
    from src.threat_radar import compute_threat_assessment
    from src.data_hub import get_hub_data

    hub = get_hub_data(lat, lon)
    return (
        compute_threat_assessment(
            hub.get("raw_data", {}),
            hub.get("details", {}),
            hub.get("scores", {}),
        )
        or {}
    )


def _task_correlations(lat, lon):
    from src.correlation_intelligence import compute_full_correlation_analysis
    from src.data_hub import get_hub_data

    hub = get_hub_data(lat, lon)
    res = (
        compute_full_correlation_analysis(
            hub.get("scores", {}),
            hub.get("details", {}),
            hub.get("raw_data", {}),
        )
        or {}
    )
    # Trim potentially huge matrices
    if isinstance(res, dict) and "correlation_matrix" in res:
        cm = res["correlation_matrix"]
        if isinstance(cm, dict) and "matrix" in cm:
            res = dict(res)
            res["correlation_matrix"] = {k: v for k, v in cm.items() if k != "matrix"}
            res["correlation_matrix"]["matrix_size"] = (
                len(cm["matrix"]) if isinstance(cm["matrix"], list) else None
            )
    return res


def _task_predictive(lat, lon):
    from src.predictive_engine import (
        compute_predictive_outlook,
        generate_prediction_narrative,
    )
    from src.data_hub import get_hub_data

    hub = get_hub_data(lat, lon)
    res = (
        compute_predictive_outlook(
            hub.get("scores", {}),
            hub.get("details", {}),
            {},  # analytics
            hub.get("raw_data", {}),
        )
        or {}
    )
    if isinstance(res, dict):
        narrative = generate_prediction_narrative(res)
        if narrative:
            res = dict(res)
            res["narrative"] = narrative
    return res


def _task_strategic(lat, lon):
    from src.strategic_synthesis import compute_strategic_assessment
    from src.data_hub import get_hub_data

    hub = get_hub_data(lat, lon)
    raw_data = dict(hub.get("raw_data", {}))
    raw_data["confidence"] = hub.get("confidence", 0.5)
    return (
        compute_strategic_assessment(
            hub.get("scores", {}),
            hub.get("details", {}),
            {},   # analytics
            {},   # ds_fusion
            {},   # cascade
            {},   # cvi
            [],   # anomalies
            [],   # trends
            {},   # topsis
            {},   # bbn
            raw_data,
        )
        or {}
    )


def _task_omniscient(lat, lon):
    from src.omniscient_engine import compute_omniscient_assessment
    from src.data_hub import get_hub_data

    hub = get_hub_data(lat, lon)
    return compute_omniscient_assessment(hub, {}) or {}


def _task_apex_sources(lat, lon):
    from src.apex_data_sources import fetch_all_apex_sources

    return fetch_all_apex_sources(lat, lon) or {}


def _task_next_gen(lat, lon):
    from src.next_gen_data_sources import fetch_all_next_gen_sources

    return fetch_all_next_gen_sources(lat, lon) or {}


def _task_global_events(lat, lon):
    from src.global_events_api import fetch_all_global_events

    res = fetch_all_global_events(timespan="24h") or {}
    # Trim long event lists for digest
    if isinstance(res, dict):
        return {k: (len(v) if isinstance(v, list) else v) for k, v in res.items()}
    return {"raw": str(res)[:500]}


# Registry: label → (callable, color, blurb)
TASK_REGISTRY: Dict[str, Tuple[Callable, str, str]] = {
    "Data Hub Aggregator": (
        _task_data_hub,
        PAL_CYAN,
        "Domain scores, confidence, SWOT counts, recommendations.",
    ),
    "Monte Carlo Simulation": (
        _task_monte_carlo,
        PAL_GOLD,
        "Stochastic uncertainty propagation across domains.",
    ),
    "Threat Radar": (
        _task_threat_radar,
        PAL_RED,
        "Cross-domain threat & vulnerability scoring.",
    ),
    "Correlation Intelligence": (
        _task_correlations,
        "#aa55ff",
        "Discover cross-domain correlations & contradictions.",
    ),
    "Predictive Engine": (
        _task_predictive,
        PAL_AMBER,
        "Forward-looking forecasts on key indicators.",
    ),
    "Strategic Synthesis": (
        _task_strategic,
        PAL_GREEN,
        "Narrative synthesis & strategic posture.",
    ),
    "Omniscient Fusion": (
        _task_omniscient,
        "#ff66aa",
        "5-algorithm fusion (CP tensor, Dempster-Shafer, copula, etc.)",
    ),
    "Apex Data Sources": (
        _task_apex_sources,
        "#5ee0ff",
        "Climate projections, volcanoes, soil moisture, UV+pollen.",
    ),
    "Next-Gen Data Sources": (
        _task_next_gen,
        "#4488ff",
        "NASA POWER, NOAA, FIRMS, WHO, HDI.",
    ),
    "Global Events Feed": (
        _task_global_events,
        "#ff9f1a",
        "GDELT, GDACS, EONET, USGS, ReliefWeb live events.",
    ),
}


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def _run_one(
    label: str, fn: Callable, lat: float, lon: float, timeout_s: int
) -> Dict[str, Any]:
    """Run a single task with internal timing + error capture."""
    t0 = time.time()
    try:
        # Timeout enforced by the outer pool; here we just invoke
        out = fn(lat, lon)
        return {
            "label": label,
            "status": "ok",
            "elapsed_s": round(time.time() - t0, 2),
            "data": out if isinstance(out, dict) else {"value": out},
        }
    except Exception as e:
        logger.exception("Auto-task '%s' failed", label)
        return {
            "label": label,
            "status": "error",
            "elapsed_s": round(time.time() - t0, 2),
            "error": str(e),
            "trace": traceback.format_exc(limit=4),
        }


def run_auto_analysis(
    lat: float, lon: float, tasks: List[str], max_parallel: int = 4, timeout_s: int = 90
) -> Dict[str, Any]:
    """Run the selected tasks in parallel and return aggregated results."""
    selected: List[Tuple[str, Callable]] = [
        (name, TASK_REGISTRY[name][0]) for name in tasks if name in TASK_REGISTRY
    ]
    started = time.time()
    results: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=max_parallel) as ex:
        futures = {
            ex.submit(_run_one, name, fn, lat, lon, timeout_s): name
            for name, fn in selected
        }
        for fut in as_completed(futures, timeout=None):
            name = futures[fut]
            try:
                results.append(fut.result(timeout=timeout_s))
            except FutTimeout:
                results.append(
                    {
                        "label": name,
                        "status": "timeout",
                        "elapsed_s": timeout_s,
                        "error": f"task exceeded {timeout_s}s",
                    }
                )
            except Exception as e:
                results.append(
                    {
                        "label": name,
                        "status": "error",
                        "elapsed_s": 0,
                        "error": str(e),
                    }
                )

    return {
        "lat": lat,
        "lon": lon,
        "started": datetime.now(timezone.utc).isoformat() + "Z",
        "total_elapsed_s": round(time.time() - started, 2),
        "task_count": len(selected),
        "tasks": sorted(results, key=lambda r: r.get("label", "")),
    }


# ---------------------------------------------------------------------------
# Cross-task synthesis (lightweight rule-based)
# ---------------------------------------------------------------------------
def _synthesise(results: List[Dict[str, Any]]) -> List[str]:
    """Generate text bullets cross-referencing task outputs."""
    out = []
    by_label = {r["label"]: r for r in results if r.get("status") == "ok"}

    hub = by_label.get("Data Hub Aggregator", {}).get("data", {})
    if hub:
        score = hub.get("overall_score")
        if score is not None:
            out.append(
                f"Overall posture **{hub.get('overall_label', '?')}** "
                f"({score:.1f}/100, confidence {round((hub.get('confidence') or 0) * 100)}%)"
                if isinstance(hub.get("confidence"), (int, float))
                else f"Overall posture {hub.get('overall_label', '?')} ({score:.1f}/100)"
            )

    threats = by_label.get("Threat Radar", {}).get("data", {})
    if isinstance(threats, dict):
        top_threat = (
            threats.get("highest_threat")
            or threats.get("top_threat")
            or threats.get("max_threat")
            or threats.get("dominant_threat")
        )
        if top_threat:
            out.append(f"Top detected threat: **{top_threat}**")
        if threats.get("overall_threat_level"):
            out.append(
                f"Overall threat level: **{threats.get('overall_threat_level')}**"
            )

    mc = by_label.get("Monte Carlo Simulation", {}).get("data", {})
    if isinstance(mc, dict):
        if mc.get("p05") is not None and mc.get("p95") is not None:
            out.append(
                f"Monte Carlo 90% CI: **{mc.get('p05'):.1f} – {mc.get('p95'):.1f}** "
                f"(median {mc.get('median', '?')})"
            )
        if mc.get("risk_level"):
            out.append(f"Stochastic risk level: **{mc.get('risk_level')}**")

    fires = (by_label.get("Next-Gen Data Sources", {}).get("data", {}) or {}).get(
        "firms_fires", {}
    )
    if fires.get("count"):
        out.append(f"Active fires nearby: **{fires.get('count')}**")

    apex = by_label.get("Apex Data Sources", {}).get("data", {}) or {}
    volc = apex.get("volcanoes", {})
    if volc.get("count"):
        out.append(
            f"Volcanoes within scan radius: **{volc.get('count')}**, "
            f"nearest **{volc.get('nearest_km', '?')} km** ({volc.get('hazard_level', '?')})"
        )
    proj = apex.get("climate_projections", {})
    if proj.get("ensemble_avg_temp") is not None:
        out.append(
            f"2050 ensemble avg temp: **{proj.get('ensemble_avg_temp')}°C** "
            f"(spread {proj.get('temp_spread')}°C across "
            f"{len(proj.get('models', {}))} CMIP6 models)"
        )

    events = by_label.get("Global Events Feed", {}).get("data", {})
    if events:
        n = sum(len(v) if isinstance(v, list) else 0 for v in events.values())
        if n:
            out.append(f"Live events relevant to zone: **{n}**")

    if not out:
        out.append("No high-signal cross-task findings.")
    return out


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def render_auto_analyzer_tab():
    """Streamlit page entry point."""
    try:
        from src.foundry_context_bar import render_foundry_context_bar

        render_foundry_context_bar("Auto Analyzer")
    except Exception:
        pass
    st.markdown(
        '<div class="pal-frame" style="margin-bottom:14px;">'
        f'<div style="font-family:{PAL_MONO};font-size:0.65rem;color:{PAL_TEXT_DIM};'
        'letter-spacing:0.18em;text-transform:uppercase;">'
        "Multi-Module Orchestration</div>"
        f'<div style="font-family:{PAL_MONO};font-size:1.15rem;color:{PAL_CYAN};'
        "letter-spacing:0.16em;text-transform:uppercase;font-weight:600;"
        'margin-top:2px;">Auto Analyzer</div>'
        f'<div style="font-family:{PAL_MONO};font-size:0.72rem;color:{PAL_TEXT_MID};'
        'margin-top:4px;letter-spacing:0.04em;">'
        "Selects N analytical modules and runs them in parallel against a "
        "single target. Aggregates outputs into a unified intelligence digest "
        "with cross-task synthesis."
        "</div></div>",
        unsafe_allow_html=True,
    )

    # Try to seed from current location
    from src.location_context import get_location

    loc = get_location() or {}
    cur_lat = loc.get("lat", 41.9028)
    cur_lon = loc.get("lon", 12.4964)

    cc1, cc2, cc3, cc4 = st.columns([1.5, 1.5, 1, 1])
    with cc1:
        lat = st.number_input(
            "Lat", -90.0, 90.0, float(cur_lat), format="%.5f", key="aa_lat"
        )
    with cc2:
        lon = st.number_input(
            "Lon", -180.0, 180.0, float(cur_lon), format="%.5f", key="aa_lon"
        )
    with cc3:
        parallel = st.slider("Parallel", 1, 8, 4, key="aa_par")
    with cc4:
        timeout_s = st.slider("Timeout/task (s)", 30, 300, 120, key="aa_tmo")

    # Task selection grid
    st.markdown(
        f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_CYAN};'
        'text-transform:uppercase;letter-spacing:0.14em;margin:14px 0 6px;">'
        "━ Select Tasks ━</div>",
        unsafe_allow_html=True,
    )
    sel_cols = st.columns(2)
    selected = []
    for i, (name, (_fn, color, blurb)) in enumerate(TASK_REGISTRY.items()):
        with sel_cols[i % 2]:
            chk_key = f"aa_chk_{i}"
            on = st.checkbox(name, value=True, key=chk_key)
            if on:
                selected.append(name)
            st.markdown(
                f'<div style="font-family:{PAL_MONO};font-size:0.62rem;'
                f"color:{PAL_TEXT_DIM};margin:-8px 0 8px 28px;"
                f'border-left:2px solid {color};padding:2px 8px;letter-spacing:0.04em;">'
                f"{_esc(blurb)}</div>",
                unsafe_allow_html=True,
            )

    bc1, bc2 = st.columns([1, 3])
    with bc1:
        run = st.button(
            f"⛛ RUN {len(selected)}",
            type="primary",
            width='stretch',
            key="aa_run",
            disabled=not selected,
        )
    with bc2:
        st.markdown(
            f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_TEXT_MID};'
            'padding:8px 0;">'
            f"{len(selected)} tasks queued · target ({lat:.4f}, {lon:.4f})"
            "</div>",
            unsafe_allow_html=True,
        )

    if run:
        with st.spinner(f"Dispatching {len(selected)} tasks in parallel…"):
            payload = run_auto_analysis(
                lat,
                lon,
                selected,
                max_parallel=parallel,
                timeout_s=timeout_s,
            )
            payload["synthesis"] = _synthesise(payload["tasks"])
            st.session_state["aa_results"] = payload

    payload = st.session_state.get("aa_results")
    if not payload:
        st.info("Select tasks and run to generate a multi-module intel digest.")
        return

    # === Header strip ===
    n_ok = sum(1 for r in payload["tasks"] if r.get("status") == "ok")
    n_err = sum(1 for r in payload["tasks"] if r.get("status") == "error")
    n_tmo = sum(1 for r in payload["tasks"] if r.get("status") == "timeout")
    cs = st.columns(4)
    metrics = [
        ("Total elapsed", f'{payload["total_elapsed_s"]}s', PAL_CYAN),
        ("Successful", n_ok, PAL_GREEN),
        ("Errors", n_err, PAL_RED if n_err else PAL_TEXT_DIM),
        ("Timeouts", n_tmo, PAL_AMBER if n_tmo else PAL_TEXT_DIM),
    ]
    for col, (label, val, color) in zip(cs, metrics):
        with col:
            st.markdown(
                f'<div style="background:{PAL_PANEL};border:1px solid {PAL_LINE};'
                f'border-left:2px solid {color};padding:8px 12px;border-radius:3px;">'
                f'<div style="font-family:{PAL_MONO};font-size:0.6rem;'
                f"color:{PAL_TEXT_DIM};letter-spacing:0.12em;"
                f'text-transform:uppercase;">{label}</div>'
                f'<div style="font-family:{PAL_MONO};font-size:1.25rem;'
                f'color:{PAL_TEXT};font-weight:600;font-variant-numeric:tabular-nums;">'
                f"{_esc(val)}</div></div>",
                unsafe_allow_html=True,
            )

    # === Synthesis ===
    st.markdown(
        f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_GOLD};'
        'text-transform:uppercase;letter-spacing:0.14em;margin:14px 0 6px;">'
        "━ Cross-Task Synthesis ━</div>",
        unsafe_allow_html=True,
    )
    for line in payload.get("synthesis", []):
        st.markdown(
            f'<div style="background:{PAL_PANEL};border:1px solid {PAL_LINE};'
            f"border-left:2px solid {PAL_GOLD};padding:8px 14px;margin:4px 0;"
            "border-radius:3px;font-family:Inter;font-size:0.88rem;"
            f'color:{PAL_TEXT};">{line}</div>',
            unsafe_allow_html=True,
        )

    # === Per-task results ===
    st.markdown(
        f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_CYAN};'
        'text-transform:uppercase;letter-spacing:0.14em;margin:14px 0 6px;">'
        "━ Per-Task Output ━</div>",
        unsafe_allow_html=True,
    )

    for r in payload["tasks"]:
        label = r.get("label", "?")
        status = r.get("status", "?")
        elapsed = r.get("elapsed_s", 0)
        meta = TASK_REGISTRY.get(label, (None, PAL_CYAN, ""))
        color = meta[1]
        sym, sym_color = {
            "ok": ("●", PAL_GREEN),
            "error": ("✕", PAL_RED),
            "timeout": ("◷", PAL_AMBER),
        }.get(status, ("·", PAL_TEXT_DIM))

        with st.expander(
            f"{sym} {label}  ·  {status}  ·  {elapsed}s",
            expanded=(status == "ok"),
        ):
            if status == "ok":
                data = r.get("data", {})
                if isinstance(data, dict) and data:
                    # Render as KV pairs (top-level), nested as JSON
                    rows = []
                    for k, v in list(data.items())[:30]:
                        if isinstance(v, (dict, list)):
                            rows.append((k, f"{type(v).__name__} ({len(v)})"))
                        else:
                            rows.append((k, str(v)[:200]))
                    body = ""
                    for k, v in rows:
                        body += (
                            '<div style="display:flex;justify-content:space-between;'
                            f'padding:3px 0;border-bottom:1px dashed {PAL_LINE};">'
                            f'<span style="font-family:{PAL_MONO};font-size:0.7rem;'
                            f"color:{PAL_TEXT_DIM};text-transform:uppercase;"
                            f'letter-spacing:0.06em;">{_esc(k)}</span>'
                            f'<span style="font-family:{PAL_MONO};font-size:0.78rem;'
                            f'color:{PAL_TEXT};">{_esc(v)}</span>'
                            "</div>"
                        )
                    st.markdown(
                        f'<div class="pal-frame" style="border-left:2px solid {color};">'
                        f"{body}</div>",
                        unsafe_allow_html=True,
                    )
                    with st.expander("Full JSON payload"):
                        st.json(data, expanded=False)
                else:
                    st.markdown(
                        f'<em style="color:{PAL_TEXT_DIM};">empty payload</em>',
                        unsafe_allow_html=True,
                    )
            else:
                st.error(r.get("error", "(no error message)"))
                if r.get("trace"):
                    with st.expander("Stack trace"):
                        st.code(r["trace"])

    # === Export ===
    st.markdown(
        f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_CYAN};'
        'text-transform:uppercase;letter-spacing:0.14em;margin:14px 0 6px;">'
        "━ Export ━</div>",
        unsafe_allow_html=True,
    )
    st.download_button(
        "📥 Download digest JSON",
        data=json.dumps(payload, default=str, indent=2),
        file_name=f"auto_digest_{lat:.4f}_{lon:.4f}.json",
        mime="application/json",
        key="aa_dl",
    )
