"""
Foundry Pipeline — single-button cascading orchestrator.

Runs the full Foundry stack against one target zone in sequence with a live
progress timeline:

    Stage 1: Zone Dossier        → data hub aggregation + scores + SWOT
    Stage 2: Auto Analyzer       → 10 analytical tasks in parallel
    Stage 3: Browser-Use Agent   → autonomous OSINT research (or fallback)
    Stage 4: Tile Segmenter      → satellite split + VLM analysis
    Stage 5: Report synthesis    → HTML + JSON unified export

Each stage is independently optional and recoverable: if any single stage
fails, the pipeline records the error and continues, producing a partial
report. The final HTML is downloadable with one click.
"""

import html as html_module
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import streamlit as st

logger = logging.getLogger(__name__)

PAL_MONO = "'JetBrains Mono','Fira Code',Consolas,monospace"
PAL_BG = "#06080d"
PAL_PANEL = "#0d1118"
PAL_LINE = "rgba(220,230,245,0.08)"
PAL_LINE_2 = "rgba(220,230,245,0.16)"
PAL_CYAN = "#5ee0ff"
PAL_GOLD = "#ffb86b"
PAL_GREEN = "#4ade80"
PAL_RED = "#ff4d5e"
PAL_AMBER = "#ff9f1a"
PAL_TEXT = "#e6ecf3"
PAL_TEXT_MID = "#9aa6b8"
PAL_TEXT_DIM = "#5d6776"


def _esc(s):
    return html_module.escape(str(s)) if s is not None else "—"


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------
def _stage_dossier(lat: float, lon: float) -> Dict[str, Any]:
    """Stage 1 — full data hub aggregation."""
    from src.data_hub import get_hub_data

    hub = get_hub_data(lat, lon)
    raw_summary = {k: type(v).__name__ for k, v in (hub.get("raw_data") or {}).items()}
    return {
        "lat": hub.get("lat"),
        "lon": hub.get("lon"),
        "overall_score": hub.get("overall_score"),
        "overall_label": hub.get("overall_label"),
        "scores": hub.get("scores", {}),
        "details_count": len(hub.get("details", {}) or {}),
        "swot": hub.get("swot", {}),
        "recommendations": hub.get("recommendations", []),
        "confidence": hub.get("confidence"),
        "raw_sources": raw_summary,
    }


def _stage_auto_analyzer(
    lat: float, lon: float, parallel: int = 4, timeout_s: int = 120
) -> Dict[str, Any]:
    """Stage 2 — run all auto_analyzer tasks."""
    from src.auto_analyzer import run_auto_analysis, TASK_REGISTRY, _synthesise

    tasks = list(TASK_REGISTRY.keys())
    res = run_auto_analysis(lat, lon, tasks, max_parallel=parallel, timeout_s=timeout_s)
    res["synthesis"] = _synthesise(res.get("tasks", []))
    return res


def _stage_browser_use(
    lat: float, lon: float, seed_summary: str, prompt: Optional[str] = None
) -> Dict[str, Any]:
    """Stage 3 — autonomous research (browser-use or fallback)."""
    from src.browser_use_agent import (
        _has_browser_use,
        _llm_provider_available,
        _run_browser_use_sync,
        _run_fallback_research,
    )

    payload = {"lat": lat, "lon": lon, "summary": seed_summary, "label": "pipeline"}
    if not prompt:
        prompt = (
            "You are an OSINT analyst. Provide a concise intelligence "
            f"briefing for ({lat:.4f}, {lon:.4f}). Cover: latest news, "
            "weather, active conflicts/disasters, and any notable events. "
            "Do at most 5 searches."
        )
    has_bu = _has_browser_use()
    provider, model = _llm_provider_available()
    if has_bu and provider:
        res = _run_browser_use_sync(prompt, model, provider)
        res["mode"] = f"browser-use+{provider}"
    else:
        res = _run_fallback_research(payload, prompt)
        res["mode"] = "fallback-osint"
    return res


def _stage_tile_segmenter(
    lat: float,
    lon: float,
    span_deg: float,
    rows: int,
    cols: int,
    zoom: int,
    provider_model: str,
    context_summary: str = "",
    parallel: int = 3,
) -> Dict[str, Any]:
    """Stage 4 — bbox split + multimodal per-tile analysis."""
    from src.tile_segmenter import (
        _download_satellite_image,
        _split_image_to_tiles,
        _attach_geocoords,
        _process_tile,
    )
    from concurrent.futures import ThreadPoolExecutor, as_completed

    bbox = (lon - span_deg, lat - span_deg, lon + span_deg, lat + span_deg)
    img = _download_satellite_image(bbox, zoom=zoom)
    if not img:
        return {"error": "image download failed", "bbox": bbox}

    tiles = _split_image_to_tiles(img, rows, cols)
    tiles = _attach_geocoords(tiles, bbox, rows, cols)

    base_prompt = (
        "Describe this satellite tile in 1-2 sentences. List visible "
        "features (buildings, vegetation, water, roads, vehicles, "
        "geometric anomalies, archaeological signatures). Then on a NEW "
        "line output a JSON object with keys: features, anomalies, keywords."
    )
    if context_summary:
        base_prompt = (
            f"Zone context (preliminary intelligence):\n{context_summary[:600]}\n\n"
            + base_prompt
        )

    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = {
            ex.submit(_process_tile, t, provider_model, base_prompt): t for t in tiles
        }
        for fut in as_completed(futs):
            try:
                results.append(fut.result())
            except Exception as e:
                results.append(
                    {"idx": -1, "raw": f"ERROR: {e}", "summary": "(error)", "json": {}}
                )

    results.sort(key=lambda r: r.get("idx", 0))

    # Aggregate digest (anomalies + keyword frequency)
    all_anomalies = []
    keyword_freq: Dict[str, int] = {}
    for r in results:
        j = r.get("json") or {}
        for a in j.get("anomalies", []) or []:
            all_anomalies.append(
                {
                    "tile": f"R{r.get('row')}C{r.get('col')}",
                    "lat": r.get("lat"),
                    "lon": r.get("lon"),
                    "anomaly": a,
                }
            )
        for k in j.get("keywords", []) or []:
            keyword_freq[k] = keyword_freq.get(k, 0) + 1

    return {
        "bbox": bbox,
        "rows": rows,
        "cols": cols,
        "zoom": zoom,
        "tile_count": len(tiles),
        "model": provider_model,
        "tile_results": results,
        "anomaly_digest": all_anomalies,
        "keyword_frequency": dict(
            sorted(keyword_freq.items(), key=lambda kv: kv[1], reverse=True)[:20]
        ),
    }


# ---------------------------------------------------------------------------
# HTML report builder
# ---------------------------------------------------------------------------
def _build_html_report(payload: Dict[str, Any]) -> str:
    """Compose a Palantir-style standalone HTML report."""
    lat = payload.get("lat", 0)
    lon = payload.get("lon", 0)
    ts = payload.get("started", datetime.now(timezone.utc).isoformat() + "Z")
    elapsed = payload.get("total_elapsed_s", 0)

    dossier = payload.get("dossier", {}) or {}
    auto = payload.get("auto_analysis", {}) or {}
    osint = payload.get("osint", {}) or {}
    tiles = payload.get("tiles", {}) or {}

    score = dossier.get("overall_score") or 0
    label = dossier.get("overall_label") or "—"
    conf = dossier.get("confidence") or 0
    if isinstance(conf, dict):
        conf = conf.get("overall", 0)
    try:
        conf_pct = round(float(conf) * 100) if float(conf) <= 1 else round(float(conf))
    except Exception:
        conf_pct = 0

    score_color = PAL_GREEN if score >= 65 else PAL_AMBER if score >= 40 else PAL_RED

    # Build HTML pieces
    def _kv(k, v):
        return (
            f'<div class="kv"><span class="k">{_esc(k)}</span>'
            f'<span class="v">{_esc(v)}</span></div>'
        )

    domain_html = ""
    for k, v in (dossier.get("scores") or {}).items():
        try:
            v_num = float(v)
        except Exception:
            v_num = 0.0
        bar_color = PAL_GREEN if v_num >= 70 else PAL_AMBER if v_num >= 40 else PAL_RED
        domain_html += (
            f'<div class="domain"><div class="dlabel">{_esc(k.replace("_"," "))}</div>'
            f'<div class="dval">{v_num:.0f}</div>'
            f'<div class="bar"><div class="fill" style="width:{min(max(v_num,0),100)}%;'
            f'background:{bar_color};"></div></div></div>'
        )

    swot = dossier.get("swot") or {}
    swot_html = ""
    for grp, color in [
        ("strengths", PAL_GREEN),
        ("weaknesses", PAL_RED),
        ("opportunities", PAL_CYAN),
        ("threats", PAL_AMBER),
    ]:
        items = swot.get(grp, []) or []
        items_html = "".join(f"<li>{_esc(i)[:200]}</li>" for i in items[:6])
        swot_html += (
            f'<div class="swot-cell" style="border-top-color:{color};">'
            f'<div class="swot-head" style="color:{color};">{grp.upper()}</div>'
            f'<ul>{items_html or "<li>—</li>"}</ul></div>'
        )

    rec_html = "".join(
        f'<div class="rec">{_esc(r)[:300]}</div>'
        for r in (dossier.get("recommendations") or [])[:10]
    )

    synth_html = "".join(
        f'<div class="synth">{_esc(s)}</div>' for s in (auto.get("synthesis") or [])
    )

    auto_tasks_html = ""
    for t in auto.get("tasks") or []:
        s = t.get("status", "?")
        sym = {"ok": "●", "error": "✕", "timeout": "◷"}.get(s, "·")
        col = {"ok": PAL_GREEN, "error": PAL_RED, "timeout": PAL_AMBER}.get(
            s, PAL_TEXT_DIM
        )
        data_preview = json.dumps(t.get("data", {}), default=str)[:300]
        auto_tasks_html += (
            f'<div class="task" style="border-left-color:{col};">'
            f'<div class="task-h"><span style="color:{col};">{sym}</span> '
            f'{_esc(t.get("label"))} '
            f'<span class="dim">({t.get("elapsed_s",0)}s)</span></div>'
            f"<pre>{_esc(data_preview)}</pre></div>"
        )

    osint_html = ""
    if osint:
        if osint.get("error"):
            osint_html = f'<div class="alert">⚠ {_esc(osint["error"])}</div>'
        else:
            wiki = osint.get("wiki") or {}
            if wiki.get("extract"):
                osint_html += (
                    '<div class="wiki">'
                    f'<div class="wikih">📘 {_esc(wiki.get("title",""))}</div>'
                    f'<div>{_esc(wiki.get("extract",""))[:600]}</div></div>'
                )
            news = osint.get("news") or []
            if news:
                osint_html += '<div class="news-h">📰 NEWS</div>'
                for n in news[:8]:
                    osint_html += (
                        '<div class="news-item">'
                        f'<a href="{_esc(n.get("url","#"))}" target="_blank">'
                        f'{_esc(n.get("title",""))[:160]}</a>'
                        f'<div class="dim">{_esc(n.get("domain",""))} · '
                        f'{_esc(n.get("date",""))}</div></div>'
                    )
            if osint.get("result"):
                osint_html += (
                    '<div class="agent-out"><pre>'
                    f'{_esc(str(osint["result"]))[:4000]}</pre></div>'
                )

    tiles_html = ""
    if tiles:
        if tiles.get("error"):
            tiles_html = f'<div class="alert">⚠ {_esc(tiles["error"])}</div>'
        else:
            tiles_html += (
                f'<div class="tile-meta">bbox: {tiles.get("bbox")} · '
                f'{tiles.get("rows")}×{tiles.get("cols")} = '
                f'{tiles.get("tile_count",0)} tiles · '
                f'zoom {tiles.get("zoom")} · model {tiles.get("model")}</div>'
            )
            anom = tiles.get("anomaly_digest") or []
            if anom:
                tiles_html += f'<div class="anom-h">⚠ ANOMALIES ({len(anom)})</div>'
                for a in anom[:30]:
                    tiles_html += (
                        f'<div class="anom-item">{_esc(a.get("tile"))} · '
                        f'<code>{_esc(a.get("lat"))},{_esc(a.get("lon"))}</code> · '
                        f'{_esc(a.get("anomaly"))[:160]}</div>'
                    )
            kw = tiles.get("keyword_frequency") or {}
            if kw:
                tiles_html += (
                    '<div class="kw-h">🏷 TOP KEYWORDS</div><div class="kw-pills">'
                )
                for k, c in kw.items():
                    tiles_html += (
                        f'<span class="kw-pill">{_esc(k)} ' f"<b>{c}</b></span>"
                    )
                tiles_html += "</div>"

    css = f"""
    body {{
        background: #06080d;
        color: {PAL_TEXT};
        font-family: 'JetBrains Mono', 'Fira Code', Consolas, monospace;
        margin: 0;
        padding: 28px 36px;
        font-size: 13px;
        line-height: 1.5;
    }}
    h1, h2, h3 {{
        font-family: 'JetBrains Mono', monospace;
        text-transform: uppercase;
        letter-spacing: 0.16em;
        color: {PAL_CYAN};
        margin: 18px 0 10px;
        font-weight: 600;
    }}
    h1 {{ font-size: 18px; border-bottom: 1px solid {PAL_LINE_2}; padding-bottom: 6px; }}
    h2 {{ font-size: 14px; color: {PAL_GOLD}; }}
    h3 {{ font-size: 12px; color: {PAL_CYAN}; }}
    .hero {{
        background: linear-gradient(135deg, {score_color}11, #0d1118);
        border: 1px solid {score_color}55;
        border-radius: 4px;
        padding: 24px 32px;
        display: flex; justify-content: space-between; align-items: flex-start;
        margin-bottom: 24px;
    }}
    .hero-score {{ font-size: 56px; color: {score_color}; line-height: 1; font-weight: 600; }}
    .hero-label {{ color: {score_color}; letter-spacing: 0.16em;
                   text-transform: uppercase; margin-top: 4px; font-size: 14px; }}
    .meta {{ color: {PAL_TEXT_MID}; font-size: 11px; line-height: 1.8; text-align: right; }}
    .meta b {{ color: {PAL_TEXT}; }}
    .domain-grid {{ display: grid;
        grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
        gap: 8px; margin-bottom: 22px; }}
    .domain {{ background: #0d1118; border: 1px solid {PAL_LINE};
               border-left: 2px solid {PAL_CYAN}; padding: 8px 10px;
               border-radius: 3px; }}
    .dlabel {{ font-size: 10px; color: {PAL_TEXT_DIM};
               letter-spacing: 0.12em; text-transform: uppercase; }}
    .dval {{ font-size: 22px; color: {PAL_TEXT}; font-weight: 600; }}
    .bar {{ height: 3px; background: #06080d; margin-top: 4px; }}
    .fill {{ height: 100%; }}
    .swot-grid {{ display: grid; grid-template-columns: repeat(4, 1fr);
                  gap: 10px; margin-bottom: 22px; }}
    .swot-cell {{ background: #0d1118; border: 1px solid {PAL_LINE};
                  border-top: 2px solid; padding: 10px 12px; border-radius: 3px; }}
    .swot-head {{ font-size: 11px; letter-spacing: 0.14em; margin-bottom: 6px;
                  text-transform: uppercase; }}
    .swot-cell ul {{ margin: 0; padding-left: 14px; }}
    .swot-cell li {{ font-size: 11px; color: {PAL_TEXT}; margin-bottom: 4px; }}
    .rec {{ background: #0d1118; border: 1px solid {PAL_LINE};
             border-left: 2px solid {PAL_GOLD}; padding: 8px 12px;
             margin: 4px 0; border-radius: 3px; font-size: 12px; }}
    .synth {{ background: #0d1118; border: 1px solid {PAL_LINE};
              border-left: 2px solid {PAL_CYAN}; padding: 8px 12px;
              margin: 4px 0; border-radius: 3px; font-size: 12px; }}
    .task {{ background: #0d1118; border: 1px solid {PAL_LINE};
             border-left: 2px solid; padding: 8px 12px; margin: 4px 0;
             border-radius: 3px; }}
    .task-h {{ font-size: 12px; }}
    .task pre {{ color: {PAL_TEXT_MID}; font-size: 10px;
                 white-space: pre-wrap; margin: 6px 0 0;
                 max-height: 80px; overflow: hidden; }}
    .news-item {{ padding: 6px 10px; border-bottom: 1px dashed {PAL_LINE};
                  font-size: 12px; }}
    .news-item a {{ color: {PAL_CYAN}; text-decoration: none; }}
    .news-h, .anom-h, .kw-h {{ color: {PAL_GOLD}; font-size: 11px;
                                letter-spacing: 0.14em;
                                text-transform: uppercase;
                                margin: 14px 0 6px;
                                border-bottom: 1px solid {PAL_LINE_2};
                                padding-bottom: 3px; }}
    .anom-item {{ padding: 4px 8px; background: #0d1118; border-radius: 2px;
                  border-left: 2px solid {PAL_RED}; margin: 3px 0;
                  font-size: 11px; }}
    .kw-pills {{ display: flex; flex-wrap: wrap; gap: 4px; }}
    .kw-pill {{ background: #0d1118; border: 1px solid {PAL_CYAN}33;
                color: {PAL_CYAN}; padding: 2px 8px; border-radius: 2px;
                font-size: 11px; }}
    .kw-pill b {{ color: {PAL_GOLD}; }}
    .agent-out pre {{ background: #0d1118; border: 1px solid {PAL_LINE};
                       padding: 10px 14px; border-radius: 3px;
                       white-space: pre-wrap; font-size: 11px;
                       color: {PAL_TEXT}; }}
    .wiki {{ background: #0d1118; border-left: 2px solid {PAL_GOLD};
             padding: 8px 12px; margin: 6px 0; }}
    .wikih {{ color: {PAL_GOLD}; font-size: 12px; margin-bottom: 4px; }}
    .alert {{ background: rgba(255,77,94,0.08); border: 1px solid {PAL_RED}55;
              color: {PAL_RED}; padding: 10px 14px; border-radius: 3px; }}
    .kv {{ display: flex; justify-content: space-between;
           padding: 4px 0; border-bottom: 1px dashed {PAL_LINE}; }}
    .k {{ color: {PAL_TEXT_DIM}; font-size: 11px;
          text-transform: uppercase; letter-spacing: 0.1em; }}
    .v {{ color: {PAL_TEXT}; font-size: 12px; }}
    .dim {{ color: {PAL_TEXT_DIM}; font-size: 10px; }}
    .tile-meta {{ color: {PAL_TEXT_MID}; font-size: 11px; margin-bottom: 8px; }}
    code {{ color: {PAL_CYAN}; }}
    """

    html = f"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8">
<title>Foundry Pipeline Report — {lat:.4f}, {lon:.4f}</title>
<style>{css}</style></head><body>
<div class="hero">
  <div>
    <div class="dim">CLASSIFIED // FOUNDRY PIPELINE DOSSIER</div>
    <div class="hero-score">{score:.1f}<span style="font-size:18px;color:{PAL_TEXT_DIM};">/100</span></div>
    <div class="hero-label">{_esc(label)}</div>
  </div>
  <div class="meta">
    LAT  <b>{lat:.5f}</b><br>
    LON  <b>{lon:.5f}</b><br>
    CONF <b>{conf_pct}%</b><br>
    DATE <b>{_esc(ts)}</b><br>
    RUN  <b>{elapsed}s</b>
  </div>
</div>

<h1>Section 1 · Domain Telemetry</h1>
<div class="domain-grid">{domain_html}</div>

<h1>Section 2 · SWOT Synthesis</h1>
<div class="swot-grid">{swot_html}</div>

<h1>Section 3 · Strategic Recommendations</h1>
{rec_html or "<em>—</em>"}

<h1>Section 4 · Auto-Analyzer · Cross-Task Synthesis</h1>
{synth_html or "<em>—</em>"}

<h2>Per-Task Outputs</h2>
{auto_tasks_html or "<em>—</em>"}

<h1>Section 5 · OSINT (Browser-Use Agent)</h1>
<div class="dim">Mode: {_esc(osint.get("mode", "—"))}</div>
{osint_html or "<em>—</em>"}

<h1>Section 6 · Tile Segmenter (Multimodal Vision)</h1>
{tiles_html or "<em>—</em>"}

<div style="margin-top:32px;text-align:center;color:{PAL_TEXT_DIM};font-size:10px;
            letter-spacing:0.18em;text-transform:uppercase;">
  TerraScout AI · Foundry Pipeline · {_esc(datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"))}
</div>
</body></html>"""
    return html


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def render_foundry_pipeline_tab():
    """Streamlit page entry point."""
    try:
        from src.foundry_context_bar import render_foundry_context_bar

        render_foundry_context_bar("Foundry Pipeline")
    except Exception:
        pass
    st.markdown(
        '<div class="pal-frame" style="margin-bottom:14px;">'
        f'<div style="font-family:{PAL_MONO};font-size:0.65rem;color:{PAL_TEXT_DIM};'
        'letter-spacing:0.18em;text-transform:uppercase;">'
        "Cascading Orchestrator</div>"
        f'<div style="font-family:{PAL_MONO};font-size:1.15rem;color:{PAL_CYAN};'
        "letter-spacing:0.16em;text-transform:uppercase;font-weight:600;"
        'margin-top:2px;">Foundry Pipeline</div>'
        f'<div style="font-family:{PAL_MONO};font-size:0.72rem;color:{PAL_TEXT_MID};'
        'margin-top:4px;letter-spacing:0.04em;">'
        "One button → runs Zone Dossier → Auto Analyzer → Browser-Use Agent → "
        "Tile Segmenter sequentially against a single zone, then composes a "
        "unified Palantir-style HTML+JSON intelligence report."
        "</div></div>",
        unsafe_allow_html=True,
    )

    from src.location_context import get_location

    loc = get_location() or {}
    cur_lat = loc.get("lat", 41.9028)
    cur_lon = loc.get("lon", 12.4964)

    # Configuration
    cc1, cc2 = st.columns(2)
    with cc1:
        lat = st.number_input(
            "Lat", -90.0, 90.0, float(cur_lat), format="%.5f", key="fp_lat"
        )
    with cc2:
        lon = st.number_input(
            "Lon", -180.0, 180.0, float(cur_lon), format="%.5f", key="fp_lon"
        )

    with st.expander("Pipeline configuration", expanded=True):
        st.markdown(
            f'<div style="font-family:{PAL_MONO};font-size:0.65rem;'
            f"color:{PAL_TEXT_DIM};letter-spacing:0.1em;"
            'text-transform:uppercase;margin-bottom:6px;">'
            "Stage Toggles</div>",
            unsafe_allow_html=True,
        )
        sc1, sc2, sc3, sc4 = st.columns(4)
        with sc1:
            run_dossier = st.checkbox("Stage 1 · Dossier", value=True, key="fp_s1")
        with sc2:
            run_auto = st.checkbox("Stage 2 · Auto Analyzer", value=True, key="fp_s2")
        with sc3:
            run_osint = st.checkbox("Stage 3 · Browser-Use", value=True, key="fp_s3")
        with sc4:
            run_tiles = st.checkbox(
                "Stage 4 · Tile Segmenter", value=False, key="fp_s4"
            )

        st.markdown("---")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            auto_par = st.slider("Auto parallel", 1, 8, 4, key="fp_auto_par")
        with c2:
            auto_tmo = st.slider(
                "Auto timeout/task (s)", 30, 300, 120, key="fp_auto_tmo"
            )
        with c3:
            tile_span = st.slider(
                "Tile span (deg)", 0.005, 0.1, 0.02, step=0.005, key="fp_tspan"
            )
        with c4:
            tile_grid = st.slider("Tile grid (NxN)", 2, 6, 3, key="fp_tgrid")

        # Provider selection for tile segmenter
        if run_tiles:
            from src.tile_segmenter import _provider_options

            providers = _provider_options()
            tile_provider = st.selectbox(
                "Tile multimodal model",
                providers,
                key="fp_tile_prov",
            )
            tile_zoom = st.slider("Tile satellite zoom", 13, 19, 16, key="fp_tzoom")
        else:
            tile_provider, tile_zoom = "fallback:rule-based", 16

        osint_prompt = st.text_area(
            "OSINT seed prompt (Stage 3)",
            "Provide a concise intelligence briefing on this zone: latest news, "
            "weather, active conflicts, recent disasters. ≤5 web searches.",
            height=80,
            key="fp_osint_prompt",
        )

    bc1, bc2 = st.columns([1, 3])
    with bc1:
        run = st.button(
            "⛛ RUN PIPELINE", type="primary", width='stretch', key="fp_run"
        )
    with bc2:
        n_stages = sum([run_dossier, run_auto, run_osint, run_tiles])
        st.markdown(
            f'<div style="font-family:{PAL_MONO};font-size:0.7rem;'
            f'color:{PAL_TEXT_MID};padding:8px 0;">'
            f"{n_stages} stages enabled · target ({lat:.4f}, {lon:.4f})"
            "</div>",
            unsafe_allow_html=True,
        )

    # === Run pipeline ===
    if run:
        from src.location_context import set_location

        set_location(lat, lon, source="foundry_pipeline")

        payload = {
            "lat": lat,
            "lon": lon,
            "started": datetime.now(timezone.utc).isoformat() + "Z",
            "stages": {},
            "errors": {},
        }
        t_start = time.time()

        timeline = st.empty()
        progress = st.progress(0.0)

        def _tick(stage_name: str, status: str, idx: int, total: int):
            color = {"running": PAL_CYAN, "ok": PAL_GREEN, "error": PAL_RED}.get(
                status, PAL_TEXT_DIM
            )
            sym = {"running": "◌", "ok": "●", "error": "✕"}.get(status, "·")
            timeline.markdown(
                f'<div style="font-family:{PAL_MONO};font-size:0.78rem;'
                f'color:{color};padding:6px 0;letter-spacing:0.1em;">'
                f"{sym} {stage_name} — {status.upper()} "
                f'<span style="color:{PAL_TEXT_DIM};">[{idx}/{total}]</span>'
                "</div>",
                unsafe_allow_html=True,
            )

        stages_to_run = []
        if run_dossier:
            stages_to_run.append("dossier")
        if run_auto:
            stages_to_run.append("auto")
        if run_osint:
            stages_to_run.append("osint")
        if run_tiles:
            stages_to_run.append("tiles")
        total = max(1, len(stages_to_run))

        # Stage 1
        if run_dossier:
            _tick("Stage 1 · Zone Dossier", "running", 1, total)
            try:
                payload["dossier"] = _stage_dossier(lat, lon)
                _tick("Stage 1 · Zone Dossier", "ok", 1, total)
            except Exception as e:
                logger.exception("Stage 1 failed")
                payload["errors"]["dossier"] = str(e)
                payload["dossier"] = {"error": str(e)}
                _tick("Stage 1 · Zone Dossier", "error", 1, total)
            progress.progress(1 / total)

        seed_summary = ""
        if isinstance(payload.get("dossier"), dict):
            d = payload["dossier"]
            seed_summary = json.dumps(
                {
                    "lat": d.get("lat"),
                    "lon": d.get("lon"),
                    "overall_score": d.get("overall_score"),
                    "label": d.get("overall_label"),
                    "scores": d.get("scores", {}),
                },
                default=str,
            )[:1200]

        # Stage 2
        if run_auto:
            idx = stages_to_run.index("auto") + 1
            _tick("Stage 2 · Auto Analyzer", "running", idx, total)
            try:
                payload["auto_analysis"] = _stage_auto_analyzer(
                    lat,
                    lon,
                    parallel=auto_par,
                    timeout_s=auto_tmo,
                )
                _tick("Stage 2 · Auto Analyzer", "ok", idx, total)
            except Exception as e:
                logger.exception("Stage 2 failed")
                payload["errors"]["auto"] = str(e)
                payload["auto_analysis"] = {"error": str(e)}
                _tick("Stage 2 · Auto Analyzer", "error", idx, total)
            progress.progress(idx / total)

        # Stage 3
        if run_osint:
            idx = stages_to_run.index("osint") + 1
            _tick("Stage 3 · Browser-Use Agent", "running", idx, total)
            try:
                payload["osint"] = _stage_browser_use(
                    lat,
                    lon,
                    seed_summary,
                    prompt=osint_prompt,
                )
                _tick("Stage 3 · Browser-Use Agent", "ok", idx, total)
            except Exception as e:
                logger.exception("Stage 3 failed")
                payload["errors"]["osint"] = str(e)
                payload["osint"] = {"error": str(e)}
                _tick("Stage 3 · Browser-Use Agent", "error", idx, total)
            progress.progress(idx / total)

        # Stage 4
        if run_tiles:
            idx = stages_to_run.index("tiles") + 1
            _tick("Stage 4 · Tile Segmenter", "running", idx, total)
            try:
                payload["tiles"] = _stage_tile_segmenter(
                    lat,
                    lon,
                    span_deg=tile_span,
                    rows=tile_grid,
                    cols=tile_grid,
                    zoom=tile_zoom,
                    provider_model=tile_provider,
                    context_summary=seed_summary,
                    parallel=auto_par,
                )
                _tick("Stage 4 · Tile Segmenter", "ok", idx, total)
            except Exception as e:
                logger.exception("Stage 4 failed")
                payload["errors"]["tiles"] = str(e)
                payload["tiles"] = {"error": str(e)}
                _tick("Stage 4 · Tile Segmenter", "error", idx, total)
            progress.progress(idx / total)

        payload["total_elapsed_s"] = round(time.time() - t_start, 2)
        st.session_state["fp_payload"] = payload

    # === Render results ===
    payload = st.session_state.get("fp_payload")
    if not payload:
        st.info("Configure stages and run the pipeline. Reports will appear here.")
        return

    n_ok = sum(
        1
        for s in ("dossier", "auto_analysis", "osint", "tiles")
        if payload.get(s) and not payload[s].get("error")
    )
    n_err = len(payload.get("errors", {}))

    cs = st.columns(4)
    metrics = [
        ("Pipeline elapsed", f'{payload.get("total_elapsed_s",0)}s', PAL_CYAN),
        ("Stages ok", n_ok, PAL_GREEN),
        ("Stages failed", n_err, PAL_RED if n_err else PAL_TEXT_DIM),
        ("Target", f'{payload.get("lat"):.3f}, {payload.get("lon"):.3f}', PAL_GOLD),
    ]
    for col, (label, val, color) in zip(cs, metrics):
        with col:
            st.markdown(
                f'<div style="background:{PAL_PANEL};border:1px solid {PAL_LINE};'
                f'border-left:2px solid {color};padding:8px 12px;border-radius:3px;">'
                f'<div style="font-family:{PAL_MONO};font-size:0.6rem;'
                f"color:{PAL_TEXT_DIM};letter-spacing:0.12em;"
                f'text-transform:uppercase;">{label}</div>'
                f'<div style="font-family:{PAL_MONO};font-size:1.15rem;'
                f"color:{PAL_TEXT};font-weight:600;"
                'font-variant-numeric:tabular-nums;">'
                f"{_esc(val)}</div></div>",
                unsafe_allow_html=True,
            )

    # === HTML report + JSON download ===
    st.markdown(
        f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_GOLD};'
        'text-transform:uppercase;letter-spacing:0.14em;margin:14px 0 6px;">'
        "━ Unified Report Export ━</div>",
        unsafe_allow_html=True,
    )

    html = _build_html_report(payload)
    json_blob = json.dumps(payload, default=str, indent=2)

    dc1, dc2, dc3 = st.columns(3)
    with dc1:
        st.download_button(
            "📄 Download HTML report",
            data=html,
            file_name=f"foundry_pipeline_{payload['lat']:.4f}_{payload['lon']:.4f}.html",
            mime="text/html",
            key="fp_dl_html",
            width='stretch',
        )
    with dc2:
        st.download_button(
            "📦 Download JSON payload",
            data=json_blob,
            file_name=f"foundry_pipeline_{payload['lat']:.4f}_{payload['lon']:.4f}.json",
            mime="application/json",
            key="fp_dl_json",
            width='stretch',
        )
    with dc3:
        if st.button(
            "🗑 Clear pipeline state", width='stretch', key="fp_clear"
        ):
            st.session_state.pop("fp_payload", None)
            st.rerun()

    # === Inline preview ===
    with st.expander("🔍 Inline HTML preview", expanded=False):
        st.components.v1.html(html, height=900, scrolling=True)

    # === Stage-by-stage summary ===
    st.markdown(
        f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_CYAN};'
        'text-transform:uppercase;letter-spacing:0.14em;margin:14px 0 6px;">'
        "━ Stage Summary ━</div>",
        unsafe_allow_html=True,
    )
    for stage_key, stage_label in [
        ("dossier", "Stage 1 · Zone Dossier"),
        ("auto_analysis", "Stage 2 · Auto Analyzer"),
        ("osint", "Stage 3 · Browser-Use Agent"),
        ("tiles", "Stage 4 · Tile Segmenter"),
    ]:
        stage = payload.get(stage_key)
        if not stage:
            continue
        ok = not stage.get("error")
        color = PAL_GREEN if ok else PAL_RED
        sym = "●" if ok else "✕"
        with st.expander(f"{sym} {stage_label}", expanded=False):
            if not ok:
                st.error(stage.get("error"))
            else:
                st.json(
                    {
                        k: (
                            type(v).__name__
                            if isinstance(v, (dict, list)) and len(str(v)) > 200
                            else v
                        )
                        for k, v in stage.items()
                    },
                    expanded=False,
                )
