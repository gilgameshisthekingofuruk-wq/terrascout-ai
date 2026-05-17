# Foundry Pipeline — Cascading Orchestrator

**File**: `src/foundry_pipeline.py` (~800 lines)
**Page**: Module Catalog → "⛛ Foundry Pipeline"
**Render fn**: `render_foundry_pipeline_tab()`

## Concept

One button → runs the entire intelligence stack against a single zone in
sequence, captures the output, and renders a unified Palantir-style HTML+JSON
report ready for download.

## Stages

```
┌────────────────────────────────────────────────────────────────────┐
│  1. Zone Dossier         data_hub.get_hub_data(lat, lon)           │
│      ─ 7 mega-fetchers · 10-domain scores · SWOT · recs            │
│                                                                    │
│  2. Auto Analyzer        auto_analyzer.run_auto_analysis(...)      │
│      ─ 10 parallel tasks (Monte Carlo, threat radar, etc.)         │
│                                                                    │
│  3. Browser-Use Agent    browser_use_agent._run_browser_use(...)   │
│      ─ Autonomous OSINT (5 max searches) + LLM synthesis           │
│      ─ Falls back to Wikipedia + GDELT + Overpass landmarks        │
│                                                                    │
│  4. Tile Segmenter       tile_segmenter._process_tile(...)         │
│      ─ Bbox split + multimodal VLM per tile                        │
│      ─ Anomaly digest + keyword frequency                          │
│                                                                    │
│  5. Report synthesis     _build_html_report(payload)               │
│      ─ Standalone Palantir-style HTML + JSON dump                  │
└────────────────────────────────────────────────────────────────────┘
```

Each stage is **independently optional** (UI checkboxes) and
**failure-isolated**: a stage exception is caught, written to
`payload["errors"][stage]`, and the pipeline continues.

## Stage configuration

UI sliders:

| Param | Default | Range | Used in |
|---|---|---|---|
| Auto parallel | 4 | 1-8 | Stage 2 ThreadPoolExecutor workers |
| Auto timeout/task | 120s | 30-300 | Stage 2 per-task timeout |
| Tile span (deg) | 0.02 | 0.005-0.1 | Stage 4 bbox half-side |
| Tile grid (NxN) | 3 | 2-6 | Stage 4 split |
| Tile satellite zoom | 16 | 13-19 | Stage 4 imagery resolution |
| OSINT seed prompt | (preset) | text | Stage 3 LLM prompt |

## Payload schema

```python
{
    "lat": float, "lon": float,
    "started": "2026-04-30T14:30:12Z",
    "total_elapsed_s": 47,
    "stages": {...},
    "errors": {"osint": "browser_use not installed"},
    "dossier": {
        "overall_score": 78.5,
        "overall_label": "Favourable",
        "scores": {"habitability": 82, ...},
        "swot": {"strengths": [...], ...},
        "recommendations": [...],
        "confidence": 0.78,
    },
    "auto_analysis": {
        "tasks": [
            {"label": "Monte Carlo Simulation", "status": "ok",
             "elapsed_s": 4, "data": {...}},
            ...
        ],
        "synthesis": ["...8 cross-task insights..."]
    },
    "osint": {
        "mode": "fallback-osint",
        "wiki": {...},
        "news": [...],
        "result": "..."  # browser-use agent text output
    },
    "tiles": {
        "bbox": [...],
        "rows": 3, "cols": 3,
        "tile_count": 9,
        "model": "ollama:llava",
        "tile_results": [...],
        "anomaly_digest": [...],
        "keyword_frequency": {"building": 7, "vegetation": 5, ...}
    }
}
```

## HTML report

`_build_html_report(payload)` produces a single self-contained HTML file
with embedded Palantir CSS. Sections:

1. **Hero** — score badge + lat/lon/conf/run-time meta
2. **Domain Telemetry** — 10 domain mini-cards with bar visualisations
3. **SWOT Synthesis** — 4-column SWOT grid (strengths/weaknesses/opp/threats)
4. **Strategic Recommendations** — gold-bordered priority cards
5. **Auto-Analyzer · Cross-Task Synthesis** — narrative + per-task tiles
6. **OSINT (Browser-Use Agent)** — Wikipedia summary + news links + agent output
7. **Tile Segmenter (Multimodal Vision)** — bbox meta, anomalies, top keywords

Color rules: score `≥65` green, `≥40` amber, `<40` red.

The HTML is `<700KB` typical (no images embedded except via CSS), and is
intended to be archived as a static intelligence artefact.

## Telegram parity

The Telegram bot exposes the full pipeline via `/pipeline` command:
```
/pipeline
   → ⚛ Foundry Pipeline running (Dossier → Auto → OSINT)…
   → ✅ Pipeline complete — sending HTML + JSON…
   → [HTML attachment]
   → [JSON attachment]
```

See `src/telegram_bot.py:cmd_pipeline`.

## Per-stage error handling

```python
try:
    payload["dossier"] = await asyncio.to_thread(_stage_dossier, lat, lon)
except Exception as e:
    payload["errors"]["dossier"] = str(e)
    payload["dossier"] = {"error": str(e)}
```

Repeated for each of the 4 work stages. Stage 5 (report) reads whatever is
in `payload` and renders empty sections for missing data.

## Foundry HUD context bar

`src/foundry_context_bar.py:render_foundry_context_bar(active_module)` is
called at the top of every Foundry page (Pipeline, Auto Analyzer, Tile
Segmenter, etc.) and shows:

- Left: `⛛ FOUNDRY › <MODULE> › lat,lon · city`
- Right: THREAT level (`FAVOURABLE/MODERATE/ELEVATED/CRITICAL`),
  REFRESH age (color-coded: green<10min, amber<30min, red>30min),
  provider badges (●/○ for Anthropic / OpenAI / Gemini / Ollama / BrwUse)

## Performance budget

Typical run on a single zone:

| Stage | Time | Notes |
|---|---|---|
| 1. Dossier | 8-15s | 7 API mega-fetchers, parallel |
| 2. Auto Analyzer | 10-30s | 10 tasks, 4 workers |
| 3. Browser-Use | 15-60s | Depends on LLM provider |
| 4. Tile Segmenter | 20-120s | NxN tiles × VLM latency |
| 5. Report | <1s | Pure string assembly |

Total: 60-220s typical. Cache the dossier in `st.session_state.ts_data_hub`
(30-min TTL) so subsequent runs reuse Stage 1 output.
