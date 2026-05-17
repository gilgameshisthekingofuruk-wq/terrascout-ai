# Architecture

```
                    ┌──────────────────────────────────────┐
                    │       Streamlit (app.py)             │
                    │  single-page router · 313 modules    │
                    └────────────────┬─────────────────────┘
                                     │  st.session_state.current_page
                                     ▼
                    ┌──────────────────────────────────────┐
                    │  module_loader.py — lazy importer    │
                    │  · IMPORT_MAP (314 entries)          │
                    │  · CUSTOM_FUNCTION_NAMES (200+)      │
                    │  · _render_function_cache            │
                    └────────────────┬─────────────────────┘
                                     │  importlib.import_module
                                     ▼
        ┌──────────┬──────────┬──────┴─────┬──────────┬──────────┐
        ▼          ▼          ▼            ▼          ▼          ▼
   _ai modules  _maps    _explorer    foundry     command    intel
   (~80 files) (~153)   dashboards   pipeline     center    dossier
```

## Lazy loading strategy

`app.py` boot path (~2-3s):
1. Render sidebar + header (no imports)
2. User clicks a module card →
   `load_module_render_function(module_id)` resolves render fn
3. The fn is cached in `_render_function_cache` for the session
4. Subsequent renders skip importlib overhead

Without lazy loading, importing all 314 modules upfront would cost 15-20s.

## Foundry stack (single-button orchestrator)

```
Stage 1 — Zone Dossier         (data_hub.py: 7 mega-fetchers)
   │
Stage 2 — Auto Analyzer        (auto_analyzer.py: 10 parallel tasks)
   │   · monte_carlo_engine
   │   · threat_radar
   │   · correlation_intelligence
   │   · predictive_engine
   │   · strategic_synthesis
   │   · omniscient_engine
   │   · apex_data_sources
   │   · next_gen_data_sources
   │   · global_events_api
   │   · data_hub
   │
Stage 3 — Browser-Use Agent    (browser_use_agent.py: OSINT)
   │   fallback path: Wikipedia + GDELT + Overpass landmarks
   │
Stage 4 — Tile Segmenter       (tile_segmenter.py: per-tile VLM)
   │   Anthropic → OpenAI → Gemini → Ollama vision → fallback
   │
Stage 5 — HTML+JSON report     (foundry_pipeline._build_html_report)
```

Each stage is independently optional and failure-isolated: a single stage
exception is captured in `payload["errors"][stage]` but the pipeline continues.

## Data hub aggregator

`src/data_hub.py:get_hub_data(lat, lon)` orchestrates:

```
fetch_soil_data            (ISRIC SoilGrids v2.0, depth 0-5cm)
fetch_weather_data         (Open-Meteo current + 7-day daily)
fetch_water_features       (Overpass: rivers/streams/wells/springs)
fetch_elevation_grid       (Open Topo Data SRTM 30m, 7×7 grid)
fetch_landuse_infrastructure (Overpass: building/highway/landuse)
fetch_protected_areas      (Overpass: boundary=protected_area)
fetch_earthquakes          (USGS, 200km radius, 1-year history)
   │
   ▼
collect_all_intelligence
fetch_all_enhanced_sources
fetch_complete_geopolitical_profile
fetch_complete_satellite_profile
fetch_all_next_gen_sources
fetch_all_advanced_sources
fetch_all_apex_sources
   │
   ▼
compute_domain_scores       (10 domains, weighted aggregation)
compute_cross_correlations  (Pearson on time-aligned series)
generate_swot               (rule-based from score patterns)
generate_recommendations    (priority-queued action items)
```

Cached in `st.session_state["ts_data_hub"]` with 30-min TTL.

## Per-user sandboxing

```
output/users/<uuid4>/
├── _meta.json          (session metadata)
├── analyses/           (saved JSON dossiers + HTML reports)
├── tiles/              (downloaded satellite imagery)
├── lidar/              (uploaded LAS/LAZ)
├── exports/            (CSV, GeoJSON)
├── logs/
└── history.jsonl       (append-only event log)
```

Bound to `st.session_state.ts_session_id`. Each browser tab is a fresh
session. Telegram users get `tg_<chatid>` ids via `get_or_create_session_by_id`.

## API resilience

`key_swap_manager.py` per-provider key pool:
- Cooldown per failure kind: `rate_limit=60s`, `quota=3600s`, `auth=86400s`
- Exponential backoff `mult = min(8, 2^(consecutive-1))`
- Health flag flips after `MAX_CONSECUTIVE=3` failures

`overpass_client.py` 5-server failover:
- `lz4.overpass-api.de` → `z.overpass-api.de` → `overpass-api.de` →
  `overpass.openstreetmap.fr` → `overpass.kumi.systems`
- HTTP 429 triggers exponential backoff capped at 8s

`rate_limiter.py` per-API politeness contracts:
- Nominatim 1 req/s (mandatory by ToS)
- NASA 30/h with DEMO_KEY
- Overpass 20/min default

## CSS architecture

`src/styles_professional.css` (3040 lines) is loaded once at app boot via
`st.markdown(unsafe_allow_html=True)`. Contains:
- Base palette (cyan #00d4ff, gold #ffb86b, red #ff4d5e, green #4ade80)
- Typography (Inter + JetBrains Mono with `font-feature-settings: "tnum"`)
- 8 component skin groups: cards, buttons, metrics, tabs, sidebar, alerts,
  dataframes, expanders
- 4 themed page overlays: Command Center, Fusion Console, Intelligence Dossier,
  Executive Brief
- Final **Palantir Foundry overlay** (lines 2598-3038) sharpens corners,
  switches to mono everywhere, adds HUD `.pal-frame` brackets and scan-lines

## Threading & concurrency

- `auto_analyzer.py` uses `ThreadPoolExecutor` (max 4 workers, per-task timeout)
- `tile_segmenter.py` uses parallel `_process_tile` per VLM call
- `async_client.py` provides `AsyncAPIClient` for batched URL fetches with
  retry pool
- `key_swap_manager.py` uses `threading.RLock` for thread-safe pool ops
- `user_isolation.py` uses `threading.RLock` for `_REGISTRY`

## Export formats

- JSON dossier (per-stage payload)
- HTML standalone report (Foundry pipeline)
- CSV (analysis tables)
- GeoJSON (polygon detections from SAM)
- GeoTIFF (satellite imagery cache)

## Observability

`src/app_logger.py` — `TerraScoutLogger` with 3 handlers:
- `logs/terrascout_<date>.log` — DEBUG+
- `logs/errors_<date>.log` — ERROR+
- stdout — WARNING+

Plus `foundry_context_bar.py` HUD strip showing live threat level + provider
badges (●/○ for Anthropic / OpenAI / Gemini / Ollama / browser-use).
