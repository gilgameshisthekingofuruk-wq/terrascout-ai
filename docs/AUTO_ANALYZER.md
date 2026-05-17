# Auto Analyzer — 10-Task Parallel Runner

**File**: `src/auto_analyzer.py` (~700 lines)
**Page**: Module Catalog → "Auto Analyzer"
**Render fn**: `render_auto_analyzer_tab()`

## Purpose

Runs 10 specialised analytical engines in parallel against a single zone
and aggregates their outputs into a unified dossier. Each task is
independent and isolated — a failure in one does not affect the others.

## The 10 tasks

`TASK_REGISTRY`:

| Task | Module | What it produces |
|---|---|---|
| Data Hub Aggregator | `data_hub` | 10-domain scores + SWOT + recs |
| Monte Carlo Simulation | `monte_carlo_engine` | 2000-iteration risk distribution |
| Threat Radar | `threat_radar` | Multi-source unified threat |
| Cross-Domain Correlations | `correlation_intelligence` | Pearson matrix + influence network |
| Predictive Engine | `predictive_engine` | 3-month / 1y / 5y forecasts |
| Strategic Synthesis | `strategic_synthesis` | Decision priority queue |
| Omniscient Engine | `omniscient_engine` | 5-fusion-algorithm aggregation |
| Apex Data Sources | `apex_data_sources` | CMIP6, volcano, soil moisture |
| Next-Gen Data Sources | `next_gen_data_sources` | NASA POWER, NOAA, FIRMS, WHO |
| Global Events API | `global_events_api` | 7-source events digest |

## Parallel execution

```python
from concurrent.futures import ThreadPoolExecutor, as_completed

def run_auto_analysis(lat, lon, tasks=None, max_parallel=4, timeout_s=120):
    tasks = tasks or list(TASK_REGISTRY.keys())
    results = []
    with ThreadPoolExecutor(max_workers=max_parallel) as ex:
        futs = {ex.submit(_safe_run, name, lat, lon): name for name in tasks}
        for fut in as_completed(futs):
            try:
                results.append(fut.result(timeout=timeout_s))
            except FutTimeout:
                results.append({"label": futs[fut], "status": "timeout",
                                 "elapsed_s": timeout_s})
    return {
        "tasks": results,
        "total_elapsed_s": ...,
        "synthesis": _synthesise(results),
    }
```

Trade-offs:
- **`max_parallel=4`** — sweet spot for I/O-bound tasks (each makes
  multiple HTTP calls). Higher values risk swamping rate-limited APIs.
- **`timeout_s=120`** — per-task timeout; covers worst case for the
  heaviest task (Monte Carlo with 2000 iterations).
- Failures are captured as `{"status": "error", "error": "..."}` and
  the pipeline continues.

## Result trimming

Each task wrapper trims its output to keep the digest <50KB total. For
example, `_task_correlations` strips the full 50×50 matrix and keeps
just the size:

```python
res["correlation_matrix"] = {
    k: v for k, v in cm.items() if k != "matrix"
}
res["correlation_matrix"]["matrix_size"] = len(cm["matrix"])
```

This protects `st.session_state` from bloating to MB scale and keeps the
report HTML small enough to email or archive.

## Cross-task synthesis

`_synthesise(results)` produces a list of 6-12 cross-task narrative
insights by inspecting the structured outputs:

- "Monte Carlo p95 = 71.2 (HIGH RISK — significant uncertainty)"
- "Threat Radar: SEISMIC HIGH at 50km nearest"
- "Correlation cluster: water_resources / agriculture / climate_comfort"
- "Forecast: water_resources DECLINING (-2.1pt/yr)"
- "Strategic priority: invest in hazard_safety"

These are deterministic templated strings — no LLM call. The narrative
is faster, free, and predictable.

## UI

`render_auto_analyzer_tab()` renders:

1. Foundry context bar (`render_foundry_context_bar`)
2. Lat/Lon inputs with map picker
3. Task selection multi-select (default: all 10)
4. Parallelism + timeout sliders
5. RUN button
6. Live progress as tasks complete
7. Per-task collapsible output cards (color-coded by status)
8. Synthesis section with cross-task insights
9. Download buttons (JSON + summary text)

All Palantir-style with `pal-frame` containers and `JetBrains Mono`
typography.

## Telegram parity

`/auto` command in `telegram_bot.py` runs the same `run_auto_analysis`
function via `asyncio.to_thread`, formats the synthesis as Markdown
bullets, and attaches the JSON file.

## Performance

| Scenario | Time | Notes |
|---|---|---|
| All 10 tasks, cold dossier, 4 workers | 25-60 s | dominated by data_hub (15s) + omniscient (8s) |
| All 10 tasks, cached dossier, 4 workers | 8-20 s | Monte Carlo + Threat Radar still compute |
| Subset of 5 tasks | 10-30 s | depends on which |

## Tests

Auto Analyzer is exercised indirectly by:
- `tests/test_smoke.py::test_module_loader_resolves` — verifies module imports
- `tests/test_module_loader.py::test_all_import_map_entries_resolve` — same

A dedicated test file `tests/test_auto_analyzer.py` could mock each
of the 10 sub-modules and assert the orchestration logic — left as
a future improvement (the underlying tasks are independently tested
through their own test suites).

## Failure isolation

Each task wrapper has the structure:

```python
def _task_X(lat, lon):
    from src.X import compute_X
    return compute_X(lat, lon)
```

If `compute_X` raises, the wrapper catches, logs, and `_safe_run`
returns:
```python
{"label": "X", "status": "error", "elapsed_s": ..., "error": "..."}
```

The orchestrator continues with the remaining 9 tasks. This is the
core resilience principle of the Foundry stack.
