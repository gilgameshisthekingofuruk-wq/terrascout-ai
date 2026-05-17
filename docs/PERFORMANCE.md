# Performance Characteristics

## Boot time

| Stage | Time | Notes |
|---|---|---|
| Streamlit fork + base imports | 1.5-2.5 s | Python 3.13, cold start |
| `app.py` first render | 0.5-1.0 s | MODULE_REGISTRY iteration |
| First module click → import | 0.5-3.0 s | Per-module first-time `importlib.import_module` |
| Subsequent module clicks | <50 ms | Cached in `_render_function_cache` |

**Total cold-start UX**: ~3-5s before first interaction.
**Hot reload via `streamlit run --server.runOnSave true`**: ~1s.

## Lazy loading impact

Without lazy loading (loading all 314 modules upfront): **15-20 s startup**.
With `module_loader.py`: **2-3 s startup**. ~7x improvement.

Memory:
- Idle (no modules loaded): ~250 MB
- After loading 30 modules: ~400 MB
- After loading all 314: ~900 MB (rare; users typically click 5-15)

## Data hub

`get_hub_data(lat, lon)` runs 7 mega-fetchers in parallel:

| Source | Median | p95 | Cache TTL |
|---|---|---|---|
| Open-Meteo current+daily | 200 ms | 800 ms | 1800 s |
| Overpass (water, landuse, protected) | 1500 ms | 5000 ms | 1800 s |
| ISRIC SoilGrids | 800 ms | 3000 ms | 1800 s |
| Open Topo Data 7×7 grid | 600 ms | 2500 ms | 1800 s |
| USGS earthquakes | 400 ms | 1500 ms | 1800 s |
| Macrostrat geology | 500 ms | 2000 ms | 1800 s |
| iNaturalist + GBIF | 1200 ms | 4000 ms | 1800 s |

Total cold: 8-15 s (parallelism dominates).
Cached repeat: 50-200 ms.

## Foundry pipeline

5-stage end-to-end on a single zone:

| Stage | Cold | With cached dossier |
|---|---|---|
| 1. Dossier | 8-15 s | 100 ms |
| 2. Auto Analyzer (10 tasks, 4 workers) | 10-30 s | 4-15 s |
| 3. Browser-Use Agent (LLM-backed) | 15-60 s | n/a |
| 4. Tile Segmenter (3×3, claude-sonnet) | 30-90 s | n/a |
| 5. Report synthesis (HTML + JSON) | <500 ms | <500 ms |

**Total**: 60-220 s typical. 95th percentile: ~5 minutes.

The single biggest cost is Stage 4 (Tile Segmenter VLM round-trips).
Switching to `gpt-4o-mini` or `gemini-2.0-flash` cuts time and cost ~3x.

## Stage-1 CV

Per-tile, single-threaded:

| Backend | 256×256 | 512×512 | 1024×1024 |
|---|---|---|---|
| OpenCV (full pipeline) | 35 ms | 80 ms | 220 ms |
| numpy fallback | 25 ms | 60 ms | 180 ms |

PNG encoding for the 4 visualisations dominates (~40 ms/tile at 1Mpx).

Parallel `analyse_tiles(max_workers=4)` scales linearly until 4 cores,
then plateau (Pillow's GIL release matters here).

## Tile Segmenter VLM latency

| Backend | ms/tile | Cost USD/1k tiles |
|---|---|---|
| Anthropic claude-sonnet-4-5 | 2000-5000 | $4-8 |
| OpenAI gpt-4o | 1500-3500 | $3-6 |
| OpenAI gpt-4o-mini | 800-1500 | $0.50-1 |
| Google gemini-2.0-flash | 600-1200 | $0.30-0.80 |
| Ollama llava (CPU) | 5000-15000 | free |
| Ollama llava (GPU 4060) | 1000-3000 | free |

Recommendation:
- Production: `gpt-4o-mini` (best quality/$ ratio)
- Cost-sensitive: `gemini-2.0-flash` (cheapest, similar quality)
- Privacy-sensitive: Ollama llava on local GPU
- Maximum quality: `claude-sonnet-4-5`

## SAM/LangSAM segmentation

Per-tile (1024×1024), single batch:

| Model | CPU | GPU 4060 8GB | GPU 3090 24GB |
|---|---|---|---|
| `sam2-hiera-tiny` | 0.8 s | 0.1 s | 0.05 s |
| `vit_h` (SAM1) | 12 s | 1.2 s | 0.5 s |
| `sam2-hiera-large` | OOM | OOM | 0.8 s |

Auto-fallback in `analyzer.py:_check_gpu()` switches to CPU if VRAM <1.5 GB.

For 200 tiles, batched processing: 60 s on GPU, 25 minutes on CPU. The
batched path uses 20 tiles/batch with explicit `gc.collect()` and
`torch.cuda.empty_cache()` to avoid OOM.

## Memory profile under heavy use

Streamlit + 30 active sessions:

| Component | Memory |
|---|---|
| Streamlit core | 250 MB |
| `_render_function_cache` (30 modules) | 200-400 MB |
| `_REGISTRY` (30 sessions × ~5KB metadata) | 150 KB |
| `st.session_state.ts_data_hub` (cached dossiers) | 30 × 1MB |
| Per-tab Plotly figures (Streamlit holds ~last 10) | 200-400 MB |
| **Total** | **~1.2 GB** |

With Stage-4 Tile Segmenter active: + 50-200 MB tile cache per active session.

Tune `streamlit run --server.maxMessageSize 200` and
`maxUploadSize = 200` (in `config.toml`) for LiDAR uploads. Larger limits
require more RAM headroom.

## Caching strategy summary

3-tier cache with different lifetimes:

```
Tier 1: Streamlit session_state         (per-tab, fastest)
Tier 2: @st.cache_data(ttl=N)           (per-process, in-memory)
Tier 3: output/.cache/*.pkl             (per-host, disk-persistent)
```

Tier 3 is via `src/advanced_cache_system.py` and used opportunistically
by aggregator dashboards (real-time globe, fire tracker).

## Benchmarks

Reproducible benchmarks via:

```bash
python -m tests.test_performance
```

This runs 3 perf tests:
1. Lazy loading time
2. Module caching speedup (`time.perf_counter_ns`)
3. Error handler overhead

Currently all pass on a Ryzen 7 4800H / 32GB RAM laptop.

## Bottlenecks identified

In descending order of impact:

1. **Network IO** to Overpass + Open-Meteo dominates cold dossier time
2. **VLM round-trips** dominate Tile Segmenter
3. **PNG encoding** in Stage-1 CV (~40 ms/tile)
4. **Plotly server-side rendering** for the 3D globe (300-500 ms)
5. **`importlib.import_module`** first-time cost per module (50-300 ms)

Recent improvements (already shipped):
- 5-server Overpass failover with 8s capped backoff
- 30-min `@st.cache_data` on all dossier components
- Lazy module loading (eliminated 12-17 s startup penalty)
- Parallel `_process_tile` in Tile Segmenter
- Stage-1 CV optional pre-filter to cut VLM volume
