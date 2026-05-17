# TerraScout AI — Documentation Index

Geospatial intelligence platform with **313 lazy-loaded analysis modules**,
Palantir-style ops-center UI, and a multi-stage AI/CV pipeline for satellite
analysis.

## Quick start

```bash
# Windows
start_pocket_gis.bat

# Manual
pip install -r requirements.txt
streamlit run app.py --server.port 8501
```

Open http://localhost:8501 in any browser.

## Documentation map

| Topic | File |
|---|---|
| System architecture | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Installation & deps | [INSTALLATION.md](INSTALLATION.md) |
| Module catalog | [MODULES.md](MODULES.md) |
| Stage-1 CV pre-processor | [STAGE1_CV.md](STAGE1_CV.md) |
| User isolation sandbox | [USER_ISOLATION.md](USER_ISOLATION.md) |
| API key rotation | [KEY_SWAP_MANAGER.md](KEY_SWAP_MANAGER.md) |
| Foundry pipeline orchestrator | [FOUNDRY_PIPELINE.md](FOUNDRY_PIPELINE.md) |
| Browser-Use OSINT agent | [BROWSER_USE.md](BROWSER_USE.md) |
| Tile Segmenter (multimodal) | [TILE_SEGMENTER.md](TILE_SEGMENTER.md) |
| Telegram bot bridge | [TELEGRAM_BOT.md](TELEGRAM_BOT.md) |
| Globe Intelligence (real-time) | [GLOBE_INTELLIGENCE.md](GLOBE_INTELLIGENCE.md) |
| Data sources used | [DATA_SOURCES.md](DATA_SOURCES.md) |
| Palantir CSS theme | [STYLES.md](STYLES.md) |
| Test harness | [TESTING.md](TESTING.md) |

## High-level numbers

- **396 Python files** in `src/` (≈343k LOC)
- **313 lazy-loaded modules** registered in `MODULE_REGISTRY` (10 categories)
- **3040-line CSS theme** (`src/styles_professional.css`) with Palantir Foundry overlay
- **10 intelligence domains** (habitability, agriculture, ecology, hazard_safety,
  water_resources, infrastructure, climate_comfort, economic_potential,
  air_environment, geological_stability)
- **5 Foundry stages**: Zone Dossier → Auto Analyzer (10 parallel tasks) →
  Browser-Use Agent → Tile Segmenter → HTML+JSON report
- **35+ free APIs**: Open-Meteo, Overpass, USGS, NASA EONET/FIRMS/POWER, GDELT,
  ReliefWeb, GeoNames, Macrostrat, ISRIC SoilGrids, Smithsonian GVP, NOAA,
  iNaturalist, GBIF, REST Countries, etc.

## Repository layout

```
process batches with gis/
├── app.py                        # Streamlit entry point
├── start_pocket_gis.bat          # Windows launcher
├── requirements.txt              # Python deps
├── .streamlit/config.toml        # Streamlit theme + server config
├── src/                          # All Python modules (396 files)
│   ├── styles_professional.css   # 3040-line Palantir theme
│   ├── module_loader.py          # Lazy import dispatcher
│   ├── analyzer.py               # SAM/LangSAM segmentation
│   ├── stage1_cv.py              # OpenCV Canny/Sobel/Hough pipeline
│   ├── tile_segmenter.py         # Multimodal per-tile VLM
│   ├── browser_use_agent.py      # Autonomous OSINT
│   ├── browser_use_chat.py       # Click-on-map chat
│   ├── global_intel_chat.py      # Real-time global feeds chat
│   ├── globe_intelligence.py     # 3D globe + 14 sections
│   ├── foundry_pipeline.py       # 5-stage orchestrator
│   ├── foundry_context_bar.py    # Top HUD strip
│   ├── auto_analyzer.py          # 10-task parallel runner
│   ├── zone_dossier.py           # Click-on-map dossier
│   ├── user_isolation.py         # Per-session sandbox
│   ├── key_swap_manager.py       # API key rotation
│   ├── telegram_bot.py           # Telegram bridge (9 commands)
│   ├── data_hub.py               # 7 mega-fetchers aggregator
│   ├── unified_intelligence.py   # 10-domain master engine
│   ├── omniscient_engine.py      # 5 fusion algorithms
│   └── ...                       # 313 _maps / _ai / _explorer modules
├── tests/                        # Test harness
│   └── test_smoke.py             # 11 smoke tests covering all subsystems
├── docs/                         # ← you are here
├── output/                       # Generated artefacts
│   └── users/<sid>/              # Per-user sandbox
└── projects/                     # Saved analyses (legacy)
```

## Run the test harness

```bash
python -m tests.test_smoke
```

Expected output: `All 11 tests OK.`

## Authoritative spec

`prompt.txt` (Italian) is the original product specification. The codebase
implements all required features:

- Selezione area + bounding box ✓
- Tile grid con metadati lat/lon ✓
- Stage 1 CV (Canny/Sobel/Hough) ✓ — `src/stage1_cv.py`
- Stage 2 AI multimodale (4 backend) ✓ — `src/tile_segmenter.py`
- Key-swap rotation ✓ — `src/key_swap_manager.py`
- Globo Real-Time ✓ — `src/globe_intelligence.py`
- Browser-Use Agent ✓ — `src/browser_use_agent.py`
- Segmentazione SAM ✓ — `src/analyzer.py`
- Isolamento Utente ✓ — `src/user_isolation.py`
- Bot Telegram ✓ — `src/telegram_bot.py`
- Stile Palantir ✓ — `src/styles_professional.css`
