# Module Catalog

The app exposes **313 modules** organised into **10 categories**, all
lazy-loaded via `src/module_loader.py`.

## Categories (from `app.py:MODULE_REGISTRY`)

| Category | Color | Modules | Examples |
|---|---|---|---|
| Analysis & AI | cyan | ~80 | open_buildings, stage1_cv, threat_matrix, mission_planner |
| Earth Science | violet | ~30 | geology, elevation, soil, earthquake, ocean, climate |
| Environment & Life | emerald | ~30 | biodiversity, air_quality, wildfires, NASA EONET |
| People & Society | pink | ~25 | civilization, migration, language, religion |
| Infrastructure & Territory | amber | ~25 | airport, bridge, transport, urban_planning |
| Thematic Maps | orange | ~50 | beer, coffee, wine, salt, pasta, pizza, music genres |
| Disasters & Risk | red | ~15 | wildfires, tsunami, volcano, hurricane, drought |
| Space & Tracking | indigo | ~10 | satellites, ISS, asteroids, meteors, space weather |
| Real-Time Monitoring | cyan | ~15 | global_dashboard, fire_tracker, climate_dashboard |
| Tools | purple | ~30 | bookmarks, project_manager, comparison, ai_chat |

## Module types

Three categories by render strategy:

### `_inline` — rendered in app.py directly

5 modules use this strategy because they share state with the SAM analyzer:

- `map_analysis` — draw a rectangle on a folium map → trigger SAM segmentation
- `image_analysis` — upload aerial image → SAM analysis on the upload
- `lidar_upload` — upload LAS/LAZ → 2D heatmap + 3D point cloud
- `history` — gallery of past analyses
- `ai_chat` — conversational rule-based agent (Italian + English)

### `_lazy_load` — fetched via module_loader

308 modules. Pattern:
```python
{"id": "stage1_cv", "icon": "📐", "name": "Stage-1 CV Pre-Processor",
 "desc": "...", "render": "_lazy_load"}
```

When clicked, `app.py` calls:
```python
fn = load_module_render_function("stage1_cv")
fn()
```

`load_module_render_function` looks up:
- `CUSTOM_FUNCTION_NAMES["stage1_cv"]` → `"render_stage1_cv_tab"` (or default)
- `MODULE_IMPORT_MAP["stage1_cv"]` → `"src.stage1_cv"`

then `importlib.import_module(...)` + `getattr(...)`. Result cached in
`_render_function_cache[f"{id}:{fn_name}"]` for the session.

### Helper modules — not directly rendered

- `analyzer` — provides `GeoAnalyzer` to the inline `_render_map_analysis`
- `ui` — provides `render_sidebar`, `render_map`, etc. used everywhere
- `project_manager` — provides `ProjectManager` for save/load

These are listed in `IMPORT_MAP` but have no `render_*_tab` function.

## Module file naming convention

Three suffixes dominate:

- `_ai.py` — uses an "AI" methodology (multi-criteria scoring, fusion algorithms)
  Examples: `agriculture_ai.py`, `viewshed_ai.py`, `military_terrain.py`
- `_maps.py` — themed map collection (10 modes per file, hand-curated dataset)
  Examples: `wine_maps.py`, `civilization_maps.py`, `space_tracker.py`
- `_explorer.py` / `_dashboard.py` — exploration UI for a data domain
  Examples: `osm_explorer.py`, `landuse_explorer.py`, `climate_dashboard.py`

## Standard module skeleton

```python
"""
<Module name> — <one-liner>.
"""
import streamlit as st
try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

# Theme constants (Palantir Foundry overlay)
PAL_MONO = "'JetBrains Mono','Fira Code',Consolas,monospace"
PAL_BG = "#06080d"
# ...

@st.cache_data(ttl=1800)
def fetch_data(lat, lon):
    """Cached API fetcher."""
    try:
        r = requests.get(..., timeout=15)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        logger.warning(f"Fetch failed: {e}")
        return {}

def compute_score(data):
    """Pure-Python scoring."""
    return ...

def render_<id>_tab():
    """Streamlit page entry point."""
    try:
        from src.foundry_context_bar import render_foundry_context_bar
        render_foundry_context_bar("<Display Name>")
    except Exception:
        pass
    
    # ... UI ...
```

## Categories breakdown

### Analysis & AI (cyan)

The largest group — ~80 modules. Sub-themes:
- **Composite assessments** (10-domain): `unified_intelligence`, `geo_profiler`,
  `intelligence_briefing`, `decision_matrix`
- **Single-domain AI**: `agriculture_ai`, `forestry_ai`, `mineral_prospecting`,
  `archaeological_ai`, `military_terrain`, `health_geography`
- **Detection / Pattern**: `pattern_recognizer`, `anomaly_detector`,
  `change_detector`, `proximity_scanner`, `stage1_cv`
- **Strategic / Decision**: `strategic_value`, `strategic_report`,
  `strategic_synthesis`, `mission_planner`

### Earth Science (violet)

Geology, elevation, soil, water, ocean, atmosphere — most use Macrostrat,
Open Topo Data, ISRIC SoilGrids, Open-Meteo Marine.

### Environment & Life (emerald)

Biodiversity (iNaturalist + GBIF), air quality (Open-Meteo AQ), wildfires
(NASA FIRMS), natural events (NASA EONET), climate trends.

### Thematic Maps (orange) — the long tail

The 50 themed-map modules implement the same prototype:
1. `MAP_MODES` list with 10 mode dicts (icon, name, description)
2. Hardcoded curated dataset (~50-200 entries)
3. Optional Overpass query for nearby live POIs
4. 10 `_render_*` functions (one per mode)
5. Single `render_<theme>_maps_tab()` dispatcher

Examples: `beer_maps`, `coffee_maps`, `wine_maps`, `pasta_maps`,
`civilization_maps`, `migration_maps`, `language_maps`, `religion_maps`.

The dataset is hand-curated because no public API serves "world's best
craft breweries with coordinates" reliably. Trade-off: large file size
(~80 KB each) but instant load and no API cost.

## How to add a new module

1. Create `src/my_module.py` with a `render_my_module_tab()` function
2. Add to `src/module_loader.py`:
   ```python
   CUSTOM_FUNCTION_NAMES["my_module"] = "render_my_module_tab"  # if non-default
   MODULE_IMPORT_MAP["my_module"] = "src.my_module"
   ```
3. Add to `app.py:MODULE_REGISTRY`:
   ```python
   {"id": "my_module", "icon": "🎯", "name": "My Module",
    "desc": "Brief description for the catalog card",
    "render": "_lazy_load"},
   ```
4. Run `python -m tests.test_smoke` — should still PASS all 11 tests
5. Restart Streamlit and the new card appears in the Module Catalog

## Index conventions

- `id` — snake_case, unique, matches `MODULE_IMPORT_MAP` key
- `icon` — single emoji
- `name` — human-readable, ~3-5 words
- `desc` — 100-200 chars, action-oriented
- `render` — `"_inline"` for the 5 special ones, `"_lazy_load"` for the rest
