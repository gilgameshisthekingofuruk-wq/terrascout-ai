# Tile Segmenter — Multimodal Per-Tile Analysis

**File**: `src/tile_segmenter.py`
**Page**: Module Catalog → "Tile Segmenter"

## Concept

User selects a bbox on the world map → the system downloads a high-resolution
satellite image → splits it into N×M tiles → sends each tile to a multimodal
VLM → aggregates the per-tile descriptions and anomalies into a unified
intelligence report.

This is the "stadio 2 — Analisi con AI Generativa" of the GeoAI-Explorer
spec.

## Pipeline

```
1. Bbox selection         (user UI)
   │
2. Image download         _download_satellite_image(bbox, zoom)
   │   primary: samgeo.tms_to_geotiff (Esri World Imagery)
   │   fallback: pure-PIL XYZ tile mosaic
   │
3. Split N×M              _split_image_to_tiles(img, rows, cols)
   │
4. Geo-attach             _attach_geocoords(tiles, bbox, rows, cols)
   │   each tile gets: row, col, idx, bytes, lat, lon, bbox
   │
5. Parallel VLM dispatch  _process_tile(tile, provider_model, prompt)
   │   ThreadPoolExecutor, max_workers=parallel
   │
6. Aggregation            anomaly_digest + keyword_frequency
```

## Backend selection

`_provider_options()` returns the available models in order:

```
anthropic:claude-sonnet-4-5    (if ANTHROPIC_API_KEY)
openai:gpt-4o                  (if OPENAI_API_KEY)
openai:gpt-4o-mini             (if OPENAI_API_KEY, cheaper)
google:gemini-2.0-flash-exp    (if GOOGLE_API_KEY/GEMINI_API_KEY)
ollama:<vision_model>          (if Ollama reachable on :11434)
fallback:rule-based            (always)
```

Vision models are filtered by name heuristic:
```python
VISION_KEYWORDS = ["llava", "bakllava", "vision", "moondream",
                   "minicpm", "qwen2.5-vl", "llama3.2-vision",
                   "gemma3", "pixtral"]
```

## Image acquisition

Two strategies:

### samgeo (preferred)

```python
from samgeo.common import tms_to_geotiff
tms_to_geotiff(
    output="output/_tile_seg_in.tif",
    bbox=[min_lon, min_lat, max_lon, max_lat],
    zoom=zoom,
    source="Satellite",
    overwrite=True,
)
```

Produces a single GeoTIFF with proper CRS metadata.

### Pure-PIL XYZ mosaic (fallback)

If samgeo is missing, the function downloads individual XYZ tiles from
`server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}`
and stitches them with PIL. Web Mercator math:

```python
def _deg2num(lat, lon, z):
    lat_r = math.radians(lat)
    n = 2 ** z
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.log(math.tan(lat_r) + 1/math.cos(lat_r)) / math.pi) / 2.0 * n)
    return x, y
```

Mosaic capped at 12 Mpx total to avoid runaway memory.

## Tile schema

After `_attach_geocoords`:

```python
{
    "row": 0, "col": 1,
    "idx": 1,
    "bytes": <PNG bytes>,
    "px_box": (256, 0, 512, 256),       # pixel bbox in source image
    "lat": 41.905,                       # tile centre
    "lon": 12.495,
    "bbox": [12.490, 41.900, 12.500, 41.910],   # tile geo bbox
}
```

`lat` is computed top-down (`row 0 = max_lat`) so the visual order matches.

## VLM prompt template

```text
Describe this satellite tile in 1-2 sentences. List visible features
(buildings, vegetation, water, roads, vehicles, geometric anomalies,
archaeological signatures). Then on a NEW line output a JSON object
with keys: features, anomalies, keywords.
```

Plus optional zone context prepended:
```text
Zone context (preliminary intelligence):
<dossier summary truncated to 600 chars>
```

## Per-tile result schema

```python
{
    "row": 0, "col": 0, "idx": 0,
    "lat": ..., "lon": ...,
    "raw": "<full LLM output>",
    "summary": "<first paragraph>",
    "json": {
        "features": ["building", "road"],
        "anomalies": ["geometric pattern at NE corner"],
        "keywords": ["urban", "asphalt"]
    },
}
```

## Aggregation

After all tiles return:

```python
{
    "bbox": (...), "rows": 3, "cols": 3, "zoom": 16,
    "tile_count": 9,
    "model": "ollama:llava",
    "tile_results": [...],

    "anomaly_digest": [
        {"tile": "R0C2", "lat": ..., "lon": ...,
         "anomaly": "rectilinear stone alignment"},
        ...
    ],

    "keyword_frequency": {
        "building": 7,
        "vegetation": 5,
        "anomaly": 3,
        ...
    }
}
```

The keyword frequency is sorted descending and capped at 20 entries.

## Combination with Stage-1 CV

Recommended workflow:
1. Run **Stage-1 CV** first (free, fast) → identifies tiles with
   `anomaly_score ≥ 45` (i.e. LIKELY_MANMADE+)
2. Forward only those tiles to **Stage-2 (this module)** → expensive VLM
   only fires where geometric evidence already exists
3. Final report shows Stage-1 (line/circle/right-angle counts + overlay) +
   Stage-2 (semantic VLM description) side-by-side per tile.

This cuts VLM cost by 5-10x on rural tiles dominated by natural terrain.

## Performance

| Backend | ≈ ms/tile | Cost |
|---|---|---|
| Anthropic claude-sonnet-4-5 | 2000-5000 | $$ |
| OpenAI gpt-4o | 1500-3500 | $$ |
| OpenAI gpt-4o-mini | 800-1500 | $ |
| Google gemini-2.0-flash | 600-1200 | $ |
| Ollama llava (local CPU) | 5000-15000 | free |
| Ollama llava (local GPU) | 1000-3000 | free |

Parallel `_process_tile` with `parallel=3` is the safe sweet spot for cloud
APIs (avoids rate-limit clusters). For Ollama, single-threaded is usually
faster (model contention).

## Error handling

Each `_process_tile` is wrapped in `try/except`. A tile failure produces:
```python
{"idx": -1, "raw": f"ERROR: {e}", "summary": "(error)", "json": {}}
```
which is sorted to the end of `tile_results` and excluded from aggregation.
