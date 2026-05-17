# Stage-1 CV Pre-Processor

**File**: `src/stage1_cv.py` (≈610 lines)
**Page**: Module Catalog → "📐 Stage-1 CV Pre-Processor"
**Render fn**: `render_stage1_cv_tab()`

## What it does

Implements the Stage-1 local CV/ML pipeline mandated by the GeoAI-Explorer
spec: scan satellite tiles for **unnatural geometric patterns** that indicate
hidden human-made structures (archaeology under canopy, ruined foundations,
buried infrastructure).

Pipeline per tile:

```
input PNG/JPEG
   │
   ├─ Canny edge map               (cv2.Canny, L2gradient=True)
   ├─ Sobel magnitude              (cv2.Sobel + cv2.magnitude → normalize)
   ├─ Hough probabilistic lines    (cv2.HoughLinesP)
   ├─ Hough circles                (cv2.HoughCircles, GRADIENT)
   ├─ Right-angle counter          (pairwise angle diffs ±8° from 90°)
   ├─ Anomaly score 0-100          (heuristic: line/circle/right-angle density)
   └─ Overlay visualisation        (cyan lines + gold circles on RGB)
```

## Backends

- **OpenCV** (`HAS_CV2=True`) — full Hough transforms, used when
  `opencv-python-headless` is installed.
- **numpy fallback** — Sobel-only via 3×3 convolution, no Hough.
  Set `HAS_CV2=False`. Output is degraded but pipeline never crashes.

Detection of OpenCV availability happens at import time:
```python
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
```

## Anomaly score

`_score_anomaly(n_lines, n_circles, right_angles, w, h)` produces a
0-100 score by combining three densities (per-Mpx normalized):

| Component | Threshold | Score |
|---|---|---|
| line density | >10/Mpx | +30 |
| line density | >5/Mpx | +18 |
| line density | >2/Mpx | +8 |
| right-angle density | >8/Mpx | +35 |
| right-angle density | >3/Mpx | +22 |
| right-angle density | >0 | +8 |
| circle density | >5/Mpx | +25 |
| circle density | >1/Mpx | +14 |
| circle count | >0 | +5 |
| mixed signal | all 3 present | +10 |

5 labels:

| Score | Label |
|---|---|
| ≥70 | STRONG_MANMADE |
| ≥45 | LIKELY_MANMADE |
| ≥20 | AMBIGUOUS |
| >0  | MOSTLY_NATURAL |
| 0   | NATURAL |

## Public API

```python
from src.stage1_cv import (
    analyse_tile,        # one image → Stage1Result
    analyse_tiles,       # batch parallel
    aggregate,           # global digest
    Stage1Result,        # dataclass
    HAS_CV2,             # bool flag
)

# Single tile
r = analyse_tile(image_bytes, tile_id="R0C0", lat=41.9, lon=12.5)
print(r.anomaly_score, r.anomaly_label, len(r.lines), len(r.circles))

# Batch
tiles = [{"bytes": b, "row": r, "col": c, "lat": ..., "lon": ...} for ...]
results = analyse_tiles(tiles, max_workers=4)
digest = aggregate(results)
```

## Tunable parameters

UI sliders (all visible in the Streamlit page):

| Param | Default | Range | Effect |
|---|---|---|---|
| `canny_lo` | 60 | 10-200 | Lower hysteresis (lower = more edges) |
| `canny_hi` | 160 | 50-400 | Upper hysteresis |
| `hough_thresh` | 80 | 30-200 | Minimum votes for a line |
| `hough_min_line` | 30 | 10-200 | Minimum line length (px) |
| `hough_max_gap` | 10 | 0-50 | Max gap to bridge in a line |

For dense urban tiles raise `hough_thresh` to 120-150 so the algorithm
doesn't drown in detections; for archaeological forest tiles drop to 40-60
to surface faint geometric remnants.

## Smoke test

`tests/test_smoke.py::test_stage1_cv_pipeline` builds a synthetic 256×256
image with one rectangle (right angles) + one circle, then runs the full
pipeline. Expected: `score≥70`, `label=STRONG_MANMADE`, ≥4 lines, ≥1 circle.

Run: `python -m tests.test_smoke`

## Integration with Foundry pipeline

Stage-1 is **separate from** but **complementary to** Stage-4 (Tile Segmenter):

- Stage-1 = local geometric analysis, free, runs without API keys
- Stage-4 = remote multimodal VLM, requires Anthropic/OpenAI/Gemini/Ollama

Workflow recommended:
1. Run Stage-1 first to surface anomalous tiles (cheap)
2. Forward only the top-N anomalous tiles to Stage-4 VLM (expensive)
3. The combined report shows Stage-1 geometric evidence + Stage-2 semantic VLM
   description side-by-side per tile.

## Performance

On a 1000×1000 px tile, single-threaded OpenCV path:
- ~120 ms (Canny + Sobel + 2 Hough + overlay)
- ~70 ms (numpy fallback, no Hough)

Parallel analyse_tiles with `max_workers=4` scales linearly up to 4 cores.
PNG encoding for the 4 visualisations is the dominant cost (~40 ms/tile).
