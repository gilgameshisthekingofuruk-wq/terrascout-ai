# Threat Radar — Multi-Source Unified Threat Aggregation

**File**: `src/threat_radar.py` (~600 lines)

## Purpose

Aggregates threats from 5 live sources into a single unified threat picture
with proximity-weighted scoring and DEFCON-style classification.

## Sources

| Source | Endpoint | Update | Filter |
|---|---|---|---|
| NASA FIRMS | `firms.modaps.eosdis.nasa.gov/api/.../FIRMS_OPEN/...` | hourly | active fires (24h) |
| GDACS | `gdacs.org` (via `details.gdacs_events`) | hourly | RED/ORANGE alerts |
| USGS | `earthquake.usgs.gov` (via `raw_data.quakes`) | 15 min | mag ≥ 3.0 |
| Air quality | `details.nearest_aq_stations` + `raw_data.air_quality` | varies | AQI / PM2.5 |
| Terrain | derived from elevation/landuse | static | landslide proxy |

## API

```python
from src.threat_radar import (
    fetch_nasa_firms_fires,    # 24h active fires near a point
    compute_threat_assessment,  # main aggregator
)

raw_data = {"quakes": {"features": [...]}, "air_quality": {...}}
details = {"gdacs_events": [...], "nearest_aq_stations": [...]}
scores = {...}
result = compute_threat_assessment(raw_data, details, scores)
```

## Scoring composition

Each source contributes up to its capped score:

| Source | Cap | Trigger |
|---|---|---|
| SEISMIC | 30 | mag ≥ 3.0 events × 2 + max_mag × 3 |
| DISASTERS (GDACS) | 35 | RED × 15 + ORANGE × 8 + proximity bonus |
| AIR QUALITY | 20 | PM2.5 > 35 = +15, AQI > 100 = +10 |
| FIRES | 30 | nearby active fires × 5 + max_brightness × 0.05 |
| TERRAIN | 10 | steep slope + recent quake activity |

Total threat_score is sum of source contributions, clamped to 100.

## Classification

```python
if threat_score >= 80: level = "CRITICAL"
elif threat_score >= 60: level = "HIGH"
elif threat_score >= 40: level = "ELEVATED"
elif threat_score >= 20: level = "MODERATE"
else: level = "LOW"
```

## Proximity weighting

A nearby threat counts more than a distant one. The aggregator multiplies
by a proximity factor:
- < 50 km: 1.5×
- 50-100 km: 1.0×
- 100-200 km: 0.6×
- > 200 km: 0.3×

This implements the basic intuition: a wildfire 30 km away is more urgent
than the same fire 250 km away.

## Output schema

```python
{
    "threat_level": "CRITICAL" | "HIGH" | "ELEVATED" | "MODERATE" | "LOW",
    "threat_score": float,
    "threat_sources": [
        {"source": "SEISMIC", "icon": "earthquake", "level": "HIGH",
         "count": 5, "nearest_km": 30, "score_contribution": 18.5,
         "detail": "Max magnitude: 4.7"},
        ...
    ],
    "threat_summary": str,         # narrative
    "fire_data": list,
    "combined_threats": int,       # total count across sources
    "proximity_alert": bool,       # True if any source < 50 km
}
```

## NASA FIRMS CSV parsing

`fetch_nasa_firms_fires(lat, lon, radius_km=100)` downloads the open
endpoint CSV and:
1. Parses headers case-insensitively (`_find_col`)
2. Extracts lat, lon, brightness, confidence, acq_date
3. Filters to `_haversine(target, fire) ≤ radius_km`
4. Sorts by distance ascending, caps at 50

The CSV path is preferred over the JSON endpoint because it doesn't
require a NASA MAP_KEY for the open dataset.

## Tests

`tests/test_threat_radar.py` covers (8 tests):
- `_haversine` zero distance
- `_haversine` Rome → Naples ≈ 190 km
- `_haversine` antipodal ≈ 20015 km
- `_find_col` case-insensitive
- `_find_col` returns None when missing
- `compute_threat_assessment` no data → empty/valid result
- `compute_threat_assessment` with quakes feeds SEISMIC source
- `compute_threat_assessment` with GDACS RED feeds DISASTERS source

Run: `pytest tests/test_threat_radar.py -v` → 8/8 PASS.
