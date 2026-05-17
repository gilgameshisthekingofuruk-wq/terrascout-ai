# Data Sources — Free APIs Used

This codebase relies on ~35 free public APIs. None require payment. A few
require optional API keys (NASA, BigQuery) but always degrade gracefully.

## Geographic / Mapping

| API | Used in | Endpoint base |
|---|---|---|
| Overpass API (OSM) | 100+ modules | 5-server failover via `overpass_client.py` |
| Nominatim | reverse geocoding | `nominatim.openstreetmap.org/reverse` |
| Open Topo Data | elevation grids | `api.opentopodata.org/v1/srtm{30,90}m` |
| Open-Elevation | fallback elevation | `api.open-elevation.com/api/v1/lookup` |
| GeoNames | landmarks/POIs | `secure.geonames.org/...` (demo account) |
| REST Countries | country metadata | `restcountries.com/v3.1/...` |

## Climate / Weather

| API | Used in | Notes |
|---|---|---|
| Open-Meteo (forecast) | weather everywhere | 14-day forecast, no key |
| Open-Meteo Archive | climate trends | 30-year ERA5 reanalysis |
| Open-Meteo Air Quality | AQI, PM2.5/10, O3 | European AQI + US AQI |
| Open-Meteo Marine | wave height, ocean currents | inland → 400 |
| Open-Meteo Flood | river discharge forecast | 7-day, regional |
| Open-Meteo Climate | CMIP6 projections | 7 high-res models, SSP3-7.0 |
| Open-Meteo Soil Moisture | depth profile | 4 layers (0-7, 7-28, 28-100, 100-255 cm) |
| Open-Meteo UV/Pollen | health indicators | per-allergen pollen counts |
| NASA POWER | solar irradiance, HDD/CDD | 30-year monthly |
| NOAA NWS | severe weather alerts | US-only, returns 404 elsewhere |
| NOAA NHC | hurricane tracking | `CurrentStorms.json` |
| NOAA SWPC | space weather Kp index | `services.swpc.noaa.gov` |

## Geology / Hazards

| API | Used in | Notes |
|---|---|---|
| USGS Earthquakes | seismic events | summary feeds + custom queries |
| USGS Water Services | streamflow | US-only `waterservices.usgs.gov` |
| Macrostrat | geological formations | `macrostrat.org/api/...` |
| Smithsonian GVP | volcanoes | WFS service `webservices.volcano.si.edu` |
| GDACS | global disaster alerts | XML RSS feed |

## Wildfires / Vegetation

| API | Notes |
|---|---|
| NASA FIRMS | active fire hotspots, MODIS+VIIRS, 24h+1d+7d windows |
| NASA EONET | natural events catalog, 30+ active events |

## Biodiversity

| API | Notes |
|---|---|
| iNaturalist | species observations radius search |
| GBIF | occurrence records, kingdom counts |

## Soil

| API | Notes |
|---|---|
| ISRIC SoilGrids v2.0 | clay, sand, silt, SOC, pH, CEC, BDOD, nitrogen at 4 depth layers |

## News / OSINT

| API | Notes |
|---|---|
| GDELT 2.0 doc | global news search, sourcecountry filter |
| GDELT 2.0 geo | geo-located news, near:lat,lon,Nkm |
| Wikipedia REST | page summary, geosearch |
| ReliefWeb | humanitarian disasters |
| WHO RSS | health alerts (multiple feeds) |

## Astronomy / Space

| API | Notes |
|---|---|
| Open-Notify | live ISS position |
| CelesTrak / N2YO | satellite TLEs (optional) |

## Health

| API | Notes |
|---|---|
| WHO GHO | global health observatory indicators |
| UNDP HDI | human development index proxy |

## Optional (require keys or auth)

| API | Required env | Used for |
|---|---|---|
| Google BigQuery | service account | Open Buildings + AlphaEarth |
| Google Earth Engine | service account | high-res satellite (geemap) |
| NASA APIs | `NASA_API_KEY` (optional) | rate-limit relief vs DEMO_KEY |
| Anthropic | `ANTHROPIC_API_KEY` | Claude (Tile Segmenter, Browser-Use) |
| OpenAI | `OPENAI_API_KEY` | GPT (Tile Segmenter, Browser-Use) |
| Google AI Studio | `GEMINI_API_KEY` | Gemini |
| Yahoo Finance | none (yfinance lib) | financial dashboard |

## Rate-limit policy (`src/rate_limiter.py`)

```python
{
    "openmeteo":       {"min_interval": 0.5,  "max_per_minute": 120},
    "overpass":        {"min_interval": 3.0,  "max_per_minute": 20},
    "nominatim":       {"min_interval": 1.0,  "max_per_minute": 60},
    "usgs_earthquake": {"min_interval": 1.0,  "max_per_minute": 60},
    "gbif":            {"min_interval": 1.0,  "max_per_minute": 60},
    "inaturalist":     {"min_interval": 2.0,  "max_per_minute": 30},
    "openaq":          {"min_interval": 2.0,  "max_per_minute": 30},
    "nasa_neo":        {"min_interval": 120.0,"max_per_minute": 1},
    "nasa_apod":       {"min_interval": 120.0,"max_per_minute": 1},
    "nasa_firms":      {"min_interval": 60.0, "max_per_minute": 1},
}
```

The Nominatim 1 req/s is **mandatory by ToS** — exceeding it can get the
project banned.

## Caching strategy

All API fetchers are wrapped in `@st.cache_data(ttl=N)`. TTL is chosen per
data freshness:

| TTL | Class of data | Examples |
|---|---|---|
| 60-300 s | rapidly-changing | aircraft, ISS, traffic, K-index |
| 300-900 s | live news, weather, AQI | GDELT, Open-Meteo current, NOAA alerts |
| 1800 s | quasi-static current | river discharge, AQI history |
| 3600 s | stable medium-term | exchange rates, archive climate, volcano list |
| 86400 s | rarely-changing | webcam list, satellites, meteor showers |

## Failure handling

Every fetcher follows the same pattern:
```python
@st.cache_data(ttl=T)
def fetch_X(...):
    try:
        r = requests.get(url, params=..., timeout=T)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        logger.warning("X fetch failed: %s", e)
        return {}                  # or [] or {"error": str(e)}
```

Downstream code always treats the result as potentially empty:
```python
items = data.get("features", []) if isinstance(data, dict) else []
```

This guarantees the app never crashes on a transient API failure.
