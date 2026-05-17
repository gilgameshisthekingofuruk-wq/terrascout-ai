# Advanced Cache System

**File**: `src/advanced_cache_system.py` (~350 lines)

## Architecture

Multi-tier cache with TTL-aware data classification:

```
                        ┌──────────────────────────────────┐
                        │   AdvancedCacheSystem.get(...)   │
                        └────────────────┬─────────────────┘
                                         │
         ┌───────────────────────────────┼───────────────────────────┐
         ▼                               ▼                            ▼
   Tier 1: Streamlit          Tier 2: Disk             Tier 3: Live fetch
   session_state              .cache/<md5>.pkl
   (RAM, per-tab,             (cross-session
    fastest)                  persistent)

         └─── if valid ─→ return ─────┘                          │
                                                                  ▼
                                               _fetch_and_cache(...)
                                                  ↓
                                         (writes to T1 + T2)
```

## TTL-by-data-class

`_get_ttl(source_name)` returns seconds based on how fast the data changes:

| Data class | TTL | Examples |
|---|---|---|
| Very fast | 60 s | aircraft, ISS, traffic |
| Fast | 300 s | weather, aurora, winds |
| Medium | 900 s | earthquakes, fires, pollution, crypto |
| Slow | 3600 s | exchange, stocks, oil, space weather |
| Very slow | 86400 s | volcanoes, satellites, webcams, meteors |
| Default | 300 s | unknown sources |

This means the SAME cache instance hosts data of vastly different
freshness without operators needing to micromanage TTLs.

## Cache key derivation

```python
def _generate_key(source_name, params):
    key_data = {"source": source_name}
    if params:
        key_data.update(params)
    key_string = json.dumps(key_data, sort_keys=True)
    return hashlib.md5(key_string.encode()).hexdigest()
```

Properties:
- **Stable across runs**: `sort_keys=True` makes parameter order
  irrelevant
- **Collision-safe**: 32-char hex MD5 → 2^128 namespace, well above
  realistic collision risk for a single user's cache
- **MD5 used for non-security**: cryptographic strength is irrelevant
  here — we just need a fast deterministic hash

## API

```python
from src.advanced_cache_system import (
    AdvancedCacheSystem,
    get_cache_system,        # singleton accessor
    cached_fetch,            # decorator
)

cache = get_cache_system()

# Manual usage
data = cache.get("weather", lambda: requests.get(...).json(),
                  params={"lat": 41.9, "lon": 12.5})

# Decorator usage
@cached_fetch("earthquakes")
def fetch_eq():
    return requests.get(USGS_URL).json()

data = fetch_eq()  # cached for 900s

# Clear / inspect
cache.clear("weather")     # specific source
cache.clear()              # everything
stats = cache.get_stats()  # → hits, misses, hit_rate, cache_size_mb
cache.warm_cache({"weather": fetch_eq, "fires": fetch_fires})  # pre-load
```

## Path traversal defence

Disk cache deserialisation is gated by a path-resolution check:

```python
resolved_cache = cache_file.resolve()
resolved_dir = self.cache_dir.resolve()
if not str(resolved_cache).startswith(str(resolved_dir)):
    raise ValueError("Cache file path traversal detected")
```

Only files inside `.cache/` are loaded. A symlink attack from the cache
dir to elsewhere would still be exploitable on systems with symlink
support — do not run this app as root.

## Force refresh

Pass `force_refresh=True` to bypass both tiers:

```python
data = cache.get("weather", fetch_weather, force_refresh=True)
```

This is rarely needed — the TTL system usually handles freshness — but
useful for "Refresh now" buttons in dashboards.

## Streamlit session_state vs `@st.cache_data`

This module is a layer on top of Streamlit's session_state. It's
**different** from `@st.cache_data`:

| | `@st.cache_data` | `AdvancedCacheSystem` |
|---|---|---|
| Scope | Per-process | Per-process + per-host (disk) |
| Persistence | Lost on rerun | Survives Streamlit restarts |
| Eviction | Streamlit-managed (LRU) | TTL only |
| Per-source TTL | One TTL per @decorator | Source-name dispatch |
| Stats / dashboard | None | get_stats() with hit-rate |

Most fetchers in TerraScout use `@st.cache_data(ttl=N)` for simplicity.
The advanced cache is reserved for big aggregator dashboards
(`global_dashboard_realtime`, `realtime_dashboard`, `fire_tracker`)
where cross-session disk persistence is valuable.

## Tests

`tests/test_advanced_cache.py` covers (12 tests):
- Cache directory created at init
- TTL-by-source dispatch (5 classes + default)
- MD5 cache key stability with reordered params
- Cache miss triggers fetch function
- TTL validity check (fresh / stale / no_ts / empty)
- `_get_cache_size()` returns numeric
- `clear(source)` removes that source's session entry
- `clear()` (no args) removes all `cache_*` session entries
- `get_stats()` structure (hits, misses, hit_rate, size)
- `get_cache_system()` singleton
- Path traversal defence is present in source

Run: `pytest tests/test_advanced_cache.py -v` → 12/12 PASS.

## Tuning

For high-volume installations, adjust the TTL table directly:
```python
ttl_config = {
    "aircraft": 30,        # bumped from 60s if you have lots of users
    "earthquakes": 1800,   # halved for tighter freshness
    ...
}
```

Or migrate the disk backend to JSON-only by editing `_fetch_and_cache`
and `get` in `advanced_cache_system.py` — JSON-serialisable payloads
are the common case.
