# Rate Limiter — Politeness Contracts

**File**: `src/rate_limiter.py` (~250 lines)

## Purpose

Per-API throttling that enforces minimum-interval-between-calls and
caps requests-per-minute. Decorator-based, thread-safe, observable.

This is **NOT** the same thing as the Key Swap Manager:
- `rate_limiter` slows down YOUR calls to be polite to the upstream API
- `key_swap_manager` reacts when the upstream API rate-limits YOU

Both work together: `rate_limiter` prevents getting rate-limited in the
first place, `key_swap_manager` recovers gracefully if you do.

## Configuration table

`API_RATE_LIMITS` (in `rate_limiter.py`) provides per-API limits:

```python
{
    "openmeteo":       {"min_interval": 0.5,   "max_calls_per_minute": 120},
    "overpass":        {"min_interval": 3.0,   "max_calls_per_minute": 20},
    "nominatim":       {"min_interval": 1.0,   "max_calls_per_minute": 60},
    "usgs_earthquake": {"min_interval": 1.0,   "max_calls_per_minute": 60},
    "gbif":            {"min_interval": 1.0,   "max_calls_per_minute": 60},
    "inaturalist":     {"min_interval": 2.0,   "max_calls_per_minute": 30},
    "openaq":          {"min_interval": 2.0,   "max_calls_per_minute": 30},
    "nasa_neo":        {"min_interval": 120.0, "max_calls_per_minute": 1},
    "nasa_apod":       {"min_interval": 120.0, "max_calls_per_minute": 1},
    "nasa_firms":      {"min_interval": 60.0,  "max_calls_per_minute": 1},
    "default":         {"min_interval": 2.0,   "max_calls_per_minute": 30},
}
```

These come from the upstream provider's documented rate-limit policy:

| API | Source of policy |
|---|---|
| Nominatim 1 req/s | Mandatory by [Nominatim ToS](https://operations.osmfoundation.org/policies/nominatim/) |
| Overpass 20/min | [Overpass usage policy](https://operations.osmfoundation.org/policies/overpass/) |
| NASA DEMO_KEY 30/h | [NASA Open APIs](https://api.nasa.gov/) |

Following these is what keeps TerraScout from getting banned.

## Decorator usage

```python
from src.rate_limiter import rate_limiter

@rate_limiter.throttle("openmeteo", min_interval=0.5)
def fetch_weather(lat, lon):
    return requests.get("https://api.open-meteo.com/...").json()

# First call: immediate
# Second call within 0.5s: blocks until 0.5s elapsed
fetch_weather(41.9, 12.5)
fetch_weather(48.8, 2.3)
```

Mechanism:
1. Acquire per-API `Lock` (thread-safe)
2. If `(now - last_call) < min_interval` → `time.sleep(diff)`
3. Update `last_call` timestamp
4. Increment `call_count`
5. Execute the function
6. On exception, increment `<api>_errors` counter and re-raise

The decorator is **drop-in** — it preserves function signature, return
value, and exceptions.

## Programmatic config

For custom APIs not in the predefined table:

```python
from src.rate_limiter import get_rate_limit_config

cfg = get_rate_limit_config("openmeteo")
# → {"min_interval": 0.5, "max_calls_per_minute": 120}

cfg = get_rate_limit_config("my_custom_api")
# → falls back to "default" config
```

Use the config to parameterise your own decorator if you need dynamic
behaviour:

```python
cfg = get_rate_limit_config("openmeteo")

@rate_limiter.throttle("openmeteo", **cfg)
def fetch():
    ...
```

## Stats and dashboard

```python
stats = rate_limiter.get_stats()
# → {
#     "total_calls": 142,
#     "total_errors": 3,
#     "api_breakdown": {
#         "openmeteo": 80, "overpass": 50, "openmeteo_errors": 2, ...
#     },
#     "last_calls": {
#         "openmeteo": 1714498212.34, ...
#     }
# }
```

The `_errors` suffix on a key indicates failure count. Total success rate:
```python
success_rate = (stats["total_calls"] - stats["total_errors"]) / stats["total_calls"] * 100
```

`display_rate_limit_dashboard()` renders a Streamlit dashboard with metric
tiles + a per-API table sorted by call volume.

## Thread safety

Each API has its own `threading.Lock` (lazy-created via
`defaultdict(Lock)`). This means:
- Two concurrent calls to **different APIs** never block each other
- Two concurrent calls to the **same API** serialise through that API's
  Lock, ensuring `min_interval` is enforced even under high concurrency

## Reset

For testing or troubleshooting:

```python
rate_limiter.reset_stats()
```

This clears `_call_counts` and `_last_call` (locks remain).

## Limitations

- The `max_calls_per_minute` field is in the config but **not enforced**
  by the current implementation — only `min_interval` is. Sliding-window
  enforcement would require a `deque` of timestamps per API. The current
  approach (min-interval) is sufficient for almost all upstream policies.
- No exponential backoff on failure — that's the Key Swap Manager's job.
- No persistence across process restarts — counters reset to 0 on boot.
- No remote / distributed coordination — if you run two TerraScout
  processes simultaneously, each enforces its own per-process limit.
  In practice this only matters when a single user opens the app on
  multiple machines.

## Tests

`tests/test_rate_limiter.py` covers (9 tests):
- Global instance exists and is correct type
- Predefined APIs have configs (openmeteo, overpass, nominatim, etc.)
- Nominatim is strict 1 req/s
- NASA APIs are strict (60s+ intervals)
- Unknown APIs fall back to default
- Decorator enforces min_interval (with timing tolerance)
- Decorator records call count
- Decorator records error count separately
- `reset_stats()` clears counters

Run: `pytest tests/test_rate_limiter.py -v` → 9/9 PASS.
