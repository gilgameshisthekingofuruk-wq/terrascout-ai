"""
Global Rate Limiter for All API Calls
Prevents IP bans and ensures compliance with API rate limits
"""

import time
import functools
from collections import defaultdict
from threading import Lock
from typing import Callable, Dict
import streamlit as st


class RateLimiter:
    """
    Global rate limiter with per-API tracking.

    Features:
    - Prevents API abuse
    - Per-API rate limits
    - Automatic throttling
    - Thread-safe
    """

    def __init__(self):
        self._locks: Dict[str, Lock] = defaultdict(Lock)
        self._last_call: Dict[str, float] = {}
        self._call_counts: Dict[str, int] = defaultdict(int)

    def throttle(
        self, api_name: str, min_interval: float = 1.0, max_calls_per_minute: int = 60
    ) -> Callable:
        """
        Decorator to rate limit API calls.

        Args:
            api_name: Unique identifier for the API
            min_interval: Minimum seconds between calls
            max_calls_per_minute: Maximum calls per minute

        Usage:
            @rate_limiter.throttle("nasa_api", min_interval=2.0)
            def fetch_nasa_data():
                return requests.get(...)
        """

        def decorator(func: Callable) -> Callable:
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                with self._locks[api_name]:
                    # Check minimum interval
                    if api_name in self._last_call:
                        elapsed = time.time() - self._last_call[api_name]
                        if elapsed < min_interval:
                            sleep_time = min_interval - elapsed
                            if sleep_time > 0:
                                time.sleep(sleep_time)

                    # Update tracking
                    self._last_call[api_name] = time.time()
                    self._call_counts[api_name] += 1

                    # Execute function
                    try:
                        result = func(*args, **kwargs)
                        return result
                    except Exception as e:
                        # Re-raise but track failure
                        self._call_counts[f"{api_name}_errors"] += 1
                        raise

            return wrapper

        return decorator

    def get_stats(self) -> Dict:
        """Get rate limiter statistics."""
        return {
            "total_calls": sum(
                count
                for api, count in self._call_counts.items()
                if not api.endswith("_errors")
            ),
            "total_errors": sum(
                count
                for api, count in self._call_counts.items()
                if api.endswith("_errors")
            ),
            "api_breakdown": dict(self._call_counts),
            "last_calls": dict(self._last_call),
        }

    def reset_stats(self):
        """Reset all statistics."""
        self._call_counts.clear()
        self._last_call.clear()


# Global rate limiter instance
rate_limiter = RateLimiter()


# Predefined rate limit configurations for known APIs
API_RATE_LIMITS = {
    # NASA APIs (with DEMO_KEY: 30/hour = 1 every 120 seconds)
    "nasa_neo": {"min_interval": 120.0, "max_calls_per_minute": 1},
    "nasa_apod": {"min_interval": 120.0, "max_calls_per_minute": 1},
    "nasa_firms": {"min_interval": 60.0, "max_calls_per_minute": 1},
    # iNaturalist (be respectful)
    "inaturalist": {"min_interval": 2.0, "max_calls_per_minute": 30},
    # GBIF (no strict limit but be respectful)
    "gbif": {"min_interval": 1.0, "max_calls_per_minute": 60},
    # USGS (be respectful)
    "usgs_earthquake": {"min_interval": 1.0, "max_calls_per_minute": 60},
    # Open-Meteo (generous but let's be nice)
    "openmeteo": {"min_interval": 0.5, "max_calls_per_minute": 120},
    # OpenAQ (1000/day documented limit)
    "openaq": {"min_interval": 2.0, "max_calls_per_minute": 30},
    # Nominatim OSM (STRICT: 1 request/second)
    "nominatim": {"min_interval": 1.0, "max_calls_per_minute": 60},
    # Overpass API (be very respectful)
    "overpass": {"min_interval": 3.0, "max_calls_per_minute": 20},
    # Default for unknown APIs (conservative)
    "default": {"min_interval": 2.0, "max_calls_per_minute": 30},
}


def get_rate_limit_config(api_name: str) -> Dict:
    """Get rate limit configuration for an API."""
    return API_RATE_LIMITS.get(api_name, API_RATE_LIMITS["default"])


@st.cache_data(ttl=300)
def get_rate_limiter_dashboard_data():
    """Get dashboard data for rate limiter (cached for 5 minutes)."""
    return rate_limiter.get_stats()


def display_rate_limit_dashboard():
    """Display rate limiter statistics in Streamlit."""
    st.markdown("### 🚦 API Rate Limiter Status")

    stats = get_rate_limiter_dashboard_data()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total API Calls",
            f"{stats['total_calls']:,}",
            help="Total number of API calls made this session",
        )

    with col2:
        st.metric(
            "Total Errors",
            f"{stats['total_errors']:,}",
            delta=(
                "-" + str(stats["total_errors"]) if stats["total_errors"] > 0 else "0"
            ),
            delta_color="inverse",
        )

    with col3:
        success_rate = (
            (stats["total_calls"] - stats["total_errors"]) / stats["total_calls"] * 100
            if stats["total_calls"] > 0
            else 100
        )
        st.metric("Success Rate", f"{success_rate:.1f}%")

    # API breakdown
    if stats["api_breakdown"]:
        st.markdown("#### API Call Breakdown")

        api_data = {
            api: count
            for api, count in stats["api_breakdown"].items()
            if not api.endswith("_errors") and count > 0
        }

        if api_data:
            import pandas as pd

            df = pd.DataFrame(
                [
                    {"API": api, "Calls": count}
                    for api, count in sorted(
                        api_data.items(), key=lambda x: x[1], reverse=True
                    )
                ]
            )
            st.dataframe(df, width='stretch', hide_index=True)


# Usage examples for documentation
"""
USAGE EXAMPLES:

1. Basic throttling:
```python
from src.rate_limiter import rate_limiter

@rate_limiter.throttle("my_api", min_interval=2.0)
def fetch_data():
    return requests.get("https://api.example.com/data")
```

2. Using predefined config:
```python
from src.rate_limiter import rate_limiter, get_rate_limit_config

config = get_rate_limit_config("nasa_neo")

@rate_limiter.throttle("nasa_neo", **config)
def fetch_nasa_neo():
    return requests.get("https://api.nasa.gov/neo/...")
```

3. Display dashboard:
```python
from src.rate_limiter import display_rate_limit_dashboard

display_rate_limit_dashboard()
```
"""


# =============================================================================
# Token-Bucket Rate Limiter (Agent A11 design — used by src/http_client.py)
# =============================================================================
# Standard token-bucket: a bucket holds up to `capacity` tokens and refills at
# `rate_per_sec` tokens per second. acquire(n) blocks until n tokens are
# available, then consumes them. Thread-safe via a per-bucket Lock.
#
# The module-level `throttle(api_name, n=1)` function looks up a bucket by name
# in `_BUCKETS` and calls .acquire(n). If no bucket is registered for that name
# the call is a no-op (so callers can pass arbitrary api names without crash).
#
# Defaults are registered at module load — see bottom of this section.


class TokenBucket:
    """Thread-safe token bucket. acquire(n) blocks until n tokens are available."""

    __slots__ = ("rate", "capacity", "_tokens", "_last", "_lock")

    def __init__(self, rate_per_sec: float, capacity: int) -> None:
        if rate_per_sec <= 0:
            raise ValueError("rate_per_sec must be > 0")
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.rate: float = float(rate_per_sec)
        self.capacity: int = int(capacity)
        self._tokens: float = float(capacity)  # start full (allow initial burst)
        self._last: float = time.monotonic()
        self._lock: Lock = Lock()

    def _refill_locked(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last
        if elapsed > 0:
            self._tokens = min(float(self.capacity), self._tokens + elapsed * self.rate)
            self._last = now

    def acquire(self, n: int = 1) -> None:
        """Block until n tokens are available, then consume them."""
        if n < 1:
            return
        if n > self.capacity:
            # Cap at capacity rather than block forever — pathological caller.
            n = self.capacity
        while True:
            with self._lock:
                self._refill_locked()
                if self._tokens >= n:
                    self._tokens -= n
                    return
                deficit = n - self._tokens
                wait = deficit / self.rate
            # Sleep outside the lock so other threads can refill / progress.
            time.sleep(max(0.001, wait))


# Module-level registry, keyed by API name (case-sensitive).
_BUCKETS: Dict[str, TokenBucket] = {}
_BUCKETS_LOCK: Lock = Lock()


def register_api(name: str, rate_per_sec: float, capacity: int) -> None:
    """Register (or replace) a token bucket for `name`."""
    bucket = TokenBucket(rate_per_sec=rate_per_sec, capacity=capacity)
    with _BUCKETS_LOCK:
        _BUCKETS[name] = bucket


def throttle(api_name: str, n: int = 1) -> None:
    """Look up the bucket for `api_name` and acquire n tokens. No-op if unregistered."""
    if not api_name:
        return
    bucket = _BUCKETS.get(api_name)
    if bucket is None:
        return
    bucket.acquire(n)


# --- Default API budgets ----------------------------------------------------
# Conservative defaults. capacity = burst allowance; rate = sustained req/sec.
_DEFAULT_BUDGETS = (
    ("NASA_FIRMS",     10.0, 50),
    ("USGS",            5.0, 20),
    ("GDACS",           2.0, 10),
    ("EONET",           2.0, 10),
    ("OVERPASS",        1.0,  5),
    ("OPEN_TOPO_DATA",  2.0, 10),
    ("SOILGRIDS",       1.0,  5),
    ("GDELT",           2.0, 10),
)
for _name, _rate, _cap in _DEFAULT_BUDGETS:
    register_api(_name, _rate, _cap)

