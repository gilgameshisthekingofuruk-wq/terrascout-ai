"""
Dedicated rate_limiter tests.

Run: python -m pytest tests/test_rate_limiter.py -v
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest


@pytest.fixture(scope="module")
def rl_module():
    from src import rate_limiter

    return rate_limiter


def test_global_instance_exists(rl_module):
    assert isinstance(rl_module.rate_limiter, rl_module.RateLimiter)


def test_known_apis_have_rate_limits(rl_module):
    """All commonly-used APIs have rate-limit configs."""
    expected = {
        "openmeteo",
        "overpass",
        "nominatim",
        "usgs_earthquake",
        "gbif",
        "inaturalist",
        "openaq",
        "nasa_neo",
        "default",
    }
    actual = set(rl_module.API_RATE_LIMITS.keys())
    assert expected.issubset(actual), f"Missing: {expected - actual}"


def test_nominatim_strict_1rps(rl_module):
    """Nominatim is mandatory 1 req/s by ToS."""
    cfg = rl_module.get_rate_limit_config("nominatim")
    assert cfg["min_interval"] >= 1.0


def test_nasa_demo_key_strict(rl_module):
    """NASA APIs throttled at 1/min for DEMO_KEY tier."""
    for api in ["nasa_neo", "nasa_apod", "nasa_firms"]:
        cfg = rl_module.get_rate_limit_config(api)
        assert cfg["min_interval"] >= 60.0


def test_unknown_api_falls_back_to_default(rl_module):
    cfg = rl_module.get_rate_limit_config("nonexistent_api_xyz")
    default = rl_module.API_RATE_LIMITS["default"]
    assert cfg == default


def test_throttle_decorator_enforces_min_interval(rl_module):
    """Two consecutive calls are spaced by at least min_interval."""
    rl = rl_module.RateLimiter()

    @rl.throttle("test_throttle_api", min_interval=0.2)
    def fn():
        return time.perf_counter()

    t1 = fn()
    t2 = fn()
    assert (t2 - t1) >= 0.18  # tolerance for sleep precision


def test_throttle_records_call_count(rl_module):
    rl = rl_module.RateLimiter()

    @rl.throttle("count_api", min_interval=0)
    def fn():
        return 1

    for _ in range(5):
        fn()

    stats = rl.get_stats()
    assert stats["api_breakdown"]["count_api"] == 5


def test_throttle_records_errors(rl_module):
    rl = rl_module.RateLimiter()

    @rl.throttle("fail_api", min_interval=0)
    def fn():
        raise RuntimeError("boom")

    for _ in range(3):
        try:
            fn()
        except RuntimeError:
            pass

    stats = rl.get_stats()
    assert stats["api_breakdown"].get("fail_api_errors") == 3


def test_reset_stats_clears(rl_module):
    rl = rl_module.RateLimiter()

    @rl.throttle("reset_api", min_interval=0)
    def fn():
        return None

    fn()
    assert rl.get_stats()["total_calls"] >= 1
    rl.reset_stats()
    assert rl.get_stats()["total_calls"] == 0
