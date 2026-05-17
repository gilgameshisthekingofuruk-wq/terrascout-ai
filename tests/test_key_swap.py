"""
Dedicated key swap manager tests.

Run: python -m pytest tests/test_key_swap.py -v
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest


@pytest.fixture
def fresh_manager():
    from src.key_swap_manager import KeySwapManager

    mgr = KeySwapManager()
    # Add 3 fake keys for a fake provider
    for k in ["sk-aaa-1234567890", "sk-bbb-2345678901", "sk-ccc-3456789012"]:
        mgr._add("fakeprov", k)
    return mgr


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_pool_size(fresh_manager):
    assert len(fresh_manager._pools["fakeprov"]) == 3


def test_acquire_returns_key(fresh_manager):
    k = fresh_manager.acquire("fakeprov")
    assert k is not None
    assert k.startswith("sk-")


def test_acquire_round_robin(fresh_manager):
    """Repeated acquire rotates through the pool."""
    seen = set()
    for _ in range(6):
        k = fresh_manager.acquire("fakeprov")
        seen.add(k)
    assert len(seen) == 3, f"Expected 3 distinct keys, got {len(seen)}"


def test_unknown_provider_returns_none(fresh_manager):
    assert fresh_manager.acquire("nonexistent") is None


def test_report_failure_sets_cooldown(fresh_manager):
    k = fresh_manager.acquire("fakeprov")
    fresh_manager.report_failure("fakeprov", k, kind="rate_limit")
    ks = fresh_manager._index["fakeprov"][k]
    assert ks.cooldown_until > time.time()
    assert ks.failure_count == 1
    assert ks.consecutive_failures == 1


def test_report_success_resets_state(fresh_manager):
    k = fresh_manager.acquire("fakeprov")
    fresh_manager.report_failure("fakeprov", k, kind="rate_limit")
    fresh_manager.report_success("fakeprov", k)
    ks = fresh_manager._index["fakeprov"][k]
    assert ks.cooldown_until == 0
    assert ks.consecutive_failures == 0
    assert ks.healthy is True
    assert ks.success_count == 1


def test_cooldown_kinds(fresh_manager):
    """Different failure kinds → different cooldown durations."""
    from src.key_swap_manager import KeySwapManager

    mgr = KeySwapManager.COOLDOWN_KIND
    assert mgr["rate_limit"] == 60
    assert mgr["quota"] == 3600
    assert mgr["auth"] == 86400
    assert mgr["timeout"] < mgr["rate_limit"]


def test_exponential_backoff(fresh_manager):
    """Repeated failures multiply cooldown."""
    k = fresh_manager.acquire("fakeprov")
    ks = fresh_manager._index["fakeprov"][k]
    base = 60  # rate_limit base

    fresh_manager.report_failure("fakeprov", k, kind="rate_limit")
    cd1 = ks.cooldown_until - time.time()
    assert abs(cd1 - base) < 2  # ~60s

    fresh_manager.report_failure("fakeprov", k, kind="rate_limit")
    cd2 = ks.cooldown_until - time.time()
    assert abs(cd2 - base * 2) < 2  # ~120s

    fresh_manager.report_failure("fakeprov", k, kind="rate_limit")
    cd3 = ks.cooldown_until - time.time()
    assert abs(cd3 - base * 4) < 2  # ~240s


def test_unhealthy_after_max_consecutive(fresh_manager):
    """After MAX_CONSECUTIVE failures the key is marked unhealthy."""
    k = fresh_manager.acquire("fakeprov")
    ks = fresh_manager._index["fakeprov"][k]
    for _ in range(3):
        fresh_manager.report_failure("fakeprov", k, kind="rate_limit")
    assert ks.healthy is False


def test_acquire_skips_cooling_keys(fresh_manager):
    """acquire() returns a healthy key even if some are cooling."""
    k1 = fresh_manager.acquire("fakeprov")
    fresh_manager.report_failure("fakeprov", k1, kind="rate_limit")
    # Try several acquires — none should return k1 while it's cooling
    for _ in range(10):
        k = fresh_manager.acquire("fakeprov")
        if k == k1:
            # Only allowed if all keys are cooling (not the case yet)
            ks1 = fresh_manager._index["fakeprov"][k1]
            other_keys = [
                fresh_manager._index["fakeprov"][kk]
                for kk in fresh_manager._index["fakeprov"]
                if kk != k1
            ]
            all_cooling = all(o.cooldown_until > time.time() for o in other_keys)
            assert all_cooling
            break


def test_masking(fresh_manager):
    """Keys are masked when displayed."""
    k = "sk-aaa-1234567890"
    ks = fresh_manager._index["fakeprov"][k]
    # Mask should preserve start + end, hide middle
    assert ks.masked != k
    assert "…" in ks.masked
    assert ks.masked[:6] == "sk-aaa"


def test_classify_exception_heuristic():
    """_classify_exception correctly classifies common errors."""
    from src.key_swap_manager import KeySwapManager

    fn = KeySwapManager._classify_exception
    assert fn(Exception("Rate limit exceeded")) == "rate_limit"
    assert fn(Exception("Quota exceeded for project")) == "quota"
    assert fn(Exception("401 Unauthorized")) == "auth"
    assert fn(Exception("Connection refused")) == "network"
    assert fn(Exception("Some random error")) == "other"


def test_with_retry_success(fresh_manager):
    """with_retry returns first successful call."""
    calls = []

    def fn(key):
        calls.append(key)
        return f"result-{len(calls)}"

    out = fresh_manager.with_retry("fakeprov", fn, max_attempts=3)
    assert out == "result-1"
    assert len(calls) == 1


def test_with_retry_rotates_on_failure(fresh_manager):
    """with_retry rotates keys on failure."""
    calls = []

    def fn(key):
        calls.append(key)
        if len(calls) < 2:
            raise Exception("rate limit")
        return "ok"

    out = fresh_manager.with_retry("fakeprov", fn, max_attempts=3)
    assert out == "ok"
    assert len(calls) == 2
    # Two different keys used
    assert calls[0] != calls[1]


def test_with_retry_raises_after_max(fresh_manager):
    """with_retry raises after exhausting attempts."""

    def fn(key):
        raise Exception("rate limit")

    with pytest.raises(RuntimeError, match="All 3 attempts failed"):
        fresh_manager.with_retry("fakeprov", fn, max_attempts=3)


def test_stats_structure(fresh_manager):
    s = fresh_manager.stats()
    assert "providers" in s
    assert "totals" in s
    assert "details" in s
    assert "snapshot_ts" in s
    assert s["totals"]["fakeprov"] == 3


def test_singleton_get_key_manager():
    """get_key_manager() returns a singleton."""
    from src.key_swap_manager import get_key_manager

    a = get_key_manager()
    b = get_key_manager()
    assert a is b


def test_no_duplicate_keys(fresh_manager):
    """Adding the same key twice has no effect."""
    initial = len(fresh_manager._pools["fakeprov"])
    fresh_manager._add("fakeprov", "sk-aaa-1234567890")  # already in pool
    assert len(fresh_manager._pools["fakeprov"]) == initial
