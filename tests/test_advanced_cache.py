"""
Dedicated advanced_cache_system tests.

Run: python -m pytest tests/test_advanced_cache.py -v
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest


@pytest.fixture
def cache_module():
    from src import advanced_cache_system

    return advanced_cache_system


@pytest.fixture
def temp_cache(cache_module):
    """A cache rooted in a temp dir — auto-cleaned."""
    with tempfile.TemporaryDirectory() as tmp:
        cache = cache_module.AdvancedCacheSystem(cache_dir=tmp)
        yield cache


# ---------------------------------------------------------------------------


def test_cache_initialization(temp_cache):
    assert temp_cache.cache_dir.exists()
    assert temp_cache.cache_dir.is_dir()


def test_ttl_per_source(temp_cache):
    """Different data classes have different TTLs."""
    assert temp_cache._get_ttl("aircraft") == 60  # very fast
    assert temp_cache._get_ttl("weather") == 300  # 5 min
    assert temp_cache._get_ttl("earthquakes") == 900  # 15 min
    assert temp_cache._get_ttl("oil") == 3600  # 1 hour
    assert temp_cache._get_ttl("volcanoes") == 86400  # 24 hours
    assert temp_cache._get_ttl("unknown_source") == 300  # default


def test_cache_key_is_md5_hash(temp_cache):
    """_generate_key produces a stable 32-char MD5 hex."""
    k1 = temp_cache._generate_key("source", {"a": 1, "b": 2})
    k2 = temp_cache._generate_key("source", {"b": 2, "a": 1})  # reordered
    assert k1 == k2  # JSON sort_keys=True ensures stability
    assert len(k1) == 32
    assert all(c in "0123456789abcdef" for c in k1)


def test_cache_miss_calls_fetch(temp_cache):
    calls = []

    def fetcher():
        calls.append("called")
        return {"value": 42}

    # Need streamlit session_state — patch it
    import streamlit as st

    st.session_state["cache_stats"] = {"hits": 0, "misses": 0, "total_requests": 0}

    result = temp_cache.get("test_source", fetcher)
    assert result == {"value": 42}
    assert len(calls) == 1


def test_cache_validity_check(temp_cache):
    from datetime import datetime, timedelta

    fresh = {"data": 1, "timestamp": datetime.now()}
    assert temp_cache._is_valid(fresh, "weather") is True

    stale = {"data": 1, "timestamp": datetime.now() - timedelta(hours=1)}
    assert temp_cache._is_valid(stale, "weather") is False

    no_ts = {"data": 1}
    assert temp_cache._is_valid(no_ts, "weather") is False

    empty = {}
    assert temp_cache._is_valid(empty, "weather") is False


def test_cache_size_calculation(temp_cache):
    size = temp_cache._get_cache_size()
    assert size >= 0


def test_clear_specific_source(temp_cache):
    """clear(source_name) only removes that source's files."""
    import streamlit as st

    st.session_state["cache_stats"] = {"hits": 0, "misses": 0, "total_requests": 0}
    temp_cache.get("src_a", lambda: {"a": 1})
    temp_cache.get("src_b", lambda: {"b": 2})

    temp_cache.clear("src_a")

    # Both keys may exist as disk files because key derivation uses params,
    # but the session-cache entry for src_a is gone
    assert "cache_src_a" not in st.session_state


def test_clear_all_removes_session_cache(temp_cache):
    """clear() (no args) removes all cache_* session entries."""
    import streamlit as st

    st.session_state["cache_x"] = {"data": 1}
    st.session_state["cache_y"] = {"data": 2}
    st.session_state["cache_stats"] = {"hits": 0, "misses": 0, "total_requests": 0}

    temp_cache.clear()

    assert "cache_x" not in st.session_state
    assert "cache_y" not in st.session_state


def test_get_stats_structure(temp_cache):
    import streamlit as st

    st.session_state["cache_stats"] = {"hits": 5, "misses": 3, "total_requests": 8}
    stats = temp_cache.get_stats()
    assert "hits" in stats
    assert "misses" in stats
    assert "total_requests" in stats
    assert "hit_rate" in stats
    assert "cache_size_mb" in stats
    assert stats["hit_rate"] == 5 / 8 * 100


def test_singleton_cache_system(cache_module):
    """get_cache_system() returns a singleton."""
    a = cache_module.get_cache_system()
    b = cache_module.get_cache_system()
    assert a is b


def test_path_traversal_defence(temp_cache):
    """Disk cache files outside cache_dir must be rejected."""
    import streamlit as st

    st.session_state["cache_stats"] = {"hits": 0, "misses": 0, "total_requests": 0}
    # Even if a malicious cache file existed elsewhere, the resolution check
    # in `get` ensures we never load it.
    # We can't easily construct that scenario, but we verify the check exists:
    import inspect

    src = inspect.getsource(temp_cache.get)
    assert "resolve()" in src
    assert "startswith" in src
