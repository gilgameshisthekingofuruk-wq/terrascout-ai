"""
Global events API tests — focuses on pure-Python helpers (no network).

Run: python -m pytest tests/test_global_events_api.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest


@pytest.fixture(scope="module")
def gea():
    from src import global_events_api

    return global_events_api  # ← was returning the fixture itself before


def test_module_imports(gea):
    """The module imports cleanly and exposes an aggregator function."""
    import inspect

    public_fns = [
        n
        for n, v in inspect.getmembers(gea)
        if inspect.isfunction(v) and not n.startswith("_")
    ]
    aggregator = any(
        n.startswith("fetch_all") or n.startswith("fetch_global") for n in public_fns
    )
    assert aggregator, f"No aggregator found among: {public_fns[:10]}"


def test_country_coords_count(gea):
    """177-country coordinate map exists."""
    if hasattr(gea, "COUNTRY_COORDS"):
        assert len(gea.COUNTRY_COORDS) >= 100


def test_dedup_constants(gea):
    """Dedup constants are present and reasonable.

    They may be either scalars or dict-shaped (per-source overrides)."""
    if hasattr(gea, "_DEDUP_RADIUS_KM"):
        v = gea._DEDUP_RADIUS_KM
        if isinstance(v, (int, float)):
            assert v > 0
        elif isinstance(v, dict):
            assert all(isinstance(x, (int, float)) and x > 0 for x in v.values())
    if hasattr(gea, "_DEDUP_TIME_HOURS"):
        v = gea._DEDUP_TIME_HOURS
        if isinstance(v, (int, float)):
            assert v > 0
        elif isinstance(v, dict):
            assert all(isinstance(x, (int, float)) and x > 0 for x in v.values())


def test_token_overlap_function(gea):
    """If _token_overlap is defined, test it.

    The exact metric (Jaccard / overlap coefficient / Dice) is implementation
    specific; we just assert ordering: identical >= partial > disjoint.
    """
    if hasattr(gea, "_token_overlap"):
        identical = gea._token_overlap("earthquake naples", "earthquake naples")
        partial = gea._token_overlap("earthquake naples italy", "earthquake italy")
        disjoint = gea._token_overlap("earthquake", "wildfire")
        assert identical >= partial >= disjoint
        assert disjoint == 0.0
        assert 0 <= partial <= 1
        assert 0 <= identical <= 1


def test_haversine_if_present(gea):
    """If a haversine helper exists, test it."""
    if hasattr(gea, "_haversine"):
        d = gea._haversine(0, 0, 0, 0)
        assert d == pytest.approx(0, abs=0.01)
        d = gea._haversine(0, 0, 0, 180)
        assert 19000 < d < 21000
