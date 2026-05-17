"""
Hub-interface contract tests (Agent B11 — 15-test suite).

Locks down the public contracts of the 5 shared hub modules that every
TerraScout AI tab depends on. Each contract is asserted with mocked I/O,
so the suite stays hermetic — no live HTTP, no real Streamlit runtime.

Modules covered:
    1. src.overpass_client.query_overpass        (3 tests)
    2. src.deep_zone_analysis.ANALYSIS_PRESETS
       + src.deep_zone_analysis.haversine_distance (3 tests)
    3. src._safe_row.safe_iterrows                (3 tests)
    4. src.data_hub.get_hub_data                  (3 tests)
    5. src.location_context.get_location          (3 tests)

Run: python -m pytest tests/test_hub_contracts.py -v
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from unittest.mock import patch, MagicMock

import pandas as pd
import pytest

# Ensure project root on sys.path before src.* imports
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ===========================================================================
# 1. overpass_client.query_overpass — 3 contract tests
# ===========================================================================


def test_overpass_success_returns_dict_with_elements():
    """First server returns 200 + JSON → caller receives a dict
    containing the parsed `elements` list (the universal Overpass shape)."""
    from src import overpass_client

    fake = MagicMock()
    fake.status_code = 200
    fake.json.return_value = {"elements": [{"type": "node", "id": 1}]}
    fake.raise_for_status = MagicMock()

    with patch("requests.post", return_value=fake):
        result = overpass_client.query_overpass("[out:json];node(1);out;")

    assert isinstance(result, dict), "contract: query_overpass returns a dict"
    assert "elements" in result, "contract: success payload must contain 'elements'"
    assert isinstance(result["elements"], list)
    assert result["elements"][0]["id"] == 1


def test_overpass_total_failure_returns_error_dict():
    """When every fallback server fails, the contract is a dict containing
    an `_error` key — never None, never a raised exception."""
    import requests

    from src import overpass_client

    with patch(
        "requests.post",
        side_effect=requests.exceptions.ConnectionError("network down"),
    ):
        result = overpass_client.query_overpass("test")

    assert isinstance(result, dict), "contract: even on failure, result is a dict"
    assert "_error" in result, "contract: failure payload must include '_error'"
    assert isinstance(result["_error"], str) and result["_error"]


def test_overpass_query_is_stripped_and_posted_correctly():
    """Whitespace must be stripped from the query, the body must be
    `data={'data': stripped}`, and POST (not GET) must be used."""
    from src import overpass_client

    fake = MagicMock()
    fake.status_code = 200
    fake.json.return_value = {"elements": []}
    fake.raise_for_status = MagicMock()

    raw_query = "   \n  [out:json];node(1);out;  \n  "
    expected = raw_query.strip()

    with patch("requests.post", return_value=fake) as posted:
        overpass_client.query_overpass(raw_query)

    assert posted.called, "contract: must use HTTP POST"
    args, kwargs = posted.call_args
    # First positional arg is the URL (one of the OVERPASS_SERVERS)
    assert args[0] in overpass_client.OVERPASS_SERVERS
    assert kwargs.get("data") == {"data": expected}, (
        "contract: body must be {'data': stripped_query}"
    )
    # User-Agent header propagated
    assert kwargs.get("headers", {}).get("User-Agent", "").startswith("TerraScout")


# ===========================================================================
# 2. deep_zone_analysis.ANALYSIS_PRESETS + haversine_distance — 3 tests
# ===========================================================================


def test_analysis_presets_shape_and_required_entries():
    """ANALYSIS_PRESETS must be a dict; 'Custom' key must exist and map to
    None; all other entries must be {'lat': float, 'lon': float} with
    coordinates inside valid Earth ranges."""
    from src.deep_zone_analysis import ANALYSIS_PRESETS

    assert isinstance(ANALYSIS_PRESETS, dict)
    assert "Custom" in ANALYSIS_PRESETS
    assert ANALYSIS_PRESETS["Custom"] is None, (
        "contract: 'Custom' preset must be None (sentinel)"
    )

    # At least a handful of known anchor presets are still wired up
    for must_exist in ("Rome, Italy", "Tokyo, Japan", "Yellowstone, Wyoming"):
        assert must_exist in ANALYSIS_PRESETS, (
            f"contract: preset '{must_exist}' must remain registered"
        )

    for name, p in ANALYSIS_PRESETS.items():
        if p is None:
            continue
        assert isinstance(p, dict), f"{name}: preset must be a dict"
        assert "lat" in p and "lon" in p, f"{name}: must have lat/lon keys"
        assert -90.0 <= p["lat"] <= 90.0, f"{name}: lat out of range"
        assert -180.0 <= p["lon"] <= 180.0, f"{name}: lon out of range"


def test_haversine_distance_zero_for_identical_points():
    """Same point → 0 km (within float tolerance). Foundational sanity check."""
    from src.deep_zone_analysis import haversine_distance

    d = haversine_distance(41.90, 12.50, 41.90, 12.50)
    assert isinstance(d, float)
    assert d == pytest.approx(0.0, abs=1e-9)


def test_haversine_distance_matches_known_great_circle():
    """Rome (41.9028, 12.4964) → Tokyo (35.6762, 139.6503) is ~9,856 km.
    Allow ±50 km tolerance (Earth's radius approximation)."""
    from src.deep_zone_analysis import haversine_distance

    d = haversine_distance(41.9028, 12.4964, 35.6762, 139.6503)
    assert d == pytest.approx(9856.0, abs=50.0), (
        f"contract: Rome→Tokyo great-circle ≈ 9856 km, got {d:.1f}"
    )

    # Sanity: symmetry — distance(A,B) == distance(B,A)
    d_rev = haversine_distance(35.6762, 139.6503, 41.9028, 12.4964)
    assert math.isclose(d, d_rev, rel_tol=1e-9)


# ===========================================================================
# 3. _safe_row.safe_iterrows — 3 contract tests
# ===========================================================================


def test_safe_iterrows_yields_index_safe_row_pairs():
    """Yields (index, _SafeRow) pairs identical in count to df rows."""
    from src._safe_row import safe_iterrows, _SafeRow

    df = pd.DataFrame(
        {"latitude": [41.9, 35.7], "name": ["Rome", "Tokyo"]}
    )
    pairs = list(safe_iterrows(df))
    assert len(pairs) == 2

    for idx, row in pairs:
        assert isinstance(idx, (int, type(df.index[0])))
        assert isinstance(row, _SafeRow)

    # Existing column lookup still works exactly like Series.__getitem__
    assert pairs[0][1]["latitude"] == 41.9
    assert pairs[1][1]["name"] == "Tokyo"


def test_safe_iterrows_returns_default_for_missing_columns():
    """Missing columns must NOT raise KeyError. Numeric-looking keys
    (lat/lon/elev/depth/score…) → 0.0; everything else → ''."""
    from src._safe_row import safe_iterrows

    df = pd.DataFrame({"name": ["Rome"]})  # latitude/longitude absent
    _, row = next(iter(safe_iterrows(df)))

    # Numeric keys default to 0.0 (per _SafeRow heuristic table)
    assert row["latitude"] == 0.0
    assert row["longitude"] == 0.0
    assert row["elevation"] == 0.0
    assert row["depth"] == 0.0
    assert row["magnitude"] == 0.0
    # Non-numeric keys default to empty string
    assert row["place"] == ""
    assert row["category"] == ""


def test_safe_iterrows_handles_empty_and_none_dataframes():
    """Empty df or None → yields nothing (no exception)."""
    from src._safe_row import safe_iterrows

    assert list(safe_iterrows(pd.DataFrame())) == []
    assert list(safe_iterrows(None)) == []  # type: ignore[arg-type]

    # And the .get() proxy method falls back without raising
    df = pd.DataFrame({"a": [1]})
    _, row = next(iter(safe_iterrows(df)))
    assert row.get("a") == 1
    assert row.get("missing", "fallback") == "fallback"


# ===========================================================================
# 4. data_hub.get_hub_data — 3 contract tests
# ===========================================================================


@pytest.fixture
def _clean_session_state():
    """Reset st.session_state between hub tests so the cache key
    `ts_data_hub` does not leak across cases."""
    import streamlit as st

    st.session_state.pop("ts_data_hub", None)
    yield
    st.session_state.pop("ts_data_hub", None)


def _patch_hub_side_effects(stack, *, include_collect=True):
    """Patch every external collector inside data_hub via the supplied
    `ExitStack`, leaving `collect_all_intelligence` optional so the caller
    can install its own mock and inspect call_count.

    Returns the resolved `collect_all_intelligence` MagicMock when it's
    installed (else None)."""
    if include_collect:
        collect_mock = stack.enter_context(
            patch(
                "src.data_hub.collect_all_intelligence",
                return_value={"weather": {}, "soil": {}},
            )
        )
    else:
        collect_mock = None

    stack.enter_context(
        patch(
            "src.data_hub.fetch_all_enhanced_sources",
            return_value={"gdacs": [], "population": {}, "openaq": []},
        )
    )
    stack.enter_context(
        patch("src.data_hub.fetch_complete_geopolitical_profile", return_value={})
    )
    stack.enter_context(
        patch("src.data_hub.fetch_complete_satellite_profile", return_value={})
    )
    stack.enter_context(
        patch(
            "src.data_hub.fetch_all_next_gen_sources",
            return_value={
                "nasa_power": {}, "noaa_alerts": [], "firms_fires": {},
                "who_health": {}, "hdi": {},
            },
        )
    )
    stack.enter_context(
        patch(
            "src.data_hub.fetch_all_advanced_sources",
            return_value={
                "marine": {}, "flood": {}, "streamflow": {},
                "reliefweb": {}, "geonames": {},
            },
        )
    )
    stack.enter_context(
        patch(
            "src.data_hub.fetch_all_apex_sources",
            return_value={
                "climate_projections": {}, "volcanoes": {},
                "climate_normals": {}, "soil_moisture": {}, "uv_pollen": {},
            },
        )
    )
    stack.enter_context(
        patch(
            "src.data_hub.compute_domain_scores",
            return_value=({"climate": 0.7}, {"climate": {"detail": "ok"}}),
        )
    )
    stack.enter_context(
        patch(
            "src.data_hub.compute_cross_correlations",
            return_value=[{"insight": "test"}],
        )
    )
    stack.enter_context(
        patch(
            "src.data_hub.generate_swot",
            return_value={"S": [], "W": [], "O": [], "T": []},
        )
    )
    stack.enter_context(
        patch("src.data_hub.generate_recommendations", return_value=["rec1"])
    )
    stack.enter_context(
        patch("src.data_hub._compute_overall_score", return_value=0.75)
    )
    stack.enter_context(
        patch(
            "src.data_hub._classify_score",
            return_value=("Excellent", "#10b981"),
        )
    )
    stack.enter_context(
        patch("src.data_hub.compute_data_confidence", return_value=0.85)
    )
    return collect_mock


def test_get_hub_data_returns_full_contract_dict(_clean_session_state):
    """Contract: returns dict containing all 11 documented keys
    (raw_data, scores, details, insights, swot, recommendations,
    overall_score, overall_label, overall_color, lat, lon)."""
    from contextlib import ExitStack
    from src import data_hub

    with ExitStack() as stack:
        _patch_hub_side_effects(stack)
        hub = data_hub.get_hub_data(41.9, 12.5)

    expected_keys = {
        "raw_data", "scores", "details", "insights", "swot",
        "recommendations", "overall_score", "overall_label",
        "overall_color", "lat", "lon",
    }
    assert isinstance(hub, dict)
    missing = expected_keys - set(hub.keys())
    assert not missing, f"contract: hub missing keys {missing}"
    assert hub["lat"] == 41.9 and hub["lon"] == 12.5
    assert hub["overall_score"] == 0.75
    assert hub["overall_label"] == "Excellent"


def test_get_hub_data_caches_and_reuses_for_same_coords(_clean_session_state):
    """Second call with same (lat, lon) within TTL must hit the session
    cache and avoid re-running collect_all_intelligence."""
    from contextlib import ExitStack
    from src import data_hub

    with ExitStack() as stack:
        collect_mock = _patch_hub_side_effects(stack)

        first = data_hub.get_hub_data(10.0, 20.0)
        second = data_hub.get_hub_data(10.0, 20.0)

    assert first is second, "contract: cache hit returns the same dict object"
    assert collect_mock.call_count == 1, (
        "contract: collect_all_intelligence must run once per (lat, lon)"
    )


def test_get_hub_data_invalidates_on_different_coords(_clean_session_state):
    """Different (lat, lon) → cache miss → collector re-runs."""
    from contextlib import ExitStack
    from src import data_hub

    with ExitStack() as stack:
        collect_mock = _patch_hub_side_effects(stack)

        data_hub.get_hub_data(10.0, 20.0)
        data_hub.get_hub_data(50.0, -100.0)  # very different coords

    assert collect_mock.call_count == 2, (
        "contract: coordinate change must invalidate the hub cache"
    )


# ===========================================================================
# 5. location_context.get_location — 3 contract tests
# ===========================================================================


@pytest.fixture
def _clean_location_state():
    """Reset st.session_state['ts_location'] between location tests."""
    import streamlit as st

    st.session_state.pop("ts_location", None)
    st.session_state.pop("ts_data_hub", None)
    yield
    st.session_state.pop("ts_location", None)
    st.session_state.pop("ts_data_hub", None)


def test_get_location_returns_none_when_unset(_clean_location_state):
    """Fresh session → get_location() must return None (not {} or KeyError)."""
    from src import location_context

    assert location_context.get_location() is None
    assert location_context.has_location() is False


def test_get_location_returns_full_dict_after_set(_clean_location_state):
    """After set_location, get_location must return a dict with the
    documented contract keys: lat, lon, display_name, address, source."""
    from src import location_context

    fake_geo = {
        "display_name": "Roma, Lazio, Italia",
        "address": {"city": "Roma", "country": "Italia"},
    }

    with patch(
        "src.location_context.reverse_geocode", return_value=fake_geo
    ), patch(
        "src.location_context.invalidate_data_hub"
    ) as invalidator:
        location_context.set_location(41.9028, 12.4964, source="manual")
        loc = location_context.get_location()

    assert isinstance(loc, dict)
    for key in ("lat", "lon", "display_name", "address", "source"):
        assert key in loc, f"contract: location dict must contain '{key}'"
    assert loc["lat"] == pytest.approx(41.9028)
    assert loc["lon"] == pytest.approx(12.4964)
    assert loc["display_name"] == "Roma, Lazio, Italia"
    assert loc["address"]["city"] == "Roma"
    assert loc["source"] == "manual"
    # set_location must have invalidated the hub cache
    assert invalidator.called, (
        "contract: set_location must invalidate the data hub cache"
    )


def test_get_short_name_prefers_city_country(_clean_location_state):
    """get_short_name() must prefer 'city, country' when both are present
    in the address dict — this is the contract every header banner uses."""
    from src import location_context

    fake_geo = {
        "display_name": "Tokyo, Kanto, Japan",
        "address": {"city": "Tokyo", "country": "Japan"},
    }

    with patch(
        "src.location_context.reverse_geocode", return_value=fake_geo
    ), patch("src.location_context.invalidate_data_hub"):
        location_context.set_location(35.6762, 139.6503, source="search")

    assert location_context.has_location() is True
    assert location_context.get_short_name() == "Tokyo, Japan"
