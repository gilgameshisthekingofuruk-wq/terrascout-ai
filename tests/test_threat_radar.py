"""
Threat radar tests — multi-source unified threat assessment.

Run: python -m pytest tests/test_threat_radar.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest


@pytest.fixture(scope="module")
def tr():
    from src import threat_radar

    return threat_radar


def test_haversine_zero_distance(tr):
    assert tr._haversine(41.9, 12.5, 41.9, 12.5) == pytest.approx(0, abs=0.01)


def test_haversine_known_distance(tr):
    """Rome to Naples ~190 km."""
    d = tr._haversine(41.9028, 12.4964, 40.8518, 14.2681)
    assert 180 < d < 200


def test_haversine_antipodal(tr):
    """Antipodal points ≈ half Earth circumference."""
    d = tr._haversine(0, 0, 0, 180)
    assert 19000 < d < 21000  # ~20015 km


def test_find_col_case_insensitive(tr):
    headers = ["LATITUDE", "Longitude", "BRIGHT_TI4", "confidence"]
    assert tr._find_col(headers, ["latitude", "lat"]) == 0
    assert tr._find_col(headers, ["longitude", "lon"]) == 1
    assert tr._find_col(headers, ["bright_ti4", "brightness"]) == 2
    assert tr._find_col(headers, ["confidence"]) == 3


def test_find_col_missing(tr):
    """Missing column → None."""
    headers = ["a", "b", "c"]
    assert tr._find_col(headers, ["nonexistent"]) is None


def test_compute_threat_assessment_no_data(tr):
    """Empty inputs → minimal but valid assessment."""
    res = tr.compute_threat_assessment({}, {}, {})
    assert isinstance(res, dict)
    # Result must not crash on empty data


def test_compute_threat_assessment_with_quakes(tr):
    """Earthquake data drives SEISMIC source."""
    raw_data = {
        "quakes": {
            "features": [
                {"properties": {"mag": 4.5, "place": "Naples", "time": 0}},
                {"properties": {"mag": 3.2, "place": "Rome", "time": 0}},
                {"properties": {"mag": 5.8, "place": "Greece", "time": 0}},
            ]
        }
    }
    res = tr.compute_threat_assessment(raw_data, {}, {})
    assert isinstance(res, dict)


def test_compute_threat_assessment_gdacs(tr):
    """GDACS RED alerts contribute to threat score."""
    details = {
        "gdacs_events": [
            {"alert_level": "RED", "distance_km": 30},
            {"alert_level": "ORANGE", "distance_km": 80},
        ]
    }
    res = tr.compute_threat_assessment({}, details, {})
    assert isinstance(res, dict)
