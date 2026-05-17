"""
Dedicated Stage-1 CV tests.

Run:
    python -m pytest tests/test_stage1_cv.py -v
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cv_module():
    from src import stage1_cv

    return stage1_cv


@pytest.fixture
def natural_image():
    """A noisy natural-looking image with no straight lines."""
    from PIL import Image
    import random

    random.seed(42)
    img = Image.new("RGB", (256, 256), (40, 70, 30))
    pixels = img.load()
    for y in range(256):
        for x in range(256):
            r, g, b = pixels[x, y]
            n = random.randint(-15, 15)
            pixels[x, y] = (
                max(0, min(255, r + n)),
                max(0, min(255, g + n)),
                max(0, min(255, b + n)),
            )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def manmade_image():
    """An image with a rectangle (right angles) and a circle."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (256, 256), (40, 80, 30))
    draw = ImageDraw.Draw(img)
    draw.rectangle([60, 60, 200, 180], outline=(220, 220, 220), width=3)
    draw.ellipse([90, 90, 170, 170], outline=(255, 200, 100), width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def grid_image():
    """An image with a strong perpendicular grid (urban-like)."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (512, 512), (50, 50, 60))
    draw = ImageDraw.Draw(img)
    for x in range(0, 512, 60):
        draw.line([(x, 0), (x, 512)], fill=(220, 220, 220), width=2)
    for y in range(0, 512, 60):
        draw.line([(0, y), (512, y)], fill=(220, 220, 220), width=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_module_imports_cleanly(cv_module):
    """Module exposes the expected public API."""
    expected = {
        "Stage1Result",
        "analyse_tile",
        "analyse_tiles",
        "aggregate",
        "render_stage1_cv_tab",
        "HAS_CV2",
    }
    actual = set(cv_module.__all__)
    assert expected.issubset(actual), f"Missing: {expected - actual}"


def test_has_cv2_flag(cv_module):
    """HAS_CV2 should be True since opencv-python-headless is installed."""
    assert cv_module.HAS_CV2 is True


def test_natural_image_low_score(cv_module, natural_image):
    """Random noise → low anomaly score (NATURAL or MOSTLY_NATURAL)."""
    r = cv_module.analyse_tile(natural_image, tile_id="natural")
    assert r.error is None
    assert r.anomaly_score < 45, f"Expected low score, got {r.anomaly_score}"
    assert r.anomaly_label in ("NATURAL", "MOSTLY_NATURAL", "AMBIGUOUS")


def test_manmade_image_high_score(cv_module, manmade_image):
    """Rectangle + circle → high score."""
    r = cv_module.analyse_tile(manmade_image, tile_id="manmade")
    assert r.error is None
    assert r.anomaly_score >= 50, f"Expected high score, got {r.anomaly_score}"
    assert r.anomaly_label in ("LIKELY_MANMADE", "STRONG_MANMADE")
    assert len(r.lines) >= 4
    assert len(r.circles) >= 1
    assert r.right_angles > 0


def test_grid_image_strong_signal(cv_module, grid_image):
    """Dense grid → at least LIKELY_MANMADE."""
    r = cv_module.analyse_tile(grid_image, tile_id="grid")
    assert r.error is None
    assert r.anomaly_score >= 60
    assert r.anomaly_label in ("LIKELY_MANMADE", "STRONG_MANMADE")
    assert r.right_angles >= 30  # dense grid → many crossings


def test_stage1_result_to_dict(cv_module, manmade_image):
    """Stage1Result.to_dict() returns the documented schema."""
    r = cv_module.analyse_tile(manmade_image, tile_id="t1", lat=41.9, lon=12.5)
    d = r.to_dict()
    expected_keys = {
        "tile_id",
        "lat",
        "lon",
        "size",
        "lines_count",
        "circles_count",
        "right_angles",
        "anomaly_score",
        "anomaly_label",
        "indicators",
        "backend",
        "error",
    }
    assert expected_keys.issubset(set(d.keys()))
    assert d["tile_id"] == "t1"
    assert d["lat"] == 41.9
    assert d["lon"] == 12.5
    assert d["size"] == [256, 256]
    assert isinstance(d["indicators"], list)


def test_filter_outputs_are_png(cv_module, manmade_image):
    """All filter outputs are valid PNG bytes."""
    r = cv_module.analyse_tile(manmade_image, tile_id="t1")
    for field in ["edges_canny_png", "edges_sobel_png", "grayscale_png", "overlay_png"]:
        data = getattr(r, field)
        assert data is not None and len(data) > 0
        assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{field} not a PNG"


def test_batch_processing(cv_module, manmade_image, natural_image):
    """analyse_tiles processes a batch and returns sorted results."""
    tiles = [
        {"bytes": manmade_image, "row": 0, "col": 0, "lat": 1.0, "lon": 1.0},
        {"bytes": natural_image, "row": 0, "col": 1, "lat": 1.0, "lon": 1.1},
        {"bytes": manmade_image, "row": 1, "col": 0, "lat": 1.1, "lon": 1.0},
    ]
    results = cv_module.analyse_tiles(tiles, max_workers=2)
    assert len(results) == 3
    # Stable sort by tile_id
    ids = [r.tile_id for r in results]
    assert ids == sorted(ids)


def test_aggregate_digest(cv_module, manmade_image):
    """aggregate() produces a meaningful digest."""
    tiles = [
        {"bytes": manmade_image, "row": 0, "col": i, "lat": 0, "lon": i}
        for i in range(4)
    ]
    results = cv_module.analyse_tiles(tiles, max_workers=2)
    digest = cv_module.aggregate(results)
    assert digest["tiles"] == 4
    assert digest["avg_anomaly_score"] > 0
    assert digest["backend"] == "opencv"
    assert digest["has_opencv"] is True
    assert "label_counts" in digest
    assert isinstance(digest["top_tiles"], list)


def test_aggregate_empty(cv_module):
    """aggregate() handles empty input."""
    assert cv_module.aggregate([]) == {"tiles": 0}


def test_invalid_image_returns_error(cv_module):
    """Garbage bytes → error in result, no crash."""
    r = cv_module.analyse_tile(b"not an image", tile_id="bad")
    assert r.error is not None
    assert "load failed" in r.error.lower() or "unidentified" in r.error.lower()


def test_pil_image_input(cv_module, manmade_image):
    """analyse_tile accepts a PIL.Image directly."""
    from PIL import Image

    pil = Image.open(io.BytesIO(manmade_image))
    r = cv_module.analyse_tile(pil, tile_id="pil")
    assert r.error is None
    assert r.anomaly_score > 0


def test_score_bounds(cv_module, manmade_image, natural_image):
    """Anomaly score always in [0, 100]."""
    for img in [manmade_image, natural_image]:
        r = cv_module.analyse_tile(img)
        assert 0 <= r.anomaly_score <= 100


def test_right_angle_counter(cv_module):
    """_count_right_angles symmetric and bounded."""
    fn = cv_module._count_right_angles
    assert fn([]) == 0
    assert fn([(0, 0, 10, 0)]) == 0  # single line
    # Horizontal + vertical = 1 right angle
    assert fn([(0, 0, 10, 0), (0, 0, 0, 10)]) == 1
    # Two horizontal + one vertical = 2 right angles
    assert fn([(0, 0, 10, 0), (0, 5, 10, 5), (0, 0, 0, 10)]) == 2


def test_anomaly_score_heuristic(cv_module):
    """_score_anomaly produces expected label transitions."""
    fn = cv_module._score_anomaly
    score, label, _ = fn(0, 0, 0, 1000, 1000)
    assert score == 0
    assert label == "NATURAL"

    score, label, ind = fn(50, 5, 25, 1000, 1000)
    assert score >= 70
    assert label == "STRONG_MANMADE"
    # Indicators must contain at least one strong-signal marker
    joined = " ".join(ind).lower()
    assert "90deg" in joined or "circle" in joined or "line_density" in joined
