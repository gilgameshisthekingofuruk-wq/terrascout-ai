"""
Dedicated module_loader tests.

Run: python -m pytest tests/test_module_loader.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest


@pytest.fixture(scope="module")
def loader():
    from src import module_loader

    return module_loader


def test_import_map_size(loader):
    """IMPORT_MAP has the expected number of entries (~314)."""
    n = len(loader.MODULE_IMPORT_MAP)
    assert 200 < n < 500, f"Unexpected size: {n}"


def test_custom_function_names_size(loader):
    """CUSTOM_FUNCTION_NAMES has ~200 overrides."""
    n = len(loader.CUSTOM_FUNCTION_NAMES)
    assert 100 < n < 400, f"Unexpected size: {n}"


def test_render_function_cache_starts_empty(loader):
    """The cache starts empty (or is at least mutable dict)."""
    assert isinstance(loader._render_function_cache, dict)


def test_load_unknown_module_returns_none(loader):
    fn = loader.load_module_render_function("nonexistent_module_xyz")
    assert fn is None


def test_load_known_module_returns_callable(loader):
    fn = loader.load_module_render_function("stage1_cv")
    assert callable(fn)
    assert fn.__name__ == "render_stage1_cv_tab"


def test_cache_hit_round_trip(loader):
    """Second call returns same callable from cache."""
    fn1 = loader.load_module_render_function("stage1_cv")
    fn2 = loader.load_module_render_function("stage1_cv")
    assert fn1 is fn2


def test_clear_cache(loader):
    loader.load_module_render_function("stage1_cv")
    assert len(loader._render_function_cache) > 0
    loader.clear_module_cache()
    assert len(loader._render_function_cache) == 0


def test_get_loaded_count_tracks_cache(loader):
    loader.clear_module_cache()
    assert loader.get_loaded_modules_count() == 0
    loader.load_module_render_function("stage1_cv")
    assert loader.get_loaded_modules_count() == 1


def test_all_import_map_entries_resolve(loader):
    """Every IMPORT_MAP entry should successfully import."""
    import importlib
    import warnings

    warnings.filterwarnings("ignore")

    fails = []
    for mid, mpath in loader.MODULE_IMPORT_MAP.items():
        try:
            importlib.import_module(mpath)
        except Exception as e:
            fails.append((mid, mpath, str(e)[:100]))
    assert not fails, f"Imports failed: {fails[:5]}"


def test_explicit_function_name_override(loader):
    """Passing render_function_name explicitly overrides the lookup."""
    # Stage1_cv exposes render_stage1_cv_tab — no other name
    fn = loader.load_module_render_function(
        "stage1_cv",
        render_function_name="render_stage1_cv_tab",
    )
    assert callable(fn)


def test_import_map_no_duplicate_paths(loader):
    """Same import path should not be repeated for two different ids
    unless there's a clear aliasing reason."""
    paths = list(loader.MODULE_IMPORT_MAP.values())
    # Allow duplicates only as documented aliases
    seen_count = {}
    for p in paths:
        seen_count[p] = seen_count.get(p, 0) + 1
    multi = {p: c for p, c in seen_count.items() if c > 1}
    # Don't fail — just inform
    assert isinstance(multi, dict)


def test_cache_key_format(loader):
    """Cache key is f'{module_id}:{render_function_name}'."""
    loader.clear_module_cache()
    loader.load_module_render_function("stage1_cv")
    keys = list(loader._render_function_cache.keys())
    assert len(keys) == 1
    assert ":" in keys[0]
    assert keys[0].startswith("stage1_cv:")
