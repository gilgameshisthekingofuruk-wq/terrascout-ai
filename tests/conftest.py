"""
Shared pytest fixtures and configuration.

Auto-discovered by pytest. Fixtures here are available to every test file.
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path
from typing import Dict

import numpy as np
import pytest

# Ensure project root on sys.path before any test imports
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Silence noisy deprecation warnings from third-party libs during tests
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    module=r"streamlit\..*",
)


# ---------------------------------------------------------------------------
# Pin the REAL streamlit package + its commonly-imported submodules into
# sys.modules at conftest-load time, BEFORE any test file that installs a
# fake `streamlit` ModuleType (notably tests/test_render_invocation.py
# which calls install_streamlit_mock() at module import).  We capture them
# here while the genuine streamlit is still resolvable, then an autouse
# fixture below restores them between tests so that any test running after
# the mock-installer can still call st.error() (which lazy-imports
# streamlit.emojis) without ModuleNotFoundError.
# ---------------------------------------------------------------------------

_REAL_STREAMLIT_MODULES: Dict[str, object] = {}
try:
    import streamlit as _real_streamlit  # noqa: F401
    # Force the lazy-import of streamlit.emojis (and a few siblings used
    # by extract_leading_icon / alert.py) so they are present in sys.modules
    # under their real package object.
    import streamlit.emojis  # noqa: F401
    import streamlit.string_util  # noqa: F401
    import streamlit.elements.alert  # noqa: F401
    for _name, _mod in list(sys.modules.items()):
        if _name == "streamlit" or _name.startswith("streamlit."):
            _REAL_STREAMLIT_MODULES[_name] = _mod
except Exception:
    # If streamlit cannot be imported at all in this environment, the
    # affected tests will fail loudly on their own.
    pass


# ---------------------------------------------------------------------------
# Session-wide configuration
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def _silence_streamlit_runtime_warnings():
    """Streamlit emits a No-runtime warning every time @st.cache_data is hit
    outside a real Streamlit run.  This is harmless but pollutes test output."""
    import logging

    logging.getLogger("streamlit.runtime.caching.cache_data_api").setLevel(
        logging.ERROR,
    )
    yield


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def src_dir(project_root: Path) -> Path:
    return project_root / "src"


@pytest.fixture(scope="session")
def docs_dir(project_root: Path) -> Path:
    return project_root / "docs"


# ---------------------------------------------------------------------------
# Module-loader cache hygiene  (fixes test_load_unknown_module_returns_none
# cache-pollution that occurs when other tests pre-populate
# _render_function_cache with a key that happens to collide with the
# "nonexistent_module_xyz:default" key under inspection).
#
# Also purges sys.modules entries for "streamlit.emojis" before each test.
# Background: st.error() calls extract_leading_emoji() which lazy-imports
# streamlit.emojis. On Python 3.14, if a prior test caused the import to
# fail and cached None in sys.modules, the next call raises
# ModuleNotFoundError instead of retrying the import.  Removing the cached
# entry between tests forces a clean re-import on demand.
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _purge_module_loader_cache():
    """Drop any pre-existing cache entry for the deliberate-unknown id used
    by test_module_loader.test_load_unknown_module_returns_none, so the test
    is isolated from cross-file ordering effects.

    Also purges any cached/None entry for streamlit.emojis so st.error()
    calls inside tested code do not raise ModuleNotFoundError on Python 3.14
    when a prior test's lazy-import attempt poisoned the sys.modules cache.
    """
    # ── streamlit.emojis sys.modules hygiene (run before AND after) ──
    for modname in ("streamlit.emojis", "streamlit.elements.lib.mutable_status_container"):
        if modname in sys.modules and sys.modules[modname] is None:
            del sys.modules[modname]

    # ── module_loader cache hygiene ──
    try:
        from src import module_loader

        module_loader._render_function_cache.pop(
            "nonexistent_module_xyz:default", None,
        )
    except Exception:
        # If module_loader cannot be imported in this test context,
        # silently skip — the affected test will fail loudly on its own.
        pass
    yield
    # Post-test cleanup: clear nonexistent_module key + repurge None entries
    try:
        from src import module_loader

        module_loader._render_function_cache.pop(
            "nonexistent_module_xyz:default", None,
        )
    except Exception:
        pass
    for modname in ("streamlit.emojis",):
        if modname in sys.modules and sys.modules[modname] is None:
            del sys.modules[modname]


# ---------------------------------------------------------------------------
# Synthetic surface fixture used by test_new_labs_deep.py (3 tests)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def surfaces() -> Dict[str, np.ndarray]:
    """
    Three 24x24 synthetic surfaces shared by stochastic_field_lab,
    manifold_dynamics_lab, and geophysical_inverse_lab tests.

      • smooth     — Gaussian peak + small noise   (typical case)
      • flat       — constant surface              (degenerate case)
      • with_nan   — smooth + 2 planted NaN cells  (robustness case)

    Mirrors the in-file _make_surfaces() helper so the deep-lab tests
    can be discovered and run by pytest (they previously errored at
    collection because no fixture provided the `surfaces` parameter).
    """
    n = 24
    rng = np.random.RandomState(42)
    x = np.linspace(0, 1, n)
    y = np.linspace(0, 1, n)
    XX, YY = np.meshgrid(x, y)

    smooth = (
        800.0
        + 600.0 * np.exp(-((XX - 0.4) ** 2 + (YY - 0.6) ** 2) / 0.05)
        + 50.0 * rng.randn(n, n)
    )
    flat = np.full((n, n), 1000.0)
    with_nan = smooth.copy()
    with_nan[3, 4] = np.nan
    with_nan[10, 12] = np.nan
    return {"smooth": smooth, "flat": flat, "with_nan": with_nan}


# ---------------------------------------------------------------------------
# Common image factories used across multiple test files
# ---------------------------------------------------------------------------


@pytest.fixture
def make_synthetic_image():
    """Factory for synthetic test images with known geometry."""
    import io
    from PIL import Image, ImageDraw

    def _factory(kind: str = "manmade", size: int = 256) -> bytes:
        if kind == "natural":
            import random

            random.seed(42)
            img = Image.new("RGB", (size, size), (40, 70, 30))
            pixels = img.load()
            for y in range(size):
                for x in range(size):
                    r, g, b = pixels[x, y]
                    n = random.randint(-15, 15)
                    pixels[x, y] = (
                        max(0, min(255, r + n)),
                        max(0, min(255, g + n)),
                        max(0, min(255, b + n)),
                    )
        elif kind == "manmade":
            img = Image.new("RGB", (size, size), (40, 80, 30))
            d = ImageDraw.Draw(img)
            d.rectangle([60, 60, 200, 180], outline=(220, 220, 220), width=3)
            d.ellipse([90, 90, 170, 170], outline=(255, 200, 100), width=3)
        elif kind == "grid":
            img = Image.new("RGB", (size, size), (50, 50, 60))
            d = ImageDraw.Draw(img)
            for x in range(0, size, 60):
                d.line([(x, 0), (x, size)], fill=(220, 220, 220), width=2)
            for y in range(0, size, 60):
                d.line([(0, y), (size, y)], fill=(220, 220, 220), width=2)
        elif kind == "blank":
            img = Image.new("RGB", (size, size), (50, 50, 50))
        else:
            raise ValueError(f"Unknown synthetic image kind: {kind}")

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    return _factory
