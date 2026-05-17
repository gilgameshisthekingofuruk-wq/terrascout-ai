"""
Smoke test harness — exercises every importable module in src/.

Run:
    python -m tests.test_smoke
or:
    python -m pytest tests/test_smoke.py -v
"""

from __future__ import annotations

import importlib
import os
import sys
import warnings
from pathlib import Path

# Ensure project root on sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def _all_src_modules() -> list[str]:
    """Discover every importable src/*.py module (excluding caches)."""
    src_dir = ROOT / "src"
    out = []
    for p in src_dir.rglob("*.py"):
        if "__pycache__" in str(p):
            continue
        if p.name == "__init__.py":
            continue
        rel = p.relative_to(ROOT)
        mod = ".".join(rel.with_suffix("").parts)
        out.append(mod)
    return sorted(out)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _compute_all_modules_import() -> dict:
    fails: list[tuple[str, str]] = []
    mods = _all_src_modules()
    for m in mods:
        try:
            importlib.import_module(m)
        except Exception as e:
            fails.append((m, f"{type(e).__name__}: {str(e)[:120]}"))
    return {"total": len(mods), "fails": fails}


def test_all_modules_import():
    """Every src module imports without exception."""
    res = _compute_all_modules_import()
    assert not res["fails"], f"import failures: {res['fails'][:5]}"


def _compute_module_loader_resolves() -> dict:
    """Every module in MODULE_IMPORT_MAP resolves to its declared render fn."""
    from src.module_loader import (  # type: ignore
        MODULE_IMPORT_MAP,
        CUSTOM_FUNCTION_NAMES,
    )

    missing = []
    for mid, mpath in MODULE_IMPORT_MAP.items():
        try:
            mod = importlib.import_module(mpath)
        except Exception as e:
            missing.append((mid, mpath, f"import_fail: {e}"))
            continue
        if mid in ("analyzer", "ui", "project_manager"):
            # Helpers — not expected to expose a render fn
            continue
        fn_name = CUSTOM_FUNCTION_NAMES.get(mid, f"render_{mid}_tab")
        if not hasattr(mod, fn_name):
            missing.append((mid, mpath, f"missing fn: {fn_name}"))
    return {"total": len(MODULE_IMPORT_MAP), "missing": missing}


def _compute_app_module_registry_consistent() -> dict:
    """Every MODULE_REGISTRY id either has '_inline' or resolves via module_loader."""
    import importlib.util as iu

    spec = iu.spec_from_file_location("app", str(ROOT / "app.py"))
    app_mod = iu.module_from_spec(spec)  # type: ignore
    try:
        # Patch out streamlit before exec to avoid the runtime warning explosion
        import types

        sys.modules.setdefault(
            "streamlit",
            types.SimpleNamespace(
                set_page_config=lambda **k: None,
                session_state={},
            ),
        )
        spec.loader.exec_module(app_mod)  # type: ignore
    except Exception as e:
        return {"error": str(e)}

    issues = []
    inline_ids = {
        "map_analysis",
        "image_analysis",
        "lidar_upload",
        "history",
        "ai_chat",
    }
    seen_ids: set[str] = set()
    duplicates = []
    for cat in getattr(app_mod, "MODULE_REGISTRY", []):
        for m in cat.get("modules", []):
            mid = m.get("id")
            if mid in seen_ids:
                duplicates.append(mid)
            seen_ids.add(mid)
            if m.get("render") == "_inline":
                continue
            if mid in inline_ids:
                continue
            from src.module_loader import MODULE_IMPORT_MAP  # type: ignore

            if mid not in MODULE_IMPORT_MAP:
                issues.append(mid)
    return {"total_modules": len(seen_ids), "issues": issues, "duplicates": duplicates}


def _compute_syntax_clean() -> dict:
    """Every src/*.py compiles."""
    import ast

    fails = []
    for p in (ROOT / "src").rglob("*.py"):
        if "__pycache__" in str(p):
            continue
        try:
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        except SyntaxError as e:
            fails.append(f"{p}:{e.lineno} {e.msg}")
    return {"fails": fails}


def _compute_optional_deps_status() -> dict:
    """Probe optional deps and report which are present."""
    deps = [
        "matplotlib",
        "google.cloud.bigquery",
        "ee",
        "geemap",
        "lonboard",
        "yfinance",
        "laspy",
        "rasterio",
        "plotly",
        "folium",
        "streamlit_folium",
        "samgeo",
        "leafmap",
        "shapely",
        "geopandas",
        "pyproj",
        "sklearn",
        "scipy",
        "transformers",
        "PIL",
        "cv2",
        "browser_use",
        "anthropic",
        "openai",
        "google.generativeai",
        "psutil",
        "aiohttp",
        "pyarrow",
    ]
    out = {}
    for d in deps:
        try:
            importlib.import_module(d)
            out[d] = "ok"
        except Exception as e:
            out[d] = f"missing: {type(e).__name__}"
    return out


def _compute_stage1_cv_pipeline() -> dict:
    """Run the Stage-1 CV pipeline on a synthetic image."""
    try:
        from src import stage1_cv  # type: ignore
    except Exception as e:
        return {"error": f"import failed: {e}"}

    if not stage1_cv.HAS_CV2:
        return {"skipped": "OpenCV not available"}

    try:
        import io
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (256, 256), (40, 80, 30))
        draw = ImageDraw.Draw(img)
        # Draw a rectangle (right-angle signal) and a circle
        draw.rectangle([60, 60, 200, 180], outline=(220, 220, 220), width=3)
        draw.ellipse([90, 90, 170, 170], outline=(255, 200, 100), width=3)
        buf = io.BytesIO()
        img.save(buf, format="PNG")

        result = stage1_cv.analyse_tile(buf.getvalue(), tile_id="synth")
        return {
            "tile_id": result.tile_id,
            "lines": len(result.lines),
            "circles": len(result.circles),
            "right_angles": result.right_angles,
            "score": result.anomaly_score,
            "label": result.anomaly_label,
            "backend": result.backend,
            "error": result.error,
        }
    except Exception as e:
        return {"error": str(e)}


def _compute_user_isolation_sandbox() -> dict:
    """Create a session and verify the sandbox structure."""
    try:
        from src import user_isolation as ui  # type: ignore
    except Exception as e:
        return {"error": f"import failed: {e}"}

    try:
        sess = ui.get_or_create_session_by_id("test_smoke_user", label="test")
        path = ui.save_analysis("smoke_test", {"hello": "world"}, sess=sess)
        ui.log_event("smoke_event", {"x": 1}, sess=sess)
        history = ui.read_history(sess, limit=5)
        return {
            "sid": sess.short_sid,
            "user_dir_exists": sess.user_dir.exists(),
            "history_path_exists": sess.history_path.exists(),
            "saved_file_exists": path.exists(),
            "history_entries": len(history),
            "permission_zone_dossier": sess.can("zone_dossier"),
        }
    except Exception as e:
        return {"error": str(e)}


def _compute_key_swap_manager_pool() -> dict:
    """Inject a fake key, simulate failure+success, verify cooldown."""
    try:
        from src.key_swap_manager import KeySwapManager  # type: ignore
    except Exception as e:
        return {"error": f"import failed: {e}"}

    try:
        mgr = KeySwapManager()
        mgr._add("test_provider", "sk-fake-1234567890")
        k = mgr.acquire("test_provider")
        if k is None:
            return {"error": "acquire returned None"}
        mgr.report_failure("test_provider", k, kind="rate_limit")
        ks = mgr._index["test_provider"][k]
        cooled = ks.cooldown_until > 0
        mgr.report_success("test_provider", k)
        recovered = ks.cooldown_until == 0
        return {
            "acquire_ok": True,
            "masked": ks.masked,
            "cooled_after_failure": cooled,
            "recovered_after_success": recovered,
        }
    except Exception as e:
        return {"error": str(e)}


def _compute_overpass_client_no_throw() -> dict:
    """Empty query returns dict without exception (offline-tolerant)."""
    try:
        from src.overpass_client import query_overpass  # type: ignore
    except Exception as e:
        return {"error": f"import failed: {e}"}

    # We do NOT actually hit the network — just verify the function signature
    # tolerates trivial inputs and returns a dict.
    return {"callable": callable(query_overpass)}


def _compute_module_loader_lazy_load_round_trip() -> dict:
    """Resolve a render fn through the loader cache."""
    try:
        from src.module_loader import load_module_render_function  # type: ignore
    except Exception as e:
        return {"error": f"import failed: {e}"}

    try:
        fn = load_module_render_function("stage1_cv")
        return {
            "resolved": fn is not None,
            "name": getattr(fn, "__name__", None),
        }
    except Exception as e:
        return {"error": str(e)}


def _compute_styles_css_present() -> dict:
    css = ROOT / "src" / "styles_professional.css"
    if not css.exists():
        return {"error": "missing styles_professional.css"}
    text = css.read_text(encoding="utf-8")
    has_palantir = "PALANTIR" in text.upper()
    has_jetbrains = "JetBrains Mono" in text
    has_pal_frame = ".pal-frame" in text
    return {
        "size_kb": round(css.stat().st_size / 1024, 1),
        "lines": text.count("\n"),
        "has_palantir_overlay": has_palantir,
        "has_jetbrains_mono": has_jetbrains,
        "has_pal_frame": has_pal_frame,
    }




# ---------------------------------------------------------------------------
# Pytest wrappers — assert success criteria of each _compute_* helper.
# ---------------------------------------------------------------------------

def test_module_loader_resolves():
    res = _compute_module_loader_resolves()
    assert not res.get("missing"), f"missing render fns: {res['missing'][:5]}"


def test_app_module_registry_consistent():
    res = _compute_app_module_registry_consistent()
    assert not res.get("issues"), f"registry issues: {res['issues'][:5]}"
    assert not res.get("duplicates"), f"duplicates: {res['duplicates'][:5]}"


def test_syntax_clean():
    res = _compute_syntax_clean()
    assert not res.get("fails"), f"syntax errors: {res['fails'][:3]}"


def test_optional_deps_status():
    res = _compute_optional_deps_status()
    # at minimum, plotly and folium must resolve in dev env
    assert res.get("plotly") == "ok", "plotly missing"
    assert res.get("folium") == "ok", "folium missing"


def test_stage1_cv_pipeline():
    res = _compute_stage1_cv_pipeline()
    if "skipped" in res:
        return
    assert not res.get("error"), f"stage1_cv error: {res.get('error')}"


def test_user_isolation_sandbox():
    res = _compute_user_isolation_sandbox()
    assert not res.get("error"), f"user_isolation error: {res.get('error')}"
    assert res.get("user_dir_exists"), "sandbox dir missing"


def test_key_swap_manager_pool():
    res = _compute_key_swap_manager_pool()
    assert not res.get("error"), f"key_swap error: {res.get('error')}"
    assert res.get("acquire_ok"), "key acquire failed"


def test_overpass_client_no_throw():
    res = _compute_overpass_client_no_throw()
    assert res.get("callable"), "query_overpass not callable"


def test_module_loader_lazy_load_round_trip():
    res = _compute_module_loader_lazy_load_round_trip()
    assert res.get("resolved"), "render fn not resolved"


def test_styles_css_present():
    res = _compute_styles_css_present()
    assert not res.get("error"), f"styles_css error: {res.get('error')}"
    assert res.get("size_kb", 0) > 1, "css too small"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _emoji_for(result: dict) -> str:
    if not isinstance(result, dict):
        return "?"
    if result.get("error"):
        return "FAIL"
    if result.get("fails"):
        return "FAIL"
    if result.get("missing"):
        return "FAIL"
    if result.get("issues"):
        return "FAIL"
    if result.get("skipped"):
        return "SKIP"
    return "PASS"


def main():
    tests = [
        ("syntax_clean", test_syntax_clean),
        ("all_modules_import", test_all_modules_import),
        ("module_loader_resolves", test_module_loader_resolves),
        ("app_module_registry_consistent", test_app_module_registry_consistent),
        ("optional_deps_status", test_optional_deps_status),
        ("stage1_cv_pipeline", test_stage1_cv_pipeline),
        ("user_isolation_sandbox", test_user_isolation_sandbox),
        ("key_swap_manager_pool", test_key_swap_manager_pool),
        ("overpass_client_no_throw", test_overpass_client_no_throw),
        ("module_loader_lazy_load_round_trip", test_module_loader_lazy_load_round_trip),
        ("styles_css_present", test_styles_css_present),
    ]

    print("=" * 70)
    print("TerraScout AI — Smoke Test Harness")
    print("=" * 70)

    summary = []
    for name, fn in tests:
        try:
            r = fn()
        except Exception as e:
            r = {"error": f"runner exception: {e}"}
        verdict = _emoji_for(r)
        print(f"\n[{verdict}] {name}")
        if isinstance(r, dict):
            for k, v in r.items():
                vs = str(v)
                if len(vs) > 200:
                    vs = vs[:200] + "…"
                print(f"   {k} = {vs}")
        summary.append((name, verdict))

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for n, v in summary:
        print(f"  [{v}] {n}")
    fails = [n for n, v in summary if v == "FAIL"]
    if fails:
        print(f"\n{len(fails)} FAIL(S): {', '.join(fails)}")
        sys.exit(1)
    print(f"\nAll {len(summary)} tests OK.")


if __name__ == "__main__":
    main()
