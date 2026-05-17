"""
EXHAUSTIVE per-module render invocation test.
Invokes the render function of EVERY entry in MODULE_IMPORT_MAP under a
mocked Streamlit so the pre-button code path runs and we catch any module
that crashes on first call.
"""
from __future__ import annotations

import importlib
import sys
import time
import traceback
import types
from pathlib import Path
from typing import Any, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── Reuse the streamlit mock from test_render_invocation.py ─────────────────
sys.path.insert(0, str(ROOT / "tests"))
from test_render_invocation import install_streamlit_mock, _StopRender  # noqa: E402

install_streamlit_mock()

from src import module_loader as ml  # noqa: E402

# Core utilities that don't have render functions by design
SKIP_NO_RENDER = {"analyzer", "ui", "project_manager"}


def main() -> int:
    all_ids = sorted(ml.MODULE_IMPORT_MAP.keys())
    print(f"[exhaustive-render] {len(all_ids)} modules to test\n")
    PASS: List[str] = []
    FAIL: List[Tuple[str, str]] = []
    NOFN: List[str] = []
    SKIP: List[str] = []

    t0 = time.time()
    for i, mid in enumerate(all_ids, 1):
        if i % 50 == 0:
            print(f"  progress {i}/{len(all_ids)}  ({time.time() - t0:.1f}s elapsed,"
                  f"  pass={len(PASS)} fail={len(FAIL)} nofn={len(NOFN)})")
        if mid in SKIP_NO_RENDER:
            SKIP.append(mid)
            continue
        path = ml.MODULE_IMPORT_MAP[mid]
        fn_name = ml.CUSTOM_FUNCTION_NAMES.get(mid, f"render_{mid}_tab")
        try:
            mod = importlib.import_module(path)
        except Exception as e:
            FAIL.append((mid, f"IMPORT: {type(e).__name__}: {e}"))
            continue
        fn = getattr(mod, fn_name, None)
        if fn is None or not callable(fn):
            NOFN.append(mid)
            continue
        try:
            fn()
            PASS.append(mid)
        except _StopRender:
            PASS.append(mid)
        except Exception as e:
            tb_last = traceback.format_exc().splitlines()[-1]
            FAIL.append((mid, f"{type(e).__name__}: {str(e)[:100]}  [{tb_last[:80]}]"))

    elapsed = time.time() - t0
    print()
    print("=" * 80)
    print(f"  TOTAL    : {len(all_ids)}")
    print(f"  PASS     : {len(PASS)}")
    print(f"  FAIL     : {len(FAIL)}")
    print(f"  NO_RENDER: {len(NOFN)}")
    print(f"  SKIP     : {len(SKIP)}  (core utilities by design)")
    print(f"  Elapsed  : {elapsed:.2f}s  ({1000*elapsed/max(1,len(all_ids)):.1f} ms/module)")
    print("=" * 80)
    if FAIL:
        print("\n[FAILURES]")
        for mid, msg in FAIL[:80]:
            print(f"  {mid:<40}  {msg}")
        if len(FAIL) > 80:
            print(f"  … and {len(FAIL) - 80} more")
    if NOFN:
        print(f"\n[NO RENDER FN]  {len(NOFN)} modules without callable render function:")
        for mid in NOFN[:30]:
            fn_name = ml.CUSTOM_FUNCTION_NAMES.get(mid, f"render_{mid}_tab")
            print(f"  {mid:<40}  expected `{fn_name}`")
        if len(NOFN) > 30:
            print(f"  … and {len(NOFN) - 30} more")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
