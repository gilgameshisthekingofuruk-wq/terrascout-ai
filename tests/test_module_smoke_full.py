"""
Comprehensive smoke test: import every entry in MODULE_IMPORT_MAP and
verify the registered render function (CUSTOM_FUNCTION_NAMES or the default
`render_<id>_tab` pattern) is present and callable.

Run from project root:
    python -m tests.test_module_smoke_full
"""
from __future__ import annotations

import importlib
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import module_loader as ml  # noqa: E402

# Categorise failures
IMPORT_ERR: List[Tuple[str, str, str]] = []   # (id, path, err)
MISSING_FN: List[Tuple[str, str, str]] = []   # (id, path, expected_fn)
NOT_CALLABLE: List[Tuple[str, str, str]] = []
PASS: List[Tuple[str, str, str]] = []         # (id, path, fn)


def _expected_render_fn(module_id: str) -> str:
    return ml.CUSTOM_FUNCTION_NAMES.get(module_id, f"render_{module_id}_tab")


def main() -> int:
    n_total = len(ml.MODULE_IMPORT_MAP)
    print(f"[smoke] testing {n_total} modules from MODULE_IMPORT_MAP")
    t0 = time.time()
    for i, (mid, path) in enumerate(sorted(ml.MODULE_IMPORT_MAP.items()), 1):
        if i % 50 == 0:
            print(f"[smoke] progress {i}/{n_total}  ({time.time()-t0:.1f}s elapsed)")
        try:
            mod = importlib.import_module(path)
        except Exception as e:
            IMPORT_ERR.append((mid, path, f"{type(e).__name__}: {e}"))
            continue
        fn_name = _expected_render_fn(mid)
        fn = getattr(mod, fn_name, None)
        if fn is None:
            MISSING_FN.append((mid, path, fn_name))
            continue
        if not callable(fn):
            NOT_CALLABLE.append((mid, path, fn_name))
            continue
        PASS.append((mid, path, fn_name))

    elapsed = time.time() - t0
    print()
    print("=" * 78)
    print(f"  TOTAL          : {n_total}")
    print(f"  PASSED         : {len(PASS)}")
    print(f"  IMPORT FAILED  : {len(IMPORT_ERR)}")
    print(f"  MISSING RENDER : {len(MISSING_FN)}")
    print(f"  NOT CALLABLE   : {len(NOT_CALLABLE)}")
    print(f"  Elapsed        : {elapsed:.2f}s")
    print("=" * 78)

    if IMPORT_ERR:
        print("\n[IMPORT ERRORS]")
        for mid, path, err in IMPORT_ERR[:50]:
            print(f"  {mid:<35} <- {path}")
            print(f"     {err}")
        if len(IMPORT_ERR) > 50:
            print(f"  … and {len(IMPORT_ERR)-50} more")

    if MISSING_FN:
        print("\n[MISSING RENDER FUNCTION]")
        for mid, path, fn_name in MISSING_FN[:50]:
            print(f"  {mid:<35}  expected `{fn_name}` in {path}")
        if len(MISSING_FN) > 50:
            print(f"  … and {len(MISSING_FN)-50} more")

    if NOT_CALLABLE:
        print("\n[NOT CALLABLE]")
        for mid, path, fn_name in NOT_CALLABLE:
            print(f"  {mid:<35}  `{fn_name}` is not callable in {path}")

    # Always exit 0 — this is informational, not a hard gate
    return 0


if __name__ == "__main__":
    sys.exit(main())
