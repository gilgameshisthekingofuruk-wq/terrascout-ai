"""
Verify the three registries are mutually consistent:
  - app.py MODULE_REGISTRY (UI catalog)
  - module_loader.MODULE_IMPORT_MAP (lazy import path)
  - module_loader.CUSTOM_FUNCTION_NAMES (render fn override)

Every UI module id in MODULE_REGISTRY must have:
  • an entry in MODULE_IMPORT_MAP
  • the importable module
  • a callable render function (CUSTOM_FUNCTION_NAMES override or default)
"""
from __future__ import annotations

import importlib
import re
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import module_loader as ml  # noqa: E402

# Parse MODULE_REGISTRY ids out of app.py with regex (avoid full streamlit import)
APP_PY = (ROOT / "app.py").read_text(encoding="utf-8", errors="ignore")
ids_in_registry: List[str] = re.findall(r'\{"id":\s*"([a-z0-9_]+)"', APP_PY)


def main() -> int:
    n_reg = len(ids_in_registry)
    n_unique = len(set(ids_in_registry))
    n_im = len(ml.MODULE_IMPORT_MAP)
    n_cu = len(ml.CUSTOM_FUNCTION_NAMES)

    print("[registry] sizes")
    print(f"  MODULE_REGISTRY (app.py)     : {n_reg} entries  ({n_unique} unique ids)")
    print(f"  MODULE_IMPORT_MAP            : {n_im}")
    print(f"  CUSTOM_FUNCTION_NAMES        : {n_cu}")

    # Check 1: every registry id has an import path (skip "_inline" only entries)
    missing_import: List[str] = []
    for mid in ids_in_registry:
        if mid in ml.MODULE_IMPORT_MAP:
            continue
        # _inline modules: handled by app.py directly (no import path needed)
        # detect by scanning the same registry entry for `"_inline"`
        if re.search(rf'"id":\s*"{mid}"[^}}]*"render":\s*"_inline"', APP_PY):
            continue
        missing_import.append(mid)

    # Check 2: every registry id resolves to a callable render fn (skip _inline)
    missing_render: List[Tuple[str, str]] = []
    bad_callable: List[Tuple[str, str]] = []
    for mid in set(ids_in_registry):
        if mid not in ml.MODULE_IMPORT_MAP:
            continue
        path = ml.MODULE_IMPORT_MAP[mid]
        try:
            mod = importlib.import_module(path)
        except Exception as e:
            missing_render.append((mid, f"import error: {e}"))
            continue
        fn_name = ml.CUSTOM_FUNCTION_NAMES.get(mid, f"render_{mid}_tab")
        fn = getattr(mod, fn_name, None)
        if fn is None:
            missing_render.append((mid, f"no `{fn_name}` in {path}"))
            continue
        if not callable(fn):
            bad_callable.append((mid, fn_name))

    # Check 3: every CUSTOM_FUNCTION_NAMES entry has an IMPORT_MAP entry
    orphan_custom: List[str] = [
        mid for mid in ml.CUSTOM_FUNCTION_NAMES if mid not in ml.MODULE_IMPORT_MAP
    ]

    # Check 4: duplicate ids in registry
    seen: dict = {}
    dups: List[str] = []
    for mid in ids_in_registry:
        seen[mid] = seen.get(mid, 0) + 1
    for mid, c in seen.items():
        if c > 1:
            dups.append(f"{mid} (×{c})")

    print()
    print(f"[registry] missing IMPORT_MAP for registered ids : {len(missing_import)}")
    for mid in missing_import:
        print(f"  - {mid}")
    print(f"[registry] missing render function              : {len(missing_render)}")
    for mid, why in missing_render:
        print(f"  - {mid}  ({why})")
    print(f"[registry] not callable                          : {len(bad_callable)}")
    for mid, fn in bad_callable:
        print(f"  - {mid}  ({fn})")
    print(f"[registry] orphan CUSTOM_FUNCTION_NAMES (no IMPORT_MAP): {len(orphan_custom)}")
    for mid in orphan_custom:
        print(f"  - {mid}")
    print(f"[registry] duplicate registry ids                : {len(dups)}")
    for d in dups:
        print(f"  - {d}")

    fail = (
        len(missing_import)
        + len(missing_render)
        + len(bad_callable)
        + len(orphan_custom)
        + len(dups)
    )
    print()
    print(f"[registry] TOTAL ISSUES = {fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
