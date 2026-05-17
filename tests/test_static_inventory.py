"""
Static AST inventory: extract every public symbol from every src/*.py file.
Builds a complete manifest:  file -> {functions[], classes[], constants[]}
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Dict, List, Set

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"


def _is_public(name: str) -> bool:
    return not name.startswith("_")


def inventory(path: Path) -> Dict[str, List[str]]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
    except SyntaxError as e:
        return {"functions": [], "classes": [], "constants": [], "syntax_error": str(e)}
    funcs: List[str] = []
    classes: List[str] = []
    consts: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and _is_public(node.name):
            args = ", ".join(a.arg for a in node.args.args[:6])
            if len(node.args.args) > 6:
                args += ", ..."
            funcs.append(f"{node.name}({args})")
        elif isinstance(node, ast.AsyncFunctionDef) and _is_public(node.name):
            funcs.append(f"async {node.name}(...)")
        elif isinstance(node, ast.ClassDef) and _is_public(node.name):
            classes.append(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id.isupper() and _is_public(tgt.id):
                    consts.append(tgt.id)
    return {"functions": funcs, "classes": classes, "constants": consts}


def main() -> int:
    files = sorted(SRC.glob("*.py"))
    print(f"[inventory] {len(files)} files to scan\n")
    manifest: Dict[str, Dict[str, Any]] = {}
    n_func = n_class = n_const = 0
    n_files_with_class = 0
    syntax_errors: List[str] = []
    for fp in files:
        info = inventory(fp)
        manifest[fp.name] = info
        if "syntax_error" in info:
            syntax_errors.append(f"{fp.name}: {info['syntax_error']}")
            continue
        n_func += len(info["functions"])
        n_class += len(info["classes"])
        n_const += len(info["constants"])
        if info["classes"]:
            n_files_with_class += 1

    print(f"  files scanned         : {len(files)}")
    print(f"  syntax errors         : {len(syntax_errors)}")
    print(f"  total public funcs    : {n_func}")
    print(f"  total public classes  : {n_class}")
    print(f"  files with classes    : {n_files_with_class}")
    print(f"  total CONSTANTS       : {n_const}")
    if syntax_errors:
        print("\n[SYNTAX ERRORS]")
        for e in syntax_errors:
            print(f"  {e}")
        return 1

    # write inventory to disk for inspection
    out = ROOT / "logs" / "static_inventory.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    print(f"\n  written: {out.relative_to(ROOT)}  ({out.stat().st_size // 1024} KB)")

    # top 10 files by public function count
    top = sorted(manifest.items(), key=lambda kv: -len(kv[1].get("functions", [])))[:10]
    print("\n  top 10 by public-function count:")
    for fname, info in top:
        print(f"    {fname:<45}  {len(info['functions']):3} funcs · {len(info['classes']):2} classes · {len(info['constants']):3} consts")
    return 0


if __name__ == "__main__":
    from typing import Any  # late import for type hint

    sys.exit(main())
