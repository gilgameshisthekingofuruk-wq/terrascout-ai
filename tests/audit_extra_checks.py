"""
Extra audit checks — supplements `tests/audit_codebase.py` with additional
granular static-analysis findings.
"""

from __future__ import annotations

import ast
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"


def _all_py_files(root: Path) -> List[Path]:
    out = []
    for p in root.rglob("*.py"):
        if "__pycache__" in str(p):
            continue
        out.append(p)
    return sorted(out)


def _read(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8")
    except Exception:
        return ""


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except Exception:
        return str(p)


# ---------------------------------------------------------------------------
# Granular checks
# ---------------------------------------------------------------------------


def check_dynamic_code_calls() -> Dict[str, Any]:
    """Find calls to runtime-eval-style builtins (security smell)."""
    risky = {"eval", "exec", "compile"}
    issues = []
    for p in _all_py_files(SRC):
        try:
            tree = ast.parse(_read(p), filename=str(p))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in risky:
                    issues.append(f"{_rel(p)}:{node.lineno} {node.func.id}()")
    return {"count": len(issues), "items": issues[:15]}


def check_none_comparison() -> Dict[str, Any]:
    """`x == None` / `x != None` — should be `is None` / `is not None`."""
    issues = []
    for p in _all_py_files(SRC):
        try:
            tree = ast.parse(_read(p), filename=str(p))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                for op, comp in zip(node.ops, node.comparators):
                    if (
                        isinstance(op, (ast.Eq, ast.NotEq))
                        and isinstance(comp, ast.Constant)
                        and comp.value is None
                    ):
                        issues.append(f"{_rel(p)}:{node.lineno}")
    return {"count": len(issues), "items": issues[:20]}


def check_bool_comparison() -> Dict[str, Any]:
    """`x == True` / `x == False` — should be `if x:` / `if not x:`."""
    issues = []
    for p in _all_py_files(SRC):
        try:
            tree = ast.parse(_read(p), filename=str(p))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                for op, comp in zip(node.ops, node.comparators):
                    if (
                        isinstance(op, (ast.Eq, ast.NotEq))
                        and isinstance(comp, ast.Constant)
                        and isinstance(comp.value, bool)
                    ):
                        issues.append(f"{_rel(p)}:{node.lineno}")
    return {"count": len(issues), "items": issues[:20]}


def check_streamlit_widget_key_duplicates() -> Dict[str, Any]:
    """Duplicate `key="..."` strings in the same file break Streamlit.

    The regex requires a leading whitespace/comma/paren before `key=` to
    avoid matching positional kwargs like `lat_key="lat"`.
    """
    pattern = re.compile(r'(?<![a-zA-Z_])key\s*=\s*"([^"]+)"')
    duplicates_per_file = []
    for p in _all_py_files(SRC):
        text = _read(p)
        keys = pattern.findall(text)
        c = Counter(keys)
        dups = {k: n for k, n in c.items() if n > 1}
        if dups:
            duplicates_per_file.append(
                {
                    "file": _rel(p),
                    "duplicates": dict(list(dups.items())[:10]),
                }
            )
    return {"count": len(duplicates_per_file), "items": duplicates_per_file[:15]}


def check_bool_comparison_in_python() -> Dict[str, Any]:
    """`x == True` outside pandas Series filters.

    Skips lines where the LHS looks like a DataFrame access `df["..."]`,
    which is an idiomatic pandas filter and NOT a Python anti-pattern.
    """
    issues = []
    for p in _all_py_files(SRC):
        try:
            text = _read(p)
            tree = ast.parse(text, filename=str(p))
        except SyntaxError:
            continue
        lines = text.split("\n")
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                for op, comp in zip(node.ops, node.comparators):
                    if (
                        isinstance(op, (ast.Eq, ast.NotEq))
                        and isinstance(comp, ast.Constant)
                        and isinstance(comp.value, bool)
                    ):
                        # Skip pandas idiom
                        line_text = (
                            lines[node.lineno - 1]
                            if node.lineno - 1 < len(lines)
                            else ""
                        )
                        if re.search(r'\w+\["[^"]+"\]', line_text):
                            continue
                        if "DataFrame" in line_text or ".loc[" in line_text:
                            continue
                        issues.append(f"{_rel(p)}:{node.lineno}")
    return {"count": len(issues), "items": issues[:20]}


def check_fstring_no_interpolation() -> Dict[str, Any]:
    """f-strings without any `{}` are wasted formatting."""
    issues = []
    pattern = re.compile(r'f"([^"{}\\]*)"')
    for p in _all_py_files(SRC):
        text = _read(p)
        for i, line in enumerate(text.split("\n"), 1):
            for m in pattern.finditer(line):
                content = m.group(1)
                if "{" not in content and "}" not in content and content:
                    issues.append(f"{_rel(p)}:{i}")
                    break
    return {"count": len(issues), "items": issues[:20]}


def check_type_hint_coverage() -> Dict[str, Any]:
    """% of public functions with at least one annotation."""
    total = 0
    typed = 0
    for p in _all_py_files(SRC):
        try:
            tree = ast.parse(_read(p), filename=str(p))
        except SyntaxError:
            continue
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("_"):
                    continue
                total += 1
                has_annot = node.returns is not None or any(
                    a.annotation is not None for a in node.args.args
                )
                if has_annot:
                    typed += 1
    pct = (typed / total * 100) if total else 0
    return {
        "total_public_functions": total,
        "typed": typed,
        "untyped": total - typed,
        "coverage_pct": round(pct, 1),
    }


def check_walrus_or_match() -> Dict[str, Any]:
    """Python 3.8+ walrus / 3.10+ match usage — informs minimum Python."""
    walrus_count = 0
    match_count = 0
    for p in _all_py_files(SRC):
        text = _read(p)
        try:
            tree = ast.parse(text, filename=str(p))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.NamedExpr):
                walrus_count += 1
            if hasattr(ast, "Match") and isinstance(node, ast.Match):
                match_count += 1
    return {
        "walrus_3_8": walrus_count,
        "match_3_10": match_count,
        "min_python": "3.10" if match_count else ("3.8" if walrus_count else "3.7"),
    }


def check_streamlit_session_state_writes() -> Dict[str, Any]:
    """Count direct `st.session_state[...] = ...` assignments per file."""
    pattern = re.compile(r"st\.session_state\[[^\]]+\]\s*=")
    counts: Counter[str] = Counter()
    for p in _all_py_files(SRC):
        text = _read(p)
        n = len(pattern.findall(text))
        if n > 0:
            counts[_rel(p)] = n
    total = sum(counts.values())
    return {
        "total_writes": total,
        "top_files": counts.most_common(10),
    }


def check_module_size_distribution() -> Dict[str, Any]:
    """File size distribution in lines."""
    sizes = []
    for p in _all_py_files(SRC):
        try:
            n = sum(1 for _ in p.read_text(encoding="utf-8").split("\n"))
            sizes.append((n, _rel(p)))
        except Exception:
            continue
    sizes.sort(reverse=True)
    return {
        "total_files": len(sizes),
        "biggest_5": sizes[:5],
        "p50_lines": sizes[len(sizes) // 2][0] if sizes else 0,
        "p95_lines": sizes[len(sizes) // 20][0] if sizes else 0,
        "total_lines": sum(s for s, _ in sizes),
    }


def check_long_lines() -> Dict[str, Any]:
    """Lines > 120 chars — readability smell."""
    issues = []
    for p in _all_py_files(SRC):
        text = _read(p)
        for i, line in enumerate(text.split("\n"), 1):
            if len(line) > 120:
                issues.append(f"{_rel(p)}:{i} ({len(line)} chars)")
    return {"count": len(issues), "items": issues[:15]}


def check_import_order() -> Dict[str, Any]:
    """Imports should be: stdlib → 3rd-party → local. Detect mixing."""
    issues = []
    stdlib = set(sys.stdlib_module_names)
    for p in _all_py_files(SRC):
        try:
            tree = ast.parse(_read(p), filename=str(p))
        except SyntaxError:
            continue
        last_kind = None
        order_kind = []
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.Import):
                top = node.names[0].name.split(".")[0]
                kind = "stdlib" if top in stdlib else "third"
                order_kind.append((node.lineno, kind))
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top == "src" or top.startswith("src"):
                    kind = "local"
                elif top in stdlib:
                    kind = "stdlib"
                else:
                    kind = "third"
                order_kind.append((node.lineno, kind))

        # Detect mixing: stdlib appearing AFTER local/third
        rank = {"stdlib": 0, "third": 1, "local": 2}
        for j in range(1, len(order_kind)):
            prev_rank = rank[order_kind[j - 1][1]]
            cur_rank = rank[order_kind[j][1]]
            if cur_rank < prev_rank:
                issues.append(
                    f"{_rel(p)}:{order_kind[j][0]} "
                    f"{order_kind[j][1]} after {order_kind[j - 1][1]}"
                )
                break
    return {"count": len(issues), "items": issues[:15]}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def run_extra():
    """Run all extra checks and print a summary."""
    checks = [
        ("dynamic_code_calls", check_dynamic_code_calls),
        ("none_comparison", check_none_comparison),
        ("bool_comparison", check_bool_comparison),
        ("streamlit_widget_key_duplicates", check_streamlit_widget_key_duplicates),
        ("fstring_no_interpolation", check_fstring_no_interpolation),
        ("type_hint_coverage", check_type_hint_coverage),
        ("walrus_or_match", check_walrus_or_match),
        ("streamlit_session_state_writes", check_streamlit_session_state_writes),
        ("module_size_distribution", check_module_size_distribution),
        ("long_lines", check_long_lines),
        ("import_order", check_import_order),
    ]
    results = {}
    for name, fn in checks:
        try:
            results[name] = fn()
        except Exception as e:
            results[name] = {"error": str(e)}
    return results


if __name__ == "__main__":
    import json

    res = run_extra()
    print(json.dumps(res, indent=2, default=str)[:5000])
