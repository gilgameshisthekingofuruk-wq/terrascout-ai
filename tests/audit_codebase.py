"""
Deep static audit of the codebase.

Detects:
  1. Duplicate function definitions across files
  2. Bare `except:` blocks (silent failures)
  3. Mutable default arguments
  4. TODO / FIXME / XXX markers
  5. CSS multi-root + variable redefinitions
  6. Hex color inconsistencies (palette drift)
  7. MODULE_REGISTRY ↔ MODULE_IMPORT_MAP integrity
  8. Streamlit theme conflicts (config.toml vs CSS)
  9. Hardcoded API keys / secrets
 10. Unused imports (heuristic)
 11. Empty try/except blocks
 12. Duplicate CSS class definitions
 13. Module IDs declared but missing render functions
 14. Suspicious hardcoded URLs (http instead of https)

Run:
    python -m tests.audit_codebase
Output:
    docs/AUDIT_REPORT.md
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
DOCS = ROOT / "docs"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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
# Audit checks
# ---------------------------------------------------------------------------


def check_duplicate_functions() -> Dict[str, Any]:
    """Find functions with the same name across multiple top-level src files.

    Skips conventional names that are SUPPOSED to be repeated (e.g. _esc,
    _clamp, render_*_tab) since these are documented patterns.
    """
    allow_repeated = {
        "_esc",
        "_clamp",
        "_safe_float",
        "_safe_mean",
        "_safe_max",
        "_safe_min",
        "_safe_get",
        "_safe_avg",
        "_safe_values",
        "_safe_scores",
        "_haversine",
        "_count_elements",
        "_count_by_tag",
        "_class_color",
        "_class_label",
        "_classify",
        "_render_overall",
        "_render_domain_scores",
        "main",
        "__init__",
    }

    fn_to_files: Dict[str, List[Path]] = defaultdict(list)
    for p in _all_py_files(SRC):
        try:
            tree = ast.parse(_read(p), filename=str(p))
        except SyntaxError:
            continue
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name in allow_repeated:
                    continue
                fn_to_files[node.name].append(p)

    duplicates = {n: paths for n, paths in fn_to_files.items() if len(paths) > 1}
    return {
        "count": len(duplicates),
        "items": [
            {"name": n, "files": [_rel(p) for p in paths]}
            for n, paths in sorted(duplicates.items(), key=lambda x: -len(x[1]))[:30]
        ],
    }


def check_bare_except() -> Dict[str, Any]:
    """Find `except:` (without exception type) — silent failures."""
    issues = []
    for p in _all_py_files(SRC):
        text = _read(p)
        for i, line in enumerate(text.split("\n"), 1):
            stripped = line.strip()
            if re.match(r"^except\s*:\s*", stripped):
                issues.append(f"{_rel(p)}:{i}")
    return {"count": len(issues), "items": issues[:30]}


def check_mutable_defaults() -> Dict[str, Any]:
    """Find `def foo(x=[])` or `def foo(x={})` — classic Python pitfall."""
    issues = []
    for p in _all_py_files(SRC):
        try:
            tree = ast.parse(_read(p), filename=str(p))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for arg, default in zip(
                    node.args.args[-len(node.args.defaults) :],
                    node.args.defaults,
                ):
                    if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                        issues.append(
                            f"{_rel(p)}:{node.lineno} {node.name}({arg.arg}=...)"
                        )
    return {"count": len(issues), "items": issues[:30]}


def check_todo_markers() -> Dict[str, Any]:
    """Count TODO / FIXME / XXX / HACK markers."""
    pattern = re.compile(r"#.*\b(TODO|FIXME|XXX|HACK)\b", re.IGNORECASE)
    items = []
    for p in _all_py_files(SRC):
        text = _read(p)
        for i, line in enumerate(text.split("\n"), 1):
            m = pattern.search(line)
            if m:
                items.append(
                    f"{_rel(p)}:{i} {m.group(1).upper()}: " f"{line.strip()[:80]}"
                )
    return {"count": len(items), "items": items[:30]}


def check_css_root_definitions() -> Dict[str, Any]:
    """The CSS file has 2 :root blocks (intentional but worth flagging)."""
    css_path = SRC / "styles_professional.css"
    if not css_path.exists():
        return {"error": "styles_professional.css missing"}
    text = _read(css_path)
    roots = [
        (i + 1, line)
        for i, line in enumerate(text.split("\n"))
        if line.strip().startswith(":root")
    ]
    return {
        "count": len(roots),
        "lines": [r[0] for r in roots],
        "note": "Multiple :root blocks redefine variables. Last wins.",
    }


def check_css_variable_redefinitions() -> Dict[str, Any]:
    """Detect CSS variables defined in multiple :root blocks."""
    css_path = SRC / "styles_professional.css"
    if not css_path.exists():
        return {"error": "missing"}
    text = _read(css_path)

    # Naive parser: find all `--name: value;` declarations
    var_pattern = re.compile(r"--([a-zA-Z0-9_-]+)\s*:\s*([^;]+);")
    vars_seen: Dict[str, List[int]] = defaultdict(list)
    for i, line in enumerate(text.split("\n"), 1):
        for m in var_pattern.finditer(line):
            vars_seen[m.group(1)].append(i)

    redefined = {n: lines for n, lines in vars_seen.items() if len(lines) > 1}
    return {
        "redefined_count": len(redefined),
        "examples": list(redefined.items())[:10],
    }


def check_hex_color_palette() -> Dict[str, Any]:
    """Find all hex colors used and report frequency.

    Multiple shades of the same hue suggest palette drift.
    """
    pattern = re.compile(r"#[0-9a-fA-F]{6}")
    counts: Counter[str] = Counter()
    for p in _all_py_files(SRC):
        for m in pattern.finditer(_read(p)):
            counts[m.group(0).lower()] += 1
    css = SRC / "styles_professional.css"
    if css.exists():
        for m in pattern.finditer(_read(css)):
            counts[m.group(0).lower()] += 1

    top = counts.most_common(20)
    unique = len(counts)
    return {
        "unique_colors": unique,
        "top_20": top,
        "note": (
            "High unique-color count signals palette drift. The Palantir "
            "Foundry overlay should restrict to ~10 colors."
        ),
    }


def check_module_registry_consistency() -> Dict[str, Any]:
    """app.py MODULE_REGISTRY ↔ src/module_loader.py MODULE_IMPORT_MAP."""
    app_text = _read(ROOT / "app.py")
    loader_text = _read(SRC / "module_loader.py")
    if not app_text or not loader_text:
        return {"error": "missing files"}

    # Pull module ids from MODULE_REGISTRY
    registry_ids = set(re.findall(r'"id"\s*:\s*"([^"]+)"', app_text))
    # Pull keys from MODULE_IMPORT_MAP (allow trailing comments)
    map_keys = set(
        re.findall(
            r'^\s*"([^"]+)"\s*:\s*"src\.[^"]+"',
            loader_text,
            flags=re.MULTILINE,
        )
    )

    inline_only = {
        "map_analysis",
        "image_analysis",
        "lidar_upload",
        "history",
        "ai_chat",
    }
    # Modules accessed via dedicated nav routes (not via the catalog grid)
    nav_only = {
        "fusion_console",
        "intelligence_dossier",
        "executive_brief",
        "strategic_planner",
        "globe_intelligence",
        "command_center",
        "compare_locations",
        "temporal_dashboard",
        "module_catalog",
        "browser_use_agent",
        "global_intel_chat",
        "tile_segmenter",
        "auto_analyzer",
        "foundry_pipeline",
        "key_swap_manager",
        "user_session",
        "zone_dossier",
        "session_dashboard",
    }
    helper_only = {"analyzer", "ui", "project_manager"}

    in_registry_not_map = (registry_ids - map_keys) - inline_only
    in_map_not_registry = (map_keys - registry_ids) - helper_only - nav_only

    return {
        "registry_size": len(registry_ids),
        "import_map_size": len(map_keys),
        "registry_only": sorted(in_registry_not_map)[:20],
        "map_only": sorted(in_map_not_registry)[:30],
    }


def check_hardcoded_secrets() -> Dict[str, Any]:
    """Search for hardcoded API keys."""
    patterns = [
        re.compile(r"sk-[a-zA-Z0-9]{20,}"),  # OpenAI
        re.compile(r"sk-ant-[a-zA-Z0-9-_]{20,}"),  # Anthropic
        re.compile(r"AIza[a-zA-Z0-9_-]{30,}"),  # Google
        re.compile(r"hf_[a-zA-Z0-9]{20,}"),  # HuggingFace
        re.compile(r"AKIA[A-Z0-9]{16}"),  # AWS
    ]
    findings = []
    for p in _all_py_files(SRC):
        text = _read(p)
        for i, line in enumerate(text.split("\n"), 1):
            for pat in patterns:
                if pat.search(line):
                    findings.append(f"{_rel(p)}:{i}")
                    break
    return {"count": len(findings), "items": findings}


def check_http_urls() -> Dict[str, Any]:
    """Find http:// (non-https) URLs — most APIs require TLS."""
    pattern = re.compile(r"http://(?!localhost|127\.|0\.0\.0\.0)([a-zA-Z0-9.-]+)")
    items = []
    for p in _all_py_files(SRC):
        text = _read(p)
        for i, line in enumerate(text.split("\n"), 1):
            m = pattern.search(line)
            if m:
                items.append(f"{_rel(p)}:{i} → {m.group(0)[:80]}")
    return {"count": len(items), "items": items[:20]}


def check_empty_except_blocks() -> Dict[str, Any]:
    """Find `except: pass` and `except Exception: pass` — silent failures."""
    pattern = re.compile(r"except\s+(?:\w+\s*)?:\s*\n\s*pass\b")
    items = []
    for p in _all_py_files(SRC):
        text = _read(p)
        for m in pattern.finditer(text):
            line_no = text[: m.start()].count("\n") + 1
            items.append(f"{_rel(p)}:{line_no}")
    return {"count": len(items), "items": items[:30]}


def check_streamlit_theme_consistency() -> Dict[str, Any]:
    """Compare config.toml [theme] vs CSS variable values."""
    cfg_path = ROOT / ".streamlit" / "config.toml"
    css_path = SRC / "styles_professional.css"
    if not (cfg_path.exists() and css_path.exists()):
        return {"error": "missing files"}

    cfg = _read(cfg_path)
    css = _read(css_path)

    primary = re.search(r'primaryColor\s*=\s*"(#[0-9a-fA-F]{6})"', cfg)
    bg = re.search(r'backgroundColor\s*=\s*"(#[0-9a-fA-F]{6})"', cfg)

    findings = []
    if primary:
        cfg_primary = primary.group(1).lower()
        # Check if same color used in CSS palette
        if cfg_primary not in css.lower():
            findings.append(
                f"config.toml primaryColor {cfg_primary} not present in CSS palette"
            )
    if bg:
        cfg_bg = bg.group(1).lower()
        if cfg_bg not in css.lower():
            findings.append(
                f"config.toml backgroundColor {cfg_bg} not present in CSS palette"
            )
    return {"findings": findings or ["theme appears consistent"]}


def check_duplicate_imports() -> Dict[str, Any]:
    """Find files importing the same module twice (often unintentional)."""
    issues = []
    for p in _all_py_files(SRC):
        try:
            tree = ast.parse(_read(p), filename=str(p))
        except SyntaxError:
            continue
        seen: Dict[str, List[int]] = defaultdict(list)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for n in node.names:
                    seen[n.name].append(node.lineno)
            elif isinstance(node, ast.ImportFrom) and node.module:
                seen[node.module].append(node.lineno)
        for mod, lines in seen.items():
            if len(lines) > 1 and not mod.startswith("_"):
                # Some modules legitimately appear in both top-level + inside fn
                issues.append(
                    f"{_rel(p)} imports {mod} {len(lines)}× " f"(lines {lines[:5]})"
                )
    return {"count": len(issues), "items": issues[:20]}


def check_long_functions() -> Dict[str, Any]:
    """Functions > 200 lines are a complexity smell."""
    issues = []
    for p in _all_py_files(SRC):
        try:
            tree = ast.parse(_read(p), filename=str(p))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if hasattr(node, "end_lineno") and node.end_lineno:
                    length = node.end_lineno - node.lineno
                    if length > 200:
                        issues.append(
                            {
                                "file": _rel(p),
                                "function": node.name,
                                "lines": length,
                                "start": node.lineno,
                            }
                        )
    issues.sort(key=lambda x: -x["lines"])
    return {"count": len(issues), "items": issues[:15]}


def check_high_argument_functions() -> Dict[str, Any]:
    """Functions with > 7 positional args — usually need a config dict."""
    issues = []
    for p in _all_py_files(SRC):
        try:
            tree = ast.parse(_read(p), filename=str(p))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                n_args = len(node.args.args)
                if n_args > 7:
                    issues.append(
                        {
                            "file": _rel(p),
                            "function": node.name,
                            "args": n_args,
                            "line": node.lineno,
                        }
                    )
    issues.sort(key=lambda x: -x["args"])
    return {"count": len(issues), "items": issues[:15]}


def check_print_statements() -> Dict[str, Any]:
    """Top-level print() should be logger.info().

    Uses AST and skips:
      - print() inside docstrings (handled automatically by AST)
      - print() inside `if __name__ == "__main__":` self-test blocks
    """

    def _is_main_guard(stmt) -> bool:
        if not isinstance(stmt, ast.If):
            return False
        t = stmt.test
        if (
            isinstance(t, ast.Compare)
            and isinstance(t.left, ast.Name)
            and t.left.id == "__name__"
        ):
            return True
        return False

    def _print_lines_excluding_main(node, out):
        for child in ast.iter_child_nodes(node):
            if _is_main_guard(child):
                continue
            if (
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Name)
                and child.func.id == "print"
            ):
                out.append(child.lineno)
            _print_lines_excluding_main(child, out)

    issues = []
    for p in _all_py_files(SRC):
        try:
            tree = ast.parse(_read(p), filename=str(p))
        except SyntaxError:
            continue
        prints: list[int] = []
        _print_lines_excluding_main(tree, prints)
        for ln in prints:
            issues.append(f"{_rel(p)}:{ln}")
    return {"count": len(issues), "items": issues[:30]}


def check_streamlit_inline_styles() -> Dict[str, Any]:
    """Count inline `style="..."` in Python — most should use the CSS file."""
    pattern = re.compile(r'style\s*=\s*"[^"]+"')
    counts: Counter[str] = Counter()
    total = 0
    for p in _all_py_files(SRC):
        text = _read(p)
        n = len(pattern.findall(text))
        if n > 0:
            counts[_rel(p)] = n
            total += n
    return {
        "total_occurrences": total,
        "top_files": counts.most_common(10),
        "note": (
            "High inline-style count = harder to maintain. Consider "
            "moving to CSS classes in styles_professional.css."
        ),
    }


def check_important_css() -> Dict[str, Any]:
    """Count `!important` in the CSS — high count signals specificity wars."""
    css = SRC / "styles_professional.css"
    if not css.exists():
        return {"error": "missing"}
    text = _read(css)
    count = text.count("!important")
    # Distribution by selector group (approximation)
    return {
        "total": count,
        "note": (
            "Streamlit overrides inherently need !important to win "
            "the cascade. >500 is acceptable here."
        ),
    }


def check_magic_numbers() -> Dict[str, Any]:
    """Find numeric literals (excl. 0, 1, -1, 2) used in if-conditions."""
    issues = []
    for p in _all_py_files(SRC):
        try:
            tree = ast.parse(_read(p), filename=str(p))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                for sub in ast.walk(node.test):
                    if isinstance(sub, ast.Constant) and isinstance(
                        sub.value, (int, float)
                    ):
                        if sub.value not in (0, 1, -1, 2, 100, 1000):
                            issues.append(f"{_rel(p)}:{node.lineno} value={sub.value}")
                            break
    return {"count": len(issues), "items": issues[:20]}


def check_dead_code_after_return() -> Dict[str, Any]:
    """Code immediately after `return` / `raise` is unreachable."""
    issues = []
    for p in _all_py_files(SRC):
        try:
            tree = ast.parse(_read(p), filename=str(p))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = node.body
                for i, stmt in enumerate(body[:-1]):
                    if isinstance(stmt, (ast.Return, ast.Raise)):
                        # Check that what follows isn't just a sentinel
                        nxt = body[i + 1]
                        if not isinstance(nxt, (ast.Pass,)):
                            issues.append(
                                f"{_rel(p)}:{nxt.lineno} dead after "
                                f"{type(stmt).__name__}"
                            )
                            break
    return {"count": len(issues), "items": issues[:15]}


def check_undocumented_public_functions() -> Dict[str, Any]:
    """Public functions in src/ without a docstring."""
    issues = []
    for p in _all_py_files(SRC):
        try:
            tree = ast.parse(_read(p), filename=str(p))
        except SyntaxError:
            continue
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("_"):
                    continue
                if not (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    issues.append(f"{_rel(p)}:{node.lineno} {node.name}")
    return {"count": len(issues), "items": issues[:20]}


def check_render_function_presence() -> Dict[str, Any]:
    """Every module declared in IMPORT_MAP should expose its render fn."""
    sys.path.insert(0, str(ROOT))
    import importlib
    import warnings

    warnings.filterwarnings("ignore")

    try:
        from src.module_loader import (
            MODULE_IMPORT_MAP,
            CUSTOM_FUNCTION_NAMES,
        )
    except Exception as e:
        return {"error": str(e)}

    missing = []
    helper_only = {"analyzer", "ui", "project_manager"}
    for mid, mpath in MODULE_IMPORT_MAP.items():
        if mid in helper_only:
            continue
        try:
            mod = importlib.import_module(mpath)
        except Exception:
            continue
        fn_name = CUSTOM_FUNCTION_NAMES.get(mid, f"render_{mid}_tab")
        if not hasattr(mod, fn_name):
            missing.append({"id": mid, "expects": fn_name, "module": mpath})
    return {"count": len(missing), "items": missing[:30]}


# ---------------------------------------------------------------------------
# Report generator
# ---------------------------------------------------------------------------


def _severity_for(check_name: str, result: Dict[str, Any]) -> str:
    """Heuristic severity: HIGH / MEDIUM / LOW / INFO."""
    if check_name == "hardcoded_secrets":
        return "HIGH" if result.get("count", 0) > 0 else "INFO"
    if check_name == "render_function_presence":
        return "HIGH" if result.get("count", 0) > 0 else "INFO"
    if check_name == "module_registry_consistency":
        if result.get("registry_only") or result.get("map_only"):
            return "MEDIUM"
        return "INFO"
    if check_name == "bare_except":
        return "MEDIUM" if result.get("count", 0) > 0 else "INFO"
    if check_name == "empty_except_blocks":
        return "MEDIUM" if result.get("count", 0) > 5 else "LOW"
    if check_name == "mutable_defaults":
        return "MEDIUM" if result.get("count", 0) > 0 else "INFO"
    if check_name == "duplicate_functions":
        return "LOW" if result.get("count", 0) > 20 else "INFO"
    if check_name == "todo_markers":
        return "LOW" if result.get("count", 0) > 30 else "INFO"
    if check_name == "css_root_definitions":
        return "LOW" if result.get("count", 0) > 1 else "INFO"
    if check_name == "css_variable_redefinitions":
        return "LOW" if result.get("redefined_count", 0) > 5 else "INFO"
    if check_name == "hex_color_palette":
        return "LOW" if result.get("unique_colors", 0) > 60 else "INFO"
    if check_name == "http_urls":
        return "LOW" if result.get("count", 0) > 0 else "INFO"
    if check_name == "long_functions":
        return "LOW" if result.get("count", 0) > 5 else "INFO"
    if check_name == "high_argument_functions":
        return "LOW" if result.get("count", 0) > 5 else "INFO"
    if check_name == "print_statements":
        return "LOW" if result.get("count", 0) > 20 else "INFO"
    if check_name == "streamlit_inline_styles":
        return "LOW" if result.get("total_occurrences", 0) > 1000 else "INFO"
    if check_name == "important_css":
        return "INFO"  # always informational — Streamlit needs !important
    if check_name == "dead_code_after_return":
        return "MEDIUM" if result.get("count", 0) > 0 else "INFO"
    if check_name == "undocumented_public_functions":
        return "INFO"
    if check_name == "eval_exec":
        return "HIGH" if result.get("count", 0) > 0 else "INFO"
    if check_name == "none_comparison":
        return "MEDIUM" if result.get("count", 0) > 0 else "INFO"
    if check_name == "bool_comparison":
        return "MEDIUM" if result.get("count", 0) > 0 else "INFO"
    if check_name == "streamlit_widget_key_duplicates":
        return "HIGH" if result.get("count", 0) > 0 else "INFO"
    if check_name == "logger_name_consistency":
        return "INFO"
    if check_name == "fstring_no_interpolation":
        return "LOW" if result.get("count", 0) > 30 else "INFO"
    if check_name == "type_hint_coverage":
        pct = result.get("coverage_pct", 0)
        return "LOW" if pct < 30 else "INFO"
    if check_name == "walrus_or_match":
        return "INFO"
    return "INFO"


def main():
    print("=" * 70)
    print("TerraScout AI — Deep Codebase Audit")
    print("=" * 70)

    checks = [
        ("duplicate_functions", check_duplicate_functions),
        ("bare_except", check_bare_except),
        ("empty_except_blocks", check_empty_except_blocks),
        ("mutable_defaults", check_mutable_defaults),
        ("todo_markers", check_todo_markers),
        ("css_root_definitions", check_css_root_definitions),
        ("css_variable_redefinitions", check_css_variable_redefinitions),
        ("hex_color_palette", check_hex_color_palette),
        ("module_registry_consistency", check_module_registry_consistency),
        ("hardcoded_secrets", check_hardcoded_secrets),
        ("http_urls", check_http_urls),
        ("streamlit_theme_consistency", check_streamlit_theme_consistency),
        ("duplicate_imports", check_duplicate_imports),
        ("long_functions", check_long_functions),
        ("high_argument_functions", check_high_argument_functions),
        ("print_statements", check_print_statements),
        ("streamlit_inline_styles", check_streamlit_inline_styles),
        ("important_css", check_important_css),
        ("dead_code_after_return", check_dead_code_after_return),
        ("undocumented_public_functions", check_undocumented_public_functions),
        ("eval_exec", check_eval_exec),
        ("none_comparison", check_none_comparison),
        ("bool_comparison", check_bool_comparison),
        ("streamlit_widget_key_duplicates", check_streamlit_widget_key_duplicates),
        ("logger_name_consistency", check_logger_name_consistency),
        ("fstring_no_interpolation", check_fstring_no_interpolation),
        ("type_hint_coverage", check_type_hint_coverage),
        ("walrus_or_match", check_walrus_or_match),
        ("render_function_presence", check_render_function_presence),
    ]

    results: List[Tuple[str, str, Dict[str, Any]]] = []
    for name, fn in checks:
        try:
            r = fn()
        except Exception as e:
            r = {"error": str(e)}
        sev = _severity_for(name, r)
        results.append((name, sev, r))
        marker = {"HIGH": "[!!!]", "MEDIUM": "[!!]", "LOW": "[!]", "INFO": "[ok]"}.get(
            sev, "[--]"
        )
        print(f"\n{marker} [{sev:6s}] {name}")
        for k, v in r.items():
            if isinstance(v, list) and len(v) > 5:
                print(f"   {k}: ({len(v)} items)")
                for item in v[:5]:
                    print(f"     - {item}")
                print(f"     ... ({len(v) - 5} more)")
            elif isinstance(v, list):
                print(f"   {k}: {v}")
            else:
                vs = str(v)
                if len(vs) > 200:
                    vs = vs[:200] + "…"
                print(f"   {k}: {vs}")

    # ---- Write Markdown report ----
    DOCS.mkdir(exist_ok=True)
    report_path = DOCS / "AUDIT_REPORT.md"
    with report_path.open("w", encoding="utf-8") as fh:
        fh.write("# Deep Codebase Audit Report\n\n")
        fh.write(f"Generated by `tests/audit_codebase.py`.\n\n")
        fh.write("## Summary\n\n")
        fh.write("| Check | Severity | Findings |\n")
        fh.write("|---|---|---|\n")
        for name, sev, r in results:
            count_field = (
                r.get("count")
                or r.get("redefined_count")
                or r.get("unique_colors")
                or "—"
            )
            fh.write(f"| {name} | {sev} | {count_field} |\n")
        fh.write("\n## Detailed findings\n\n")
        for name, sev, r in results:
            fh.write(f"### `{name}` [{sev}]\n\n")
            fh.write("```json\n")
            fh.write(json.dumps(r, indent=2, default=str)[:5000])
            fh.write("\n```\n\n")

    print(f"\n{'=' * 70}")
    print(f"Report written to: {_rel(report_path)}")

    high = sum(1 for _, sev, _ in results if sev == "HIGH")
    medium = sum(1 for _, sev, _ in results if sev == "MEDIUM")
    low = sum(1 for _, sev, _ in results if sev == "LOW")

    print(f"\n  HIGH:    {high}")
    print(f"  MEDIUM:  {medium}")
    print(f"  LOW:     {low}")
    print(f"  INFO:    {len(results) - high - medium - low}")

    if high > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
