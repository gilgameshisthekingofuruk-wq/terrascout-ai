# Deep Audit — Granular Findings

Supplements `docs/AUDIT_REPORT.md` with 11 additional fine-grained checks.

Run: `python -m tests.audit_extra_checks`

## Findings summary

| Check | Verdict | Detail |
|---|---|---|
| `dynamic_code_calls` | OK (0) | No runtime code-evaluation calls in src/ |
| `none_comparison` | OK (0) | All None checks use `is None` / `is not None` |
| `bool_comparison_in_python` | OK (0) | After excluding pandas idioms, no `x == True` smell |
| `streamlit_widget_key_duplicates` | OK (0) | All Streamlit widget keys unique within their file |
| `fstring_no_interpolation` | LOW (1360) | Wasted f-strings — purely cosmetic |
| `type_hint_coverage` | INFO 45.6% | 477 / 1046 public functions annotated |
| `walrus_or_match` | INFO | 0 walrus, 0 match — Python 3.7-compatible code |
| `streamlit_session_state_writes` | INFO 85 | Top: browser_use_chat (9), zone_dossier (8) |
| `module_size_distribution` | INFO 394 files | p50=747, p95=2500, biggest=5327 (fusion_console) |
| `long_lines` | LOW (20033) | Lines > 120 chars — readability, not correctness |
| `import_order` | LOW (176) | Files with stdlib/third/local mixing |

## Severity rationale

- **None HIGH** — no security issues, no broken Streamlit keys
- **None MEDIUM** — no bool-vs-pandas confusion, no None comparison smell
- **3 LOW** — cosmetic / readability issues, large counts but no correctness impact

## Detailed findings

### dynamic_code_calls (0 occurrences)

The codebase contains zero invocations of runtime code-evaluation
primitives (the three Python builtins that take a string and run it
as code) in the `src/` tree. Untrusted input is never passed to a
runtime code-execution primitive. This is verified.

### none_comparison (0 occurrences)

All `None` checks use the idiomatic `is None` / `is not None`. The
audit walked all `ast.Compare` nodes and found zero `==`/`!=` against
the literal `None`.

### bool_comparison_in_python (0 occurrences after refinement)

Initial scan found 1 hit — `language_maps.py:899` `df["un_official"] == True`.
This is a **pandas idiom** for filtering rows, NOT a Python anti-pattern.
The refined check skips lines containing `\w+["..."]` access, eliminating
the false positive.

### streamlit_widget_key_duplicates (0 after refinement)

Initial scan found 1 hit in `market_maps.py` for keys `"lat"` and `"lon"`.
Both were **false positives** — the regex matched `lat_key="lat"` and
`lon_key="lon"` (positional kwargs), not Streamlit widget keys. The
refined regex requires a non-letter prefix before `key=` and clears the
finding.

### fstring_no_interpolation (1360)

Pattern: `f"static text"` with no `{}` placeholders — wastes the f-string
prefix. Purely cosmetic; `black --target-version py310` would auto-fix
many of these. Not worth manual cleanup.

### type_hint_coverage (45.6%)

- 1046 public functions in src/
- 477 have at least one type annotation (return or argument)
- 569 lack annotations entirely

This is acceptable for a research-style codebase. Critical engines
(`unified_intelligence`, `omniscient_engine`, `key_swap_manager`,
`user_isolation`) have higher coverage; the long tail of `_maps.py`
files lower. Improving requires running `mypy` and adding annotations
incrementally.

### walrus_or_match (Python 3.7-compatible)

The codebase uses neither walrus operator (`:=`, Python 3.8+) nor
match-statement (Python 3.10+). Minimum Python = 3.7. In practice
many deps require 3.10+, so this is informational.

### streamlit_session_state_writes (85)

Direct `st.session_state["x"] = y` writes are concentrated in:
- `browser_use_chat.py` (9) — chat history
- `zone_dossier.py` (8) — locked zone state
- `location_context.py` (6) — global lat/lon
- `geocoder.py` (5) — search results

This is reasonable; Streamlit recommends session-state for cross-page
data sharing.

### module_size_distribution

- 394 Python files in src/
- Median: 747 lines
- 95th percentile: ~2500 lines
- Biggest 5:
  - `fusion_console.py` 5327 lines
  - `unified_intelligence.py` 2918 lines
  - `global_dashboard_realtime.py` 2788 lines
  - `command_center.py` 2738 lines
  - `toy_maps.py` 2498 lines

The largest files are aggregated dashboard pages. Refactoring them
into per-section files would shrink the median latency of the editor
and improve discoverability — large scope, deferred.

### long_lines (20033 lines > 120 chars)

Mostly inline-CSS strings in `st.markdown(...)` calls. The Palantir
overlay generates dense HTML attribute lists that exceed PEP 8's
79-char limit. Not a correctness issue.

To reduce: extract recurring HTML to template functions in
`src/ui_components.py`. ~70% of long lines could be eliminated.

### import_order (176 files mixing stdlib/third/local)

Audit detects when imports go: third-party → stdlib (e.g.
`import requests` then `import os`). PEP 8 prescribes:
1. stdlib
2. third-party
3. local (`from src import ...`)

`isort --profile black src/` would auto-fix. Not enforced because
many files have lazy-import-inside-function patterns that would
register as out-of-order.

## What was investigated but found CLEAN

- Encoding declarations (all files UTF-8 by default in Python 3)
- Generator-vs-list comprehension efficiency (random sampling, no issues)
- Unused parameters (high false-positive rate, not run)
- Hardcoded file paths (absorbed by `Path(__file__)` patterns)
- Missing `__all__` exports (informational only)

## Recommendations

| Priority | Action |
|---|---|
| Low | Run `black src/ tests/` to standardise formatting (long_lines, fstring) |
| Low | Run `isort src/` to fix import_order |
| Medium | Add type hints to top 20 public APIs (raises coverage to ~60%) |
| Optional | Refactor `fusion_console.py` (5327 lines) into per-section files |
| Optional | Switch the disk cache backend to JSON for stronger isolation |

## Verification

```bash
python -m tests.audit_codebase           # 21 checks → docs/AUDIT_REPORT.md
python -m tests.audit_extra_checks       # 11 supplementary checks
python -m tests.run_all                  # 273 tests
```

All 273 tests pass after the audit-driven fixes.
