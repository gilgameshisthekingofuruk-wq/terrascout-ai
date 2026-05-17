"""
Master test runner — runs the full suite and produces a one-line summary.

Run:
    python -m tests.run_all
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    print("=" * 70)
    print("TerraScout AI — Master Test Runner")
    print("=" * 70)

    py = sys.executable

    # 1. Smoke harness
    print("\n[1/2] Smoke harness ...")
    r1 = subprocess.run(
        [py, "-W", "ignore", "-m", "tests.test_smoke"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    smoke_ok = r1.returncode == 0
    smoke_out = r1.stdout.strip().splitlines()
    smoke_summary = next(
        (l for l in smoke_out if l.startswith("All ") or l.endswith("FAIL(S):")),
        smoke_out[-1] if smoke_out else "<no output>",
    )

    # 2. Pytest suite
    print("\n[2/2] Pytest suite ...")
    r2 = subprocess.run(
        [
            py,
            "-W",
            "ignore",
            "-m",
            "pytest",
            "tests/",
            "-v",
            "--tb=short",
            "-q",
            "--ignore=tests/test_smoke.py",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    pytest_ok = r2.returncode == 0
    pytest_out = r2.stdout.strip().splitlines()
    pytest_summary = next(
        (
            l
            for l in reversed(pytest_out)
            if "passed" in l.lower() or "failed" in l.lower() or "error" in l.lower()
        ),
        "<no summary>",
    )

    # ----- Final report -----
    print("\n" + "=" * 70)
    print("FINAL")
    print("=" * 70)
    print(f"  Smoke  [{'PASS' if smoke_ok else 'FAIL'}]  {smoke_summary}")
    print(f"  Pytest [{'PASS' if pytest_ok else 'FAIL'}]  {pytest_summary}")

    if not smoke_ok or not pytest_ok:
        print("\nDetails:")
        if not smoke_ok:
            print("  Smoke stderr:")
            print(r1.stderr[:1000])
        if not pytest_ok:
            print("  Pytest stdout (tail):")
            print("\n".join(pytest_out[-30:]))
        sys.exit(1)

    print("\nALL TESTS OK")


if __name__ == "__main__":
    main()
