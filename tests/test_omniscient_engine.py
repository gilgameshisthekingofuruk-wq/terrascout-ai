"""
Omniscient engine tests — 5 fusion algorithm helpers.

Run: python -m pytest tests/test_omniscient_engine.py -v
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest


@pytest.fixture(scope="module")
def oe():
    from src import omniscient_engine

    return omniscient_engine


# ---------------------------------------------------------------------------
# Linear algebra helpers
# ---------------------------------------------------------------------------


def test_dot_product(oe):
    assert oe._dot([1, 2, 3], [4, 5, 6]) == 32  # 4+10+18


def test_dot_product_zeros(oe):
    assert oe._dot([0, 0, 0], [1, 2, 3]) == 0


def test_norm_unit_vector(oe):
    assert oe._norm([1, 0, 0]) == 1.0


def test_norm_3_4_5(oe):
    """Pythagorean (3, 4) → 5."""
    assert oe._norm([3, 4]) == 5.0


def test_norm_zero(oe):
    assert oe._norm([0, 0, 0]) == 0.0


# ---------------------------------------------------------------------------
# Rank + Spearman
# ---------------------------------------------------------------------------


def test_rank_data_basic(oe):
    """Rank the values."""
    ranks = oe._rank_data([10, 20, 30])
    # Smallest = rank 1
    assert ranks[0] == 1
    assert ranks[1] == 2
    assert ranks[2] == 3


def test_rank_data_reverse(oe):
    ranks = oe._rank_data([30, 20, 10])
    assert ranks[0] == 3
    assert ranks[2] == 1


def test_rank_ties(oe):
    """Tied values share average rank."""
    ranks = oe._rank_data([10, 10, 30])
    # Both tied at average rank 1.5
    assert abs(ranks[0] - ranks[1]) < 0.01
    assert ranks[2] > ranks[0]


def test_spearman_perfect_positive(oe):
    """Perfect monotonic increasing → ρ = 1."""
    x = [1, 2, 3, 4, 5]
    y = [10, 20, 30, 40, 50]
    rho = oe._spearman_corr(x, y)
    assert abs(rho - 1.0) < 0.01


def test_spearman_perfect_negative(oe):
    """Perfect monotonic decreasing → ρ = -1."""
    x = [1, 2, 3, 4, 5]
    y = [50, 40, 30, 20, 10]
    rho = oe._spearman_corr(x, y)
    assert abs(rho - (-1.0)) < 0.01


def test_spearman_independent(oe):
    """Random-ish data → low |ρ|."""
    x = [1, 2, 3, 4, 5]
    y = [3, 1, 4, 1, 5]
    rho = oe._spearman_corr(x, y)
    assert abs(rho) < 1.0


# ---------------------------------------------------------------------------
# Grade
# ---------------------------------------------------------------------------


def test_grade_top(oe):
    """Top scores → A+."""
    assert oe._grade(95).startswith("A")


def test_grade_pass(oe):
    """Mid score → C/B."""
    g = oe._grade(75)
    assert g[0] in ("A", "B", "C")


def test_grade_fail(oe):
    """Low score → D/F."""
    g = oe._grade(20)
    assert g[0] in ("D", "F")


# ---------------------------------------------------------------------------
# Safe float
# ---------------------------------------------------------------------------


def test_safe_float_valid(oe):
    assert oe._safe_float(3.14) == 3.14


def test_safe_float_string(oe):
    assert oe._safe_float("3.14") == 3.14


def test_safe_float_garbage(oe):
    assert oe._safe_float("not a number") == 0.0


def test_safe_float_none(oe):
    assert oe._safe_float(None) == 0.0


def test_safe_float_custom_default(oe):
    assert oe._safe_float("garbage", default=42.0) == 42.0


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------


def test_module_exposes_5_main_algorithms(oe):
    """The 5 fusion algorithms are public callables."""
    expected_fns = [
        "tensor_decomposition",
        "enhanced_evidence_fusion",
        "copula_dependency_analysis",
        "evidential_reasoning_synthesis",
        "mcgdm_synthesis",
    ]
    for name in expected_fns:
        assert hasattr(oe, name), f"Missing fusion algorithm: {name}"
        assert callable(getattr(oe, name))


def test_compute_omniscient_assessment_callable(oe):
    """Master orchestrator is callable."""
    assert callable(oe.compute_omniscient_assessment)


def test_search_and_visualize_callable(oe):
    """Keyword search across results is callable."""
    assert callable(oe.search_and_visualize)
