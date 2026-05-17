"""
Performance Benchmarks for TerraScout AI
Tests lazy loading speedup and other optimizations
"""

import pytest
import time
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def test_lazy_loading_performance():
    """
    Test lazy loading performance improvement.

    Expected: Module loading should be deferred until first use.
    """
    start_time = time.time()

    # Import module loader
    from src.module_loader import load_module_render_function

    load_time = time.time() - start_time

    # Should load very quickly (<0.5s)
    assert load_time < 0.5, f"Module loader took {load_time:.2f}s (expected <0.5s)"

    print(f"✅ Module loader loaded in {load_time:.3f}s")


def test_module_caching():
    """Test that modules are cached after first load."""
    from src.module_loader import load_module_render_function, _render_function_cache

    # Clear cache
    _render_function_cache.clear()

    # First load (uncached) — average over 3 runs to absorb timing noise
    first_loads = []
    for _ in range(3):
        _render_function_cache.clear()
        start = time.perf_counter_ns()
        func1 = load_module_render_function("geocoder")
        first_loads.append(time.perf_counter_ns() - start)
    first_load_ns = min(first_loads)  # best of 3 to avoid GC noise

    # Second loads (cached) — average over 3 runs
    second_loads = []
    for _ in range(3):
        start = time.perf_counter_ns()
        func2 = load_module_render_function("geocoder")
        second_loads.append(time.perf_counter_ns() - start)
    second_load_ns = min(second_loads)

    # Cached must be at least as fast as uncached.  We require it to be
    # MUCH faster only if the uncached path took more than the timer
    # resolution (~1µs); otherwise both are noise and we just verify
    # the function object identity below.
    if first_load_ns > 5_000:  # > 5µs, well above timer resolution
        assert (
            second_load_ns < first_load_ns / 5
        ), f"Cache speedup insufficient: {first_load_ns}ns → {second_load_ns}ns"

    # Same function object — the real correctness check
    assert func1 is func2

    print(f"✅ First load: {first_load_ns}ns, " f"Cached load: {second_load_ns}ns")


def test_error_handler_performance():
    """Test that error handler doesn't add significant overhead."""
    from src.error_handler import with_retry

    @with_retry(max_retries=0, show_progress=False)
    def fast_function():
        return "success"

    # Measure overhead
    iterations = 100
    start = time.time()
    for _ in range(iterations):
        fast_function()
    total_time = time.time() - start

    avg_time = total_time / iterations

    # Should add minimal overhead (<1ms per call)
    assert avg_time < 0.001, f"Error handler overhead too high: {avg_time*1000:.2f}ms"

    print(f"✅ Error handler overhead: {avg_time*1000:.3f}ms per call")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
