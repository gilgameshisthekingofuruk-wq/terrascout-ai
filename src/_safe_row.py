"""
Safe row-access helpers for `df.iterrows()` loops.

Many modules iterate DataFrames with `for _, row in df.iterrows():` and
then index columns directly: `row["latitude"]`. If the DataFrame schema
drifts (older `@st.cache_data` results, fallback empty frames, upstream
column-name changes), `row["..."]` raises `KeyError` and crashes the
whole tab.

`safe_iterrows(df)` yields the same (index, row) pairs but wraps each
row in a `_SafeRow` proxy whose `__getitem__` returns a safe default
("" for strings, 0.0 for numerics, None for everything else) instead
of raising. The proxy forwards all other Series attributes/methods
(`.get`, `.to_dict`, `.iloc`, etc.) untouched.

This converts hard crashes into visible "missing data" cells without
requiring a rewrite of every call site.
"""

from __future__ import annotations

import logging
from typing import Any, Iterator, Mapping, Optional, Tuple  # noqa: F401

import pandas as pd

logger = logging.getLogger(__name__)

_WARNED_KEYS: set = set()


class _SafeRow:
    """Series proxy returning safe defaults for missing keys."""

    __slots__ = ("_s",)

    def __init__(self, s: pd.Series) -> None:
        object.__setattr__(self, "_s", s)

    def __getitem__(self, key: Any) -> Any:
        s = self._s
        try:
            return s[key]
        except (KeyError, IndexError):
            wkey = (id(s.index), str(key))
            if wkey not in _WARNED_KEYS:
                _WARNED_KEYS.add(wkey)
                logger.warning(
                    "safe_iterrows: missing column %r; columns=%s",
                    key, list(s.index),
                )
            # Pick a sensible default by likely type
            kl = str(key).lower()
            if any(t in kl for t in ("lat", "lon", "depth", "elev", "alt", "mag",
                                      "value", "score", "count", "size", "dist",
                                      "year", "amount", "rate", "pct", "percent",
                                      "duration", "freq", "temp", "press")):
                return 0.0
            return ""

    def __setitem__(self, key: Any, value: Any) -> None:
        self._s[key] = value

    def __contains__(self, key: Any) -> bool:
        return key in self._s.index

    def __iter__(self) -> Iterator:
        return iter(self._s)

    def __len__(self) -> int:
        return len(self._s)

    def __repr__(self) -> str:
        return f"_SafeRow({self._s!r})"

    def get(self, key: Any, default: Any = None) -> Any:
        try:
            if key in self._s.index:
                return self._s[key]
        except Exception:  # noqa: BLE001
            pass
        return default

    def __getattr__(self, name: str) -> Any:
        return getattr(self._s, name)


def safe_iterrows(df: pd.DataFrame) -> Iterator[Tuple[Any, _SafeRow]]:
    """Like `df.iterrows()` but yields `_SafeRow`-wrapped rows."""
    if df is None or len(df) == 0:
        return
    for idx, row in df.iterrows():
        yield idx, _SafeRow(row)


__all__ = ["safe_iterrows", "_SafeRow"]
