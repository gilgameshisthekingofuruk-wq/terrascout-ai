"""Shared canonical helpers used across TerraScout AI lab modules.

This package centralises duplicated numerical / scientific primitives so
individual lab files can import a single, well-tested implementation
instead of redefining them locally.

Currently exposed:
    algorithms - 14 canonical numerical helpers identified by Agent B16.
"""

from . import algorithms  # noqa: F401

__all__ = ["algorithms"]
