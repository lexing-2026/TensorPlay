# mypy: allow-untyped-defs
r"""Vulkan namespace and runtime helpers.

This package exposes device-memory accounting for the Vulkan backend.  It is
importable even when the backend is not built, in which case
:func:`is_available` reports ``False`` and the counters read zero.  With an
extension that predates these bindings the counters raise ``RuntimeError``
instead, so importing the package never fails on a stale build.
"""

import tensorplay

from . import memory as memory
from .memory import (
    empty_cache,
    max_memory_allocated,
    max_memory_cached,
    max_memory_reserved,
    memory_allocated,
    memory_cached,
    memory_reserved,
    memory_stats,
    reset_accumulated_memory_stats,
    reset_peak_memory_stats,
    synchronize,
)

__all__ = [
    "empty_cache",
    "is_available",
    "memory",
    "memory_allocated",
    "memory_cached",
    "memory_reserved",
    "memory_stats",
    "max_memory_allocated",
    "max_memory_cached",
    "max_memory_reserved",
    "reset_accumulated_memory_stats",
    "reset_peak_memory_stats",
    "synchronize",
]


def is_available() -> bool:
    r"""Return whether the Vulkan backend is available in this build."""
    try:
        return tensorplay.is_vulkan_available()
    except (AttributeError, NotImplementedError):
        return False