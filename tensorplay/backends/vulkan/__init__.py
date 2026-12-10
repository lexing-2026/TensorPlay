# mypy: allow-untyped-defs
"""Vulkan backend property helpers.

Whether this build carries the backend at all, and whether an adapter could be
claimed right now.  The runtime answer is the one the operator surface and the
``tensorplay.vulkan`` device module already give; this module keeps it next to
the other backend flags.
"""

from functools import lru_cache

import tensorplay


__all__ = [
    "is_built",
    "is_available",
]


def is_built() -> bool:
    r"""Return whether this build carries Vulkan support.

    A true answer does not mean an adapter is usable; it only means this binary
    could drive one on a machine that has it.
    """
    # A binary older than this flag reports nothing, and no Vulkan support can
    # be claimed for it.
    return bool(getattr(tensorplay._C, "_has_vulkan", False))


@lru_cache
def is_available() -> bool:
    r"""Return a bool indicating if Vulkan is currently available."""
    return bool(tensorplay.is_vulkan_available())
