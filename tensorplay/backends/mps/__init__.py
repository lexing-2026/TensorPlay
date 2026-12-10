# mypy: allow-untyped-defs
"""MPS backend property helpers.

Answers the questions asked of the Metal backend before any tensor exists:
whether this build carries MPS code at all, whether a Metal device can be used
right now, which macOS release the process runs on, and how to name the device
and count its GPU cores.
"""

import platform
import sys
from functools import lru_cache

import tensorplay


__all__ = [
    "get_core_count",
    "get_name",
    "is_built",
    "is_available",
    "is_macos13_or_newer",
    "is_macos_or_newer",
]


def is_built() -> bool:
    r"""Return whether this build carries MPS support.

    A true answer does not mean a Metal device is usable; it only means this
    binary could drive one on a machine that has it.
    """
    # A binary older than this flag reports nothing, and no MPS support can be
    # claimed for it.
    return bool(getattr(tensorplay._C, "_has_mps", False))


@lru_cache
def is_available() -> bool:
    r"""Return a bool indicating if MPS is currently available."""
    return bool(tensorplay._C._mps.is_available())


@lru_cache
def is_macos_or_newer(major: int, minor: int) -> bool:
    r"""Return a bool indicating whether the process runs on the given macOS
    release or newer."""
    if sys.platform != "darwin":
        return False
    release = platform.mac_ver()[0]
    if not release:
        return False
    major_text, _, rest = release.partition(".")
    minor_text = rest.partition(".")[0] or "0"
    try:
        running = (int(major_text), int(minor_text))
    except ValueError:
        return False
    return running >= (major, minor)


@lru_cache
def is_macos13_or_newer(minor: int = 0) -> bool:
    r"""Return a bool indicating whether MPS is running on macOS 13 or newer."""
    return is_macos_or_newer(13, minor)


@lru_cache
def get_name() -> str:
    r"""Return the Metal device name."""
    return tensorplay._C._mps.get_device_name()


@lru_cache
def get_core_count() -> int:
    r"""Return the GPU core count.

    One core holds 16 execution units of 8 ALUs each, so a single core can run
    3072 threads concurrently.
    """
    # Absent from extensions older than this binding, where no core count can
    # be reported.
    binding = getattr(tensorplay._C._mps, "get_core_count", None)
    if binding is None:
        return 0
    return int(binding())
