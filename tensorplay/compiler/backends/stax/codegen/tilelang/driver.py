"""What the TileLang emitter needs to know about the machine it writes for.

TileLang is a tile-level language: a kernel is written as a Python function
that describes blocks of work over tensor tiles, and a backend turns that
description into whatever the accelerator runs -- source for a graphics
processor, and, on the builds that carry them, source for the domestic
accelerators whose programmes are written as tiles rather than as threads.

Three things are decided here rather than in the emitter:

* whether TileLang is installed and loadable at all, so that asking for this
  emitter without it is a named failure instead of an import error deep in a
  compile;
* which target a device maps to, because the language is the same on every
  one of them and only that mapping differs;
* how a region's flat index space is cut into blocks, which is a property of
  the machine rather than of the region.

Everything read from the environment is read per call: a run that changes a
setting between two compiles gets the setting it asked for on the second one.
"""

from __future__ import annotations

import functools
import importlib.util

__all__ = [
    "block_size",
    "debug",
    "fold_block",
    "fold_threads",
    "gemm",
    "has_tilelang",
    "require_tilelang",
    "strict",
    "target_for_device",
    "threads",
]

#: The names devices go by, and the target each of them is written for.
#: A device whose name is absent has no TileLang backend here, which is a
#: refusal at the point a kernel would be written rather than a wrong guess.
_DEVICE_TARGETS = {
    "cuda": "cuda",
    "hip": "hip",
    "rocm": "hip",
    "npu": "npu",
    "ascend": "npu",
}

#: The block of elements one kernel launch covers when nothing says otherwise.
_DEFAULT_BLOCK = 1024

#: The threads one such launch is asked for.  The block is distributed over
#: them, so the two are chosen together: a block no larger than the threads
#: leaves each thread one element and costs a launch for very little work.
_DEFAULT_THREADS = 256


def has_tilelang() -> bool:
    """Whether the TileLang package is installed, without importing it."""

    return importlib.util.find_spec("tilelang") is not None


@functools.cache
def _load() -> tuple[bool, str]:
    """Load TileLang once, and remember what loading it said.

    A package can be installed and still fail to load -- its native libraries
    built against another runtime -- and that is as unusable as one that is not
    there.  The message is kept with the verdict so the failure can be reported
    where the emitter is chosen.
    """

    if not has_tilelang():
        return False, "tilelang is not installed"
    try:
        # The package preloads its tensor runtime on import; that ordering is
        # its own business and is left to it.
        import tilelang  # noqa: F401

        import tilelang.language  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - any failure is a failed load
        return False, f"{type(exc).__name__}: {exc}"
    return True, ""


def require_tilelang() -> None:
    """Refuse to write TileLang kernels when TileLang cannot be loaded.

    The refusal names the package and what loading it said, because the two
    answers a caller can act on are "install it" and "the install is broken",
    and which one applies is what the message has to carry.
    """

    ok, why = _load()
    if not ok:
        raise RuntimeError(
            "selected the stax TileLang backend, which needs the `tilelang` "
            f"package, but it cannot be used here ({why}). Install it with "
            "`pip install tilelang` or select another backend with "
            "TP_CUDA_BACKEND=triton."
        )


def _positive(value, default: int) -> int:
    """A count as a setting may state it, or the default when it states none."""

    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return number if number > 0 else default


def _settings():
    """The section these switches live in, read where they are used."""

    from ... import config

    return config.tilelang


def block_size() -> int:
    """The flat block one launch covers, as this run asked for."""

    return _positive(_settings().block, _DEFAULT_BLOCK)


def threads() -> int:
    """The threads one launch is asked for, as this run asked for."""

    return _positive(_settings().threads, _DEFAULT_THREADS)


def strict() -> bool:
    """Whether a region this emitter cannot write is a failure or a fallback.

    A region it cannot write is normally handed to the other writer, which is
    what makes this backend usable while it covers part of the language.  A
    caller that wants to know whether a program really ran through TileLang
    asks for strict, and then a fallback is not silent but fatal.
    """

    return bool(_settings().strict)


def debug() -> bool:
    """Whether each written programme is reported as it is written."""

    return bool(_settings().debug)


def fold_block() -> int:
    """How many outputs one launch of a fold covers, or nothing to be told."""

    return max(0, _positive(_settings().fold_block, 0)) if _settings().fold_block else 0


def fold_threads() -> int:
    """How many threads one launch of a fold is asked for, or nothing to be told."""

    value = _settings().fold_threads
    return _positive(value, 0) if value else 0


def gemm() -> bool:
    """Whether a product is written here rather than left to the library call.

    A product written here is a tiled programme over shared memory, which is
    what makes a domestic target -- whose library call this backend has no
    binding for -- able to run one.  A run that wants the library call turns it
    off and the product falls back with the rest.
    """

    return bool(_settings().gemm)


def target_for_device(device) -> str | None:
    """The TileLang target a device is written for, where there is one.

    The name from the environment wins: a machine that runs one accelerator
    through another's runtime says which by setting it.  Otherwise the device
    kind decides, and a kind this table does not name has no target here.
    """

    override = _settings().target
    if override:
        return override
    kind = getattr(device, "type", device)
    if not isinstance(kind, str):
        kind = str(kind)
    return _DEVICE_TARGETS.get(kind)
