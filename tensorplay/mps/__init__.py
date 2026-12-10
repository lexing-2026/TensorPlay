# mypy: allow-untyped-defs
r"""MPS (Metal Performance Shaders) namespace and runtime helpers.

This package adds support for MPS tensor types on Apple silicon.

It is lazily initialized, so you can always import it, and use
:func:`is_available()` to determine if your system supports MPS.
"""

import threading
from typing import Any, Optional

import tensorplay
import tensorplay._C
from tensorplay._C import Device
from tensorplay._C import _mps as _lmps

from . import profiler as profiler
from .event import Event
from .streams import (
    Stream,
    StreamContext,
    current_stream,
    default_stream,
    set_stream,
    stream,
)

_initialized = False
_tls = threading.local()
_initialization_lock = threading.Lock()


def _lazy_init() -> None:
    global _initialized
    if _initialized:
        return
    with _initialization_lock:
        if _initialized:
            return
        _initialized = True


def is_available() -> bool:
    r"""Return a bool indicating if MPS is currently available."""
    return _lmps.is_available()


def device_count() -> int:
    r"""Return the number of MPS devices available."""
    return _lmps.device_count()


def current_device() -> int:
    r"""Return the index of a currently selected device."""
    _lazy_init()
    return _lmps.current_device()


def synchronize(device: Any = None) -> None:
    r"""Wait for all kernels in all streams on the MPS device to complete.

    Args:
        device (tensorplay.Device or int, optional): device for which to synchronize.
            MPS exposes a single device, so this argument is accepted for API
            compatibility and defaults to device 0.
    """
    _lazy_init()
    if isinstance(device, int):
        idx = device
    elif isinstance(device, Device):
        idx = device.index
    elif device is None:
        idx = -1
    else:
        raise TypeError(f"Invalid device: {device!r}")
    return _lmps.synchronize(idx)


def memory_allocated(device: Any = None) -> int:
    r"""Return the current memory allocated by tensors on the MPS device.

    Args:
        device (tensorplay.Device or int, optional): accepted for API compatibility.
    """
    _lazy_init()
    return _lmps.memory_allocated(_get_device_index(device, optional=True))


def memory_reserved(device: Any = None) -> int:
    r"""Return the current reserved memory on the MPS device.

    Args:
        device (tensorplay.Device or int, optional): accepted for API compatibility.
    """
    _lazy_init()
    return _lmps.memory_reserved(_get_device_index(device, optional=True))


def empty_cache() -> None:
    r"""Release all unoccupied cached memory currently held by the caching
    allocator so that those can be used by other GPU applications.
    """
    _lazy_init()
    return _lmps.empty_cache()


def set_per_process_memory_fraction(fraction) -> None:
    r"""Cap how much device memory this process may allocate through the MPS allocator.

    The allowed size is ``fraction`` multiplied by the device's recommended
    maximum working set (``recommended_max_memory()``). An allocation that
    would cross the cap raises an out-of-memory error, after the allocator has
    first released every cached buffer it can.

    Args:
        fraction (float): Range ``0`` to ``2``. Passing ``0`` means unlimited,
            and values above ``1.0`` allow going past the device's recommended
            working set.
    """
    if not isinstance(fraction, float):
        raise TypeError("Invalid type for fraction argument, must be `float`")
    if fraction < 0 or fraction > 2:
        raise ValueError(f"Invalid fraction value: {fraction}. Allowed range: 0~2")
    _lazy_init()
    _lmps.set_memory_fraction(fraction)


def current_allocated_memory() -> int:
    r"""Return the memory occupied by live tensors, in bytes.

    Cached buffers held by the allocator are not counted; use
    :func:`driver_allocated_memory` for the figure that includes them.
    """
    _lazy_init()
    return _lmps.current_allocated_memory()


def driver_allocated_memory() -> int:
    r"""Return the total memory Metal has allocated for this process, in bytes.

    This includes the allocator's cached buffers as well as allocations made
    by Metal frameworks outside it.
    """
    _lazy_init()
    return _lmps.driver_allocated_memory()


def recommended_max_memory() -> int:
    r"""Return the device's recommended maximum working set, in bytes."""
    _lazy_init()
    return _lmps.recommended_max_memory()


def max_memory_allocated() -> int:
    r"""Return the peak memory occupied by live tensors since the last reset, in bytes."""
    _lazy_init()
    return _lmps.peak_memory_allocated()


def max_memory_reserved() -> int:
    r"""Return the peak memory Metal has allocated for this process, cache included."""
    _lazy_init()
    return _lmps.peak_memory_reserved()


def reset_peak_memory_stats() -> None:
    r"""Reset the peaks reported by :func:`max_memory_allocated` and
    :func:`max_memory_reserved` to their current values."""
    _lazy_init()
    _lmps.reset_peak_memory_stats()


def get_per_process_memory_fraction() -> float:
    r"""Return the fraction set by :func:`set_per_process_memory_fraction`.

    ``0.0`` means no cap, which is the default.
    """
    _lazy_init()
    return _lmps.get_memory_fraction()


def memory_stats() -> dict:
    r"""Return memory figures for the MPS device as a flat dict.

    Keys follow the ``<kind>_bytes.all.<stat>`` convention: ``allocated_bytes``
    counts live tensors, ``reserved_bytes`` what Metal holds for this process
    including the allocator's cache, and ``driver_bytes`` what the allocator
    has handed out in total.
    """
    _lazy_init()
    return {
        "allocated_bytes.all.current": _lmps.current_allocated_memory(),
        "allocated_bytes.all.peak": _lmps.peak_memory_allocated(),
        "reserved_bytes.all.current": _lmps.memory_reserved(),
        "reserved_bytes.all.peak": _lmps.peak_memory_reserved(),
        "driver_bytes.all.current": _lmps.driver_allocated_memory(),
        "recommended_max_bytes": _lmps.recommended_max_memory(),
    }


def memory_stats_as_nested_dict() -> dict:
    r"""Return :func:`memory_stats` with the dotted keys expanded into nested dicts."""
    result: dict = {}
    for key, value in memory_stats().items():
        node = result
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return result


def get_device_properties(device: Any = None) -> dict:
    r"""Return what the device reports about itself.

    MPS exposes a single device, so there is no per-index table to index into.
    """
    _lazy_init()
    return {
        "name": _lmps.get_device_name(),
        "core_count": _lmps.get_core_count(),
        "recommended_max_memory": _lmps.recommended_max_memory(),
    }


def compile_shader(source: str) -> list:
    r"""Compile Metal shader source and keep the library for the process.

    The functions the source defines stay addressable by name through the
    libraries this module holds, so a later compile of the same kernel is not
    needed.

    Args:
        source (str): Metal shading language source.

    Returns:
        list[str]: names of the functions the source defines.
    """
    _lazy_init()
    return _lmps.compile_shader(source)


def load_metallib(path: str) -> list:
    r"""Load a precompiled ``.metallib`` from ``path`` and keep it for the process.

    Returns:
        list[str]: names of the functions the library defines.
    """
    _lazy_init()
    return _lmps.load_metallib(path)


def _get_default_mps_generator():
    r"""Return the generator that MPS random kernels draw their seeds from.

    MPS kernels share the process-wide generator, which is also the one used
    by the host backend, so seeding through here affects both.
    """
    return tensorplay._C.default_generator()


def get_rng_state(device: Any = "mps"):
    r"""Return the random number generator state as a ByteTensor.

    Args:
        device (tensorplay.Device or int, optional): accepted for API
            compatibility; MPS has a single generator.
    """
    _lazy_init()
    return _get_default_mps_generator().get_state()


def set_rng_state(new_state, device: Any = "mps") -> None:
    r"""Set the random number generator state.

    Args:
        new_state (tensorplay.ByteTensor): the desired state.
        device (tensorplay.Device or int, optional): accepted for API
            compatibility; MPS has a single generator.
    """
    _lazy_init()
    _get_default_mps_generator().set_state(new_state)


def manual_seed(seed: int) -> None:
    r"""Set the seed for generating random numbers.

    Safe to call when MPS is unavailable: the call is then ignored.
    """
    # Global seeding reaches here on every device, including builds without
    # Metal, so an unavailable backend must not raise.
    if not tensorplay._C._has_mps:
        return
    _lazy_init()
    _get_default_mps_generator().manual_seed(int(seed))


def seed() -> int:
    r"""Set the seed for generating random numbers to a random number."""
    _lazy_init()
    return _get_default_mps_generator().seed()


def is_initialized() -> bool:
    r"""Whether this module has been initialized by a call that needed the device."""
    return _initialized


def set_device(device: Any) -> None:
    r"""Select the MPS device for the calling thread.

    MPS exposes a single device, so only index 0 is accepted; the argument is
    validated so a typo fails here instead of silently running on device 0.

    Args:
        device (tensorplay.Device or int): the device to select.
    """
    index = _get_device_index(device)
    if index not in (0, -1):
        raise AssertionError(f"MPS device index must be 0, but got {device!r}")
    # There is nothing to switch: the backend has one device, and selecting it
    # is what initializing the module already did.
    _lazy_init()


class device:
    r"""Context manager that selects an MPS device for its block.

    Args:
        device (tensorplay.Device or int): the device to select.
    """

    def __init__(self, device: Any) -> None:
        self.idx = _get_device_index(device)
        if self.idx == -1:
            self.idx = current_device()

    def __enter__(self) -> "device":
        self.prev_idx = current_device()
        set_device(self.idx)
        return self

    def __exit__(self, type: Any, value: Any, traceback: Any) -> None:
        set_device(self.prev_idx)
        self.idx = -1


def _get_device_index(device: Any, optional: bool = False) -> int:
    """Resolve a device argument to an integer index."""
    if isinstance(device, int):
        return device
    if isinstance(device, Device):
        return device.index if device.index >= 0 else 0
    if device is None:
        return 0
    if optional:
        return 0
    raise ValueError(f"Expected an MPS device, but got: {device!r}")


__all__ = [
    "is_available",
    "is_initialized",
    "device_count",
    "current_device",
    "set_device",
    "device",
    "synchronize",
    "memory_allocated",
    "memory_reserved",
    "max_memory_allocated",
    "max_memory_reserved",
    "memory_stats",
    "memory_stats_as_nested_dict",
    "get_device_properties",
    "reset_peak_memory_stats",
    "empty_cache",
    "set_per_process_memory_fraction",
    "get_per_process_memory_fraction",
    "current_allocated_memory",
    "driver_allocated_memory",
    "recommended_max_memory",
    "get_rng_state",
    "set_rng_state",
    "manual_seed",
    "seed",
    "compile_shader",
    "load_metallib",
    "Stream",
    "StreamContext",
    "current_stream",
    "default_stream",
    "set_stream",
    "stream",
    "Event",
    "profiler",
]