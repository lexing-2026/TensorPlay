# mypy: allow-untyped-defs
r"""Vulkan memory allocation and accounting helpers.

The native allocator exposes current and peak counters for memory in use,
memory reserved from the driver, and memory parked in the reuse pools, plus
allocation/reuse counters.  ``empty_cache`` returns parked resources to the
driver once the calling thread's queue has drained; memory in use is never
touched.  ``synchronize`` drains that queue and promotes whatever it parked
into the reuse pools.

The Vulkan backend currently serves a single adapter, so device indices other
than 0 (or ``None`` for the current device) are rejected.
"""

import collections
from typing import Any

import tensorplay

try:
    from tensorplay._C import _vulkan as _lvulkan
except ImportError:  # the loaded extension predates the memory bindings
    _lvulkan = None


def _bindings():
    if _lvulkan is None:
        raise RuntimeError(
            "The loaded tensorplay._C was built without the Vulkan memory "
            "bindings; rebuild the extension to use this module."
        )
    return _lvulkan


__all__ = [
    "empty_cache",
    "memory_allocated",
    "memory_cached",
    "memory_reserved",
    "memory_stats",
    "memory_stats_as_nested_dict",
    "max_memory_allocated",
    "max_memory_cached",
    "max_memory_reserved",
    "reset_accumulated_memory_stats",
    "reset_peak_memory_stats",
    "synchronize",
]


def _get_device_index(device: Any, optional: bool = False) -> int:
    if device is None:
        return -1 if optional else 0
    if isinstance(device, int):
        return device
    if isinstance(device, str):
        if device == "vulkan":
            return 0
        if device.startswith("vulkan:"):
            return int(device.split(":", 1)[1])
        raise ValueError(f"Expected a Vulkan device, got {device!r}")
    if isinstance(device, tensorplay.device):
        if not device.is_vulkan():
            raise ValueError(f"Expected a Vulkan device, got {device!r}")
        index = device.index
        return 0 if index is None or index < 0 else index
    raise TypeError(f"device must be a Vulkan device or an int, got {type(device)}")


def empty_cache() -> None:
    r"""Release all unoccupied cached memory currently held by the allocator.

    Resources parked in the reuse pools are destroyed after the calling
    thread's Vulkan queue reaches idle, making that memory available to other
    applications.  Memory occupied by live tensors is not affected.
    """
    _bindings().empty_cache()


def synchronize(device: Any = None) -> None:
    r"""Wait for every command this thread submitted to the device to finish.

    The Vulkan backend binds one command stream to each calling thread, so this
    drains the calling thread's stream only.  Parked resources move into the
    reuse pools once the stream is idle, which is why memory freed by dropped
    tensors can still be reused right after a call.
    """
    _bindings().synchronize(_get_device_index(device, optional=True))


def memory_allocated(device: Any = None) -> int:
    r"""Return the bytes of device memory currently occupied by live tensors."""
    return _bindings().memory_allocated(_get_device_index(device, optional=True))


def max_memory_allocated(device: Any = None) -> int:
    r"""Return the peak value of :func:`memory_allocated` since the last reset."""
    return _bindings().max_memory_allocated(_get_device_index(device, optional=True))


def memory_reserved(device: Any = None) -> int:
    r"""Return the bytes of device memory the allocator currently holds.

    This includes the slack of partially used memory blocks and the resources
    parked for reuse, so it is never smaller than :func:`memory_allocated`.
    """
    return _bindings().memory_reserved(_get_device_index(device, optional=True))


def max_memory_reserved(device: Any = None) -> int:
    r"""Return the peak value of :func:`memory_reserved` since the last reset."""
    return _bindings().max_memory_reserved(_get_device_index(device, optional=True))


def memory_cached(device: Any = None) -> int:
    r"""Return the bytes parked in the allocator's reuse pools."""
    return _bindings().memory_cached(_get_device_index(device, optional=True))


def max_memory_cached(device: Any = None) -> int:
    r"""Return the peak value of :func:`memory_cached` since the last reset."""
    return _bindings().max_memory_cached(_get_device_index(device, optional=True))


def reset_peak_memory_stats(device: Any = None) -> None:
    r"""Reset the peak counters tracked by the allocator."""
    _bindings().reset_peak_memory_stats(_get_device_index(device, optional=True))


def reset_accumulated_memory_stats(device: Any = None) -> None:
    r"""Reset the cumulative allocation and reuse counters."""
    _bindings().reset_accumulated_memory_stats(_get_device_index(device, optional=True))


def memory_stats_as_nested_dict(device: Any = None) -> dict[str, Any]:
    r"""Return the allocator statistics as nested dictionaries.

    Byte groups (``allocated_bytes``, ``reserved_bytes``, ``cached_bytes``)
    are grouped by field, and the flat scalar counters are returned under
    ``"allocator"``.
    """
    native = dict(_bindings().memory_stats(_get_device_index(device, optional=True)))
    if not native:
        return {}

    grouped: dict[str, Any] = {"allocator": {}}
    for key, value in native.items():
        parts = key.split(".")
        if len(parts) == 2 and parts[1] in {"current", "peak", "allocated", "freed"}:
            grouped.setdefault(parts[0], {})[parts[1]] = int(value)
        elif len(parts) == 3:
            grouped.setdefault(parts[0], {}).setdefault(parts[1], {})[
                parts[2]
            ] = int(value)
        else:
            grouped["allocator"][key] = int(value)
    return grouped


def memory_stats(device: Any = None) -> dict[str, Any]:
    r"""Return a dictionary of Vulkan allocator statistics.

    The returned mapping is a flat ``key -> value`` view using the same key
    layout as the host caching allocator (for example
    ``"allocated_bytes.all.current"``).  Values are byte counts or
    allocation/reuse counts.
    """
    native = dict(_bindings().memory_stats(_get_device_index(device, optional=True)))
    return collections.OrderedDict(sorted(native.items()))