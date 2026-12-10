# mypy: allow-untyped-defs
r"""Vulkan namespace and runtime helpers.

This package is the device module for the Vulkan backend: device selection,
ordering primitives and device-memory accounting.  It requires an extension
that carries the Vulkan bindings; importing it fails loudly otherwise.

The backend serves a single adapter and binds one command stream to each
calling thread, so there is exactly one device to select and every recorded
event is already ordered behind all work this thread submitted.
"""

from contextlib import AbstractContextManager
from typing import Any

import tensorplay
from .._streambase import EventBase, StreamBase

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
    memory_stats_as_nested_dict,
    reset_accumulated_memory_stats,
    reset_peak_memory_stats,
    synchronize,
)

__all__ = [
    "empty_cache",
    "is_available",
    "is_initialized",
    "memory",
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
    "device_count",
    "current_device",
    "set_device",
    "current_stream",
    "stream",
    "Stream",
    "StreamContext",
    "Event",
]

_initialized = False


def is_available() -> bool:
    r"""Return whether the Vulkan backend is available in this build."""
    global _initialized
    available = bool(tensorplay.is_vulkan_available())
    if available:
        _initialized = True
    return available


def is_initialized() -> bool:
    r"""Whether the backend context has been created.

    The context is created by the first successful availability probe, which
    is also what the first tensor placed on the device triggers.
    """
    return _initialized


def device_count() -> int:
    r"""Number of adapters the backend serves; either one or none."""
    return 1 if is_available() else 0


def current_device() -> int:
    r"""Index of the adapter in use; the backend serves a single adapter."""
    return 0


def set_device(device: Any) -> None:
    r"""Select the adapter by index.

    Only index 0 exists, so anything else is rejected rather than silently
    accepted.
    """
    index = memory._get_device_index(device, optional=False)
    if index not in (0, -1):
        raise ValueError(
            f"the Vulkan backend serves a single adapter, but device index "
            f"{index} was requested"
        )


class Stream(StreamBase):
    r"""The ordered command stream bound to the calling thread.

    There is no per-stream handle to create: the backend keeps one stream per
    thread, so every instance refers to that same stream.
    """

    def __init__(self, device: Any = None, priority: int = -1) -> None:
        self.device = device
        self.priority = priority

    def query(self) -> bool:
        r"""Whether this thread's submitted work has completed.

        The extension exposes no completion query, so the answer is obtained by
        waiting; it is never ``True`` for work that is still in flight.
        """
        self.synchronize()
        return True

    def synchronize(self) -> None:
        r"""Block until every command this thread submitted has finished."""
        synchronize()

    def wait_stream(self, stream) -> None:
        r"""No-op: a single stream already orders all of this thread's work."""

    def record_event(self, event=None):
        r"""Return an event already ordered behind the submitted work."""
        return Event() if event is None else event

    def wait_event(self, event) -> None:
        r"""No-op: a single stream already orders all of this thread's work."""


class Event(EventBase):
    r"""Completion marker for the calling thread's command stream."""

    def query(self) -> bool:
        r"""Whether the work this event marks has completed.

        The extension exposes no fence query, so the answer is obtained by
        waiting; it is never ``True`` for work that is still in flight.
        """
        self.synchronize()
        return True

    def record(self, stream=None) -> None:
        r"""No-op: the marker is ordered behind the stream's submitted work."""

    def synchronize(self) -> None:
        r"""Block until the work this event marks has finished."""
        synchronize()

    def wait(self, stream=None) -> None:
        r"""No-op: a single stream already orders all of this thread's work."""


_default_stream = Stream()
_current_stream = _default_stream


def current_stream(device: Any = None) -> Stream:
    r"""The command stream bound to the calling thread."""
    return _current_stream


class StreamContext(AbstractContextManager):
    r"""Context manager selecting a command stream.

    The selection is bookkeeping only: the backend always runs work on the
    calling thread's stream, so entering this block changes what
    :func:`current_stream` reports and nothing else.
    """

    cur_stream: Stream | None

    def __init__(self, stream):
        self.stream = stream
        self.prev_stream = _default_stream

    def __enter__(self):
        cur_stream = self.stream
        if cur_stream is None:
            return

        global _current_stream
        self.prev_stream = _current_stream
        _current_stream = cur_stream

    def __exit__(self, type: Any, value: Any, traceback: Any) -> None:
        cur_stream = self.stream
        if cur_stream is None:
            return

        global _current_stream
        _current_stream = self.prev_stream


def stream(stream: Stream) -> AbstractContextManager:
    r"""Select a command stream within a ``with`` block."""
    return StreamContext(stream)
