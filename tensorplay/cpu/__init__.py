# mypy: allow-untyped-defs
"""Host-device module: the always-present backend.

The host executes eagerly and synchronously, so most device queries
collapse to constants. Ordering primitives that other backends provide
through streams are emulated with lightweight placeholders so generic
code can spell the same stream/event sequence on any device.
"""

from collections.abc import Mapping
from contextlib import AbstractContextManager
from functools import lru_cache
from types import MappingProxyType
from typing import Any

import tensorplay
from .._streambase import EventBase, StreamBase

__all__ = [
    "is_available",
    "is_initialized",
    "synchronize",
    "current_device",
    "current_stream",
    "stream",
    "set_device",
    "device_count",
    "Stream",
    "StreamContext",
    "Event",
    "get_capabilities",
]


def _native_capabilities() -> dict:
    try:
        probe = getattr(
            getattr(tensorplay._C, "_cpu", None), "_get_cpu_capability", None
        )
        if callable(probe):
            return dict(probe())
    except (ImportError, AttributeError):
        pass
    return {"architecture": "unknown"}


@lru_cache(None)
def get_capabilities() -> Mapping[str, Any]:
    """Runtime capability flags for the host.

    Keys are feature names with boolean support values, plus an
    ``architecture`` string entry. The result is cached after the first
    call.
    """
    return MappingProxyType(_native_capabilities())


def _is_feature_supported(name: str) -> bool:
    return bool(get_capabilities().get(name, False))


def _is_avx2_supported() -> bool:
    """Whether the host reports AVX2 support."""
    return _is_feature_supported("avx2")


def _is_avx512_supported() -> bool:
    """Whether the host reports the AVX-512 foundation instructions."""
    return _is_feature_supported("avx512_f")


def _is_avx512_bf16_supported() -> bool:
    """Whether the host reports AVX-512 bfloat16 conversion support."""
    return _is_feature_supported("avx512_bf16")


def _is_vnni_supported() -> bool:
    """Whether the host reports AVX-512 VNNI support."""
    return _is_feature_supported("avx512_vnni")


def _is_amx_tile_supported() -> bool:
    """Whether the host reports the AMX tile registers."""
    return _is_feature_supported("amx_tile")


def _is_amx_fp16_supported() -> bool:
    """Whether the host reports AMX float16 support."""
    return _is_feature_supported("amx_fp16")


def _init_amx() -> bool:
    """Ask the kernel to grant this process the AMX tile state."""
    init = getattr(getattr(tensorplay._C, "_cpu", None), "_init_amx", None)
    if init is None:
        return False
    return bool(init())


def is_available() -> bool:
    """The host backend is always compiled in."""
    return True


def synchronize(device=None) -> None:
    """Wait for host work to complete; host execution is synchronous."""


class Stream(StreamBase):
    """Placeholder stream; host memory has no asynchronous ordering."""

    def __init__(self, priority: int = -1) -> None:
        pass

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        pass

    def wait_stream(self, stream) -> None:
        pass

    def record_event(self) -> None:
        pass

    def wait_event(self, event) -> None:
        pass


class Event(EventBase):
    def query(self) -> bool:
        return True

    def record(self, stream=None) -> None:
        pass

    def synchronize(self) -> None:
        pass

    def wait(self, stream=None) -> None:
        pass


_default_stream = Stream()
_current_stream = _default_stream


def current_stream(device=None) -> Stream:
    """The currently selected placeholder stream for the host."""
    return _current_stream


class StreamContext(AbstractContextManager):
    """Context manager selecting a placeholder host stream."""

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
    """Select a placeholder host stream within a ``with`` block."""
    return StreamContext(stream)


def device_count() -> int:
    """Number of host devices; always one."""
    return 1


def set_device(device) -> None:
    """Select the host device; there is only one, so this is a no-op."""


def current_device() -> str:
    """The host device spelling."""
    return "cpu"


def is_initialized() -> bool:
    """The host backend needs no lazy initialization."""
    return True


from . import amp as amp
