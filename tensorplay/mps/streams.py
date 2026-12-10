# mypy: allow-untyped-defs
r"""Streams for the MPS (Metal) backend.

A stream is a serial queue of Metal work: everything recorded on one stream
runs in submission order, and work on two different streams may overlap. The
backend keeps a pool of reusable streams, so creating one does not create a
command queue; ``Stream()`` takes the next id from that pool and
``Stream(id)`` names an existing one, with id 0 always the default stream.
"""

from typing import Any, Optional

import tensorplay
from tensorplay._C import _mps as _lmps

__all__ = [
    "Stream",
    "StreamContext",
    "current_stream",
    "default_stream",
    "set_stream",
    "stream",
]


class Stream:
    r"""A queue of Metal work.

    Args:
        stream_id (int, optional): id of an existing stream. When omitted, the
            next stream of the device's pool is used.
    """

    def __init__(self, stream_id: Optional[int] = None) -> None:
        if stream_id is None:
            self._stream_id = _lmps.new_stream()
        else:
            stream_id = int(stream_id)
            pool_size = _lmps.stream_pool_size()
            if stream_id < 0 or stream_id > pool_size:
                raise ValueError(
                    f"Invalid MPS stream id {stream_id}; the device has ids "
                    f"0..{pool_size}"
                )
            self._stream_id = stream_id

    @property
    def stream_id(self) -> int:
        r"""Id of this stream; 0 is the default stream."""
        return self._stream_id

    @property
    def device(self) -> Any:
        r"""The device this stream belongs to."""
        return tensorplay.device("mps")

    @property
    def device_type(self) -> str:
        return "mps"

    def query(self) -> bool:
        r"""Return True when every launch recorded on this stream has been waited on."""
        return not _lmps.stream_has_pending_work(self._stream_id)

    def synchronize(self) -> None:
        r"""Block until every launch recorded on this stream has completed."""
        _lmps.synchronize_stream(self._stream_id)

    def __enter__(self) -> "Stream":
        self._previous_stream_id = _lmps.current_stream()
        _lmps.set_stream(self._stream_id)
        return self

    def __exit__(self, type: Any, value: Any, traceback: Any) -> None:
        _lmps.set_stream(getattr(self, "_previous_stream_id", 0))

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, Stream):
            return self._stream_id == other._stream_id
        if isinstance(other, int):
            return self._stream_id == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self._stream_id, "mps"))

    def __repr__(self) -> str:
        return f"tensorplay.mps.Stream(stream_id={self._stream_id}, device='mps')"


def current_stream(device: Any = None) -> Stream:
    r"""Return the calling thread's current stream.

    Args:
        device (tensorplay.Device or int, optional): accepted for API
            compatibility; MPS has a single device.
    """
    return Stream(int(_lmps.current_stream()))


def default_stream(device: Any = None) -> Stream:
    r"""Return the device's default stream, the one work goes to by default."""
    return Stream(0)


class StreamContext:
    r"""Makes a stream current for the duration of a ``with`` block.

    Work dispatched inside the block lands on ``stream``; the caller's previous
    stream is restored afterwards. The manager is a no-op for ``None``.
    """

    cur_stream: Optional["Stream"]

    def __init__(self, stream: Optional[Any]) -> None:
        self.stream = stream
        self.prev_stream: Optional["Stream"] = None

    def __enter__(self) -> Any:
        if self.stream is None:
            return None
        self.prev_stream = current_stream()
        set_stream(self.stream)
        return self.stream

    def __exit__(self, type: Any, value: Any, traceback: Any) -> None:
        if self.stream is None or self.prev_stream is None:
            return
        set_stream(self.prev_stream)


def stream(stream_: Optional[Any]) -> StreamContext:
    r"""Wrap ``stream_`` in a context manager that makes it current.

    Passing ``None`` makes the context a no-op.
    """
    return StreamContext(stream_)


def set_stream(stream_: Any) -> None:
    r"""Make ``stream_`` the current stream of the calling thread.

    Passing ``None`` leaves the current stream alone, so the way back to the
    default stream is ``set_stream(default_stream())``.
    """
    if stream_ is None:
        return
    if isinstance(stream_, Stream):
        _lmps.set_stream(stream_._stream_id)
        return
    _lmps.set_stream(int(stream_))
