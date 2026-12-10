# mypy: allow-untyped-defs
r"""Metal tooling for the MPS backend.

``metal_capture`` records the Metal work submitted inside its block into a
``.gputrace`` document that Xcode's GPU debugger can open. Capturing has to be
enabled before the process starts, because Metal only allows it when
``MTL_CAPTURE_ENABLED=1`` is in the environment; ``is_metal_capture_enabled()``
reports whether that is the case.

Duration profiling of dispatches is served by the runtime's own profiler
(:mod:`tensorplay.profiler`), which records every op with a GPU-timeline
duration rather than emitting OS signposts.
"""

import contextlib
from collections.abc import Iterator

import tensorplay
from tensorplay._C import _mps as _lmps

__all__ = [
    "metal_capture",
    "is_metal_capture_enabled",
    "is_capturing_metal",
]


def is_metal_capture_enabled() -> bool:
    r"""Whether ``metal_capture`` can run in this process.

    Requires ``MTL_CAPTURE_ENABLED=1`` in the environment at start-up.
    """
    return tensorplay._C._has_mps and _lmps.is_capture_enabled()


def is_capturing_metal() -> bool:
    r"""Whether a Metal capture is in progress."""
    return _lmps.is_capturing()


@contextlib.contextmanager
def metal_capture(fname: str) -> Iterator[None]:
    r"""Capture the Metal work submitted inside the block into ``<fname>.gputrace``.

    The document is written to the process' working directory when the block
    exits, whether it exited normally or by an exception; the block's work is
    drained first so the trace is complete.

    Args:
        fname (str): name of the trace, without the ``.gputrace`` suffix.
    """
    try:
        _lmps.start_capture(fname)
        yield
    finally:
        # stop_capture drains the streams before closing the capture, even when
        # the body raised, so the trace covers the work it enqueued.
        _lmps.stop_capture()
