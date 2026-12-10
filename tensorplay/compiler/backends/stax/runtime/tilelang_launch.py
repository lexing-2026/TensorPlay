"""Running a tile programme on the stream the compilation is already using.

The tile language asks the process which work stream is current and launches
there.  A compilation of this repository keeps its own idea of the current
stream, and the two are only the same by accident: unless they are brought
together, a kernel can be launched on one stream while the work that fills its
inputs is still queued on another, and read a buffer before it holds anything.

So each launch is preceded by telling the tile language's side which stream is
current.  The stream is wrapped once and remembered: wrapping it again would
allocate on every launch, which for a pointwise kernel is more work than the
kernel itself.

The stream is handed over through the tensor runtime the tile language is
built against, which is where it reads one from; a device whose namespace that
runtime does not offer is launched on the runtime's default stream.  Nothing
here is needed when the compilation is running on that default stream, which is
the ordinary case; the hand-over is skipped then.
"""

from __future__ import annotations

__all__ = ["enter_stream"]

#: The stream each device was last told about, with the object handed over.
_frames: dict[int, tuple[int, object]] = {}


def _namespace(device_kind: str):
    """The runtime's namespace for this device, or nothing if it has none."""

    import torch

    namespace = getattr(torch, device_kind, None)
    if namespace is None or not hasattr(namespace, "ExternalStream"):
        return None
    return namespace


def enter_stream(
    stream_pointer: int, device_index: int = 0, device_kind: str = "cuda"
) -> None:
    """Make a compilation's current stream the one the tile language launches on.

    The stream arrives as the raw pointer a runtime hands out, because that is
    what the compilation has; the tile language's side is told through the
    tensor runtime's own notion of a stream, which is what it reads.
    """

    pointer = int(stream_pointer)
    known = _frames.get(device_index)
    if known is not None and known[0] == pointer:
        return

    namespace = _namespace(device_kind)
    if namespace is None:
        # Nothing to hand over to, so the launch keeps the stream the runtime
        # starts on rather than being told about one it cannot name.
        _frames.pop(device_index, None)
        return

    if pointer == 0:
        # The default stream is the one both sides start on.  It is put back
        # only when a stream of the compilation's own was handed over before,
        # and the state is remembered either way: this is the ordinary case, so
        # a launch on it must not do any work beyond naming it.
        if known is not None:
            namespace.set_stream(namespace.default_stream(device_index))
        _frames[device_index] = (0, None)
        return

    stream = namespace.ExternalStream(pointer, device=device_index)
    namespace.set_stream(stream)
    _frames[device_index] = (pointer, stream)
