# mypy: allow-untyped-defs
r"""Synchronization markers for the MPS (Metal) backend.

An event is recorded on the current MPS stream and can then be waited on by
later work, queried for completion, or timed against another event. The
underlying handles live in a process-wide pool, so creating an event is cheap
and an ``Event`` that is no longer referenced returns its handle to the pool.
"""

import tensorplay

__all__ = ["Event"]


class Event:
    r"""Wrapper around an MPS event.

    MPS events are synchronization markers that can be used to monitor the
    device's progress, to accurately measure timing, and to synchronize MPS
    streams.

    Args:
        enable_timing (bool, optional): whether the event should measure time
            (default: ``False``)
    """

    def __init__(self, enable_timing: bool = False) -> None:
        self._event_id = tensorplay._C._mps.acquire_event(enable_timing)

    def __del__(self) -> None:
        # Construction may have raised (no MPS device), and the interpreter may
        # already be tearing ``tensorplay._C`` down here.
        event_id = getattr(self, "_event_id", 0)
        if event_id > 0 and getattr(tensorplay._C, "_mps", None) is not None:
            tensorplay._C._mps.release_event(event_id)

    def record(self) -> None:
        r"""Record the event on the current stream."""
        tensorplay._C._mps.record_event(self._event_id, False)

    def wait(self) -> None:
        r"""Make all future work submitted to the current stream wait for this event."""
        tensorplay._C._mps.wait_for_event(self._event_id, False)

    def query(self) -> bool:
        r"""Return True if all work currently captured by the event has completed."""
        return tensorplay._C._mps.query_event(self._event_id)

    def synchronize(self) -> None:
        r"""Wait until the work currently captured by this event has completed.

        This blocks the calling thread until the event fires.
        """
        tensorplay._C._mps.synchronize_event(self._event_id)

    def elapsed_time(self, end_event: "Event") -> float:
        r"""Return the time elapsed in milliseconds between this event and ``end_event``."""
        return tensorplay._C._mps.elapsed_time(self._event_id, end_event._event_id)
