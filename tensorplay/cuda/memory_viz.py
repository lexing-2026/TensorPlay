"""Public alias for :mod:`tensorplay.cuda._memory_viz`.

The implementation lives in ``_memory_viz``; this module re-exports it so the
text views (``segsum``, ``trace``), the flamegraph views (``segments``,
``memory``, ``compare``) and the HTML timeline views (``trace_plot``,
``segment_plot``, ``profile_plot``) can be imported without the leading
underscore.
"""

from ._memory_viz import (  # noqa: F401
    compare,
    format_flamegraph,
    memory,
    profile_plot,
    segment_plot,
    segments,
    segsum,
    trace,
    trace_plot,
)

__all__ = [
    "format_flamegraph",
    "segments",
    "memory",
    "compare",
    "segsum",
    "trace",
    "trace_plot",
    "segment_plot",
    "profile_plot",
]
