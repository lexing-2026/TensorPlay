"""Public alias for :mod:`tensorplay.cuda._memory_viz`.

The implementation lives in ``_memory_viz``; this module re-exports it so the
text views (``segsum``, ``trace``), the flamegraph input generators
(``segments``, ``memory``, ``compare``) and the HTML timeline helpers
(``trace_plot``, ``segment_plot``) can be imported without the leading
underscore.
"""

from ._memory_viz import (  # noqa: F401
    compare,
    format_flamegraph,
    memory,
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
]
