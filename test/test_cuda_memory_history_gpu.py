"""Allocator allocation-history and snapshot tests (need a real GPU)."""

import pytest

import tensorplay as tp

pytestmark = pytest.mark.skipif(
    not tp.cuda.is_available(), reason="CUDA runtime is not available"
)

from tensorplay.cuda import _memory_viz  # noqa: E402
from tensorplay.cuda import memory as cuda_memory  # noqa: E402


def _cuda_device():
    return tp.Device("cuda", 0)


def test_record_history_attaches_frames():
    device = _cuda_device()
    tp.cuda.init()
    tp.cuda.empty_cache()
    cuda_memory._record_memory_history(
        "all", context="all", max_entries=100000, clear_history=True
    )
    try:
        x = tp.randn((64, 64), device=device)
        y = tp.matmul(x, x)
        ptr = int(y.untyped_storage().data_ptr())

        snapshot = cuda_memory._snapshot()
        for key in (
            "segments",
            "device_traces",
            "allocator_settings",
            "external_annotations",
            "host_segments",
            "host_traces",
        ):
            assert key in snapshot

        actions = [
            entry["action"]
            for trace in snapshot["device_traces"]
            for entry in trace
        ]
        assert "alloc" in actions
        assert "segment_alloc" in actions

        # At least one live slice carries the call site that allocated it.
        live = [
            block
            for segment in snapshot["segments"]
            for block in segment["blocks"]
            if block["state"] == "active_allocated" and block["frames"]
        ]
        assert live, "no live block carried stack frames"
        assert live[0]["frames"][0]["filename"]

        traceback = cuda_memory._allocation_traceback(ptr)
        assert traceback, "no traceback for a live allocation"
        assert any(frame["name"] for frame in traceback)
    finally:
        cuda_memory._record_memory_history(None)


def test_snapshot_text_views_accept_history():
    device = _cuda_device()
    tp.cuda.init()
    cuda_memory._record_memory_history("all", context="all")
    try:
        x = tp.randn((32, 32), device=device)
        snapshot = cuda_memory._snapshot()

        summary = _memory_viz.segsum(snapshot)
        assert "total_reserved" in summary
        text = _memory_viz.trace(snapshot)
        assert "TOTAL MEM" in text or "entries" in text
        # The HTML timeline is self-contained and must not need a plotting
        # package.
        html = _memory_viz.trace_plot(snapshot, filter_freed=True)
        assert "<svg" in html
        assert x.numel() == 32 * 32
    finally:
        cuda_memory._record_memory_history(None)


def test_snapshot_flamegraph_views():
    device = _cuda_device()
    tp.cuda.init()
    cuda_memory._record_memory_history("all", context="all")
    try:
        x = tp.randn((48, 48), device=device)
        snapshot = cuda_memory._snapshot()

        for render in (_memory_viz.segments, _memory_viz.memory):
            svg = render(snapshot)
            assert "<svg" in svg and len(svg) > 500

        # Comparing a snapshot with itself must render instead of failing on
        # an empty stack set.
        svg = _memory_viz.compare(snapshot["segments"], snapshot["segments"])
        assert "<svg" in svg

        # The built-in renderer must work when no external tool is present.
        svg = _memory_viz.segment_plot(snapshot)
        assert "<svg" in svg
        assert x.numel() == 48 * 48
    finally:
        cuda_memory._record_memory_history(None)
