import gc

import pytest

import tensorplay as tp
import tensorplay.cuda.memory as cuda_mem


pytestmark = pytest.mark.skipif(
    not tp.cuda.is_available(), reason="CUDA device required"
)


def _reset_allocator():
    gc.collect()
    tp.cuda.synchronize()
    cuda_mem._set_allocator_settings(
        "expandable_segments:False,max_split_size_mb:0,garbage_collection_threshold:0.0"
    )
    tp.cuda.set_per_process_memory_fraction(1.0, 0)
    tp.cuda.empty_cache()
    tp.cuda.reset_peak_memory_stats(0)
    tp.cuda.reset_accumulated_memory_stats(0)


def test_empty_cache_preserves_free_slices_of_partially_live_segments():
    _reset_allocator()
    # Reserve an 8 MiB segment, free it into the cache, then split it by
    # allocating a 2 MiB live slice (leaving a 6 MiB free remainder slice).
    big = tp.empty((2 * 1024 * 1024,), dtype=tp.float32, device="cuda:0")
    del big
    live = tp.empty((512 * 1024,), dtype=tp.float32, device="cuda:0")

    reserved_before = tp.cuda.memory_reserved(0)
    tp.cuda.empty_cache()
    reserved_after = tp.cuda.memory_reserved(0)
    assert reserved_after == reserved_before

    # Every segment's blocks must still cover its full total_size (no dropped free slices).
    for seg in tp.cuda.memory_snapshot(0):
        assert seg["total_size"] == sum(b["size"] for b in seg["blocks"])

    # Allocating a second 2 MiB tensor must reuse the preserved 6 MiB remainder
    # rather than issuing a fresh cudaMalloc.
    second = tp.empty((512 * 1024,), dtype=tp.float32, device="cuda:0")
    assert tp.cuda.memory_reserved(0) == reserved_after

    del second
    del live
    tp.cuda.empty_cache()


def test_per_process_memory_fraction_enforcement():
    _reset_allocator()
    try:
        tp.cuda.set_per_process_memory_fraction(0.005, 0)
        frac = tp.cuda.get_per_process_memory_fraction(0)
        assert abs(frac - 0.005) < 1e-4

        _, total_bytes = tp.cuda.mem_get_info(0)
        # Request well above 0.5% of total VRAM (2% of VRAM).
        oversized_elems = max(1, int(total_bytes * 0.02) // 4)
        with pytest.raises(RuntimeError, match="per-process memory fraction cap"):
            _ = tp.empty((oversized_elems,), dtype=tp.float32, device="cuda:0")

        nested = tp.cuda.memory_stats_as_nested_dict(0)
        assert nested["num_alloc_retries"] >= 1
        assert nested["num_ooms"] >= 1
    finally:
        tp.cuda.set_per_process_memory_fraction(1.0, 0)
        assert tp.cuda.get_per_process_memory_fraction(0) == 1.0
        tp.cuda.empty_cache()


def test_max_split_size_mb_prevents_splitting_oversize_blocks():
    _reset_allocator()
    try:
        cuda_mem._set_allocator_settings("max_split_size_mb:20")
        stats = tp.cuda.memory_stats_as_nested_dict(0)
        assert stats["max_split_size"] == 20 * 1024 * 1024

        # Cache a 24 MiB block (>= max_split_size).
        oversize = tp.empty((6 * 1024 * 1024,), dtype=tp.float32, device="cuda:0")
        oversize_ptr = oversize.data_ptr()
        del oversize

        # Request a 4 MiB block (< max_split_size): must NOT split the 24 MiB block.
        medium = tp.empty((1 * 1024 * 1024,), dtype=tp.float32, device="cuda:0")
        assert medium.data_ptr() != oversize_ptr

        # Re-requesting 24 MiB reuses the intact oversize block.
        oversize_again = tp.empty((6 * 1024 * 1024,), dtype=tp.float32, device="cuda:0")
        assert oversize_again.data_ptr() == oversize_ptr

        del oversize_again
        del medium
    finally:
        _reset_allocator()


def test_pool_stats_and_reset_accumulated_memory_stats():
    _reset_allocator()
    small_t = tp.empty((1024,), dtype=tp.float32, device="cuda:0")
    large_t = tp.empty((1024 * 1024,), dtype=tp.float32, device="cuda:0")

    nested = tp.cuda.memory_stats_as_nested_dict(0)
    assert nested["allocated_bytes"]["small_pool"]["current"] >= 4096
    assert nested["allocated_bytes"]["small_pool"]["allocated"] >= 4096
    assert nested["allocated_bytes"]["large_pool"]["current"] >= 4 * 1024 * 1024
    assert nested["allocated_bytes"]["large_pool"]["allocated"] >= 4 * 1024 * 1024
    assert nested["reserved_bytes"]["small_pool"]["peak"] > 0
    assert nested["reserved_bytes"]["large_pool"]["peak"] > 0

    tp.cuda.reset_accumulated_memory_stats(0)
    after_reset = tp.cuda.memory_stats_as_nested_dict(0)
    assert after_reset["allocated_bytes"]["all"]["allocated"] == 0
    assert after_reset["allocated_bytes"]["all"]["freed"] == 0
    assert after_reset["allocated_bytes"]["all"]["current"] >= 4 * 1024 * 1024 + 4096

    del small_t
    del large_t
    tp.cuda.empty_cache()


def test_cross_stream_event_pool_stress():
    _reset_allocator()
    # Other suites may still hold live tensors; only the allocations this
    # test makes have to come back to their starting point.
    allocated_before = tp.cuda.memory_allocated(0)
    s1 = tp.cuda.Stream(device=0)
    s2 = tp.cuda.Stream(device=0)
    for _ in range(100):
        with tp.cuda.stream(s1):
            x = tp.ones((2048,), dtype=tp.float32, device="cuda:0")
            x.record_stream(s2)
        with tp.cuda.stream(s2):
            y = x + 1.0
        del x
        del y
    tp.cuda.synchronize(0)
    tp.cuda.empty_cache()
    assert tp.cuda.memory_allocated(0) == allocated_before


def test_expandable_segments_grow_and_unmap_partially_live_segment():
    _reset_allocator()
    try:
        cuda_mem._set_allocator_settings("expandable_segments:True")
        allocated_before = tp.cuda.memory_allocated(0)
        reserved_before = tp.cuda.memory_reserved(0)
        # Anchor a 2 MiB live tensor and expand the same segment with a 40 MiB tensor.
        anchor = tp.full((512 * 1024,), 3.0, dtype=tp.float32, device="cuda:0")
        big = tp.full((10 * 1024 * 1024,), 2.0, dtype=tp.float32, device="cuda:0")
        assert float((anchor[:8] + 1.0).sum().item()) == pytest.approx(32.0)
        assert float((big[:8] + 1.0).sum().item()) == pytest.approx(24.0)

        snaps = tp.cuda.memory_snapshot(0)
        exp_snaps = [s for s in snaps if s["is_expandable"]]
        assert exp_snaps, "Expected at least one VMM expandable segment"
        for seg in exp_snaps:
            assert seg["total_size"] == sum(b["size"] for b in seg["blocks"])

        reserved_with_big = tp.cuda.memory_reserved(0)
        assert reserved_with_big >= 40 * 1024 * 1024

        # Free big while keeping anchor alive; empty_cache() must physically
        # unmap the freed chunks even though anchor still resides in the segment.
        del big
        tp.cuda.empty_cache()
        reserved_after_unmap = tp.cuda.memory_reserved(0)
        assert reserved_after_unmap <= reserved_with_big - 20 * 1024 * 1024

        # Live anchor data must remain intact after unmapping sibling pages.
        assert float(anchor[:8].sum().item()) == pytest.approx(24.0)
        for seg in tp.cuda.memory_snapshot(0):
            assert seg["total_size"] == sum(b["size"] for b in seg["blocks"])

        # Re-expanding the segment works cleanly.
        regrown = tp.full((10 * 1024 * 1024,), 5.0, dtype=tp.float32, device="cuda:0")
        assert float(regrown[:4].sum().item()) == pytest.approx(20.0)

        del regrown
        del anchor
        tp.cuda.empty_cache()
        assert tp.cuda.memory_allocated(0) == allocated_before
        assert tp.cuda.memory_reserved(0) == reserved_before
    finally:
        _reset_allocator()


def test_expandable_segments_memory_history_map_unmap_events():
    _reset_allocator()
    try:
        cuda_mem._set_allocator_settings("expandable_segments:True")
        cuda_mem._record_memory_history("all", clear_history=True)
        buf = tp.ones((6 * 1024 * 1024,), dtype=tp.float32, device="cuda:0")
        del buf
        tp.cuda.empty_cache()
        snap = cuda_mem._snapshot()
        actions = {
            ev["action"]
            for trace in snap.get("device_traces", [])
            for ev in trace
        }
        assert "segment_map" in actions
        assert "segment_unmap" in actions
    finally:
        cuda_mem._record_memory_history(None)
        _reset_allocator()
