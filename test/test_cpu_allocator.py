import gc
import os
import sys
import threading

import pytest

import tensorplay as tp
import tensorplay.profiler as tp_prof


def _read_rss_mib() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as fp:
        for line in fp:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or not os.path.exists("/proc/self/status"),
    reason="RSS accounting via /proc/self/status is Linux-only",
)
def test_cpu_allocator_returns_memory_on_dynamic_sizes():
    gc.collect()
    before = _read_rss_mib()
    # Allocate 400 distinct sizes (~1 MiB - ~1.4 MiB each, ~480 MiB cumulative).
    # Without returning freed blocks to the OS/libc allocator, RSS would grow
    # monotonically by hundreds of MiB.
    for i in range(400):
        buf = tp.ones((262144 + i * 256,), dtype=tp.float32)
        del buf
    gc.collect()
    after = _read_rss_mib()
    assert after - before < 80.0, (
        f"CPU allocator retained {after - before:.1f} MiB across dynamic sizes"
    )


def test_cpu_allocator_zero_byte_tensor():
    z = tp.empty((0,), dtype=tp.float32)
    assert z.numel() == 0
    assert z.shape == (0,)
    z2 = z.clone()
    assert z2.numel() == 0


def test_cpu_allocator_multithreaded_alloc_free():
    errors = []

    def worker(tid: int) -> None:
        try:
            for i in range(200):
                a = tp.ones((1024 + tid * 37 + i * 13,), dtype=tp.float32)
                b = a + 2.0
                assert b.shape == a.shape
                assert float(b[0].item()) == 3.0
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors, errors


def test_cpu_allocator_profile_memory_exact_bytes():
    with tp_prof.profile(profile_memory=True) as prof:
        x = tp.zeros((1024,), dtype=tp.float32)  # exact 4096 bytes
        del x
    alloc_sizes = [e[2] for e in prof.mem_events if e[3]]
    free_sizes = [e[2] for e in prof.mem_events if not e[3]]
    assert 4096 in alloc_sizes
    assert 4096 in free_sizes
