"""GPU tests for CUDA MemPool, use_mem_pool, CUDAPluggableAllocator, and change_current_allocator."""

import ctypes
import gc
import os
import shutil
import subprocess
import sys
import textwrap

import pytest

import tensorplay as tp

pytestmark = pytest.mark.skipif(not tp.cuda.is_available(), reason="needs CUDA")


def _build_pluggable_so(tmp_path):
    """Compile a minimal CUDA pluggable allocator .so with call counters."""
    gcc = shutil.which("gcc") or shutil.which("cc")
    if gcc is None:
        pytest.skip("gcc not available to compile pluggable allocator test .so")

    cuda_inc = "/usr/local/cuda/include"
    cuda_lib = "/usr/local/cuda/lib64"
    if not os.path.exists(os.path.join(cuda_inc, "cuda_runtime_api.h")):
        pytest.skip("CUDA headers not found in /usr/local/cuda/include")

    src = tmp_path / "pluggable_alloc.c"
    so = tmp_path / "libpluggable_alloc.so"
    src.write_text(
        textwrap.dedent(
            """
            #include <cuda_runtime_api.h>
            #include <stddef.h>
            #include <stdint.h>

            static int64_t g_alloc_count = 0;
            static int64_t g_free_count = 0;
            static int64_t g_alloc_bytes = 0;
            static int64_t g_free_bytes = 0;

            void* my_alloc(size_t size, int device, cudaStream_t stream) {
                (void)device;
                (void)stream;
                void* ptr = NULL;
                if (cudaMalloc(&ptr, size) != cudaSuccess) {
                    return NULL;
                }
                __atomic_add_fetch(&g_alloc_count, 1, __ATOMIC_SEQ_CST);
                __atomic_add_fetch(&g_alloc_bytes, (int64_t)size, __ATOMIC_SEQ_CST);
                return ptr;
            }

            void my_free(void* ptr, size_t size, int device, cudaStream_t stream) {
                (void)device;
                (void)stream;
                if (ptr != NULL) {
                    cudaFree(ptr);
                    __atomic_add_fetch(&g_free_count, 1, __ATOMIC_SEQ_CST);
                    __atomic_add_fetch(&g_free_bytes, (int64_t)size, __ATOMIC_SEQ_CST);
                }
            }

            int64_t get_alloc_count(void) {
                return __atomic_load_n(&g_alloc_count, __ATOMIC_SEQ_CST);
            }
            int64_t get_free_count(void) {
                return __atomic_load_n(&g_free_count, __ATOMIC_SEQ_CST);
            }
            int64_t get_alloc_bytes(void) {
                return __atomic_load_n(&g_alloc_bytes, __ATOMIC_SEQ_CST);
            }
            int64_t get_free_bytes(void) {
                return __atomic_load_n(&g_free_bytes, __ATOMIC_SEQ_CST);
            }
            """
        )
    )
    cmd = [
        gcc,
        "-shared",
        "-fPIC",
        "-O2",
        f"-I{cuda_inc}",
        str(src),
        f"-L{cuda_lib}",
        f"-Wl,-rpath,{cuda_lib}",
        "-lcudart",
        "-o",
        str(so),
    ]
    subprocess.run(cmd, check=True)
    return str(so)


def test_mempool_isolation_reuse_and_nested_contexts():
    pool_a = tp.cuda.MemPool()
    pool_b = tp.cuda.MemPool()
    assert isinstance(pool_a.id, tuple) and len(pool_a.id) == 2
    assert pool_a.id[0] > 0 and pool_b.id[0] > pool_a.id[0]
    assert pool_a.use_count() == 1
    assert pool_b.use_count() == 1

    with tp.cuda.use_mem_pool(pool_a):
        assert pool_a.use_count() == 2
        t_a = tp.empty(256 * 1024, dtype=tp.float32, device="cuda")
        addr_a = t_a.data_ptr()
        snap_a = pool_a.snapshot()
        assert len(snap_a) >= 1
        assert all(seg["segment_pool_id"] == pool_a.id for seg in snap_a)
        assert len(pool_b.snapshot()) == 0

        # Nested pool_b routes inner allocations to pool_b without disturbing pool_a.
        with tp.cuda.use_mem_pool(pool_b):
            assert pool_b.use_count() == 2
            t_b = tp.empty(256 * 1024, dtype=tp.float32, device="cuda")
            snap_b = pool_b.snapshot()
            assert len(snap_b) >= 1
            assert all(seg["segment_pool_id"] == pool_b.id for seg in snap_b)
        assert pool_b.use_count() == 1

        # Releasing t_a parks its block in pool_a; next same-size allocation reuses it.
        del t_a
        gc.collect()
        t_a2 = tp.empty(256 * 1024, dtype=tp.float32, device="cuda")
        assert t_a2.data_ptr() == addr_a

    assert pool_a.use_count() == 1
    assert pool_b.use_count() == 1

    # Tensors stay valid after pool handle is dropped; segments reclaim lazily on tensor free.
    t_a2.fill_(7.0)
    t_b.fill_(3.0)
    del pool_a, pool_b
    gc.collect()
    assert (t_a2.sum().item() == 7.0 * 256 * 1024)
    assert (t_b.sum().item() == 3.0 * 256 * 1024)
    del t_a2, t_b
    gc.collect()


def test_mempool_no_split_prevents_block_splitting():
    pool = tp.cuda.MemPool(no_split=True)
    with tp.cuda.use_mem_pool(pool):
        big = tp.empty(1024 * 1024, dtype=tp.float32, device="cuda")  # 4 MiB (large pool)
        big_ptr = big.data_ptr()
        del big
        gc.collect()
        medium = tp.empty(512 * 1024, dtype=tp.float32, device="cuda")  # 2 MiB (large pool)
        assert medium.data_ptr() == big_ptr
        snap = pool.snapshot()
        matching = [s for s in snap if s["address"] == big_ptr]
        assert len(matching) == 1
        # Because no_split=True, the 4 MiB segment was NOT split into 2 MiB + 2 MiB.
        assert len(matching[0]["blocks"]) == 1
        assert matching[0]["blocks"][0]["size"] >= 4 * 1024 * 1024
    del medium, pool
    gc.collect()


def test_mempool_shared_with_cuda_graph():
    pool = tp.cuda.MemPool()
    assert pool.use_count() == 1

    x = tp.ones(1024, device="cuda")
    # Warm up stream/allocator
    _ = x + 1.0
    tp.cuda.synchronize()

    g = tp.cuda.CUDAGraph()
    with tp.cuda.graph(g, pool=pool):
        y = x * 2.0 + 3.0

    # Pool is referenced by both MemPool handle and the captured CUDAGraph.
    assert pool.use_count() == 2
    g.replay()
    tp.cuda.synchronize()
    assert tp.allclose(y, tp.full((1024,), 5.0, device="cuda"))

    g.reset()
    assert pool.use_count() == 1
    del y, g, pool
    gc.collect()


def test_pluggable_allocator_with_mempool(tmp_path):
    so_path = _build_pluggable_so(tmp_path)
    lib = ctypes.CDLL(so_path)
    lib.get_alloc_count.restype = ctypes.c_int64
    lib.get_free_count.restype = ctypes.c_int64
    lib.get_alloc_bytes.restype = ctypes.c_int64
    lib.get_free_bytes.restype = ctypes.c_int64

    alloc = tp.cuda.CUDAPluggableAllocator(so_path, "my_alloc", "my_free")
    pool = tp.cuda.MemPool(allocator=alloc)
    assert pool.allocator is not None

    before_allocs = lib.get_alloc_count()
    before_frees = lib.get_free_count()

    with tp.cuda.use_mem_pool(pool):
        a = tp.ones(4096, dtype=tp.float32, device="cuda")
        b = a * 3.0 + 2.0
    tp.cuda.synchronize()
    assert abs(b.sum().item() - 5.0 * 4096) < 1e-3

    mid_allocs = lib.get_alloc_count()
    assert mid_allocs >= before_allocs + 2

    # Drop pool and allocator references while tensors are still alive to verify
    # DataPtr deleters retain ownership cleanly.
    del pool, alloc
    gc.collect()
    assert abs(b.sum().item() - 5.0 * 4096) < 1e-3

    del a, b
    gc.collect()
    tp.cuda.synchronize()

    after_allocs = lib.get_alloc_count()
    after_frees = lib.get_free_count()
    assert after_frees - before_frees == after_allocs - before_allocs
    assert lib.get_free_bytes() == lib.get_alloc_bytes()


def test_change_current_allocator_in_fresh_process(tmp_path):
    so_path = _build_pluggable_so(tmp_path)
    script = textwrap.dedent(
        f"""
        import ctypes, gc
        import tensorplay as tp

        assert tp.cuda.get_allocator_backend() == "native"
        alloc = tp.cuda.CUDAPluggableAllocator({so_path!r}, "my_alloc", "my_free")
        tp.cuda.change_current_allocator(alloc)
        assert tp.cuda.get_allocator_backend() == "pluggable"

        lib = ctypes.CDLL({so_path!r})
        lib.get_alloc_count.restype = ctypes.c_int64
        lib.get_free_count.restype = ctypes.c_int64

        x = tp.ones(8192, dtype=tp.float32, device="cuda")
        y = x * 4.0 + 1.0
        tp.cuda.synchronize()
        assert abs(y.sum().item() - 5.0 * 8192) < 1e-3
        assert lib.get_alloc_count() >= 2

        # Swapping allocator after initialization must raise RuntimeError.
        try:
            tp.cuda.change_current_allocator(alloc)
            raise AssertionError("expected RuntimeError on re-swap after allocation")
        except RuntimeError as exc:
            assert "already initialized" in str(exc).lower()

        del x, y
        gc.collect()
        tp.cuda.synchronize()
        assert lib.get_free_count() == lib.get_alloc_count()
        print("OK")
        """
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OK" in res.stdout
