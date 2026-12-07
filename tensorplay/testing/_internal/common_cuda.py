"""CUDA-specific test helpers: memory-leak detection and non-default-stream
enforcement.

These helpers are only meaningful on a CUDA build. Importing this module on a
CPU-only build succeeds; the guards simply skip their work.
"""

import contextlib
import unittest

import tensorplay as tp

__all__ = [
    "CUDA_ALREADY_INITIALIZED_ON_IMPORT",
    "CUDA_DEVICE",
    "TEST_MULTIGPU",
    "TEST_CUDNN",
    "TEST_CUDNN_VERSION",
    "CudaMemoryLeakCheck",
    "CudaNonDefaultStream",
    "skipCUDAMemoryLeakCheckIf",
    "skipCUDANonDefaultStreamIf",
    "deviceCountAtLeast",
    "get_cuda_memory_usage",
]

_CUDA_AVAILABLE = tp.cuda.is_available()
CUDA_ALREADY_INITIALIZED_ON_IMPORT = tp.cuda.is_initialized()
TEST_MULTIGPU = _CUDA_AVAILABLE and tp.cuda.device_count() >= 2
CUDA_DEVICE = tp.device("cuda:0") if _CUDA_AVAILABLE else None

_cudnn = getattr(tp.backends, "cudnn", None)
TEST_CUDNN = bool(_cudnn is not None and _cudnn.is_available())
TEST_CUDNN_VERSION = _cudnn.version() if TEST_CUDNN else 0


def get_cuda_memory_usage(device=None):
    """Returns the bytes currently allocated on ``device``."""
    return tp.cuda.memory_allocated(device) if _CUDA_AVAILABLE else 0


def skipCUDAMemoryLeakCheckIf(condition):
    """Marks a test to skip the CUDA memory-leak check when ``condition`` holds."""
    def decorator(fn):
        fn._do_cuda_memory_leak_check = not condition
        return fn
    return decorator


def skipCUDANonDefaultStreamIf(condition):
    """Marks a test to skip non-default-stream enforcement when ``condition`` holds."""
    def decorator(fn):
        fn._do_cuda_non_default_stream = not condition
        return fn
    return decorator


class CudaMemoryLeakCheck:
    """Context manager that fails when a test leaks CUDA memory.

    Records the allocated and cached bytes before the test body and checks
    afterwards that they returned to the baseline.  A test that allocates a
    tensor and forgets to release it will fail with a message naming the
    leaked byte count.

    On a CPU-only build this is a no-op.
    """

    def __init__(self, test_case, name="", ignore_alloc=False,
                 ignore_alloc_size=False):
        self.test_case = test_case
        self.name = name
        self.ignore_alloc = ignore_alloc
        self.ignore_alloc_size = ignore_alloc_size
        self.alloc_before = 0
        self.cached_before = 0

    def __enter__(self):
        if not _CUDA_AVAILABLE:
            return self
        tp.cuda.synchronize()
        tp.cuda.empty_cache()
        self.alloc_before = tp.cuda.memory_allocated()
        self.cached_before = tp.cuda.memory_reserved()
        return self

    def _check(self):
        if not _CUDA_AVAILABLE:
            return
        tp.cuda.synchronize()
        alloc_after = tp.cuda.memory_allocated()
        cached_after = tp.cuda.memory_reserved()
        self.test_case.assertEqual(
            self.alloc_before, alloc_after,
            msg=(
                f"The test leaked {alloc_after - self.alloc_before} bytes of "
                f"CUDA memory ({self.name})."
            ),
        )
        self.test_case.assertEqual(
            self.cached_before, cached_after,
            msg=(
                f"The test leaked {cached_after - self.cached_before} bytes of "
                f"cached CUDA memory ({self.name})."
            ),
        )

    def __exit__(self, *exc_info):
        self._check()
        return False


class CudaNonDefaultStream:
    """Context manager that runs the test body on a non-default CUDA stream.

    This exposes code paths that accidentally rely on the default stream and
    would break under stream capture or when the caller uses a custom stream.

    On a CPU-only build this is a no-op.
    """

    def __enter__(self):
        if not _CUDA_AVAILABLE:
            return self
        self._stream_ctx = tp.cuda.stream(tp.cuda.Stream())
        self._stream_ctx.__enter__()
        return self

    def __exit__(self, *exc_info):
        if not _CUDA_AVAILABLE:
            return False
        tp.cuda.synchronize()
        self._stream_ctx.__exit__(*exc_info)
        return False


def deviceCountAtLeast(count):
    """Skip unless at least ``count`` CUDA devices exist."""
    available = tp.cuda.device_count() if _CUDA_AVAILABLE else 0
    return unittest.skipIf(
        available < count,
        f"requires at least {count} CUDA devices, found {available}",
    )
