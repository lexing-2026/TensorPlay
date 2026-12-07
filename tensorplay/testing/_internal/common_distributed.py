"""Distributed test helpers.

The common case for a distributed unit test is a single process that needs a
process group so that collectives and ``DistributedDataParallel`` work.  The
:func:`init_process_group_single` context manager sets one up and tears it
down, and :func:`run_in_process_group` generalizes to a multi-process run.

Backend availability checks keep tests portable: a build without NCCL simply
skips the NCCL cases.
"""

import contextlib
import os
import tempfile
import unittest

import tensorplay as tp

__all__ = [
    "TEST_DISTRIBUTED",
    "TEST_SKIPS",
    "skipIfNoDistributed",
    "skipIfNoGloo",
    "skipIfNoNCCL",
    "skipIfNoMPI",
    "requires_gloo",
    "requires_nccl",
    "requires_mpi",
    "has_gloo",
    "has_nccl",
    "has_mpi",
    "at_least_x_gpu",
    "skip_if_lt_x_gpu",
    "get_timeout",
    "captured_output",
    "init_process_group_single",
    "run_in_process_group",
]

# Populated by callers that need to record known-failing (test, backend)
# combinations; the value shape is ``(skip_message, test_name)``.
TEST_SKIPS = {}


def _available(fn_name):
    try:
        fn = getattr(tp.distributed, fn_name, None)
        return bool(fn()) if fn is not None else False
    except Exception:
        return False


TEST_DISTRIBUTED = tp.distributed.is_available() if hasattr(tp, "distributed") else False

skipIfNoDistributed = unittest.skipIf(
    not TEST_DISTRIBUTED, "distributed package is not available"
)


def has_gloo():
    return TEST_DISTRIBUTED and _available("is_gloo_available")


def has_nccl():
    return TEST_DISTRIBUTED and _available("is_nccl_available")


def has_mpi():
    return TEST_DISTRIBUTED and _available("is_mpi_available")


skipIfNoGloo = unittest.skipIf(not has_gloo(), "gloo backend is not available")
skipIfNoNCCL = unittest.skipIf(not has_nccl(), "nccl backend is not available")
skipIfNoMPI = unittest.skipIf(not has_mpi(), "mpi backend is not available")


@contextlib.contextmanager
def _temporary_init_file():
    directory = tempfile.mkdtemp(prefix="tp-dist-")
    yield "file://" + os.path.join(directory, "init")


@contextlib.contextmanager
def init_process_group_single(backend="gloo"):
    """Initializes a one-process group for the duration of the block.

    If a group is already initialized the manager leaves it untouched, so
    nested use is safe.
    """
    if not TEST_DISTRIBUTED:
        raise unittest.SkipTest("distributed package is not available")
    if tp.distributed.is_initialized():
        yield
        return
    with _temporary_init_file() as init_method:
        tp.distributed.init_process_group(
            backend=backend, init_method=init_method, rank=0, world_size=1
        )
        try:
            yield
        finally:
            tp.distributed.destroy_process_group()


def _process_entry(rank, world_size, backend, init_method, fn):
    tp.distributed.init_process_group(
        backend=backend, init_method=init_method, rank=rank, world_size=world_size
    )
    try:
        fn(rank, world_size)
    finally:
        tp.distributed.destroy_process_group()


def run_in_process_group(fn, world_size=1, backend="gloo"):
    """Runs ``fn(rank, world_size)`` inside a process group.

    ``world_size == 1`` runs inline in the current process.  Larger groups
    are spawned with the multiprocessing launcher.  The call blocks until all
    processes finish and propagates the first worker failure.
    """
    if not TEST_DISTRIBUTED:
        raise unittest.SkipTest("distributed package is not available")
    if world_size == 1:
        with init_process_group_single(backend=backend):
            fn(0, 1)
        return

    with _temporary_init_file() as init_method:
        tp.multiprocessing.spawn(
            _process_entry,
            args=(world_size, backend, init_method, fn),
            nprocs=world_size,
            join=True,
        )


def requires_gloo():
    """Decorator that skips the test when gloo is unavailable."""
    return skipIfNoGloo


def requires_nccl():
    """Decorator that skips the test when NCCL is unavailable."""
    return skipIfNoNCCL


def requires_mpi():
    """Decorator that skips the test when MPI is unavailable."""
    return skipIfNoMPI


def at_least_x_gpu(x):
    """Returns True when at least ``x`` CUDA devices are present."""
    return tp.cuda.is_available() and tp.cuda.device_count() >= x


def skip_if_lt_x_gpu(x):
    """Decorator that skips the test when fewer than ``x`` GPUs exist."""
    return unittest.skipUnless(
        at_least_x_gpu(x), f"requires at least {x} CUDA devices"
    )


def get_timeout(test_id):
    """Returns the default multi-process timeout, in seconds."""
    return 1000


@contextlib.contextmanager
def captured_output():
    """Captures ``stdout`` and ``stderr`` for the duration of the block."""
    import io
    import sys

    new_out, new_err = io.StringIO(), io.StringIO()
    old_out, old_err = sys.stdout, sys.stderr
    try:
        sys.stdout, sys.stderr = new_out, new_err
        yield sys.stdout, sys.stderr
    finally:
        sys.stdout, sys.stderr = old_out, old_err
