"""MPS (Metal) device test helpers.

The helpers degrade to no-ops on a build without an MPS backend, so tests can
import this module unconditionally and use the decorators to skip.
"""

import contextlib
import unittest

import tensorplay as tp

__all__ = [
    "TEST_MPS",
    "skipMPSIf",
    "skipIfMPSUnavailable",
    "onlyMPS",
    "empty_cache",
    "MPSMemoryLeakCheck",
]

TEST_MPS = tp.mps.is_available() if hasattr(tp, "mps") else False


def _mps_available() -> bool:
    return bool(TEST_MPS)


skipIfMPSUnavailable = unittest.skipIf(
    not _mps_available(), "MPS is not available on this build"
)


def skipMPSIf(condition, reason):
    """Skips the decorated test when ``condition`` holds on an MPS build."""
    def decorator(fn):
        if _mps_available() and condition:
            return unittest.skip(reason)(fn)
        return fn

    return decorator


def onlyMPS(fn):
    """Marks a test to run only when an MPS device is present."""
    return unittest.skipIf(
        not _mps_available(), "MPS is not available on this build"
    )(fn)


def empty_cache():
    """Releases cached MPS buffers, if the backend is present."""
    if _mps_available():
        tp.mps.empty_cache()


class MPSMemoryLeakCheck:
    """Context manager that fails when a test leaks MPS memory.

    On a build without an MPS allocator counter the check is a no-op.
    """

    def __init__(self, test_case, name=""):
        self.test_case = test_case
        self.name = name
        self._before = 0
        self._has_counter = False

    def __enter__(self):
        if not _mps_available():
            return self
        tp.mps.synchronize()
        empty_cache()
        counter = getattr(tp.mps, "current_allocated_memory", None)
        if counter is not None:
            self._has_counter = True
            self._before = counter()
        return self

    def __exit__(self, *exc_info):
        if not _mps_available() or not self._has_counter:
            return False
        tp.mps.synchronize()
        after = tp.mps.current_allocated_memory()
        self.test_case.assertEqual(
            self._before,
            after,
            msg=f"The test leaked {after - self._before} bytes of MPS memory ({self.name}).",
        )
        return False
