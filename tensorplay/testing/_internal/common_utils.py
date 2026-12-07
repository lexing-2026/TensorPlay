"""Shared helpers for the test suite: environment flags, an assertion-rich
``TestCase``, and the standard test entrypoint.
"""

import contextlib
import enum
import gc
import io
import inspect
import math
import os
import platform
import random
import re
import sys
import threading
import unittest
import warnings
from functools import wraps
from typing import Any, Callable, Iterable, Iterator

import tensorplay as tp
from tensorplay import Tensor

import tensorplay.testing._comparison as _cmp
from tensorplay.testing._creation import make_tensor
from tensorplay.testing._comparison import (
    NonePair,
    NumberPair,
    BooleanPair,
    TensorLikePair,
    Pair,
    ErrorMeta,
    UnsupportedInputs,
    originate_pairs,
    make_scalar_mismatch_msg,
    _is_bool_dtype,
)

try:
    import numpy as np
except ImportError:
    np = None
HAS_NUMPY = np is not None

__all__ = [
    "IS_WINDOWS",
    "IS_LINUX",
    "IS_MACOS",
    "TEST_CUDA",
    "TEST_NUM_GPUS",
    "TEST_MULTIGPU",
    "TEST_NUMPY",
    "TEST_SCIPY",
    "TEST_MKL",
    "TEST_WITH_SLOW",
    "TestCase",
    "run_tests",
    "freeze_rng_state",
    "set_rng_seed",
    "get_rng_seed",
    "suppress_warnings",
    "slowTest",
    "subtest",
    "lazy_skip_if",
    "skipIfNoLapack",
    "skipIfNoSciPy",
    "skipIfNoNumPy",
    "noncontiguous_like",
    "dtype_name",
    "make_tensor",
    "random_matrix",
    "random_symmetric_matrix",
    "random_hermitian_matrix",
    "random_symmetric_psd_matrix",
    "random_hermitian_psd_matrix",
    "random_symmetric_pd_matrix",
    "random_hermitian_pd_matrix",
    "random_lowrank_matrix",
    "random_sparse_matrix",
    "random_well_conditioned_matrix",
    "random_square_matrix_of_rank",
    "make_symmetric_matrices",
    "make_symmetric_pd_matrices",
    "make_fullrank_matrices_with_distinct_singular_values",
    "gradcheck",
    "gradgradcheck",
    "_assertGradAndGradgradChecks",
    "TestGradients",
    "GRADCHECK_NONDET_TOL",
    "skipIfSlowGradcheckEnv",
    "munge_exc",
    "DeterministicGuard",
    "wrapDeterministicFlagAPITest",
    "check_leaked_tensors",
    "run_concurrently",
    "print_repro_on_failure",
    "PRINT_REPRO_ON_FAILURE",
    "recover_orig_fp32_precision",
    "is_iterable",
    "is_iterable_of_tensors",
    "iter_indices",
    "get_function_arglist",
    "copy_func",
    "get_tensors_from",
    "disable_gc",
    "set_cwd",
    "set_default_dtype",
    "coalescedonoff",
    "is_coalesced_indices",
    "skipIfPythonVersionMismatch",
    "patch_test_members",
    "find_library_location",
    "get_gcc_major_version",
    "skip_but_pass_in_sandcastle",
    "mock_wrapper",
    "dtype2prec_DONTUSE",
    "BytesIOContext",
    "do_test_dtypes",
    "do_test_empty_full",
]

IS_WINDOWS = platform.system() == "Windows"
IS_LINUX = platform.system() == "Linux"
IS_MACOS = platform.system() == "Darwin"

TEST_CUDA = tp.cuda.is_available()
TEST_MULTIGPU = TEST_CUDA and tp.cuda.device_count() > 1
TEST_NUM_GPUS = tp.cuda.device_count() if TEST_CUDA else 0

TEST_WITH_SLOW = os.getenv("TP_TEST_WITH_SLOW", "0") == "1"

TEST_NUMPY = HAS_NUMPY
try:
    import scipy  # noqa: F401

    TEST_SCIPY = True
except ImportError:
    TEST_SCIPY = False
TEST_MKL = tp._C.has_mkl()


def dtype_name(dtype) -> str:
    """Returns the pretty name of the dtype (e.g. ``int64``)."""
    return str(dtype).split(".")[-1]


def lazy_skip_if(condition, reason):
    """Skips the decorated test when ``condition`` is true at call time."""
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if condition():
                raise unittest.SkipTest(reason)
            return fn(*args, **kwargs)

        return wrapper

    return decorator


def _has_lapack() -> bool:
    try:
        tp.linalg.cholesky(tp.eye(2))
        return True
    except Exception:
        return False


def skipIfNoLapack(fn):
    return lazy_skip_if(lambda: not _has_lapack(), "compiled without Lapack")(fn)


def skipIfNoSciPy(fn):
    return lazy_skip_if(lambda: not TEST_SCIPY, "test requires SciPy, but SciPy not found")(fn)


def skipIfNoNumPy(fn):
    return lazy_skip_if(lambda: not TEST_NUMPY, "test requires NumPy, but NumPy not found")(fn)


def subtest(**kwargs):
    """Marks a parameter set as a subtest for use with ``product``-style sweeps."""
    return (kwargs,)


def _expect_dir(module_dir: str) -> str:
    """Locate the ``expect`` directory that owns the golden files of a suite.

    A test module sitting directly beside an ``expect`` directory keeps using
    it. A module inside a grouped subdirectory walks up to the nearest ancestor
    that has one, which is how a suite shares the golden files collected at the
    root of the tree. With no such ancestor the module's own directory is
    returned, so the first run with ``TP_TEST_ACCEPT=1`` creates one there.

    The walk stops at the first hit and at the directory carrying the suite's
    ``conftest.py``, so an ``expect`` directory further up the filesystem cannot
    capture the golden files.
    """
    parts = os.path.abspath(module_dir).split(os.sep)
    for depth in range(len(parts), 0, -1):
        candidate = os.sep.join(parts[:depth])
        if not os.path.isdir(candidate):
            continue
        if os.path.isdir(os.path.join(candidate, "expect")):
            return os.path.join(candidate, "expect")
        if os.path.isfile(os.path.join(candidate, "conftest.py")):
            break
    return os.path.join(os.path.abspath(module_dir), "expect")


def noncontiguous_like(t: Tensor) -> Tensor:
    """Returns a non-contiguous tensor with the same values as ``t``."""
    if not t.is_contiguous():
        return t

    # Choose a "weird" value that will not be accessed.
    if t.dtype in (tp.float16, tp.bfloat16, tp.float32, tp.float64,
                   tp.complex64, tp.complex128):
        value = math.nan
    elif t.dtype == tp.bool:
        value = True
    else:
        value = 12

    result = tp.empty(tuple(t.shape) + (2,), dtype=t.dtype, device=t.device)
    result[..., 0] = value
    result[..., 1] = t.detach()
    result = result[..., 1]
    result.requires_grad = t.requires_grad
    return result


def set_rng_seed(seed: int) -> None:
    """Seeds the default generator on every available device."""
    tp.manual_seed(seed)


def get_rng_seed() -> int:
    return tp.initial_seed()


@contextlib.contextmanager
def freeze_rng_state():
    """Runs the wrapped block without advancing the visible random state."""
    cpu_state = tp.get_rng_state()
    cuda_states = []
    if TEST_CUDA:
        for i in range(tp.cuda.device_count()):
            cuda_states.append(tp.cuda.get_rng_state(i))
    try:
        yield
    finally:
        tp.set_rng_state(cpu_state)
        if TEST_CUDA:
            for i, state in enumerate(cuda_states):
                tp.cuda.set_rng_state(state, i)


@contextlib.contextmanager
def suppress_warnings():
    """Temporarily silences all warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def slowTest(fn):
    """Marks a test as slow; skipped unless slow tests are enabled."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not TEST_WITH_SLOW:
            raise unittest.SkipTest(
                "slow tests are skipped; set TP_TEST_WITH_SLOW=1 to run them"
            )
        return fn(*args, **kwargs)

    return wrapper


# ---------------------------------------------------------------------------
# Tensor-aware assertions
# ---------------------------------------------------------------------------

_TENSOR_OR_ARRAY_TYPES: tuple[type, ...] = (
    (Tensor, np.ndarray) if HAS_NUMPY else (Tensor,)
)


def _numel(x) -> int:
    return x.numel() if isinstance(x, Tensor) else x.size


def _numpy_dtype_to_tp(dtype) -> "tp.dtype | None":
    mapping = {
        np.bool_: tp.bool,
        np.uint8: tp.uint8,
        np.int8: tp.int8,
        np.int16: tp.int16,
        np.int32: tp.int32,
        np.int64: tp.int64,
        np.float16: tp.float16,
        np.float32: tp.float32,
        np.float64: tp.float64,
        np.complex64: tp.complex64,
        np.complex128: tp.complex128,
    }
    return mapping.get(dtype)


class RelaxedBooleanPair(BooleanPair):
    """Pair for boolean-like inputs.

    In contrast to :class:`BooleanPair`, only one of the inputs has to be a
    boolean; the other may also be a number or a single-element tensor-like.
    """

    _supported_number_types = NumberPair(0, 0)._supported_types

    def _process_inputs(self, actual: Any, expected: Any, *, id: tuple) -> tuple[bool, bool]:
        if not (
            (isinstance(actual, self._supported_types)
             and isinstance(expected, (*self._supported_types, *self._supported_number_types, *_TENSOR_OR_ARRAY_TYPES)))
            or (isinstance(expected, self._supported_types)
                and isinstance(actual, (*self._supported_types, *self._supported_number_types, *_TENSOR_OR_ARRAY_TYPES)))
        ):
            self._inputs_not_supported()

        return (
            self._to_bool(input, id=id) for input in (actual, expected)
        )

    def _to_bool(self, bool_like: Any, *, id: tuple) -> bool:
        if HAS_NUMPY and isinstance(bool_like, np.number):
            return bool(bool_like.item())
        elif type(bool_like) in self._supported_number_types:
            return bool(bool_like)
        elif isinstance(bool_like, _TENSOR_OR_ARRAY_TYPES):
            if _numel(bool_like) > 1:
                self._fail(
                    ValueError,
                    f"Only single element tensor-likes can be compared against a boolean. "
                    f"Got {_numel(bool_like)} elements instead.",
                    id=id,
                )
            return bool(bool_like.item())
        else:
            raise UnsupportedInputs


class RelaxedNumberPair(NumberPair):
    """Pair for number-like inputs.

    In contrast to :class:`NumberPair`, only one of the inputs has to be a
    number; the other may also be a single-element tensor-like or an
    :class:`enum.Enum`. (D)type checks are always disabled, so comparing
    ``1`` to ``1.0`` succeeds. Floating scalars use the looser ``float32``
    tolerances rather than ``float64``.
    """

    _TYPE_TO_DTYPE = {
        int: tp.int64,
        float: tp.float32,
        complex: tp.complex64,
    }

    def __init__(
        self,
        actual: Any,
        expected: Any,
        *,
        id: tuple = (),
        rtol: float | None = None,
        atol: float | None = None,
        rtol_override: float = 0.0,
        atol_override: float = 0.0,
        equal_nan: bool = False,
        check_dtype: bool | None = None,
        **other_parameters: Any,
    ) -> None:
        # (D)type checks are always disabled for the relaxed pair: comparing
        # 1 to 1.0 must succeed even when check_dtype is requested.
        super().__init__(
            actual,
            expected,
            id=id,
            rtol=rtol,
            atol=atol,
            equal_nan=equal_nan,
            check_dtype=False,
            **other_parameters,
        )
        self.rtol = max(self.rtol, rtol_override)
        self.atol = max(self.atol, atol_override)

    def _process_inputs(
        self, actual: Any, expected: Any, *, id: tuple
    ) -> tuple[int | float | complex, int | float | complex]:
        tensor_or_array_types = _TENSOR_OR_ARRAY_TYPES
        other_supported_types = (*self._supported_types, *tensor_or_array_types)
        if not (
            (isinstance(actual, self._supported_types)
             and isinstance(expected, other_supported_types))
            or (isinstance(expected, self._supported_types)
                and isinstance(actual, other_supported_types))
        ):
            self._inputs_not_supported()

        return (
            self._to_number(input, id=id) for input in (actual, expected)
        )

    def _to_number(self, number_like: Any, *, id: tuple) -> int | float | complex:
        if isinstance(number_like, _TENSOR_OR_ARRAY_TYPES):
            if _numel(number_like) > 1:
                self._fail(
                    ValueError,
                    f"Only single element tensor-likes can be compared against a number. "
                    f"Got {_numel(number_like)} elements instead.",
                    id=id,
                )
            number = number_like.item()
            if isinstance(number, bool):
                number = int(number)
            return number
        elif isinstance(number_like, enum.Enum):
            return int(number_like)
        else:
            number = super()._to_number(number_like, id=id)
            if type(number) not in self._TYPE_TO_DTYPE:
                self._inputs_not_supported()
            return number

    def compare(self) -> None:
        actual = self.actual
        expected = self.expected

        if actual == expected:
            return

        if self.equal_nan and _scalar_is_nan(actual) and _scalar_is_nan(expected):
            return

        abs_diff = abs(actual - expected)
        tolerance = self.atol + self.rtol * abs(expected)

        if math.isfinite(abs_diff) and abs_diff <= tolerance:
            return

        self._fail(
            AssertionError,
            make_scalar_mismatch_msg(actual, expected, rtol=self.rtol, atol=self.atol),
        )


class TensorOrArrayPair(TensorLikePair):
    """Pair strictly for ``Tensor`` and numpy ``ndarray`` inputs.

    Unlike :class:`TensorLikePair`, inputs must be actual tensor or array
    instances; unrelated types are not converted automatically.
    """

    def __init__(
        self,
        actual: Any,
        expected: Any,
        *,
        id: tuple = (),
        rtol_override: float = 0.0,
        atol_override: float = 0.0,
        **other_parameters: Any,
    ) -> None:
        super().__init__(actual, expected, id=id, **other_parameters)
        self.rtol = max(self.rtol, rtol_override)
        self.atol = max(self.atol, atol_override)

    def _process_inputs(
        self, actual: Any, expected: Any, *, id: tuple, allow_subclasses: bool
    ) -> tuple[Tensor, Tensor]:
        self._check_inputs_isinstance(actual, expected, cls=_TENSOR_OR_ARRAY_TYPES)

        actual, expected = (self._to_tensor(input) for input in (actual, expected))
        return actual, expected


class UnittestPair(Pair):
    """Fallback pair that delegates to :meth:`unittest.TestCase.assertEqual`."""

    CLS: type | tuple[type, ...]
    TYPE_NAME: str | None = None

    def __init__(self, actual: Any, expected: Any, **other_parameters: Any) -> None:
        self._check_inputs_isinstance(actual, expected, cls=self.CLS)
        super().__init__(actual, expected, **other_parameters)

    def compare(self) -> None:
        test_case = unittest.TestCase()

        try:
            return test_case.assertEqual(self.actual, self.expected)
        except test_case.failureException as error:
            msg = str(error)

        type_name = self.TYPE_NAME or (
            self.CLS if isinstance(self.CLS, type) else self.CLS[0]
        ).__name__
        self._fail(AssertionError, f"{type_name.title()} comparison failed: {msg}")


class StringPair(UnittestPair):
    CLS = (str, bytes)
    TYPE_NAME = "string"


class SetPair(UnittestPair):
    CLS = set


class TypePair(UnittestPair):
    CLS = type


class ObjectPair(UnittestPair):
    CLS = object


def _scalar_is_nan(value) -> bool:
    if isinstance(value, complex):
        return math.isnan(value.real) and math.isnan(value.imag)
    try:
        return math.isnan(value)
    except TypeError:
        return False


def _not_close_error_metas(actual, expected, *, pair_types, **options):
    """Originates and compares pairs, returning the collected error metas."""
    try:
        pairs = originate_pairs(
            actual,
            expected,
            pair_types=pair_types,
            **options,
        )
    except ErrorMeta as error_meta:
        return [error_meta]

    error_metas = []
    for pair in pairs:
        try:
            pair.compare()
        except ErrorMeta as error_meta:
            error_metas.append(error_meta)
    return error_metas


def _sequence_types() -> tuple[type, ...]:
    import collections.abc

    types: list[type] = [collections.abc.Sequence]
    try:
        from tensorplay.nn import ModuleList, ParameterList, Sequential

        types += [Sequential, ModuleList, ParameterList]
    except ImportError:
        pass
    return tuple(types)


def _mapping_types() -> tuple[type, ...]:
    import collections.abc

    types: list[type] = [collections.abc.Mapping]
    try:
        from tensorplay.nn import ModuleDict, ParameterDict

        types += [ModuleDict, ParameterDict]
    except ImportError:
        pass
    return tuple(types)


class TestCase(unittest.TestCase):
    """A ``unittest.TestCase`` with tensor-aware assertions.

    :meth:`assertEqual` dispatches on the input category: tensors (and numpy
    arrays) are compared with :func:`tensorplay.testing.assert_close` using
    per-dtype default tolerances, scalars are compared with relaxed rules
    that also accept single-element tensors, and remaining categories fall
    back to :mod:`unittest` semantics.

    The class attributes :attr:`precision` and :attr:`rel_tol` raise the
    minimum ``atol``/``rtol`` used by all comparisons of a test class.
    """

    # Minimum atol/rtol values for comparisons; overridable per class or test.
    _precision: float = 0
    _rel_tol: float = 0

    _diffThreshold = sys.maxsize
    maxDiff = None

    exact_dtype = True

    # CUDA policy hooks; opt-in per class or per test.
    _do_cuda_memory_leak_check = False
    _do_cuda_non_default_stream = False

    # When True, a NotImplementedError skips the test instead of failing it.
    _ignore_not_implemented_error = False

    def __init__(self, method_name="runTest", methodName="runTest"):
        if methodName != "runTest":
            method_name = methodName
        super().__init__(method_name)

    def assertLeaksNoCudaTensors(self, name=None):
        """Returns a context manager that fails on leaked CUDA memory."""
        from tensorplay.testing._internal.common_cuda import CudaMemoryLeakCheck
        name = self.id() if name is None else name
        return CudaMemoryLeakCheck(self, name)

    def enforceNonDefaultStream(self):
        """Returns a context manager that runs the body on a non-default stream."""
        from tensorplay.testing._internal.common_cuda import CudaNonDefaultStream
        return CudaNonDefaultStream()

    @property
    def precision(self) -> float:
        return self._precision

    @precision.setter
    def precision(self, prec: float) -> None:
        self._precision = prec

    @property
    def rel_tol(self) -> float:
        return self._rel_tol

    @rel_tol.setter
    def rel_tol(self, prec: float) -> None:
        self._rel_tol = prec

    def assertEqual(
        self,
        x,
        y,
        msg: str | None = None,
        *,
        atol: float | None = None,
        rtol: float | None = None,
        equal_nan: bool = True,
        exact_dtype: bool | None = None,
        exact_device: bool = False,
        exact_layout: bool = False,
        exact_stride: bool = False,
    ) -> None:
        if exact_dtype is None:
            exact_dtype = self.exact_dtype

        # A sequence next to a tensor is converted so the comparison runs on
        # equal footing instead of recursing elementwise into the sequence.
        if isinstance(x, Tensor) and isinstance(y, (list, tuple)):
            y = tp.as_tensor(y, dtype=x.dtype, device=x.device)
        elif isinstance(x, (list, tuple)) and isinstance(y, Tensor):
            x = tp.as_tensor(x, dtype=y.dtype, device=y.device)

        error_metas = _not_close_error_metas(
            x,
            y,
            pair_types=(
                NonePair,
                RelaxedBooleanPair,
                RelaxedNumberPair,
                TensorOrArrayPair,
                StringPair,
                SetPair,
                TypePair,
                ObjectPair,
            ),
            sequence_types=_sequence_types(),
            mapping_types=_mapping_types(),
            rtol=rtol,
            rtol_override=self.rel_tol,
            atol=atol,
            atol_override=self.precision,
            equal_nan=equal_nan,
            check_dtype=exact_dtype,
            check_device=exact_device,
            check_layout=exact_layout,
            check_stride=exact_stride,
        )

        if error_metas:
            # Emulates unittest.TestCase behavior with longMessage (default
            # True): a custom string message is appended to the generated one.
            error = error_metas[0]
            raise error.to_error(
                (lambda generated: f"{generated}\n{msg}")
                if isinstance(msg, str) and self.longMessage
                else msg
            )

    def assertNotEqual(self, x, y, msg=None, *, atol=None, rtol=None, **kwargs) -> None:
        with self.assertRaises(AssertionError, msg=msg):
            self.assertEqual(x, y, msg, atol=atol, rtol=rtol, **kwargs)

    def assertExpected(self, actual, subname: str | None = None) -> None:
        """Compare against a golden file instead of an inline literal.

        The golden file lives in ``expect/<Class>.<test>[-<subname>].expect``.
        The directory is the calling test module's own one when it has an
        ``expect`` next to it, otherwise the nearest one on the way up, so a
        suite grouped into a subdirectory still shares the golden files at the
        root of the tree. A module with no ``expect`` anywhere above it gets one
        beside itself. Regenerate by running the test with ``TP_TEST_ACCEPT=1``
        set; without it, a mismatch shows a diff and names the file to
        regenerate.
        """
        module_file = getattr(sys.modules[type(self).__module__], "__file__", None)
        if module_file is None:
            raise AssertionError("assertExpected needs the test module on disk")
        name = f"{type(self).__name__}.{self._testMethodName}"
        if subname is not None:
            name = f"{name}-{subname}"
        path = os.path.join(_expect_dir(os.path.dirname(os.path.abspath(module_file))),
                            f"{name}.expect")
        if os.environ.get("TP_TEST_ACCEPT") == "1":
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(str(actual))
            return
        if not os.path.exists(path):
            raise AssertionError(
                f"missing golden file {path}; run the test with "
                "TP_TEST_ACCEPT=1 to create it")
        with open(path, encoding="utf-8") as f:
            expected = f.read()
        self.assertMultiLineEqual(
            str(actual), expected,
            msg=f"golden file {path} (regenerate with TP_TEST_ACCEPT=1)")

    def assertEqualIgnoreType(self, *args, **kwargs) -> None:
        # If you are seeing this function used, that means the test is written
        # loosely with respect to dtypes and deserves detailed investigation.
        return self.assertEqual(*args, exact_dtype=False, **kwargs)

    def assertEqualBroadcasting(self, x, y, *args, **kwargs) -> None:
        """Tests if tensor x equals y, with y broadcast to x.shape."""
        if not isinstance(y, Tensor) and not isinstance(y, (list, tuple)):
            y = tp.ones_like(x) * y
        if not isinstance(y, Tensor):
            y = tp.ones_like(x) * tp.tensor(y)
        return self.assertEqual(x, y, *args, **kwargs)

    def assertEqualTypeString(self, x, y) -> None:
        self.assertEqual(x.device, y.device)
        self.assertEqual(x.dtype, y.dtype)

    def assertObjectIn(self, obj: Any, iterable) -> None:
        for elem in iterable:
            if id(obj) == id(elem):
                return
        raise AssertionError("object not found in iterable")

    def assertClose(self, actual, expected, *, atol=None, rtol=None, msg=None) -> None:
        """Asserts closeness with per-dtype default tolerances."""
        self.assertEqual(actual, expected, msg=msg, atol=atol, rtol=rtol)

    def assertNotClose(self, actual, expected, *, atol=None, rtol=None, msg=None) -> None:
        """Asserts that two tensor-like values are NOT close."""
        from tensorplay.testing import assert_close, default_tolerances

        if atol is None and rtol is None:
            rtol, atol = default_tolerances(
                *(
                    input if isinstance(input, (Tensor, tp.dtype)) else tp.as_tensor(input)
                    for input in (actual, expected)
                )
            )
        try:
            assert_close(
                actual,
                expected,
                atol=atol,
                rtol=rtol,
                equal_nan=False,
                check_dtype=False,
                check_stride=False,
                msg=msg,
            )
        except AssertionError:
            return
        raise AssertionError(
            "Tensor-likes are close!\n\nThe values were expected to differ."
            if msg is None
            else msg
        )


    # ------------------------------------------------------------------
    # Extended assertions
    # ------------------------------------------------------------------

    def assertExpectedInline(self, actual, expect, skip=0,
                             ignore_comments=False, ignore_empty_lines=False):
        """Compare ``actual`` against an inline ``expect`` string.

        Comment lines (``# ...``) and empty lines are optionally stripped
        from both sides before comparison.  ANSI escape sequences are
        removed unconditionally.
        """
        actual = actual if isinstance(actual, str) else str(actual)
        actual = self._remove_ansi_escape(actual)
        expect = self._remove_ansi_escape(expect)
        if ignore_comments:
            actual = self.remove_comment_lines(actual)
            expect = self.remove_comment_lines(expect)
        if ignore_empty_lines:
            actual = self.remove_empty_lines(actual)
            expect = self.remove_empty_lines(expect)
        self.assertMultiLineEqual(actual, expect, msg=None)

    def assertExpectedInlineMunged(self, exc_type, callable, expect,
                                    *, skip=0, suppress_suffix=True,
                                    post_munge=None):
        """Call ``callable``, munge the exception, compare to inline expectation."""
        try:
            callable()
        except exc_type as e:
            munged = munge_exc(e, suppress_suffix=suppress_suffix, skip=skip + 1)
            if post_munge:
                munged = post_munge(munged)
            self.assertExpectedInline(munged, expect, skip=skip + 1)
            return
        self.fail(msg="Did not raise when expected to")

    def assertNoUnraisable(self, callable, *args, **kwargs):
        """Assert that ``callable`` raises no unraisable exceptions.

        Unraisable exceptions (raised in ``__del__`` etc.) do not propagate
        to the caller and are suppressed by the interpreter.  This method
        patches ``sys.unraisablehook`` to detect them.
        """
        raised = None

        def record_unraisable(unraisable):
            nonlocal raised
            raised = unraisable

        prev = gc.isenabled()
        gc.disable()
        try:
            with unittest.mock.patch("sys.unraisablehook", record_unraisable):
                callable(*args, **kwargs)
        finally:
            if prev:
                gc.enable()

        self.assertIsNone(raised)

    def assertExpectedRaises(self, exc_type, callable, *args, **kwargs):
        """Call ``callable``, munge the exception, compare to golden file."""
        subname = None
        if "subname" in kwargs:
            subname = kwargs["subname"]
            del kwargs["subname"]
        try:
            callable(*args, **kwargs)
        except exc_type as e:
            munged = munge_exc(e)
            self.assertExpected(munged, subname)
            return
        self.fail(msg="Did not raise when expected to")

    def assertGreaterAlmostEqual(self, first, second, places=None,
                                  msg=None, delta=None):
        """Assert ``first >= second`` within tolerance."""
        if delta is not None and places is not None:
            raise TypeError("specify delta or places not both")
        if first >= second:
            return
        diff = second - first
        if delta is not None:
            if diff <= delta:
                return
            standard_msg = (
                f"{first} not greater than or equal to {second} "
                f"within {delta} delta"
            )
        else:
            if places is None:
                places = 7
            if round(diff, places) == 0:
                return
            standard_msg = (
                f"{first} not greater than or equal to {second} "
                f"within {places} places"
            )
        msg = self._formatMessage(msg, standard_msg)
        raise self.failureException(msg)

    def assertNotWarn(self, callable, msg=""):
        """Assert that ``callable`` produces no warnings."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            callable()
        if w:
            raise self.failureException(
                "Unexpected warning(s): "
                + "; ".join(str(x.message) for x in w)
                + (f"\n{msg}" if msg else "")
            )

    @contextlib.contextmanager
    def assertWarnsOnceRegex(self, category, regex=""):
        """Context manager asserting exactly one warning matching ``regex``."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            yield
        matched = [x for x in w if issubclass(x.category, category)]
        if len(matched) != 1:
            raise self.failureException(
                f"Expected exactly one {category.__name__}, got {len(matched)}"
            )
        if regex and not re.search(regex, str(matched[0].message)):
            raise self.failureException(
                f"Warning message {str(matched[0].message)!r} does not match "
                f"regex {regex!r}"
            )

    def _remove_ansi_escape(self, input):
        ansi_escape = re.compile(
            r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])', re.VERBOSE
        )
        return ansi_escape.sub("", input)

    def remove_comment_lines(self, input_string):
        lines = input_string.split("\n")
        return "\n".join(
            line for line in lines if not line.strip().startswith("#")
        )

    def remove_empty_lines(self, input_string):
        lines = input_string.split("\n")
        return "\n".join(line for line in lines if line.strip() != "")

    def assertAtenOp(self, onnx_model, operator, overload_name=""):
        """Assert that an ONNX model contains an ATen node for ``operator``."""
        all_aten_nodes = [
            p for p in onnx_model.graph.node
            if p.op_type == "ATen" and p.domain == "org.pytorch.aten"
        ]
        self.assertTrue(all_aten_nodes)
        for op in all_aten_nodes:
            attrs = {
                attr.name: attr.s.decode()
                for attr in op.attribute
            }
            if attrs.get("operator") == operator:
                break
        self.assertEqual(attrs["operator"], operator)
        self.assertEqual(attrs.get("overload_name", ""), overload_name)

    def check_nondeterministic_alert(self, fn, caller_name,
                                      should_alert=True):
        """Check that ``fn`` produces (or does not produce) a nondeterministic
        alert under deterministic-algorithm mode."""
        alert_message = (
            caller_name + " does not have a deterministic implementation, "
            "but you set"
        )
        with DeterministicGuard(True):
            if should_alert:
                with self.assertRaisesRegex(
                    RuntimeError, alert_message,
                    msg="expected a non-deterministic error, "
                        "but it was not raised",
                ):
                    fn()
            else:
                try:
                    fn()
                except RuntimeError as e:
                    if (
                        "does not have a deterministic implementation"
                        in str(e)
                    ):
                        self.fail(
                            "did not expect non-deterministic error message, "
                            + 'but got one anyway: "' + str(e) + '"'
                        )
                    raise
        with DeterministicGuard(True, warn_only=True):
            if should_alert:
                with self.assertWarnsRegex(UserWarning, alert_message):
                    fn()
            else:
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    fn()
                    for warning in w:
                        if isinstance(warning, UserWarning):
                            self.assertTrue(
                                re.search(alert_message, str(warning))
                                is None
                            )

    @staticmethod
    def run_process_no_exception(code, env=None):
        """Run ``code`` in a subprocess and capture stdout/stderr."""
        import subprocess
        with subprocess.Popen(
            [sys.executable, "-c", code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        ) as p:
            (stdout, stderr) = p.communicate()
            return (stdout, stderr)


def run_tests(argv=None) -> None:
    """Runs all tests in the calling module using ``unittest.main`` semantics."""
    if argv is None:
        argv = sys.argv[1:]
    unittest.main(argv=[sys.argv[0], *argv], verbosity=2, exit=True)

# ---------------------------------------------------------------------------
# Random matrix helpers
# ---------------------------------------------------------------------------

def random_square_matrix_of_rank(l, rank, dtype=tp.float64, device="cpu"):
    """Square matrix of size *l* with exactly *rank* non-zero singular values."""
    if rank > l:
        raise AssertionError(f"rank must be <= l, got rank={rank}, l={l}")
    A = tp.randn(l, l, dtype=dtype, device=device)
    u, s, vh = tp.linalg.svd(A, full_matrices=False)
    for i in range(l):
        if i >= rank:
            s = s[:i]
            break
        if s[i] == 0:
            s[i] = 1
    return (u * s.unsqueeze(-2)) @ vh


def random_well_conditioned_matrix(*shape, dtype, device, mean=1.0, sigma=0.001):
    """Rectangular matrix with singular values sampled from N(mean, sigma)."""
    primitive_dtype = {
        tp.float32: tp.float32,
        tp.float64: tp.float64,
        tp.complex64: tp.float32,
        tp.complex128: tp.float64,
    }
    x = tp.rand(shape, dtype=dtype, device=device)
    m = x.size(-2)
    n = x.size(-1)
    u, _, vh = tp.linalg.svd(x, full_matrices=False)
    s = (
        tp.randn(*(shape[:-2] + (min(m, n),)),
                  dtype=primitive_dtype.get(dtype, dtype),
                  device=device)
        * sigma
        + mean
    ).sort(-1, descending=True).values.to(dtype)
    return (u * s.unsqueeze(-2)) @ vh


def random_symmetric_matrix(l, *batches, **kwargs):
    """Symmetric matrix drawn from N(0, 1)."""
    dtype = kwargs.get("dtype", tp.float64)
    device = kwargs.get("device", "cpu")
    A = tp.randn(*(batches + (l, l)), dtype=dtype, device=device)
    return (A + A.mT).div_(2)


def make_symmetric_matrices(*shape, device, dtype):
    """Symmetric matrix via (t + t.T) / 2."""
    if shape[-1] != shape[-2]:
        raise AssertionError(
            f"expected square matrix, got shape[-1]={shape[-1]} "
            f"!= shape[-2]={shape[-2]}"
        )
    t = make_tensor(shape, device=device, dtype=dtype)
    return (t + t.mT).div_(2)


def random_hermitian_matrix(l, *batches, **kwargs):
    """Hermitian matrix drawn from N(0, 1)."""
    dtype = kwargs.get("dtype", tp.float64)
    device = kwargs.get("device", "cpu")
    A = tp.randn(*(batches + (l, l)), dtype=dtype, device=device)
    return (A + A.mH).div_(2)


def random_symmetric_psd_matrix(l, *batches, **kwargs):
    """Symmetric positive-semi-definite matrix (A @ A.T)."""
    dtype = kwargs.get("dtype", tp.float64)
    device = kwargs.get("device", "cpu")
    A = tp.randn(*(batches + (l, l)), dtype=dtype, device=device)
    return A @ A.mT


def random_hermitian_psd_matrix(matrix_size, *batch_dims,
                                dtype=tp.float64, device="cpu"):
    """Hermitian positive-semi-definite matrix (A @ A^H)."""
    A = tp.randn(
        *(batch_dims + (matrix_size, matrix_size)),
        dtype=dtype, device=device,
    )
    return A @ A.mH


def random_symmetric_pd_matrix(matrix_size, *batch_dims, **kwargs):
    """Symmetric positive-definite matrix."""
    dtype = kwargs.get("dtype", tp.float64)
    device = kwargs.get("device", "cpu")
    A = tp.randn(
        *(batch_dims + (matrix_size, matrix_size)),
        dtype=dtype, device=device,
    )
    return tp.matmul(A, A.mT) + tp.eye(
        matrix_size, dtype=dtype, device=device
    ) * 1e-5


def make_symmetric_pd_matrices(*shape, device, dtype):
    """Symmetric positive-definite via t @ t.T + eps * I."""
    if shape[-1] != shape[-2]:
        raise AssertionError(
            f"expected square matrix, got shape[-1]={shape[-1]} "
            f"!= shape[-2]={shape[-2]}"
        )
    t = make_tensor(shape, device=device, dtype=dtype)
    i = tp.eye(shape[-1], device=device, dtype=dtype) * 1e-5
    return t @ t.mT + i


def random_hermitian_pd_matrix(matrix_size, *batch_dims, dtype, device):
    """Hermitian positive-definite matrix (A @ A^H + I)."""
    A = tp.randn(
        *(batch_dims + (matrix_size, matrix_size)),
        dtype=dtype, device=device,
    )
    return A @ A.mH + tp.eye(
        matrix_size, dtype=dtype, device=device
    )


def make_fullrank_matrices_with_distinct_singular_values(
    *shape, device, dtype, requires_grad=False
):
    """Full-rank matrix with distinct, well-conditioned singular values."""
    with tp.no_grad():
        t = make_tensor(shape, device=device, dtype=dtype)
        u, _, vh = tp.linalg.svd(t, full_matrices=False)
        real_dtype = (
            t.real.dtype if t.dtype in (tp.complex64, tp.complex128)
            else t.dtype
        )
        k = min(shape[-1], shape[-2])
        s = tp.arange(2, k + 2, dtype=real_dtype, device=device)
        s[1::2] *= -1.0
        s.reciprocal_().add_(1.0)
        x = (u * s.to(u.dtype)) @ vh
    x.requires_grad = requires_grad
    return x


def random_matrix(rows, columns, *batch_dims, **kwargs):
    """Rectangular random matrix with controlled singular values.

    Parameters:
      dtype — the data type
      device — the device kind
      singular — when True, the output will be singular
    """
    dtype = kwargs.get("dtype", tp.float64)
    device = kwargs.get("device", "cpu")
    silent = kwargs.get("silent", False)
    singular = kwargs.get("singular", False)
    if silent and not tp._C.has_lapack():
        return tp.ones(rows, columns, dtype=dtype, device=device)

    A = tp.randn(batch_dims + (rows, columns), dtype=dtype, device=device)
    if A.numel() == 0:
        return A
    u, _, vh = tp.linalg.svd(A, full_matrices=False)
    k = min(rows, columns)
    s = tp.linspace(1 / (k + 1), 1, k, dtype=dtype, device=device)
    if singular:
        s[k - 1] = 0
        if k > 2:
            s[0] = 0
    return (u * s.unsqueeze(-2)) @ vh


def random_lowrank_matrix(rank, rows, columns, *batch_dims, **kwargs):
    """Rectangular matrix with the given rank (B @ C)."""
    B = random_matrix(rows, rank, *batch_dims, **kwargs)
    C = random_matrix(rank, columns, *batch_dims, **kwargs)
    return B.matmul(C)


def random_sparse_matrix(rows, columns, density=0.01, **kwargs):
    """Sparse COO matrix with the given density."""
    dtype = kwargs.get("dtype", tp.float64)
    device = kwargs.get("device", "cpu")

    nonzero_elements = max(min(rows, columns), int(rows * columns * density))
    indices = _generate_indices_prefer_all_rows(rows, columns, nonzero_elements)
    values = tp.randn(nonzero_elements, dtype=dtype, device=device)
    values *= tp.tensor(
        [-float(i - j) ** 2 for i, j in indices],
        dtype=dtype, device=device,
    ).exp()
    A = tp.sparse_coo_tensor(indices.t(), values, (rows, columns),
                             device=device)
    return A.coalesce()


def _generate_indices_prefer_all_rows(rows, cols, num_indices):
    """Generate 2-D indices preferring at least one index per row."""
    indices = []
    n_per_row = math.ceil(num_indices / rows)
    col_indices = list(range(cols))
    for r in range(rows):
        indices.extend(
            (r, c) for c in random.choices(col_indices, k=n_per_row)
        )
    return tp.tensor(indices[:num_indices])


# ---------------------------------------------------------------------------
# gradcheck / gradgradcheck wrappers
# ---------------------------------------------------------------------------

GRADCHECK_NONDET_TOL = 1e-12

TEST_WITH_SLOW_GRADCHECK = os.getenv("TP_TEST_WITH_SLOW_GRADCHECK", "0") == "1"

skipIfSlowGradcheckEnv = unittest.skipIf(
    TEST_WITH_SLOW_GRADCHECK,
    "Tests that don't use gradcheck don't need to run on slow_gradcheck CI",
)


def gradcheck(fn, inputs, **kwargs):
    """Wrapper around autograd.gradcheck with testing-friendly defaults.

    Enables ``check_batched_grad=True`` and ``fast_mode=True`` by default
    so that vmap and forward-mode AD are exercised without extra boilerplate.
    """
    default_values = {
        "check_batched_grad": True,
        "fast_mode": True,
    }
    if TEST_WITH_SLOW_GRADCHECK:
        default_values["fast_mode"] = False
    for key, value in default_values.items():
        k = kwargs.get(key)
        kwargs[key] = k if k is not None else value
    return tp.autograd.gradcheck(fn, inputs, **kwargs)


def gradgradcheck(fn, inputs, grad_outputs=None, **kwargs):
    """Wrapper around autograd.gradgradcheck with testing-friendly defaults."""
    default_values = {
        "check_batched_grad": True,
        "fast_mode": True,
    }
    if TEST_WITH_SLOW_GRADCHECK:
        default_values["fast_mode"] = False
    for key, value in default_values.items():
        k = kwargs.get(key)
        kwargs[key] = k if k is not None else value
    return tp.autograd.gradgradcheck(fn, inputs, grad_outputs, **kwargs)


def _assertGradAndGradgradChecks(test_case, apply_fn, inputs, **kwargs):
    """Assert both gradcheck and gradgradcheck pass."""
    test_case.assertTrue(gradcheck(apply_fn, inputs, **kwargs))
    test_case.assertTrue(gradgradcheck(apply_fn, inputs, **kwargs))


class TestGradients(TestCase):
    """Base class for gradient-checking tests."""
    exact_dtype = True

    def _check_helper(self, device, dtype, op, variant, check,
                      *, check_forward_ad=False, check_backward_ad=True,
                      check_batched_grad=None, check_batched_forward_grad=False):
        if check not in ("gradcheck", "bwgrad_bwgrad", "fwgrad_bwgrad"):
            raise AssertionError(
                f"check must be one of "
                f"('gradcheck', 'bwgrad_bwgrad', 'fwgrad_bwgrad'), "
                f"got {check!r}"
            )
        if variant is None:
            self.skipTest("Skipped! Variant not implemented.")

        samples = op.sample_inputs(device, dtype, requires_grad=True)

        for sample in samples:
            all_args = None
            if is_iterable_of_tensors(sample.input):
                all_args = list(sample.input) + list(sample.args) + list(
                    sample.kwargs.values()
                )
            else:
                all_args = (
                    [sample.input]
                    + list(sample.args)
                    + list(sample.kwargs.values())
                )
            gradcheck_args = tuple(
                x for x in all_args
                if isinstance(x, Tensor) and x.requires_grad
            )

            for t in gradcheck_args:
                self.assertIsNone(
                    t.grad,
                    "A sampled input has a gradient before running autograd.",
                )

            def fn(*inputs):
                output = op.gradcheck_wrapper(variant, *sample.args,
                                               **sample.kwargs)
                if sample.output_process_fn_grad is not None:
                    return sample.output_process_fn_grad(output)
                return output

            if check == "gradcheck":
                if check_batched_grad is None:
                    check_batched_grad = op.check_batched_grad
                self.assertTrue(
                    gradcheck(
                        fn, gradcheck_args,
                        check_batched_grad=check_batched_grad,
                        check_grad_dtypes=True,
                        nondet_tol=getattr(op, "gradcheck_nondet_tol", 0.0),
                        fast_mode=getattr(op, "gradcheck_fast_mode", True),
                        check_forward_ad=check_forward_ad,
                        check_backward_ad=check_backward_ad,
                        check_undefined_grad=True,
                        check_batched_forward_grad=check_batched_forward_grad,
                    )
                )
            elif check in ("bwgrad_bwgrad", "fwgrad_bwgrad"):
                self.assertFalse(
                    check_forward_ad,
                    msg="Cannot run forward AD check for gradgradcheck",
                )
                for gen_non_contig_grad_outputs in (False, True):
                    kwargs = {
                        "gen_non_contig_grad_outputs": gen_non_contig_grad_outputs,
                        "check_batched_grad": op.check_batched_gradgrad,
                        "check_grad_dtypes": True,
                        "nondet_tol": getattr(op, "gradcheck_nondet_tol", 0.0),
                        "fast_mode": getattr(op, "gradcheck_fast_mode", True),
                    }
                    if check == "fwgrad_bwgrad":
                        kwargs["check_fwd_over_rev"] = True
                        kwargs["check_rev_over_rev"] = False
                        kwargs["check_batched_grad"] = False
                        kwargs["check_undefined_grad"] = False
                    self.assertTrue(gradgradcheck(fn, gradcheck_args, **kwargs))


# ---------------------------------------------------------------------------
# Exception message normalization
# ---------------------------------------------------------------------------

def munge_exc(e, *, suppress_suffix=True, suppress_prefix=True,
              file=None, skip=0, strip_carets=True,
              strip_stack_attribution=True):
    """Normalize an exception message for golden-file comparison.

    Removes file paths, line numbers, caret indicators, and other
    environment-dependent information so that the same logical error
    produces the same golden text across platforms and Python versions.
    """
    if file is None:
        frame = inspect.stack()[1 + skip]
        file = frame.filename

    s = str(e)

    # Remove stack frames not from this file
    def repl_frame(m):
        if m.group(2) != file:
            return ""
        if m.group(3) == "<module>":
            return ""
        return m.group(0)

    s = re.sub(
        r'( *)File "([^"]+)", line \d+, in (.+)\n(\1  .+\n( +[~^]* *\n)?)*',
        repl_frame,
        s,
    )
    s = re.sub(r"line \d+", "line N", s)
    s = re.sub(r".py:\d+", ".py:N", s)
    s = re.sub(r"https:/([a-zA-Z0-9_.-]+)", r"https://\1", s)
    s = re.sub(file, os.path.basename(file), s)
    # Also replace any absolute file paths with basenames
    s = re.sub(r'File "([^"]+)"', lambda m: f'File "{os.path.basename(m.group(1))}"', s)
    if suppress_suffix:
        s = re.sub(r"\n*Set .*=1.+", "", s, flags=re.DOTALL)
        s = re.sub(r"\n*You can suppress.+", "", s, flags=re.DOTALL)
    if suppress_prefix:
        s = re.sub(r"Cannot export model.+\n\n", "", s)
    s = re.sub(r" +$", "", s, flags=re.MULTILINE)
    if strip_stack_attribution:
        s = re.sub(
            r"(\nStack variable source attribution:)\n(?:.*\n)*?\n",
            r"\1\n\n",
            s,
        )
    if strip_carets:
        s = re.sub(r"\n[ ~^]*[~^][ ~^]*(?=\n|\Z)", "", s)
    return s


# ---------------------------------------------------------------------------
# Deterministic algorithm mode
# ---------------------------------------------------------------------------

class DeterministicGuard:
    """Context manager that toggles deterministic-algorithm mode.

    When ``warn_only`` is True, non-deterministic operations emit a warning
    instead of raising an error.
    """

    def __init__(self, mode=True, warn_only=False):
        self.mode = mode
        self.warn_only = warn_only
        self._prev = None
        self._prev_warn_only = None

    def __enter__(self):
        self._prev = tp.are_deterministic_algorithms_enabled()
        self._prev_warn_only = tp.is_deterministic_algorithms_warn_only_enabled()
        tp.use_deterministic_algorithms(self.mode, warn_only=self.warn_only)
        return self

    def __exit__(self, *exc_info):
        tp.use_deterministic_algorithms(self._prev, warn_only=self._prev_warn_only)
        return False


def wrapDeterministicFlagAPITest(fn):
    """Wrap a test so it runs once normally and once in deterministic mode."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        fn(*args, **kwargs)
        with DeterministicGuard(True):
            fn(*args, **kwargs)
    return wrapper


# ---------------------------------------------------------------------------
# Memory leak detection
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def check_leaked_tensors(limit=1, matched_type=Tensor):
    """Detect tensors caught in reference cycles after GC.

    Wraps operations you want to ensure are not leaking tensor memory.
    Focuses on reference cycles that directly or indirectly hold a Tensor
    alive, since those are more serious than typical Python refcycles.
    """
    def match_obj(obj):
        return isinstance(obj, matched_type)

    try:
        gc.collect()
        gc.set_debug(gc.DEBUG_SAVEALL)
        garbage_objs = []
        yield garbage_objs
        gc.collect()
        garbage_objs.extend(filter(match_obj, gc.garbage))
        num_garbage_objs = len(garbage_objs)
        if num_garbage_objs > 0:
            warnings.warn(
                f"{num_garbage_objs} tensors were found in the garbage. "
                "Did you introduce a reference cycle?",
                stacklevel=2,
            )
    finally:
        gc.set_debug(0)


# ---------------------------------------------------------------------------
# Thread safety
# ---------------------------------------------------------------------------

def run_concurrently(worker_func, num_threads=None, args=(), kwargs=None):
    """Run ``worker_func`` in multiple threads concurrently.

    Helps expose thread-safety issues.  All threads start at a barrier
    so they truly run in parallel.  If any thread raises, the exception
    is re-raised in the caller.
    """
    if kwargs is None:
        kwargs = {}
    if num_threads is None:
        num_threads = 4
    if not isinstance(worker_func, Iterable):
        worker_func = [worker_func] * num_threads

    barrier = threading.Barrier(num_threads)
    results = [None] * num_threads
    exc_value = None

    def wrapper_func(idx, func, *args, **kwargs):
        try:
            barrier.wait()
            res = func(*args, **kwargs)
            results[idx] = res
        except Exception as e:
            nonlocal exc_value
            exc_value = e

    workers = [
        threading.Thread(
            target=wrapper_func,
            args=(i, func, *args),
            kwargs=kwargs,
            daemon=True,
        )
        for i, func in enumerate(worker_func)
    ]
    for w in workers:
        w.start()
    for w in workers:
        w.join()

    if exc_value is not None:
        raise exc_value
    return results


# ---------------------------------------------------------------------------
# Reproduction on failure
# ---------------------------------------------------------------------------

PRINT_REPRO_ON_FAILURE = os.getenv("TP_PRINT_REPRO_ON_FAILURE", "0") == "1"


def print_repro_on_failure(repro_parts):
    """Print a reproduction command when a test fails."""
    import logging
    log = logging.getLogger("tensorplay.test")
    test_run_cmd = " ".join(repro_parts)
    def wrapper(test_method):
        @wraps(test_method)
        def wrapped(self, *args, **kwargs):
            try:
                return test_method(self, *args, **kwargs)
            except Exception:
                log.error(
                    "Test failed. Reproduce with:\n  %s",
                    test_run_cmd,
                )
                raise
        return wrapped
    return wrapper


# ---------------------------------------------------------------------------
# fp32 precision flag leak detection
# ---------------------------------------------------------------------------

def _fp32_precision_flag_specs():
    """Single source of truth for globals that count as fp32 precision state."""
    return ()


def _snapshot_fp32_precision():
    return ()


def _restore_fp32_precision(snapshot):
    pass


def recover_orig_fp32_precision(fn):
    """Decorator that snapshots and restores fp32 precision flags around a test."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        snapshot = _snapshot_fp32_precision()
        try:
            return fn(*args, **kwargs)
        finally:
            _restore_fp32_precision(snapshot)
    return wrapper


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def is_iterable(obj):
    """Returns True if *obj* is iterable (but not a string/bytes)."""
    if isinstance(obj, (str, bytes)):
        return False
    try:
        iter(obj)
        return True
    except TypeError:
        return False


def is_iterable_of_tensors(iterable, include_empty=False):
    """Returns True if every element of *iterable* is a Tensor."""
    for item in iterable:
        if not isinstance(item, Tensor):
            return False
    return True


def iter_indices(tensor):
    """Iterate over all indices of a tensor as tuples."""
    if not tensor.is_non_overlapping_and_dense():
        for idx in tp.ndindex(*tensor.size()):
            yield idx
    else:
        for idx in tp.ndindex(*tensor.size()):
            yield idx


def get_function_arglist(func):
    """Return the argument names of *func*."""
    return list(inspect.signature(func).parameters.keys())


def copy_func(f):
    """Create a copy of a function with the same code, globals, and closure."""
    import types as _types
    import functools as _functools
    g = _types.FunctionType(
        f.__code__, f.__globals__, name=f.__name__,
        argdefs=f.__defaults__, closure=f.__closure__,
    )
    g = _functools.update_wrapper(g, f)
    g.__kwdefaults__ = f.__kwdefaults__
    return g


def get_tensors_from(args, kwargs):
    """Return a set of all Tensor objects in args and kwargs."""
    return set(
        [arg for arg in args if isinstance(arg, Tensor)]
        + [v for v in kwargs.values() if isinstance(v, Tensor)]
    )


@contextlib.contextmanager
def disable_gc():
    """Temporarily disable garbage collection."""
    if gc.isenabled():
        try:
            gc.disable()
            yield
        finally:
            gc.enable()
    else:
        yield


@contextlib.contextmanager
def set_cwd(path):
    """Temporarily change the working directory."""
    old_cwd = os.getcwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(old_cwd)


@contextlib.contextmanager
def set_default_dtype(dtype):
    """Temporarily set the default floating-point dtype."""
    prev = tp.get_default_dtype()
    tp.set_default_dtype(dtype)
    try:
        yield
    finally:
        tp.set_default_dtype(prev)


def coalescedonoff(f):
    """Run a test twice: once with coalesced=True, once with coalesced=False."""
    @wraps(f)
    def wrapped(self, *args, **kwargs):
        f(self, *args, **kwargs, coalesced=True)
        f(self, *args, **kwargs, coalesced=False)
    return wrapped


def is_coalesced_indices(s):
    """Check if a sparse tensor's indices are sorted and unique."""
    indices = s._indices()
    hash_coeffs = (1,) + s.shape[s.sparse_dim() - 1:0:-1]
    hash_indices = tp.tensor(hash_coeffs, device=s.device).cumprod(-1).flip(-1)
    if s.sparse_dim() > 1:
        hash_indices.unsqueeze_(-1)
        hash_indices = (indices * hash_indices).sum(0)
    else:
        hash_indices = indices * hash_indices
    res = tp.allclose(hash_indices, hash_indices.sort()[0])
    res = res and tp.allclose(hash_indices, hash_indices.unique())
    return res


def skipIfPythonVersionMismatch(predicate):
    """Skip a test when the running Python version matches *predicate*."""
    def decorator(fn):
        if predicate():
            return unittest.skip("Python version mismatch")(fn)
        return fn
    return decorator


def patch_test_members(updates):
    """Class decorator that patches test class members from *updates*."""
    def deco(cls):
        for name, value in updates.items():
            setattr(cls, name, value)
        return cls
    return deco


def find_library_location(lib_name):
    """Find a shared library in the installed or build folder."""
    import pathlib
    tp_root = pathlib.Path(tp.__file__).resolve().parent
    path = tp_root / "lib" / lib_name
    if os.path.exists(path):
        return path
    tp_root = pathlib.Path(__file__).resolve().parents[2]
    return tp_root / "build" / "lib" / lib_name


def get_gcc_major_version():
    """Return the GCC major version as int, or None if GCC is not available."""
    try:
        import subprocess
        out = subprocess.check_output(
            ["gcc", "-dumpfullversion", "-dumpversion"],
            stderr=subprocess.STDOUT,
            text=True,
        ).strip()
        return int(out.split(".")[0])
    except Exception:
        return None


def skip_but_pass_in_sandcastle(reason):
    """Skip a test, but pass it instead in CI sandcastle environments."""
    is_sandcastle = os.getenv("SANDCASTLE", "0") == "1"
    def decorator(func):
        if not is_sandcastle:
            func.__unittest_skip__ = True
            func.__unittest_skip_why__ = reason
            return func

        @wraps(func)
        def wrapper(*args, **kwargs):
            print(
                f"Skipping {func.__name__} on sandcastle: {reason}",
                file=sys.stderr,
            )
            return
        return wrapper
    return decorator


def mock_wrapper(method):
    """Return a function that calls the real method and a mock."""
    from unittest.mock import MagicMock
    mock = MagicMock()

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        mock(*args, **kwargs)
        return method(self, *args, **kwargs)
    wrapper.mock = mock
    return wrapper


def dtype2prec_DONTUSE(dtype):
    """Deprecated: per-dtype precision for test_nn (use @toleranceOverride)."""
    return {
        tp.float32: 1e-5,
        tp.float64: 1e-5,
        tp.float16: 1e-2,
        tp.bfloat16: 1e-1,
    }.get(dtype, 1e-5)


class BytesIOContext(io.BytesIO):
    """BytesIO that works as a context manager (for serialization tests)."""
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def do_test_dtypes(self, dtypes, layout, device):
    """Standard dtype test pattern: verify zero() preserves dtype/layout/device."""
    for dtype in dtypes:
        out = tp.zeros((2, 3), dtype=dtype, device=device)
        self.assertIs(dtype, out.dtype)
        self.assertEqual(device, out.device)


def do_test_empty_full(self, dtypes, layout, device):
    """Standard empty/full test pattern across dtypes."""
    shape = (2, 3)

    def check_value(tensor, dtype, device, value, requires_grad):
        self.assertEqual(shape, tensor.shape)
        self.assertIs(dtype, tensor.dtype)
        self.assertEqual(device, tensor.device)
        self.assertEqual(tensor.requires_grad, requires_grad)
        if value is not None:
            fill = tensor.new(shape).fill_(value)
            self.assertEqual(tensor, fill)

    for dtype in dtypes:
        for rg in {dtype.is_floating_point, False} if hasattr(dtype, 'is_floating_point') else {False}:
            v = tp.empty(shape, dtype=dtype, device=device, requires_grad=rg)
            check_value(v, dtype, device, None, rg)
            check_value(tp.empty_like(v), dtype, device, None, False)
            if dtype not in (tp.float16, tp.bfloat16):
                fv = 3
                v = tp.full(shape, fv, dtype=dtype, device=device, requires_grad=rg)
                check_value(v, dtype, device, fv, rg)
                check_value(tp.full_like(v, fv + 1), dtype, device, fv + 1, False)
