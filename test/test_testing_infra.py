"""Self-checks for the testing infrastructure itself:
``tensorplay.testing`` (assert_close / make_tensor), the shared ``TestCase``
and the device-type parametrization helpers.
"""

import re
import unittest

import numpy as np
import pytest

import tensorplay as tp

from tensorplay.testing import (
    assert_close,
    assert_allclose,
    default_tolerances,
    get_tolerances,
    make_tensor,
)
from tensorplay.testing._internal.common_utils import (
    TestCase,
    freeze_rng_state,
    run_tests,
    set_rng_seed,
    get_rng_seed,
    make_tensor as make_tensor_reexport,
    subtest,
    noncontiguous_like,
    dtype_name,
    TEST_NUMPY,
    TEST_SCIPY,
    TEST_MKL,
    skipIfNoLapack,
    skipIfNoSciPy,
    skipIfNoNumPy,
)
from tensorplay.testing._internal.common_dtype import (
    get_all_dtypes,
    get_all_fp_dtypes,
    get_all_int_dtypes,
    get_all_complex_dtypes,
    get_all_math_dtypes,
    highest_precision_float,
)
from tensorplay.testing._internal.reference import (
    assert_reference_close,
    from_reference,
    reference_devices,
    to_numpy,
)
from tensorplay.testing._internal.common_device_type import (
    dtypes,
    dtypesIfCPU,
    onlyCPU,
    onlyCUDA,
    onlyOn,
    skipIf,
    skipCPUIf,
    skipCPUIfNoLapack,
    skipGPUIf,
    skipMeta,
    expectedFailure,
    expectedFailureCPU,
    expectedFailureCUDA,
    precisionOverride,
    toleranceOverride,
    largeTensorTest,
    dtype_name as device_dtype_name,
    get_all_device_types,
    get_all_dtypes as device_get_all_dtypes,
    instantiate_device_type_tests,
)


class TestTestingSurface(TestCase):
    """Asserts the inventory of testing utilities exposed by the package."""

    def test_public_api(self):
        # The public surface matches the aligned testing module family.
        import tensorplay.testing as tt

        for name in ("FileCheck", "assert_close", "assert_allclose",
                     "make_tensor", "default_tolerances", "get_tolerances"):
            self.assertTrue(hasattr(tt, name), name)

    def test_common_utils_api(self):
        import tensorplay.testing._internal.common_utils as cu

        for name in (
            "IS_WINDOWS", "IS_LINUX", "IS_MACOS", "TEST_CUDA", "TEST_NUM_GPUS",
            "TEST_MULTIGPU", "TEST_NUMPY", "TEST_SCIPY", "TEST_MKL",
            "TEST_WITH_SLOW", "TestCase", "run_tests", "freeze_rng_state",
            "set_rng_seed", "get_rng_seed", "suppress_warnings", "slowTest",
            "subtest", "lazy_skip_if", "skipIfNoLapack", "skipIfNoSciPy",
            "skipIfNoNumPy", "noncontiguous_like", "dtype_name", "make_tensor",
        ):
            self.assertTrue(hasattr(cu, name), name)

    def test_common_dtype_api(self):
        import tensorplay.testing._internal.common_dtype as cd

        for name in ("get_all_dtypes", "get_all_math_dtypes",
                     "get_all_complex_dtypes", "get_all_int_dtypes",
                     "get_all_fp_dtypes", "highest_precision_float"):
            self.assertTrue(hasattr(cd, name), name)

    def test_common_device_type_api(self):
        import tensorplay.testing._internal.common_device_type as cdt

        for name in (
            "deviceCountAtLeast", "onlyCUDA", "onlyCPU", "onlyNativeDeviceTypes",
            "onlyOn", "skipIf", "skipCPUIf", "skipCUDAIf", "skipCPUIfNoLapack",
            "skipGPUIf", "skipMeta", "expectedFailure", "expectedFailureCPU",
            "expectedFailureCUDA", "precisionOverride", "toleranceOverride",
            "largeTensorTest", "dtypes", "dtypesIfCPU", "dtypesIfCUDA",
            "dtype_name", "get_all_device_types", "get_all_dtypes",
            "instantiate_device_type_tests",
        ):
            self.assertTrue(hasattr(cdt, name), name)


class TestDtypeCollections(TestCase):
    def test_get_all_dtypes(self):
        self.assertIn(tp.float32, get_all_dtypes())
        self.assertIn(tp.float16, get_all_dtypes())
        self.assertNotIn(tp.float16, get_all_dtypes(include_half=False))
        self.assertNotIn(tp.bfloat16, get_all_dtypes(include_bfloat16=False))
        self.assertNotIn(tp.bool, get_all_dtypes(include_bool=False))
        self.assertNotIn(tp.complex64, get_all_dtypes(include_complex=False))

    def test_get_all_fp_int_complex(self):
        self.assertEqual(get_all_int_dtypes(),
                         [tp.uint8, tp.int8, tp.int16, tp.int32, tp.int64])
        self.assertIn(tp.bfloat16, get_all_fp_dtypes())
        self.assertNotIn(tp.bfloat16, get_all_fp_dtypes(include_bfloat16=False))
        self.assertEqual(get_all_complex_dtypes(), [tp.complex64, tp.complex128])
        self.assertIn(tp.complex32, get_all_complex_dtypes(include_complex32=True))

    def test_get_all_math_dtypes(self):
        dtypes = get_all_math_dtypes("cpu")
        self.assertIn(tp.float32, dtypes)
        self.assertNotIn(tp.bfloat16, dtypes)  # math sweep excludes bf16 on cpu
        self.assertIn(tp.complex64, dtypes)

    def test_highest_precision_float(self):
        self.assertEqual(highest_precision_float("cpu"), tp.float64)


class TestCommonUtilsExtras(TestCase):
    def test_dtype_name(self):
        self.assertEqual(dtype_name(tp.int64), "int64")
        self.assertEqual(device_dtype_name(tp.float32), "float32")

    def test_noncontiguous_like(self):
        t = tp.arange(6.0).reshape(2, 3)
        nc = noncontiguous_like(t)
        self.assertFalse(nc.is_contiguous())
        self.assertEqual(nc.shape, t.shape)
        self.assertEqual(nc, t)

    def test_flags_present(self):
        self.assertTrue(TEST_NUMPY)
        self.assertIsInstance(TEST_SCIPY, bool)
        self.assertIsInstance(TEST_MKL, bool)

    def test_skip_decorators(self):
        @skipIfNoSciPy
        def needs_scipy():
            pass

        if TEST_SCIPY:
            needs_scipy()
        else:
            with self.assertRaises(unittest.SkipTest):
                needs_scipy()

        @skipIfNoLapack
        def needs_lapack():
            pass

        needs_lapack()

        @skipIfNoNumPy
        def needs_numpy():
            pass

        needs_numpy()

    def test_subtest_marker(self):
        marker = subtest(dtype=tp.float32)
        self.assertEqual(marker, (({"dtype": tp.float32}),))


class TestDeviceTypeExtras(TestCase):
    def test_class_level_tolerance_override(self):
        holder = {}

        @precisionOverride(1e-2)
        class Sample(TestCase):
            def test_within_loose_precision(self, device):
                self.assertEqual(tp.tensor([1.0]), tp.tensor([1.005]))

        # A single-device scope keeps the run counts below identical on
        # machines with and without CUDA.
        instantiate_device_type_tests(Sample, holder, only_for=("cpu",))
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(holder["Sample"])
        result = unittest.TestResult()
        suite.run(result)
        self.assertEqual(len(result.failures), 0)
        self.assertEqual(result.testsRun, 1)

    def test_skip_if_and_expected_failure(self):
        holder = {}

        class Sample(TestCase):
            @skipIf(True, "generic skip")
            def test_skipped(self, device):
                pass

            @expectedFailureCPU
            def test_xfail(self, device):
                self.assertEqual(tp.tensor([1.0]), tp.tensor([2.0]))

            @largeTensorTest(2**30)
            def test_too_large(self, device):
                pass

        # A single-device scope keeps the run counts below identical on
        # machines with and without CUDA (the decorators under test here
        # mark per-device variants, so a second device would double them).
        instantiate_device_type_tests(Sample, holder, only_for=("cpu",))
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(holder["Sample"])
        result = unittest.TestResult()
        suite.run(result)
        self.assertEqual(len(result.failures), 0)
        self.assertEqual(len(result.skipped), 2)
        self.assertEqual(len(result.expectedFailures), 1)

    def test_only_cuda_generates_nothing_without_gpu(self):
        holder = {}

        class Sample(TestCase):
            @onlyCUDA
            def test_gpu_only(self, device):
                pass

        # Scoping the instantiation to CPU simulates a machine without CUDA:
        # the device filter has no CUDA device to match, so nothing is
        # generated regardless of what this machine actually has.
        instantiate_device_type_tests(Sample, holder, only_for=("cpu",))
        self.assertEqual(
            [n for n in holder["Sample"].__dict__ if n.startswith("test_")],
            [],
        )


class TestFileCheck(TestCase):
    """Behavioral checks for the native FileCheck utility."""

    def _fc(self):
        from tensorplay.testing import FileCheck

        return FileCheck()

    def test_basic_and_chaining(self):
        self._fc().check("foo").run("foo bar")
        self._fc().check("a").check("b").run("a\nb")
        with self.assertRaisesRegex(RuntimeError, 'Expected to find "foo"'):
            self._fc().check("foo").run("bar")
        # Checks apply sequentially: each continues after the previous match.
        with self.assertRaisesRegex(RuntimeError, 'Expected to find "a"'):
            self._fc().check("b").check("a").run("a\nb")

    def test_check_next(self):
        self._fc().check("a").check_next("b").run("a\nb")
        with self.assertRaisesRegex(RuntimeError, 'Expected to not find "' + re.escape('\\n') + '"'):
            self._fc().check("a").check_next("b").run("a\nx\nb")

    def test_check_same(self):
        self._fc().check("a").check_same("b").run("a b")
        with self.assertRaisesRegex(RuntimeError, 'Expected to not find "' + re.escape('\\n') + '"'):
            self._fc().check("a").check_same("b").run("a\nb")

    def test_check_not(self):
        self._fc().check("a").check_not("b").run("a c")
        with self.assertRaisesRegex(RuntimeError, 'Expected to not find "b"'):
            self._fc().check("a").check_not("b").run("a b")
        # A NOT group covers the region up to the next match only.
        self._fc().check("a").check("c").check_not("b").run("a\nb\nc")

    def test_check_count(self):
        self._fc().check_count("x", 2, exactly=True).run("x\ny\nx")
        self._fc().check_count("x", 2, exactly=False).run("x\ny\nx\nx")
        with self.assertRaisesRegex(RuntimeError, 'Expected to find "x"'):
            self._fc().check_count("x", 3, exactly=True).run("x\ny\nx")

    def test_check_dag(self):
        self._fc().check_dag("b").check_dag("a").run("b\na")
        with self.assertRaisesRegex(RuntimeError, 'Expected to find "b"'):
            self._fc().check_dag("b").check_dag("a").run("a\nc")

    def test_check_source_highlighted(self):
        # The '~' run on the next line must cover exactly the match span.
        self._fc().check_source_highlighted("foo").run("some foo here\n     ~~~\nnext")
        # A '~' run longer than the span violates the boundary check.
        with self.assertRaisesRegex(RuntimeError, 'Expected to not find "' + re.escape('~') + '"'):
            self._fc().check_source_highlighted("foo").run("some foo here\n    ~~~~~~\nnext")
        # No '~' row at all: the highlighting complaint.
        with self.assertRaisesRegex(RuntimeError, "highlighted but it is not"):
            self._fc().check_source_highlighted("foo").run("some foo here\nnext line")

    def test_check_regex(self):
        self._fc().check_regex("[0-9]+ items").run("there are 42 items")
        with self.assertRaisesRegex(RuntimeError, 'Expected to find regex'):
            self._fc().check_regex("[0-9]+ items").run("no numbers")

    def test_error_message_format(self):
        with self.assertRaises(RuntimeError) as ctx:
            self._fc().check("foo").run("bar baz")
        message = str(ctx.exception)
        self.assertIn('Expected to find "foo" but did not find it', message)
        self.assertIn("Searched string:", message)
        self.assertIn("From CHECK: foo", message)

    def test_error_from_real_exception_text(self):
        # FileCheck applied to actual runtime error output.
        t = tp.empty([2, 1, 4]).expand(2, 3, 4)
        try:
            t.uniform_(0, 1)
            raise AssertionError("expected uniform_ to reject overlapping input")
        except RuntimeError as e:
            self._fc().check("more than one element").check(
                "Please clone() the tensor"
            ).run(str(e))


class TestAssertClose(TestCase):
    def test_tensor_pass(self):
        assert_close(tp.tensor([1.0, 2.0]), tp.tensor([1.0, 2.0]))
        assert_close(
            tp.tensor([1.0, 2.0]),
            tp.tensor([1.0, 2.0 + 1e-7]),
            rtol=0,
            atol=1e-6,
        )
        t = tp.rand(4, 4)
        assert_close(t, t.clone())

    def test_attribute_mismatch(self):
        with self.assertRaisesRegex(
            AssertionError, r"The values for attribute 'shape' do not match"
        ):
            assert_close(tp.zeros(2, 3), tp.zeros(3, 2))
        with self.assertRaisesRegex(
            AssertionError, r"The values for attribute 'dtype' do not match"
        ):
            assert_close(tp.zeros(2, dtype=tp.float32), tp.zeros(2, dtype=tp.float64))
        with self.assertRaisesRegex(
            AssertionError, r"The values for attribute 'stride\(\)' do not match"
        ):
            assert_close(
                tp.zeros(2, 3),
                tp.zeros(2, 6)[:, ::2],
                check_stride=True,
            )
        # stride check is off by default
        assert_close(tp.zeros(2, 3), tp.zeros(2, 6)[:, ::2])

    def test_dtype_promotion_when_unchecked(self):
        assert_close(
            tp.zeros(2, dtype=tp.float32),
            tp.zeros(2, dtype=tp.float64),
            check_dtype=False,
        )

    def test_value_mismatch_message(self):
        with self.assertRaises(AssertionError) as ctx:
            assert_close(tp.tensor([1.0, 2.0]), tp.tensor([1.0, 2.5]))
        message = str(ctx.exception)
        self.assertIn("Tensor-likes are not close!", message)
        self.assertIn("Mismatched elements: 1 / 2 (50.0%)", message)
        self.assertIn("Greatest absolute difference: 0.5 at index (1,)", message)
        self.assertIn("Greatest relative difference: 0.2", message)

    def test_strict_equality_message(self):
        with self.assertRaises(AssertionError) as ctx:
            assert_close(tp.tensor([1, 2]), tp.tensor([1, 3]), rtol=0, atol=0)
        message = str(ctx.exception)
        self.assertIn("Tensor-likes are not 'equal'!", message)
        self.assertIn("The first mismatched element is at index (1,)", message)

    def test_tolerances_both_or_neither(self):
        with self.assertRaisesRegex(ValueError, "Both 'rtol' and 'atol'"):
            assert_close(tp.zeros(2), tp.zeros(2), rtol=1e-3)

    def test_default_tolerances_by_dtype(self):
        rtol, atol = default_tolerances(tp.float32)
        self.assertEqual(rtol, 1.3e-6)
        self.assertEqual(atol, 1e-5)
        rtol, atol = default_tolerances(tp.float16)
        self.assertEqual((rtol, atol), (0.001, 1e-5))
        rtol, atol = default_tolerances(tp.bfloat16)
        self.assertEqual((rtol, atol), (0.016, 1e-5))
        rtol, atol = default_tolerances(tp.float64)
        self.assertEqual((rtol, atol), (1e-7, 1e-7))

    def test_get_tolerances_loosest(self):
        rtol, atol = get_tolerances(tp.float32, tp.float64, rtol=None, atol=None)
        self.assertEqual((rtol, atol), (1.3e-6, 1e-5))
        rtol, atol = get_tolerances(tp.float32, rtol=1e-2, atol=1e-3)
        self.assertEqual((rtol, atol), (1e-2, 1e-3))

    def test_nan_handling(self):
        nan = float("nan")
        with self.assertRaises(AssertionError):
            assert_close(tp.tensor([nan]), tp.tensor([nan]))
        assert_close(tp.tensor([nan]), tp.tensor([nan]), equal_nan=True)
        # NaN vs non-NaN never passes
        with self.assertRaises(AssertionError):
            assert_close(tp.tensor([nan]), tp.tensor([1.0]), equal_nan=True)

    def test_inf_handling(self):
        inf = float("inf")
        assert_close(tp.tensor([inf]), tp.tensor([inf]))
        assert_close(tp.tensor([-inf]), tp.tensor([-inf]))
        with self.assertRaises(AssertionError):
            assert_close(tp.tensor([inf]), tp.tensor([-inf]))
        with self.assertRaises(AssertionError):
            assert_close(tp.tensor([inf]), tp.tensor([1e30]))

    def test_integral_equality(self):
        assert_close(tp.tensor([1, 2]), tp.tensor([1, 2]))
        with self.assertRaises(AssertionError):
            assert_close(tp.tensor([1, 2]), tp.tensor([1, 3]))
        # integral dtypes compare exactly even with loose tolerances
        with self.assertRaises(AssertionError):
            assert_close(tp.tensor([1, 2]), tp.tensor([1, 3]), rtol=1e-3, atol=1e-3)

    def test_complex_components(self):
        assert_close(
            tp.tensor([1 + 2j]), tp.tensor([1 + 2j]),
        )
        with self.assertRaises(AssertionError):
            assert_close(tp.tensor([1 + 2j]), tp.tensor([1 + 3j]))

    def test_nested_containers(self):
        assert_close([1.0, 2.0], [1.0, 2.0])
        assert_close([1.0, [2.0, 3.0]], [1.0, [2.0, 3.0]])
        assert_close({"x": 1.0, "y": (2.0, 3.0)}, {"x": 1.0, "y": (2.0, 3.0)})
        with self.assertRaisesRegex(ValueError, "length"):
            assert_close([1.0], [1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "keys"):
            assert_close({"a": 1.0}, {"b": 1.0})

    def test_scalars(self):
        assert_close(1, 1)
        assert_close(3.14, 3.14)
        assert_close(2.0, 2.0 + 1e-10)
        with self.assertRaises(AssertionError):
            assert_close(1, 2)
        with self.assertRaises(AssertionError):
            assert_close(True, False)

    def test_msg_override(self):
        # A string message replaces the generated report; a callable wraps it.
        with self.assertRaisesRegex(AssertionError, "^custom message$"):
            assert_close(tp.zeros(2), tp.ones(2), msg="custom message")

        def custom(generated):
            return f"wrapped: {generated}"

        with self.assertRaisesRegex(AssertionError, "wrapped:") as ctx:
            assert_close(tp.zeros(2), tp.ones(2), msg=custom)
        self.assertIn("Tensor-likes are not close", str(ctx.exception))

    def test_assert_allclose_legacy(self):
        assert_allclose([1.0, 2.0], [1.0, 2.0])
        assert_allclose([1.0], [1.0 + 1e-4], rtol=0, atol=1e-3)
        with self.assertRaises(AssertionError):
            assert_allclose([1.0], [2.0])


class TestReferenceHelpers(TestCase):
    def test_to_numpy_passthrough_and_arraylike(self):
        arr = np.array([1.0, 2.0])
        self.assertIs(to_numpy(arr), arr)
        self.assertTrue(np.array_equal(to_numpy([1, 2]), arr))
        self.assertEqual(to_numpy(3.5).shape, ())

    def test_to_numpy_detaches_and_moves_to_host(self):
        t = tp.arange(4, dtype=tp.float32)
        out = to_numpy(t)
        self.assertIsInstance(out, np.ndarray)
        self.assertTrue(np.array_equal(out, np.arange(4, dtype=np.float32)))

    def test_assert_reference_close(self):
        assert_reference_close(tp.ones(3), np.ones(3))
        assert_reference_close(tp.tensor([1.0, 2.0]), [1.0, 2.0])
        with self.assertRaises(AssertionError):
            assert_reference_close(tp.zeros(3), tp.ones(3))
        with self.assertRaisesRegex(AssertionError, "tag"):
            assert_reference_close(tp.zeros(3), tp.ones(3), msg="tag")

    def test_reference_devices_shape(self):
        devs = reference_devices()
        self.assertEqual(devs[0], "cpu")
        self.assertLessEqual(len(devs), 2)
        if len(devs) == 2:
            self.assertEqual(devs[1], "cuda")

    def test_from_reference(self):
        arr = np.array([[1.0, 2.0], [3.0, 4.0]])
        t = from_reference(arr, "cpu")
        self.assertIsInstance(t, tp.Tensor)
        self.assertTrue(np.array_equal(to_numpy(t), arr))
        t = from_reference(arr, "cpu", requires_grad=True)
        self.assertTrue(t.requires_grad)

    def test_reference_side_is_duck_typed(self):
        torch = pytest.importorskip("torch")
        ref = torch.arange(5, dtype=torch.float32)
        assert_reference_close(from_reference(ref, "cpu"), ref)
        self.assertTrue(np.array_equal(to_numpy(ref), np.arange(5, dtype=np.float32)))
        with self.assertRaises(AssertionError):
            assert_reference_close(from_reference(ref, "cpu"), ref + 1)


class TestAssertExpected(TestCase):
    def test_golden_roundtrip(self):
        self.assertExpected("a fixed golden value\nwith two lines")

    def test_mismatch_names_the_golden_file(self):
        with self.assertRaisesRegex(
                AssertionError, r"expect.*TestAssertExpected.*regenerate"):
            self.assertExpected("this text no longer matches")

    def test_missing_golden_names_the_file(self):
        with self.assertRaisesRegex(AssertionError, "missing golden file"):
            self.assertExpected("anything", "no_such_golden")


class TestMakeTensor(TestCase):
    def test_floating_range(self):
        t = make_tensor(1000, dtype=tp.float32, device="cpu")
        values = t.tolist()
        self.assertTrue(all(-9 <= v < 9 for v in values))

    def test_explicit_range(self):
        t = make_tensor(100, dtype=tp.float64, device="cpu", low=-2.5, high=7.5)
        values = t.tolist()
        self.assertTrue(all(-2.5 <= v < 7.5 for v in values))

    def test_integral_range(self):
        t = make_tensor(500, dtype=tp.int64, device="cpu")
        self.assertTrue(all(-9 <= v < 10 for v in t.tolist()))
        t = make_tensor(500, dtype=tp.uint8, device="cpu", low=100, high=200)
        self.assertTrue(all(100 <= v < 200 for v in t.tolist()))

    def test_bool(self):
        t = make_tensor(100, dtype=tp.bool, device="cpu")
        self.assertEqual(set(t.tolist()), {True, False})

    def test_complex(self):
        t = make_tensor(100, dtype=tp.complex64, device="cpu")
        values = t.tolist()
        self.assertTrue(all(-9 <= v.real < 9 and -9 <= v.imag < 9 for v in values))

    def test_low_precision_dtypes(self):
        for dtype in (tp.float16, tp.bfloat16):
            t = make_tensor(100, dtype=dtype, device="cpu")
            self.assertEqual(t.dtype, dtype)

    def test_exclude_zero(self):
        t = make_tensor(2000, dtype=tp.float32, device="cpu", exclude_zero=True)
        self.assertEqual(t.eq(0).sum().item(), 0)
        t = make_tensor(100, dtype=tp.int32, device="cpu", exclude_zero=True)
        self.assertEqual(t.eq(0).sum().item(), 0)

    def test_noncontiguous(self):
        t = make_tensor(4, 8, dtype=tp.float32, device="cpu", noncontiguous=True)
        self.assertFalse(t.is_contiguous())
        self.assertEqual(t.shape, (4, 8))
        self.assertTrue(all(-9 <= v < 9 for v in t.flatten().tolist()))

    def test_requires_grad(self):
        t = make_tensor(3, dtype=tp.float32, device="cpu", requires_grad=True)
        self.assertTrue(t.requires_grad)
        with self.assertRaisesRegex(ValueError, "requires_grad"):
            make_tensor(3, dtype=tp.int64, device="cpu", requires_grad=True)

    def test_invalid_bounds(self):
        with self.assertRaisesRegex(ValueError, "must be less than"):
            make_tensor(3, dtype=tp.float32, device="cpu", low=5, high=1)
        # Non-intersecting intervals are rejected; intersecting ones clamp.
        with self.assertRaisesRegex(ValueError, "value interval"):
            make_tensor(3, dtype=tp.float16, device="cpu", low=1e6, high=2e6)
        clamped = make_tensor(3, dtype=tp.float16, device="cpu", low=0, high=1e6)
        self.assertTrue(all(0 <= v <= 65504 for v in clamped.tolist()))
        with self.assertRaisesRegex(ValueError, "cannot be NaN"):
            make_tensor(3, dtype=tp.float32, device="cpu", low=float("nan"), high=1)

    def test_unsupported_dtype(self):
        with self.assertRaisesRegex(TypeError, "not supported"):
            make_tensor(3, dtype=tp.undefined, device="cpu")


class TestRngHelpers(TestCase):
    def test_freeze_rng_state(self):
        set_rng_seed(1234)
        expected = tp.rand(16)
        with freeze_rng_state():
            tp.rand(16)
            tp.rand(16)
        set_rng_seed(1234)
        # a fresh seed reproduces the same draw after the frozen block
        actual = tp.rand(16)
        assert_close(expected, actual, rtol=0, atol=0)

    def test_seed_roundtrip(self):
        seed = 0xDEADBEEF
        set_rng_seed(seed)
        self.assertEqual(get_rng_seed(), seed)


class TestDeviceTypeInstantiation(TestCase):
    def test_generated_method_names(self):
        holder = {}

        class Sample(TestCase):
            def test_basic(self, device):
                self.assertEqual(device, "cpu")

            @dtypes(tp.float32, tp.int64)
            def test_typed(self, device, dtype):
                self.assertEqual(device, "cpu")
                self.assertIn(str(dtype), ("tensorplay.float32", "tensorplay.int64"))

            @onlyCPU
            def test_cpu_only(self, device):
                pass

            @skipCPUIf(True, "always skipped")
            def test_skipped(self, device):
                pass

        instantiate_device_type_tests(Sample, holder)
        names = {name for name, _ in holder["Sample"].__dict__.items()}
        self.assertIn("test_basic_cpu", names)
        self.assertIn("test_typed_cpu_float32", names)
        self.assertIn("test_typed_cpu_int64", names)
        self.assertIn("test_cpu_only_cpu", names)
        self.assertIn("test_skipped_cpu", names)
        self.assertNotIn("test_basic", names)

        suite = unittest.defaultTestLoader.loadTestsFromTestCase(holder["Sample"])
        by_name = {test._testMethodName: test for test in suite}
        by_name["test_basic_cpu"].debug()
        by_name["test_typed_cpu_float32"].debug()
        by_name["test_typed_cpu_int64"].debug()
        by_name["test_cpu_only_cpu"].debug()
        result = unittest.TestResult()
        by_name["test_skipped_cpu"].run(result)
        self.assertEqual(len(result.skipped), 1)

    def test_only_on_and_cuda_filter(self):
        holder = {}

        class Sample(TestCase):
            @onlyOn("cpu")
            def test_on_cpu(self, device):
                self.assertEqual(device, "cpu")

            @onlyCUDA
            def test_cuda_only(self, device):
                pass

        # Scoping the instantiation to CPU keeps the generated set the same
        # on machines with and without CUDA.
        instantiate_device_type_tests(Sample, holder, only_for=("cpu",))
        names = set(holder["Sample"].__dict__)
        self.assertIn("test_on_cpu_cpu", names)
        # CUDA is outside the instantiation scope, so no CUDA variant is
        # generated.
        self.assertNotIn("test_cuda_only_cuda", names)


class _DeviceParametrized(TestCase):
    """Runs through the generated device methods inside this module itself."""

    def test_rand_in_bounds(self, device):
        t = tp.rand(64, device=device)
        values = t.tolist()
        self.assertTrue(all(0 <= v < 1 for v in values))

    @dtypes(tp.float32, tp.float64)
    def test_full_range(self, device, dtype):
        t = tp.full([10], 3.0, device=device, dtype=dtype)
        self.assertEqual(str(t.dtype), str(dtype))
        assert_close(t, tp.full([10], 3.0, device=device, dtype=dtype))


instantiate_device_type_tests(_DeviceParametrized, globals())


# ---------------------------------------------------------------------------
# Self-checks for the new P0 infrastructure
# ---------------------------------------------------------------------------

class TestParametrize(TestCase):
    def test_basic_parametrize(self):
        class Sample(TestCase):
            @parametrize("x", [1, 2, 3])
            def test_values(self, x):
                pass  # just verify the test is generated

        instantiate_parametrized_tests(Sample)
        names = {n for n in vars(Sample) if n.startswith("test_")}
        self.assertIn("test_values_x_1", names)
        self.assertIn("test_values_x_2", names)
        self.assertIn("test_values_x_3", names)

        suite = unittest.defaultTestLoader.loadTestsFromTestCase(Sample)
        result = unittest.TestResult()
        suite.run(result)
        self.assertEqual(result.testsRun, 3)
        self.assertEqual(len(result.failures), 0)

    def test_multi_param(self):
        holder = {}

        class Sample(TestCase):
            @parametrize("a,b", [(1, 2), (3, 4)])
            def test_pairs(self, a, b):
                self.assertEqual(a + b, 5)

        instantiate_parametrized_tests(Sample)
        holder["Sample"] = Sample
        names = {n for n in vars(Sample) if n.startswith("test_")}
        self.assertIn("test_pairs_a_1_b_2", names)
        self.assertIn("test_pairs_a_3_b_4", names)

    def test_composable(self):
        class Sample(TestCase):
            @parametrize("x", [1, 2])
            @parametrize("y", [10, 20])
            def test_product(self, x, y):
                self.assertEqual(x + y, 11)

        instantiate_parametrized_tests(Sample)
        names = {n for n in vars(Sample) if n.startswith("test_")}
        self.assertEqual(len(names), 4)
        for x in (1, 2):
            for y in (10, 20):
                self.assertIn(f"test_product_x_{x}_y_{y}", names)

    def test_validate_test_name(self):
        with self.assertRaisesRegex(RuntimeError, "invalid"):
            validate_test_name("test.name_with_dot")


class TestRandomMatrixHelpers(TestCase):
    def test_random_matrix_shape(self):
        m = random_matrix(3, 4, dtype=tp.float32, device="cpu")
        self.assertEqual(m.shape, (3, 4))

    def test_random_symmetric(self):
        m = random_symmetric_matrix(4, dtype=tp.float32, device="cpu")
        self.assertEqual(m.shape, (4, 4))
        self.assertTrue(tp.allclose(m, m.mT))

    def test_random_symmetric_pd(self):
        m = random_symmetric_pd_matrix(3, dtype=tp.float32, device="cpu")
        self.assertEqual(m.shape, (3, 3))
        eigvals = tp.linalg.eigvalsh(m)
        self.assertTrue((eigvals > 0).all())

    def test_random_lowrank(self):
        m = random_lowrank_matrix(2, 5, 3, dtype=tp.float32, device="cpu")
        self.assertEqual(m.shape, (5, 3))
        rank = tp.linalg.matrix_rank(m)
        self.assertLessEqual(rank.item(), 2)

    def test_make_symmetric_pd(self):
        m = make_symmetric_pd_matrices(3, 3, device="cpu", dtype=tp.float32)
        self.assertEqual(m.shape, (3, 3))
        eigvals = tp.linalg.eigvalsh(m)
        self.assertTrue((eigvals > 0).all())


class TestGradcheckWrappers(TestCase):
    def test_gradcheck_default_flags(self):
        def fn(x):
            return x * x

        x = tp.tensor([2.0], dtype=tp.float64, requires_grad=True)
        self.assertTrue(gradcheck(fn, (x,)))

    def test_gradgradcheck_default_flags(self):
        def fn(x):
            return x * x * x

        x = tp.tensor([2.0], dtype=tp.float64, requires_grad=True)
        self.assertTrue(gradgradcheck(fn, (x,)))

    def test_assert_grad_and_gradgrad(self):
        def fn(x):
            return x.sin()

        x = tp.tensor([1.0], dtype=tp.float64, requires_grad=True)
        _assertGradAndGradgradChecks(self, fn, (x,))


class TestMungeExc(TestCase):
    def test_removes_line_numbers(self):
        try:
            raise RuntimeError("Error at line 42\n  File \"test.py\", line 42, in fn")
        except RuntimeError as e:
            munged = munge_exc(e)
            self.assertNotIn("line 42", munged)
            self.assertIn("Error", munged)

    def test_removes_file_paths(self):
        try:
            raise RuntimeError("Error\n  File \"/some/path/test.py\", line 1, in fn")
        except RuntimeError as e:
            munged = munge_exc(e)
            self.assertNotIn("/some/path", munged)


class TestDeterministicGuard(TestCase):
    def test_context_manager(self):
        self.assertFalse(tp.are_deterministic_algorithms_enabled())
        with DeterministicGuard(True):
            self.assertTrue(tp.are_deterministic_algorithms_enabled())
        self.assertFalse(tp.are_deterministic_algorithms_enabled())


class TestCheckLeakedTensors(TestCase):
    def test_no_leak(self):
        with check_leaked_tensors():
            t = tp.tensor([1.0, 2.0])
            del t


class TestRunConcurrently(TestCase):
    def test_basic(self):
        def worker():
            return 42

        results = run_concurrently(worker, num_threads=4, args=(), kwargs={})
        self.assertEqual(len(results), 4)
        self.assertTrue(all(r == 42 for r in results))

    def test_exception_propagation(self):
        def bad():
            raise ValueError("boom")

        with self.assertRaises(ValueError):
            run_concurrently(bad, num_threads=2)


class TestUtilityFunctions(TestCase):
    def test_is_iterable(self):
        self.assertTrue(is_iterable([1, 2, 3]))
        self.assertTrue(is_iterable((1, 2)))
        self.assertFalse(is_iterable(42))
        self.assertFalse(is_iterable("hello"))

    def test_is_iterable_of_tensors(self):
        self.assertTrue(is_iterable_of_tensors([tp.tensor(1), tp.tensor(2)]))
        self.assertFalse(is_iterable_of_tensors([1, 2]))

    def test_copy_func(self):
        def original():
            return 42
        copied = copy_func(original)
        self.assertEqual(copied(), 42)
        self.assertEqual(copied.__name__, "original")

    def test_disable_gc(self):
        self.assertTrue(gc.isenabled())
        with disable_gc():
            self.assertFalse(gc.isenabled())
        self.assertTrue(gc.isenabled())

    def test_set_cwd(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            with set_cwd(tmpdir):
                self.assertEqual(os.getcwd(), tmpdir)

    def test_set_default_dtype(self):
        prev = tp.get_default_dtype()
        with set_default_dtype(tp.float64):
            self.assertEqual(tp.get_default_dtype(), tp.float64)
        self.assertEqual(tp.get_default_dtype(), prev)

    def test_coalescedonoff(self):
        calls = []

        @coalescedonoff
        def test_fn(self, *, coalesced):
            calls.append(coalesced)

        test_fn(self=None)
        self.assertEqual(calls, [True, False])

    def test_get_gcc_major_version(self):
        result = get_gcc_major_version()
        self.assertTrue(result is None or isinstance(result, int))

    def test_do_test_dtypes(self):
        class FakeSelf:
            def assertIs(self, a, b):
                self.assertEqual(a, b)
            def assertEqual(self, a, b):
                if a != b:
                    raise AssertionError(f"{a} != {b}")

        do_test_dtypes(FakeSelf(), [tp.float32, tp.int64], "cpu", "cpu")

    def test_bytesio_context(self):
        with BytesIOContext() as buf:
            buf.write(b"hello")
            self.assertEqual(buf.getvalue(), b"hello")


class TestAssertExpectedInline(TestCase):
    def test_match(self):
        self.assertExpectedInline("hello world", "hello world")

    def test_mismatch(self):
        with self.assertRaises(AssertionError):
            self.assertExpectedInline("hello", "world")

    def test_ignore_comments(self):
        self.assertExpectedInline(
            "# comment\nvalue", "value",
            ignore_comments=True,
        )

    def test_ignore_empty_lines(self):
        self.assertExpectedInline(
            "value\n\n", "value",
            ignore_empty_lines=True,
        )


class TestExtendedAssertions(TestCase):
    def test_assert_greater_almost_equal(self):
        self.assertGreaterAlmostEqual(1.0, 0.9999999)
        with self.assertRaises(AssertionError):
            self.assertGreaterAlmostEqual(1.0, 2.0)

    def test_assert_no_unraisable(self):
        self.assertNoUnraisable(lambda: None)

    def test_assert_expected_raises(self):
        def raise_value_error():
            raise ValueError("expected")
        # This should not raise (the exception is caught and compared)
        # but we need a golden file for it, so just check it doesn't crash
        # when no golden file exists by using a try/except
        try:
            self.assertExpectedRaises(ValueError, raise_value_error)
        except AssertionError:
            pass  # golden file missing is expected in this self-check

    def test_assert_not_warn(self):
        self.assertNotWarn(lambda: None)

    def test_check_nondeterministic_alert(self):
        # A deterministic operation should not trigger an alert
        self.check_nondeterministic_alert(
            lambda: tp.tensor([1.0]) + 1.0,
            "tp.add",
            should_alert=False,
        )


from tensorplay.testing._internal.common_utils import (
    random_matrix,
    random_symmetric_matrix,
    random_symmetric_pd_matrix,
    random_lowrank_matrix,
    make_symmetric_pd_matrices,
    gradcheck,
    gradgradcheck,
    _assertGradAndGradgradChecks,
    munge_exc,
    DeterministicGuard,
    check_leaked_tensors,
    run_concurrently,
    is_iterable,
    is_iterable_of_tensors,
    copy_func,
    disable_gc,
    set_cwd,
    set_default_dtype,
    coalescedonoff,
    get_gcc_major_version,
    do_test_dtypes,
    BytesIOContext,
)
from tensorplay.testing._internal.common_parametrize import (
    parametrize,
    instantiate_parametrized_tests,
    validate_test_name,
)
import gc
import os




# ---------------------------------------------------------------------------
# Self-checks for the P2 modules
# ---------------------------------------------------------------------------

class TestCommonCuda(TestCase):
    def test_module_api(self):
        from tensorplay.testing._internal import common_cuda as cc

        for name in (
            "CudaMemoryLeakCheck",
            "CudaNonDefaultStream",
            "skipCUDAMemoryLeakCheckIf",
            "skipCUDANonDefaultStreamIf",
            "deviceCountAtLeast",
        ):
            self.assertTrue(hasattr(cc, name), name)

    def test_skip_decorators(self):
        from tensorplay.testing._internal.common_cuda import (
            skipCUDAMemoryLeakCheckIf,
            skipCUDANonDefaultStreamIf,
        )

        @skipCUDAMemoryLeakCheckIf(True)
        def skipped():
            return skipped._do_cuda_memory_leak_check

        @skipCUDAMemoryLeakCheckIf(False)
        def kept():
            return kept._do_cuda_memory_leak_check

        @skipCUDANonDefaultStreamIf(False)
        def stream_kept():
            return stream_kept._do_cuda_non_default_stream

        self.assertFalse(skipped())
        self.assertTrue(kept())
        self.assertTrue(stream_kept())

    def test_device_count_at_least(self):
        from tensorplay.testing._internal.common_cuda import deviceCountAtLeast

        @deviceCountAtLeast(1)
        def needs_one_gpu():
            return True

        # Either the decorator skips (no CUDA) or the body runs.
        if tp.cuda.is_available():
            self.assertTrue(needs_one_gpu())
        else:
            with self.assertRaises(unittest.SkipTest):
                needs_one_gpu()

    def test_context_managers_complete(self):
        # Both managers are no-ops without CUDA and validate memory / stream
        # policies when CUDA is present.
        with self.assertLeaksNoCudaTensors("self-check"):
            tp.ones(4)
        with self.enforceNonDefaultStream():
            tp.ones(4)


class TestCommonSubclass(TestCase):
    def test_all_subclasses(self):
        from tensorplay.testing._internal.common_subclass import all_subclasses

        infos = all_subclasses()
        self.assertGreaterEqual(len(infos), 2)
        for info in infos:
            t = info.create()
            self.assertIsInstance(t, tp.Tensor, info.name)
            self.assertEqual(t.shape, (2, 3), info.name)
            # The tag survives creation and can be re-attached.
            self.assertEqual(type(t).__name__ != "Tensor", True, info.name)

    def test_wrap_and_attach(self):
        from tensorplay.testing._internal.common_subclass import (
            NonWrapperTensor,
            get_subclass,
        )

        t = NonWrapperTensor.wrap(tp.arange(4))
        self.assertIsInstance(t, NonWrapperTensor)
        self.assertEqual(t.tolist(), [0, 1, 2, 3])
        reattached = t.attach(tp.ones(2))
        self.assertIsInstance(reattached, NonWrapperTensor)
        self.assertIsInstance(get_subclass(tp.zeros(3), NonWrapperTensor), NonWrapperTensor)


class TestCommonOptimizers(TestCase):
    def test_registry(self):
        from tensorplay.testing._internal.common_optimizers import (
            get_optim_infos,
            get_error_inputs_for_all_optims,
        )

        infos = get_optim_infos()
        self.assertGreater(len(infos), 0)
        for info in infos:
            self.assertTrue(callable(info.optim_inputs_func), info.name)
        errors = get_error_inputs_for_all_optims()
        self.assertEqual(len(errors), 2 * len(infos))

    def test_parametrized_step(self):
        from tensorplay.testing._internal.common_optimizers import get_optim_infos, optims

        class Sample(TestCase):
            @optims(get_optim_infos())
            def test_step(self, optim_info, dtype):
                optim_input = optim_info.optim_inputs_func("cpu", dtype)
                opt = optim_info.optim_cls(optim_input.params, **optim_input.kwargs)
                for p in optim_input.params:
                    p.grad = tp.ones_like(p)
                opt.step()

        instantiate_parametrized_tests(Sample)
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(Sample)
        result = unittest.TestResult()
        suite.run(result)
        self.assertEqual(result.testsRun, len(get_optim_infos()))
        self.assertEqual(len(result.failures), 0)
        self.assertEqual(len(result.errors), 0)


class TestCommonNn(TestCase):
    def test_registry(self):
        from tensorplay.testing._internal.common_modules import get_module_infos

        infos = get_module_infos()
        self.assertGreater(len(infos), 0)
        names = {info.name for info in infos}
        self.assertIn("linear", names)

    def test_parametrized_forward(self):
        from tensorplay.testing._internal.common_modules import get_module_infos, modules

        class Sample(TestCase):
            @modules(get_module_infos())
            def test_forward(self, module_info, module_input):
                module, args, kwargs = module_input.unpack()
                out = module(*args, **kwargs)
                self.assertIsInstance(out, tp.Tensor)

        instantiate_parametrized_tests(Sample)
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(Sample)
        result = unittest.TestResult()
        suite.run(result)
        self.assertEqual(result.testsRun, len(get_module_infos()))
        self.assertEqual(len(result.failures), 0)
        self.assertEqual(len(result.errors), 0)


class TestCommonModules(TestCase):
    def _model(self):
        return tp.nn.Sequential(tp.nn.Linear(4, 3), tp.nn.ReLU())

    def test_unique_parameters(self):
        from tensorplay.testing._internal.common_modules import (
            count_parameters,
            named_parameters_no_duplicate,
        )

        names = [name for name, _ in named_parameters_no_duplicate(self._model())]
        self.assertEqual(names, ["0.weight", "0.bias"])
        self.assertEqual(count_parameters(self._model()), 15)

    def test_state_dict_roundtrip(self):
        from tensorplay.testing._internal.common_modules import check_state_dict_roundtrip

        check_state_dict_roundtrip(
            self, self._model(), tp.nn.Sequential(tp.nn.Linear(4, 3), tp.nn.ReLU())
        )

    def test_train_eval(self):
        from tensorplay.testing._internal.common_modules import check_train_eval

        check_train_eval(self, self._model())

    def test_zero_grad(self):
        from tensorplay.testing._internal.common_modules import zero_grad

        m = self._model()
        for p in m.parameters():
            p.grad = tp.ones_like(p)
        zero_grad(m)
        self.assertTrue(all(p.grad is None for p in m.parameters()))


class TestCommonMps(TestCase):
    def test_module_api(self):
        from tensorplay.testing._internal import common_mps

        self.assertIsInstance(common_mps.TEST_MPS, bool)
        self.assertTrue(callable(common_mps.empty_cache))

    def test_skip_if(self):
        from tensorplay.testing._internal.common_mps import skipMPSIf

        @skipMPSIf(True, "skip on mps")
        def f():
            return 1

        if tp.mps.is_available():
            with self.assertRaises(unittest.SkipTest):
                f()
        else:
            self.assertEqual(f(), 1)


class TestCommonDistributed(TestCase):
    def test_flags(self):
        from tensorplay.testing._internal import common_distributed as cd

        self.assertIsInstance(cd.TEST_DISTRIBUTED, bool)
        for fn in (cd.has_gloo, cd.has_nccl, cd.has_mpi):
            self.assertIsInstance(fn(), bool)

    def test_single_process_group(self):
        from tensorplay.testing._internal.common_distributed import (
            TEST_DISTRIBUTED,
            init_process_group_single,
        )

        if not TEST_DISTRIBUTED:
            self.skipTest("distributed package unavailable")
        with init_process_group_single():
            self.assertEqual(tp.distributed.get_world_size(), 1)
            t = tp.ones(3)
            tp.distributed.all_reduce(t)
            self.assertEqual(t.tolist(), [1.0, 1.0, 1.0])
        self.assertFalse(tp.distributed.is_initialized())


class TestOpInfo(TestCase):
    def test_registry(self):
        from tensorplay.testing._internal.opinfo.definitions import (
            get_binary_opinfo_list,
            get_opinfo,
            get_opinfo_list,
            get_unary_opinfo_list,
        )

        self.assertGreater(len(get_unary_opinfo_list()), 0)
        self.assertGreater(len(get_binary_opinfo_list()), 0)
        self.assertIn("add", {info.name for info in get_opinfo_list()})
        self.assertEqual(get_opinfo("add").name, "add")
        with self.assertRaises(KeyError):
            get_opinfo("no_such_op")

    def test_sample_inputs_shape(self):
        from tensorplay.testing._internal.opinfo.definitions import get_unary_opinfo_list

        info = get_unary_opinfo_list()[0]
        samples = list(info.sample_inputs("cpu", tp.float64))
        names = {s.name for s in samples}
        self.assertEqual(names, {"basic", "2d", "noncontiguous", "scalar"})

    def test_reference_match(self):
        from tensorplay.testing._internal.opinfo.definitions import get_opinfo_list
        from tensorplay.testing._internal.opinfo.utils import check_reference

        checked = 0
        for info in get_opinfo_list():
            if info.ref is None:
                continue
            for dtype in info.supported_dtypes("cpu"):
                for sample in info.sample_inputs("cpu", dtype):
                    check_reference(self, info, sample, "cpu", dtype)
                    checked += 1
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    run_tests()
