"""Tests for the TileLang device backend.

The backend writes a region's pointwise groups as tile programmes and hands
everything else to the flat pointer writer.  What is checked here is that the
choice is wired in, that what is written runs and agrees with the interpreter,
that the boundary of what it writes is where it says it is, and that a group
outside that boundary still produces a correct answer.
"""

import unittest
from unittest import mock

import sympy

import tensorplay as tp
from tensorplay.compiler.backends.stax import config
from tensorplay.compiler.backends.stax.codegen.tilelang import driver
from tensorplay.compiler.backends.stax.codegen.tilelang.kernel import is_dense
from tensorplay.compiler.backends.stax.codegen.tilelang.overrides import (
    TileLangOverrides,
    supported_ops,
    tl_dtype,
)
from tensorplay.compiler.backends.stax.codegen.tilelang.scheduling import (
    TileLangScheduling,
)


def _tilelang_ready() -> bool:
    return driver.has_tilelang() and driver.require_tilelang() is None


def _cuda_ready() -> bool:
    return tp.cuda.is_available() if hasattr(tp, "cuda") else False


def _run(model, *args, strict=True, native_strict=False):
    """Compile and call a model through the TileLang writer.

    The region is lowered when it is first called rather than when it is
    compiled, so the call is made inside the block that selects the writer --
    outside it, the lowering would read the default setting instead.
    """

    with config.patch(
        {"cuda_backend": "tilelang", "tilelang.strict": bool(strict)}
    ):
        compiled = tp.compile(
            model, backend="stax", dynamic=False, strict_native=native_strict
        )
        return compiled(*[arg.clone() for arg in args])


class DriverTest(unittest.TestCase):
    """What the backend decides before it writes anything."""

    def test_target_by_device_kind(self):
        for kind, target in (("cuda", "cuda"), ("hip", "hip"), ("npu", "npu")):
            self.assertEqual(driver.target_for_device(kind), target)

    def test_device_with_no_target_is_refused(self):
        self.assertIsNone(driver.target_for_device("mps"))

    def test_target_can_be_named_by_the_run(self):
        with config.patch({"tilelang.target": "npu"}):
            self.assertEqual(driver.target_for_device("cuda"), "npu")

    def test_missing_package_error_is_actionable(self):
        with mock.patch.object(driver, "_load", return_value=(False, "not there")):
            with self.assertRaises(RuntimeError) as ctx:
                driver.require_tilelang()
        message = str(ctx.exception)
        self.assertIn("tilelang", message)
        self.assertIn("install", message.lower())
        self.assertIn("TP_CUDA_BACKEND", message)

    def test_block_and_threads_are_settings(self):
        defaults = (driver.block_size(), driver.threads())
        with config.patch({"tilelang.block": 2048, "tilelang.threads": 512}):
            self.assertEqual((driver.block_size(), driver.threads()), (2048, 512))
        with config.patch({"tilelang.block": 0}):
            self.assertEqual(driver.block_size(), defaults[0])

    def test_the_settings_a_kernel_was_written_under_are_snapshotted(self):
        # The block is written into the programme, so a cached artefact has to
        # be keyed on it; a setting held only in the environment is not.
        from tensorplay.compiler.backends.stax.config import save_config_portable

        snapshot = save_config_portable()
        for name in ("tilelang.block", "tilelang.threads", "tilelang.fold_block"):
            self.assertIn(name, snapshot)


class LayoutTest(unittest.TestCase):
    """Which buffers a kernel may be handed."""

    def _layout(self, sizes, strides):
        return mock.Mock(size=tuple(sizes), stride=tuple(strides))

    def test_packed_layouts_are_dense(self):
        self.assertTrue(is_dense(self._layout((4, 8), (8, 1))))
        self.assertTrue(is_dense(self._layout((12,), (1,))))
        self.assertTrue(is_dense(self._layout((1, 8), (999, 1))))

    def test_strided_layouts_are_not(self):
        self.assertFalse(is_dense(self._layout((4, 8), (1, 4))))
        self.assertFalse(is_dense(self._layout((4, 8), (16, 1))))

    def test_symbolic_layouts_are_not(self):
        self.assertFalse(is_dense(self._layout((sympy.Symbol("s"), 8), (8, 1))))


class SpellingTest(unittest.TestCase):
    """The boundary of what this writer writes."""

    def test_known_operations_are_spelled(self):
        self.assertIn("add", supported_ops)
        self.assertIn("sigmoid", supported_ops)
        self.assertIn("load", supported_ops)

    def test_unspelled_operations_are_refused(self):
        handler = TileLangOverrides()
        with self.assertRaises(NotImplementedError):
            handler.lgamma("x")
        # A reduction is excluded however it would be spelled: it describes a
        # shape of body this writer does not write.
        self.assertNotIn("reduction", supported_ops)
        self.assertNotIn("scan", supported_ops)

    def test_a_special_function_may_be_written_through_its_decomposition(self):
        # Nothing here knows how to call an error function's complement, but the
        # layer above decomposes it into operations this writer does spell.
        self.assertIn("erfc", supported_ops)
        self.assertIn("ops.erf", str(TileLangOverrides.erfc("x")))

    def test_arithmetic_is_written_with_the_types_it_was_given(self):
        self.assertEqual(TileLangOverrides.add("a", "b"), "(a + b)")
        self.assertEqual(TileLangOverrides.where("c", "a", "b"), "T.if_then_else(c, a, b)")
        self.assertEqual(
            TileLangOverrides.to_dtype("x", tp.float32), "T.Cast('float32', x)"
        )
        self.assertEqual(TileLangOverrides.constant(2.0, tp.float32), "T.float32(2.0)")

    def test_element_types_map_to_names(self):
        self.assertEqual(tl_dtype(tp.bfloat16), "bfloat16")
        with self.assertRaises(NotImplementedError):
            tl_dtype(tp.float8_e4m3fn) if hasattr(tp, "float8_e4m3fn") else _raise()


def _raise():
    raise NotImplementedError


class StreamBridgeTest(unittest.TestCase):
    """Handing the compilation's stream over before a launch."""

    def setUp(self):
        from tensorplay.compiler.backends.stax.runtime import tilelang_launch

        self.launch = tilelang_launch
        self.launch._frames.clear()

        class Namespace:
            def __init__(self):
                self.handed_over = []
                self.defaults = []

            def ExternalStream(self, pointer, device=0):
                return ("stream", pointer, device)

            def set_stream(self, stream):
                self.handed_over.append(stream)

            def default_stream(self, device=0):
                self.defaults.append(device)
                return ("default", device)

        self.namespace = Namespace()

    def tearDown(self):
        self.launch._frames.clear()

    def test_a_stream_is_handed_over_once_and_remembered(self):
        with mock.patch.object(self.launch, "_namespace", return_value=self.namespace):
            self.launch.enter_stream(4096, 0)
            self.launch.enter_stream(4096, 0)
        # Wrapping the same stream again would allocate on every launch.
        self.assertEqual(self.namespace.handed_over, [("stream", 4096, 0)])

    def test_the_default_stream_is_named_rather_than_wrapped(self):
        with mock.patch.object(self.launch, "_namespace", return_value=self.namespace):
            self.launch.enter_stream(4096, 0)
            self.launch.enter_stream(0, 0)
        # Coming back to the default stream still has to be said, or the next
        # launch keeps the stream the previous one left behind.
        self.assertEqual(self.namespace.defaults, [0])
        self.assertEqual(self.namespace.handed_over, [("stream", 4096, 0), ("default", 0)])

    def test_a_device_with_no_namespace_is_left_alone(self):
        with mock.patch.object(self.launch, "_namespace", return_value=None):
            self.launch.enter_stream(4096, 0)  # nothing to hand the stream over to
        self.assertEqual(self.namespace.handed_over, [])


class SchedulingTest(unittest.TestCase):
    """The choice between this writer and the other one."""

    def test_backend_is_registered_as_a_device_writer(self):
        from tensorplay.compiler.backends.stax.codegen import common

        common.init_backend_registration()
        writer = common.get_scheduling_for_device("cuda")
        schedules = {}
        for name in ("triton", "tilelang"):
            with config.patch({"cuda_backend": name}):
                schedules[name] = type(writer(None)).__name__
        self.assertEqual(schedules["triton"], "CUDACombinedScheduling")
        self.assertEqual(schedules["tilelang"], "TileLangScheduling")

    def test_unknown_writer_is_refused(self):
        from tensorplay.compiler.backends.stax.codegen import common

        with config.patch({"cuda_backend": "no such writer"}):
            with self.assertRaises(RuntimeError) as ctx:
                common.init_backend_registration()
        self.assertIn("TP_CUDA_BACKEND", str(ctx.exception))

    def test_a_compiled_device_region_is_named_by_its_writer(self):
        from tensorplay.compiler.backends.stax.backend import _codegen_tag

        with config.patch({"cuda_backend": "tilelang"}):
            self.assertEqual(_codegen_tag(True), "tilelang")
        with config.patch({"cuda_backend": "triton"}):
            self.assertEqual(_codegen_tag(True), "triton")
        self.assertEqual(_codegen_tag(False), "stax-cpu")

    def test_this_writer_falls_back_for_what_it_cannot_write(self):
        with mock.patch.object(driver, "_load", return_value=(True, "")):
            scheduling = TileLangScheduling(None)
        self.assertIsInstance(scheduling.fallback, object)
        # The other writer is only built when something needs it.
        self.assertEqual(type(scheduling.fallback).__name__, "TritonScheduling")


@unittest.skipUnless(
    _tilelang_ready() and _cuda_ready(), "needs TileLang and a device to run on"
)
class NumericEquivalenceTest(unittest.TestCase):
    """What is written is the region's answer."""

    def assert_matches(self, model, *args, strict=True, tolerance=1e-5):
        got = _run(model, *args, strict=strict)
        want = model(*args)
        error = float((got.float() - want.float()).abs().max())
        self.assertLessEqual(error, tolerance, f"max error {error}")
        return got

    def test_pointwise_chain(self):
        def model(a, b):
            return tp.sigmoid(tp.tanh(a + b) * 3.0) - a * 2.0 + tp.sqrt(tp.abs(b))

        x = tp.randn(64, 128, device="cuda")
        y = tp.randn(64, 128, device="cuda")
        self.assert_matches(model, x, y)

    def test_broadcast_and_a_tail_block(self):
        def model(x, bias):
            return tp.tanh(x + bias) * 2.0

        x = tp.randn(37, 53, device="cuda")
        bias = tp.randn(53, device="cuda")
        self.assert_matches(model, x, bias)

    def test_half_precision(self):
        def model(a, b):
            return (a * b) + a

        x = tp.randn(64, 64, device="cuda", dtype=tp.float16)
        y = tp.randn(64, 64, device="cuda", dtype=tp.float16)
        self.assert_matches(model, x, y, tolerance=1e-2)

    def test_integers_and_comparisons(self):
        def model(a):
            return tp.where(a > 50, a * 3 + 7, a - 5)

        x = tp.randint(0, 100, (4096,), device="cuda", dtype=tp.int32)
        self.assert_matches(model, x)

    def test_written_in_place(self):
        def model(x):
            y = x * 2.0
            y.add_(1.0)
            return tp.relu(y)

        x = tp.randn(1000, device="cuda")
        self.assert_matches(model, x)

    def test_a_fold_over_a_three_dimensional_space(self):
        # The flat point is folded back into three coordinates, and the
        # decomposition is a sum of quotients: written without the parentheses
        # it is a different point.
        def model(x):
            return x.sum(dim=2, keepdim=True)

        x = tp.randn(4, 8, 1000, device="cuda")
        # A thousand terms added in tiles land in a different order, so the
        # answer agrees with a sequential sum to float32 rounding, not exactly.
        self.assert_matches(model, x, tolerance=1e-4)

    def test_a_fold_long_enough_to_be_split(self):
        # A fold this long is written as several launches over pieces of the
        # axis, so the index arithmetic carries the piece as well as the row.
        def model(x):
            return x.sum(dim=1, keepdim=True)

        x = tp.randn(8, 65536, device="cuda")
        self.assert_matches(model, x, strict=False, tolerance=1e-3)

    def test_a_group_outside_the_boundary_still_answers(self):
        def model(x):
            return x - x.mean(dim=1, keepdim=True)

        x = tp.randn(16, 256, device="cuda")
        # The group is a reduction, so the other writer takes it and the answer
        # is still the region's.
        self.assert_matches(model, x, strict=True)

    def test_a_fold_whose_epilogue_answers_every_point(self):
        # The fold answers each row's average and the epilogue then answers every
        # point of the row with it, which is one launch per row rather than two
        # regions.
        def model(x):
            return x - x.mean(dim=1, keepdim=True)

        x = tp.randn(64, 128, device="cuda")
        self.assert_matches(model, x, strict=True)

    def test_a_fold_of_a_row_that_is_not_the_last_axis(self):
        # Same shape of body, with the folded axis first: the row is one column,
        # and which axis was folded is decided by what the bodies read.
        def model(x):
            return x - x.mean(dim=0, keepdim=True)

        x = tp.randn(96, 64, device="cuda")
        self.assert_matches(model, x, strict=True)

    def test_two_folds_of_one_row(self):
        # A row's average and then its spread: the second fold reads the first
        # one's answer, which is held rather than written out and read back.
        def model(x):
            mean = x.mean(dim=-1, keepdim=True)
            var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
            return (x - mean) / tp.sqrt(var + 1e-5)

        x = tp.randn(128, 256, device="cuda")
        self.assert_matches(model, x, strict=True, tolerance=1e-4)

    def test_a_row_normalised_and_then_softened(self):
        # The shape a log-softmax has: the largest of the row, then the total of
        # the exponentials taken off it.
        def model(x):
            return tp.log_softmax(x, dim=-1)

        x = tp.randn(128, 256, device="cuda")
        self.assert_matches(model, x, strict=True, tolerance=1e-5)

    def test_a_fold_of_conditions(self):
        def model(x):
            mask = x > 0
            return mask.any(dim=1).float() + mask.all(dim=1).float()

        x = tp.randn(256, 64, device="cuda")
        self.assert_matches(model, x, strict=True)

    def test_a_fold_that_answers_a_position(self):
        # The position is folded as well as the value: the tile keeps the value,
        # and a second fold of the positions settles on the first one that holds
        # it, which is what a tie means.
        def model(x):
            return tp.stack(
                [x.max(dim=1).values, x.argmax(dim=1).float()], 1
            )

        x = tp.randn(256, 64, device="cuda")
        self.assert_matches(model, x, strict=True)

    def test_a_fold_that_answers_the_smallest_position(self):
        def model(x):
            return x.argmin(dim=1).float()

        x = tp.randn(37, 53, device="cuda")
        self.assert_matches(model, x, strict=True)

    def test_a_fold_that_answers_a_position_of_a_constantly_tied_row(self):
        def model(x):
            return x.argmax(dim=1).float()

        x = tp.zeros(64, 64, device="cuda") + 3.0
        self.assert_matches(model, x, strict=True)

    def test_a_fold_of_a_row_and_of_its_spread(self):
        # The spread is measured from the mean the first fold answered, so a row
        # that is far from zero does not lose it to the magnitude.
        def model(x):
            return tp.stack([x.mean(dim=1), x.var(dim=1), x.std(dim=1)], 1)

        x = tp.randn(128, 256, device="cuda")
        self.assert_matches(model, x, strict=True)

    def test_a_written_group_beside_a_fallen_back_one_runs(self):
        def model(x):
            centred = x - x.mean(dim=1, keepdim=True)
            return tp.tanh(centred) * 3.0

        x = tp.randn(64, 128, device="cuda")
        # Both writers write into one call here; the call passes a stream to
        # each of them, and each has to name a stream it has read itself.
        self.assert_matches(model, x, strict=False)

    def test_strict_compilation_refuses_that_group(self):
        def model(x):
            return x.prod(dim=1)

        x = tp.randn(31, 128, device="cuda")
        # Strict says the lowerer may not hand a region back: the compile fails,
        # and what it says is that this writer was asked and had no form for it.
        with self.assertRaises(Exception) as caught:
            _run(model, x, native_strict=True)
        self.assertIn("strict TileLang", str(caught.exception))


@unittest.skipUnless(
    _tilelang_ready() and _cuda_ready(), "needs TileLang and a device to run on"
)
class WalkTest(unittest.TestCase):
    """A running total along an axis, which answers every point of it."""

    def assert_walks(self, model, *args, written=True, tolerance=1e-5):
        from tensorplay.compiler.backends.stax.codegen.tilelang.kernel import (
            TileLangKernel,
        )

        seen = []
        original = TileLangKernel.codegen_kernel

        def record(self, *a, **k):
            source = original(self, *a, **k)
            seen.append(self._walked)
            return source

        with mock.patch.object(TileLangKernel, "codegen_kernel", record):
            got = _run(model, *args)
        want = model(*args)
        scale = float(want.float().abs().max()) or 1.0
        error = float((got.float() - want.float()).abs().max()) / scale
        self.assertEqual(bool(seen), written, f"written={bool(seen)}")
        self.assertLessEqual(error, tolerance, f"relative error {error}")
        return got

    def test_a_walk_along_a_row(self):
        self.assert_walks(lambda x: x.cumsum(-1), tp.randn(512, 512, device="cuda"))

    def test_a_walk_along_a_column_under_a_short_row(self):
        # The walked axis is the outer one, so the launch is a column of the
        # space rather than a row of it.
        self.assert_walks(lambda x: x.cumsum(0), tp.randn(64, 96, device="cuda"))

    def test_a_walk_along_a_long_axis(self):
        # More points to walk than a block has threads: the launch is widened to
        # the largest block the walk is written for.
        self.assert_walks(lambda x: x.cumsum(1), tp.randn(64, 8192, device="cuda"))

    def test_a_walk_of_a_three_dimensional_space(self):
        self.assert_walks(lambda x: x.cumsum(1), tp.randn(8, 16, 32, device="cuda"))

    def test_a_walk_whose_axis_does_not_fill_a_share_of_the_block(self):
        # The walked axis is padded out with the identity of its combination,
        # which for a running sum is a zero: the points it adds are not written.
        self.assert_walks(lambda x: x.cumsum(-1), tp.randn(1, 1000, device="cuda"))
        self.assert_walks(lambda x: x.cumsum(1), tp.randn(37, 129, device="cuda"))

    def test_a_walk_a_reduction_reads(self):
        # The walk leaves its answer in place, so the fold after it reads that
        # rather than a copy of it, and the two are one launch.
        self.assert_walks(
            lambda x: x.cumsum(1).sum(-1), tp.randn(256, 256, device="cuda")
        )

    def test_a_walk_over_integers_is_handed_over(self):
        # The running form is the floating one: an integer walk keeps its own
        # accumulation, which is what the other writer writes.
        x = tp.randint(0, 9, (256, 64), device="cuda", dtype=tp.int32)
        got = self.assert_walks(lambda a: a.cumsum(1), x, written=False)
        self.assertEqual(got.dtype, x.cumsum(1).dtype)

    def test_a_walk_of_a_product_is_handed_over(self):
        # A combination the language has no running form for.
        x = tp.rand(64, 64, device="cuda")
        self.assert_walks(lambda a: (a + 1.0).cumprod(1), x, written=False)

    def test_a_walk_followed_by_a_pointwise_part_is_handed_over(self):
        # What follows answers every folded point and names them by their point
        # in the space, which a walk leaves nowhere to read.
        x = tp.randn(256, 256, device="cuda")
        self.assert_walks(lambda a: a.cumsum(1) * 2.0 + 1.0, x, written=False)


@unittest.skipUnless(
    _tilelang_ready() and _cuda_ready(), "needs TileLang and a device to run on"
)
class GeneratedProgramTest(unittest.TestCase):
    """What the written programme looks like."""

    def test_a_pointwise_region_is_written_as_a_tile_loop(self):
        from tensorplay.compiler.backends.stax.codegen.tilelang.kernel import (
            TileLangKernel,
        )

        written = []
        original = TileLangKernel.codegen_kernel

        def record(self):
            source = original(self)
            written.append(source)
            return source

        def model(a):
            return tp.exp(a) + 1.0

        with mock.patch.object(TileLangKernel, "codegen_kernel", record):
            _run(model, tp.randn(10000, device="cuda"))

        self.assertTrue(written, "no programme was written")
        source = written[0]
        self.assertIn("T.Kernel(", source)
        self.assertIn("T.Parallel(", source)
        self.assertIn("T.exp(", source)
        self.assertIn("if xindex < 10000:", source)
        self.assertNotIn("tl.", source)


if __name__ == "__main__":
    unittest.main()
