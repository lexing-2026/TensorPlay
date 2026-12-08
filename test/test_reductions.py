import numpy as np

import tensorplay as tp

from tensorplay.testing._internal.common_utils import TestCase, run_tests
from tensorplay.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyCPU,
)


class TestReduction(TestCase):
    def test_prod(self, device):
        x = tp.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
        self.assertEqual(x.prod().item(), 24.0)

        p0 = x.prod(dim=0)
        self.assertEqual(p0[0].item(), 3.0)
        self.assertEqual(p0[1].item(), 8.0)

        p1 = x.prod(dim=1)
        self.assertEqual(p1[0].item(), 2.0)
        self.assertEqual(p1[1].item(), 12.0)

    def test_all_any(self, device):
        x = tp.tensor([[1, 0], [1, 1]], dtype=tp.float32, device=device)
        self.assertTrue(x.any().item())
        self.assertFalse(x.all().item())

        y = tp.tensor([1, 1], dtype=tp.float32, device=device)
        self.assertTrue(y.all().item())

        z = tp.tensor([0, 0], dtype=tp.float32, device=device)
        self.assertFalse(z.any().item())

        x_all0 = x.all(dim=0)
        self.assertTrue(x_all0[0].item())
        self.assertFalse(x_all0[1].item())

    def test_argmax_argmin(self, device):
        x = tp.tensor([[1.0, 5.0, 2.0], [4.0, 3.0, 6.0]], device=device)

        self.assertEqual(x.argmax().item(), 5)
        self.assertEqual(x.argmin().item(), 0)

        am0 = x.argmax(dim=0)
        self.assertEqual(am0[0].item(), 1)
        self.assertEqual(am0[1].item(), 0)
        self.assertEqual(am0[2].item(), 1)

        am1 = x.argmax(dim=1)
        self.assertEqual(am1[0].item(), 1)
        self.assertEqual(am1[1].item(), 2)

    @onlyCPU
    def test_argmax_argmin_refuse_an_axis_the_payload_does_not_carry(self, device):
        x = tp.tensor([[1.0, 5.0, 2.0], [4.0, 3.0, 6.0]], device=device)
        for axis in (2, -3, 7):
            for name in ("argmax", "argmin"):
                with self.assertRaisesRegex(
                        RuntimeError,
                        r"Dimension out of range \(expected to be in range of "
                        r"\[-2, 1\], but got " + str(axis) + r"\)"):
                    getattr(tp, name)(x, axis)

        # An axis inside the range answers from either end, and the range is
        # settled before the walk asks whether the axis holds anything.
        self.assertEqual(x.argmax(dim=-2)[0].item(), 1)
        self.assertEqual(x.argmin(dim=-1)[1].item(), 1)
        empty = tp.zeros((0, 3), device=device)
        with self.assertRaisesRegex(IndexError, "non-zero size"):
            tp.argmax(empty, 0)

    def test_sum_mean(self, device):
        x = tp.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
        self.assertEqual(x.sum().item(), 10.0)
        self.assertEqual(x.mean().item(), 2.5)

    def test_variance_family_accepts_positional_unbiased(self, device):
        x = tp.tensor([1.0, 3.0], dtype=tp.float32, device=device)
        for name, expected in (
            ("var", 1.0), ("std", 1.0),
            ("var_mean", (1.0, 2.0)), ("std_mean", (1.0, 2.0)),
        ):
            fn = getattr(tp, name)
            result = fn(x, False)
            if isinstance(result, tuple):
                result = tuple(t.item() for t in result)
            else:
                result = result.item()
            self.assertEqual(result, expected)

    def test_tensor_equality_via_assert_equal(self, device):
        x = tp.arange(0, 6, device=device).reshape((2, 3))
        expected = tp.tensor([[0, 1, 2], [3, 4, 5]], dtype=tp.int64, device=device)
        self.assertEqual(x, expected)

        # Strided views are compared by value
        self.assertEqual(x.t().contiguous(), expected.t().contiguous())

    def test_logsumexp_reduces_any_set_of_dimensions(self, device):
        tp.manual_seed(0)
        x = tp.randn(2, 3, 4, dtype=tp.float64, device=device, requires_grad=True)
        ref = tp.log(tp.exp(x).sum((0, 2)))
        for dims in ((0, 2), [2, 0], (-1, 0), [0, -1]):
            self.assertTrue(tp.allclose(tp.logsumexp(x, dims), ref))
        self.assertEqual(tuple(x.logsumexp([0, 2], keepdim=True).shape), (1, 3, 1))
        self.assertTrue(tp.allclose(tp.logsumexp(x, ()), tp.log(tp.exp(x).sum())))
        self.assertTrue(tp.allclose(tp.logsumexp(x, [1]), tp.logsumexp(x, 1)))
        # The gradient is the softmax over the reduced entries.
        (g,) = tp.autograd.grad(tp.logsumexp(x, (0, 2)).sum(), x)
        self.assertTrue(tp.allclose(g, tp.exp(x - ref.reshape(1, 3, 1))))
        out = tp.empty(0, dtype=tp.float64, device=device)
        tp.logsumexp(x.detach(), (2, 0), out=out)
        self.assertTrue(tp.allclose(out, ref))
        with self.assertRaisesRegex(RuntimeError, "multiple times"):
            tp.logsumexp(x, (1, -2))

    def test_logsumexp_promotes_integers_and_keeps_infinities(self, device):
        ints = tp.tensor([[0, 1], [2, 3]], device=device)
        got = tp.logsumexp(ints, 1)
        self.assertEqual(got.dtype, tp.get_default_dtype())
        self.assertTrue(tp.allclose(got.cpu(), tp.log(tp.exp(ints.cpu().float()).sum(1))))
        inf = float("inf")
        x = tp.tensor([[inf, inf, 1.0], [-inf, -inf, -inf]], device=device)
        self.assertEqual(tp.logsumexp(x, 1).tolist(), [inf, -inf])

    def test_logsumexp_under_vmap_reduces_each_sample(self, device):
        tp.manual_seed(0)
        x = tp.randn(5, 2, 3, 4, device=device)
        for dims, keepdim in (((0, 2), False), ([-1], True), ((), False)):
            got = tp.func.vmap(lambda t: tp.logsumexp(t, dims, keepdim))(x)
            want = tp.stack([tp.logsumexp(t, dims, keepdim) for t in x])
            self.assertEqual(tuple(got.shape), tuple(want.shape))
            self.assertTrue(tp.allclose(got, want))
        # The batch dimension need not lead.
        moved = tp.func.vmap(lambda t: tp.logsumexp(t, (0,)), in_dims=2)(x)
        self.assertTrue(tp.allclose(moved, tp.logsumexp(x, 0).transpose(0, 1)))

    def test_sum_over_no_listed_dimension_under_vmap_keeps_the_batch(self, device):
        x = tp.arange(24, dtype=tp.float32, device=device).reshape(4, 2, 3)
        got = tp.func.vmap(lambda t: t.sum(dim=[]))(x)
        self.assertEqual(got.tolist(), [t.sum().item() for t in x])
        scalars = tp.arange(4, dtype=tp.float32, device=device)
        self.assertEqual(tp.func.vmap(lambda t: t.sum(dim=[]))(scalars).tolist(),
                         [0.0, 1.0, 2.0, 3.0])
        self.assertEqual(tp.func.vmap(lambda t: tp.logsumexp(t, []))(scalars).tolist(),
                         [0.0, 1.0, 2.0, 3.0])

    @onlyCPU
    def test_norm_two_reads_the_stream_of_squares_in_vectors(self, device):
        # Sizes straddle the width below which the scalar row walk is used, and
        # the strided case keeps the iterator path honest against the
        # contiguous one.
        for dtype, np_dtype in ((tp.float32, "float32"), (tp.float64, "float64")):
            for n in (1024, 4095, 65536, 1 << 20):
                data = np.random.RandomState(n % 97 + 1).standard_normal(n) * 0.5
                values = data.astype(np_dtype)
                expected = float(np.sqrt(np.sum(values.astype("float64") ** 2)))
                x = tp.tensor(values.copy(), dtype=dtype, device=device)
                self.assertEqual(x.norm().item(), expected, atol=1e-4, rtol=1e-4)
                self.assertEqual(tp.linalg.vector_norm(x, 2).item(), expected,
                                 atol=1e-4, rtol=1e-4)
        wide = np.random.RandomState(11).standard_normal((1024, 1024)).astype("float32")
        expected = float(np.sqrt(np.sum(wide.astype("float64") ** 2)))
        strided = tp.tensor(wide.copy(), device=device).t()
        self.assertEqual(strided.norm().item(), expected, atol=1e-4, rtol=1e-4)

    # ---- sum and mean over a chosen set of axes ---------------------------

    def _np(self, tensor):
        return tensor.detach().cpu().numpy()

    def _check(self, got, want, rtol=1e-6, atol=1e-8):
        np.testing.assert_allclose(self._np(got), np.asarray(want, dtype=np.float64),
                                   rtol=rtol, atol=atol)

    def test_sum_over_one_axis_matches_the_column_totals(self, device):
        a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        x = tp.tensor(a.copy(), device=device)
        self._check(tp.sum(x, 0), a.sum(0))
        self._check(tp.sum(x, 1), a.sum(1))

    def test_sum_over_several_axes_matches_numpy(self, device):
        a = np.random.RandomState(0).standard_normal((2, 3, 4))
        x = tp.tensor(a.copy(), device=device)
        for dims in ((0, 2), (2, 0), (-1, 0), [1, 2]):
            self._check(tp.sum(x, dims), a.sum(axis=tuple(dims)))

    def test_sum_with_keepdim_keeps_a_unit_axis(self, device):
        a = np.random.RandomState(1).standard_normal((2, 3, 4))
        x = tp.tensor(a.copy(), device=device)
        got = tp.sum(x, 1, True)
        self.assertEqual(tuple(got.shape), (2, 1, 4))
        self._check(got, a.sum(1, keepdims=True))

    def test_mean_over_several_axes_matches_numpy(self, device):
        a = np.random.RandomState(2).standard_normal((2, 3, 4))
        x = tp.tensor(a.copy(), device=device)
        self._check(tp.mean(x, (0, 2)), a.mean((0, 2)))
        self._check(tp.mean(x, 1, keepdim=True), a.mean(1, keepdims=True))

    def test_a_whole_number_sum_is_widened_to_64_bits(self, device):
        for dtype in (tp.int8, tp.int16, tp.int32, tp.uint8, tp.bool):
            x = tp.ones((3, 4), dtype=dtype, device=device)
            got = tp.sum(x)
            self.assertEqual(got.dtype, tp.int64)
            self.assertEqual(got.item(), 12)
            self.assertEqual(tp.sum(x, 0).dtype, tp.int64)

    def test_a_floating_sum_keeps_its_dtype(self, device):
        for dtype in (tp.float16, tp.float32, tp.float64):
            x = tp.ones((2, 3), dtype=dtype, device=device)
            self.assertEqual(tp.sum(x).dtype, dtype)
            self.assertEqual(tp.mean(x).dtype, dtype)

    def test_the_dtype_argument_casts_the_input_first(self, device):
        x = tp.ones((2, 3), dtype=tp.int32, device=device)
        got = tp.sum(x, dtype=tp.float32)
        self.assertEqual(got.dtype, tp.float32)
        self.assertEqual(got.item(), 6.0)
        self.assertEqual(tp.mean(x, dtype=tp.float64).dtype, tp.float64)

    def test_an_empty_reduction_is_the_identity_of_the_operation(self, device):
        empty = tp.zeros((0, 3), device=device)
        self.assertEqual(tp.sum(empty).item(), 0.0)
        self.assertEqual(tp.prod(empty).item(), 1.0)
        self._check(tp.sum(empty, 0), [0.0, 0.0, 0.0])
        self._check(tp.prod(empty, 0), [1.0, 1.0, 1.0])
        # A mean divides by zero samples, so the answer is undefined.
        self.assertTrue(np.isnan(tp.mean(empty).item()))
        self.assertTrue(np.isnan(self._np(tp.mean(empty, 0))).all())

    def test_a_scalar_reduces_to_itself(self, device):
        scalar = tp.tensor(4.0, device=device)
        self.assertEqual(tp.sum(scalar).item(), 4.0)
        self.assertEqual(tp.mean(scalar).item(), 4.0)
        self.assertEqual(tp.prod(scalar).item(), 4.0)

    def test_a_repeated_axis_is_refused(self, device):
        x = tp.zeros((2, 3), device=device)
        with self.assertRaisesRegex(
                RuntimeError, "multiple times|duplicate dimension"):
            tp.sum(x, (0, 0))

    def test_an_axis_outside_the_payload_is_refused(self, device):
        x = tp.zeros((2, 3), device=device)
        for axis in (2, -3):
            with self.assertRaisesRegex(IndexError, "out of range"):
                tp.sum(x, axis)

    def test_the_gradient_of_a_sum_over_one_axis_broadcasts_back(self, device):
        x = tp.ones((2, 3), dtype=tp.float64, device=device, requires_grad=True)
        tp.sum(x, 1, True).sum().backward()
        self.assertEqual(x.grad.tolist(), [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])

    def test_the_gradient_of_a_mean_scales_by_the_sample_count(self, device):
        x = tp.ones((4, 3), dtype=tp.float64, device=device, requires_grad=True)
        tp.mean(x, 0).sum().backward()
        self.assertEqual(x.grad.tolist(), [[0.25] * 3] * 4)

    # ---- running accumulations -------------------------------------------

    def test_cumsum_matches_the_running_total(self, device):
        a = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
        x = tp.tensor(a.copy(), dtype=tp.int64, device=device)
        self._check(tp.cumsum(x, 0), a.cumsum(0), rtol=0, atol=0)
        self._check(tp.cumsum(x, 1), a.cumsum(1), rtol=0, atol=0)
        self._check(tp.cumsum(x, -1), a.cumsum(1), rtol=0, atol=0)

    def test_cumprod_matches_the_running_product(self, device):
        a = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
        x = tp.tensor(a.copy(), dtype=tp.int64, device=device)
        self._check(tp.cumprod(x, 0), a.cumprod(0), rtol=0, atol=0)
        self._check(tp.cumprod(x, 1), a.cumprod(1), rtol=0, atol=0)

    def test_a_running_accumulation_can_widen_its_dtype(self, device):
        x = tp.full((3,), 2, dtype=tp.int32, device=device)
        self.assertEqual(tp.cumsum(x, 0).dtype, tp.int64)
        self.assertEqual(tp.cumsum(x, 0, dtype=tp.float64).dtype, tp.float64)
        self.assertEqual(tp.cumsum(x, 0, dtype=tp.float64).tolist(),
                         [2.0, 4.0, 6.0])

    def test_cumsum_of_an_empty_axis_is_empty(self, device):
        x = tp.zeros((0, 3), device=device)
        self.assertEqual(tuple(tp.cumsum(x, 0).shape), (0, 3))
        self.assertEqual(tp.cumsum(tp.zeros((2, 0), device=device), 1).tolist(),
                         [[], []])

    def test_logcumsumexp_accumulates_in_the_log_domain(self, device):
        x = tp.zeros(3, dtype=tp.float64, device=device)
        self._check(tp.logcumsumexp(x, 0), np.log(np.arange(1, 4)), rtol=1e-12)

    def test_logcumsumexp_keeps_the_largest_term(self, device):
        x = tp.tensor([1000.0, 1000.0], dtype=tp.float64, device=device)
        self._check(tp.logcumsumexp(x, 0), [1000.0, 1000.0 + np.log(2.0)],
                    rtol=1e-12)

    # ---- extrema and their indices ---------------------------------------

    def test_amax_and_amin_over_a_list_of_axes(self, device):
        a = np.random.RandomState(3).standard_normal((2, 3, 4))
        x = tp.tensor(a.copy(), device=device)
        for dims in ((0, 2), [1]):
            self._check(tp.amax(x, dims), a.max(axis=tuple(dims)))
            self._check(tp.amin(x, dims), a.min(axis=tuple(dims)))

    def test_amax_keepdim_matches_numpy(self, device):
        a = np.array([[3.0, 1.0], [2.0, 4.0]])
        x = tp.tensor(a.copy(), device=device)
        self._check(tp.amax(x, 1, True), a.max(1, keepdims=True))
        self._check(tp.amin(x, 0, True), a.min(0, keepdims=True))

    def test_amax_propagates_a_missing_value(self, device):
        x = tp.tensor([[1.0, float("nan")], [2.0, 3.0]], device=device)
        self.assertTrue(np.isnan(tp.amax(x).item()))
        self.assertTrue(np.isnan(self._np(tp.amax(x, 1))[0]))

    def test_argmax_and_argmin_report_the_first_extreme(self, device):
        x = tp.tensor([[1.0, 3.0, 3.0], [5.0, 5.0, 2.0]], device=device)
        self.assertEqual(tp.argmax(x, 1).tolist(), [1, 0])
        self.assertEqual(tp.argmin(x, 1).tolist(), [0, 2])
        self.assertEqual(tp.argmax(x).item(), 3)

    def test_argmax_keepdim_reports_a_unit_axis(self, device):
        x = tp.tensor([[1.0, 3.0], [5.0, 2.0]], device=device)
        got = tp.argmax(x, 0, True)
        self.assertEqual(tuple(got.shape), (1, 2))
        self.assertEqual(got.tolist(), [[1, 0]])

    def test_max_and_min_with_an_axis_return_values_and_indices(self, device):
        x = tp.tensor([[1.0, 4.0, 2.0], [3.0, 5.0, 0.0]], device=device)
        values, indices = tp.max(x, 1)
        self.assertEqual(values.tolist(), [4.0, 5.0])
        self.assertEqual(indices.tolist(), [1, 1])
        values, indices = tp.min(x, 0)
        self.assertEqual(values.tolist(), [1.0, 4.0, 0.0])
        self.assertEqual(indices.tolist(), [0, 0, 1])

    def test_aminmax_answers_both_extremes_in_one_pass(self, device):
        x = tp.tensor([[1.0, 4.0], [3.0, 0.0]], device=device)
        low, high = tp.aminmax(x)
        self.assertEqual(low.item(), 0.0)
        self.assertEqual(high.item(), 4.0)
        low, high = tp.aminmax(x, 1)
        self.assertEqual(low.tolist(), [1.0, 0.0])
        self.assertEqual(high.tolist(), [4.0, 3.0])

    # ---- variance and standard deviation ---------------------------------

    def test_the_correction_selects_the_divisor(self, device):
        a = np.array([1.0, 3.0, 5.0])
        x = tp.tensor(a.copy(), device=device)
        self.assertAlmostEqual(tp.var(x, correction=0).item(), float(a.var(ddof=0)))
        self.assertAlmostEqual(tp.var(x, correction=1).item(), float(a.var(ddof=1)))
        self.assertAlmostEqual(tp.std(x, correction=1).item(), float(a.std(ddof=1)))
        # The default divisor is the sample count minus one.
        self.assertAlmostEqual(tp.var(x).item(), float(a.var(ddof=1)))

    def test_the_positional_flag_is_the_unbiased_switch(self, device):
        a = np.array([1.0, 3.0, 5.0])
        x = tp.tensor(a.copy(), device=device)
        self.assertAlmostEqual(tp.var(x, False).item(), float(a.var(ddof=0)))
        self.assertAlmostEqual(tp.var(x, True).item(), float(a.var(ddof=1)))

    def test_variance_along_an_axis_matches_numpy(self, device):
        a = np.random.RandomState(4).standard_normal((3, 4))
        x = tp.tensor(a.copy(), device=device)
        self._check(tp.var(x, 0, correction=0), a.var(0, ddof=0), rtol=1e-10, atol=1e-12)
        self._check(tp.std(x, 1, correction=1), a.std(1, ddof=1), rtol=1e-10, atol=1e-12)
        self._check(tp.var(x, 1, correction=0, keepdim=True),
                    a.var(1, ddof=0, keepdims=True), rtol=1e-10, atol=1e-12)

    def test_the_variance_family_reports_both_moments(self, device):
        a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        x = tp.tensor(a.copy(), device=device)
        variance, mean = tp.var_mean(x, 1, correction=0)
        self._check(variance, a.var(1, ddof=0))
        self._check(mean, a.mean(1))
        deviation, mean = tp.std_mean(x, 0, correction=0)
        self._check(deviation, a.std(0, ddof=0))
        self._check(mean, a.mean(0))

    # ---- boolean reductions ----------------------------------------------

    def test_any_and_all_over_a_list_of_axes(self, device):
        x = tp.tensor([[1, 0], [2, 3]], dtype=tp.float32, device=device)
        self.assertEqual(tp.any(x, 1).tolist(), [True, True])
        self.assertEqual(tp.all(x, 0).tolist(), [True, False])
        self.assertEqual(tp.any(x, 0, True).tolist(), [[True, True]])
        self.assertFalse(tp.all(x).item())

    def test_boolean_reductions_accept_a_nonzero_symbol(self, device):
        x = tp.tensor([0.0, -0.0, 2.0], device=device)
        self.assertTrue(tp.any(x).item())
        self.assertFalse(tp.all(x).item())
        self.assertFalse(tp.any(tp.zeros((0,), device=device)).item())
        self.assertTrue(tp.all(tp.zeros((0,), device=device)).item())

    def test_count_nonzero_counts_the_nonzero_entries(self, device):
        x = tp.tensor([[0, 1, 0], [2, 0, -3]], dtype=tp.int64, device=device)
        self.assertEqual(tp.count_nonzero(x).item(), 3)
        self.assertEqual(tp.count_nonzero(x, 0).tolist(), [1, 1, 1])
        self.assertEqual(tp.count_nonzero(x, 1).tolist(), [1, 2])

    # ---- missing-value reductions ----------------------------------------

    def test_nansum_skips_missing_values(self, device):
        x = tp.tensor([[1.0, float("nan")], [3.0, 4.0]], device=device)
        self.assertEqual(tp.nansum(x).item(), 8.0)
        self.assertEqual(tp.nansum(x, 0).tolist(), [4.0, 4.0])
        self.assertEqual(tp.nansum(x, 1).tolist(), [1.0, 7.0])

    def test_nansum_of_all_missing_values_is_zero(self, device):
        nan = float("nan")
        x = tp.tensor([nan, nan], device=device)
        self.assertEqual(tp.nansum(x).item(), 0.0)

    def test_nanmean_divides_by_the_observed_count(self, device):
        x = tp.tensor([1.0, float("nan"), 5.0], device=device)
        self.assertAlmostEqual(tp.nanmean(x).item(), 3.0)
        x2 = tp.tensor([[float("nan"), 2.0], [4.0, float("nan")]], device=device)
        self.assertEqual(tp.nanmean(x2, 1).tolist(), [2.0, 4.0])
        self.assertTrue(np.isnan(tp.nanmean(
            tp.tensor([float("nan")], device=device)).item()))

    # ---- distances and vector norms -------------------------------------

    def test_dist_selects_the_order_of_the_difference(self, device):
        x = tp.tensor([0.0, 0.0], device=device)
        y = tp.tensor([3.0, 4.0], device=device)
        self.assertAlmostEqual(tp.dist(x, y, 2).item(), 5.0)
        self.assertAlmostEqual(tp.dist(x, y, 1).item(), 7.0)
        self.assertAlmostEqual(tp.dist(x, y, float("inf")).item(), 4.0)
        self.assertAlmostEqual(tp.dist(y, y, 2).item(), 0.0)

    def test_a_vector_norm_selects_the_order(self, device):
        x = tp.tensor([3.0, -4.0], device=device)
        self.assertAlmostEqual(tp.linalg.vector_norm(x, 3).item(),
                               float((3.0 ** 3 + 4.0 ** 3) ** (1.0 / 3.0)))
        self.assertAlmostEqual(tp.linalg.vector_norm(x, 1).item(), 7.0)
        self.assertAlmostEqual(tp.linalg.vector_norm(x, float("inf")).item(), 4.0)
        self.assertAlmostEqual(tp.linalg.vector_norm(x, 2).item(), 5.0)

    def test_a_matrix_norm_keeps_the_two_axis_forms(self, device):
        a = np.array([[1.0, -2.0], [3.0, 4.0]])
        x = tp.tensor(a.copy(), device=device)
        self._check(tp.linalg.matrix_norm(x, "fro"), [np.linalg.norm(a, "fro")])
        # Order one sums each column and takes the largest total.
        self._check(tp.linalg.matrix_norm(x, 1), [float(np.abs(a).sum(0).max())])

    def test_linalg_norm_of_a_matrix_uses_the_matrix_orders(self, device):
        a = np.array([[1.0, -2.0], [3.0, 4.0]])
        x = tp.tensor(a.copy(), device=device)
        for order in (1, -1, 2, -2, float("inf"), float("-inf"), "fro"):
            self._check(tp.linalg.norm(x, order),
                        [np.linalg.norm(a, order)])
        # With no order the payload is read as one long vector.
        self.assertAlmostEqual(tp.linalg.norm(x).item(),
                               float(np.linalg.norm(a)))

    def test_linalg_norm_without_an_axis_refuses_a_higher_rank(self, device):
        x = tp.zeros((2, 2, 2), device=device)
        with self.assertRaises(ValueError):
            tp.linalg.norm(x, 1)
        with self.assertRaises(ValueError):
            tp.linalg.norm(tp.zeros((2,), device=device), "fro")

    # ---- the identity of the empty axis -----------------------------------

    def test_a_reduction_of_a_unit_axis_passes_through(self, device):
        x = tp.tensor([[1.0], [2.0]], device=device)
        self.assertEqual(tp.sum(x, 1).tolist(), [1.0, 2.0])
        self.assertEqual(tp.sum(x, 1, True).tolist(), [[1.0], [2.0]])
        self.assertEqual(tp.amax(x, 1).tolist(), [1.0, 2.0])
        self.assertEqual(tp.cumsum(x, 1).tolist(), [[1.0], [2.0]])

    def test_the_total_order_is_the_greatest_and_least_element(self, device):
        x = tp.tensor([[-2.0, 5.0], [0.0, 3.0]], device=device)
        self.assertEqual(tp.max(x).item(), 5.0)
        self.assertEqual(tp.min(x).item(), -2.0)
        self.assertEqual(tp.amax(x).item(), 5.0)
        self.assertEqual(tp.amin(x).item(), -2.0)

    def test_a_reduction_result_can_be_scaled_by_its_wrap(self, device):
        a = np.array([[1.0, 2.0], [3.0, 4.0]])
        x = tp.tensor(a.copy(), device=device)
        self.assertAlmostEqual((tp.sum(x, 1) * 2).sum().item(),
                               float(a.sum(1).sum() * 2))


instantiate_device_type_tests(TestReduction, globals())

if __name__ == "__main__":
    run_tests()
