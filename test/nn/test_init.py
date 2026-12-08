import unittest
import math
import tensorplay as tp
import tensorplay.nn.init as init

class TestInit(unittest.TestCase):
    def test_constant(self):
        t = tp.empty([2, 2])
        init.constant_(t, 3.0)
        self.assertTrue((t == 3.0).all().item())

    def test_ones_zeros(self):
        t = tp.empty([2, 2])
        init.ones_(t)
        self.assertTrue((t == 1.0).all().item())
        
        init.zeros_(t)
        self.assertTrue((t == 0.0).all().item())

    def test_eye(self):
        t = tp.empty([3, 3])
        init.eye_(t)
        # Check diagonal
        for i in range(3):
            self.assertEqual(t[i, i].item(), 1.0)
        self.assertEqual(t.sum().item(), 3.0)

    def test_calculate_gain(self):
        self.assertEqual(init.calculate_gain('relu'), math.sqrt(2.0))
        self.assertEqual(init.calculate_gain('linear'), 1.0)
        with self.assertRaises(ValueError):
            init.calculate_gain('invalid_nonlinearity')

    def test_kaiming_uniform(self):
        # Statistical test is flaky, so just check it runs and changes values
        t = tp.zeros([100, 100])
        init.kaiming_uniform_(t)
        self.assertNotEqual(t.sum().item(), 0.0)
        self.assertNotEqual(t.std().item(), 0.0)

    def test_xavier_uniform(self):
        t = tp.zeros([100, 100])
        init.xavier_uniform_(t)
        self.assertNotEqual(t.sum().item(), 0.0)

    def test_dirac(self):
        t = tp.zeros([2, 2, 3, 3]) # Output, Input, H, W
        init.dirac_(t)
        # Should be 1 at center of diagonals
        self.assertEqual(t[0, 0, 1, 1].item(), 1.0)
        self.assertEqual(t[1, 1, 1, 1].item(), 1.0)
        self.assertEqual(t[0, 1, 1, 1].item(), 0.0)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _generator(self, seed=17):
        generator = tp.Generator()
        generator.manual_seed(seed)
        return generator

    # ------------------------------------------------------------------
    # gain
    # ------------------------------------------------------------------

    def test_calculate_gain_known_nonlinearities(self):
        for name in [
            "linear",
            "conv1d",
            "conv2d",
            "conv3d",
            "conv_transpose1d",
            "conv_transpose2d",
            "conv_transpose3d",
            "sigmoid",
        ]:
            self.assertEqual(init.calculate_gain(name), 1.0)
        self.assertAlmostEqual(init.calculate_gain("tanh"), 5.0 / 3.0)
        self.assertAlmostEqual(init.calculate_gain("relu"), math.sqrt(2.0))
        self.assertEqual(init.calculate_gain("selu"), 0.75)
        self.assertAlmostEqual(
            init.calculate_gain("leaky_relu"), math.sqrt(2.0 / (1.0 + 0.01**2))
        )
        self.assertAlmostEqual(
            init.calculate_gain("leaky_relu", 0.2), math.sqrt(2.0 / (1.0 + 0.2**2))
        )

    def test_calculate_gain_rejects_invalid_arguments(self):
        with self.assertRaises(ValueError):
            init.calculate_gain("bogus")
        with self.assertRaises(ValueError):
            init.calculate_gain("leaky_relu", "not a number")

    # ------------------------------------------------------------------
    # uniform, normal and truncated normal
    # ------------------------------------------------------------------

    def test_uniform_fills_the_half_open_interval(self):
        tensor = tp.empty([50, 40])
        result = init.uniform_(tensor, -2.0, 3.0)

        self.assertIs(result, tensor)
        self.assertGreaterEqual(float(tensor.min()), -2.0)
        self.assertLess(float(tensor.max()), 3.0)
        self.assertAlmostEqual(float(tensor.mean()), 0.5, delta=0.2)

    def test_uniform_rejects_an_inverted_interval(self):
        with self.assertRaises(RuntimeError):
            init.uniform_(tp.empty([5]), 2.0, 1.0)

    def test_normal_respects_mean_and_std(self):
        tensor = tp.empty([50, 40])
        result = init.normal_(tensor, mean=4.0, std=0.0)

        self.assertIs(result, tensor)
        self.assertTrue(bool((tensor == 4.0).all()))

    def test_trunc_normal_stays_inside_wide_bounds(self):
        tensor = tp.empty([400])
        result = init.trunc_normal_(tensor, 0.0, 1.0, -2.0, 2.0, self._generator())

        self.assertIs(result, tensor)
        self.assertGreaterEqual(float(tensor.min()), -2.0)
        self.assertLessEqual(float(tensor.max()), 2.0)

    def test_trunc_normal_stays_inside_a_narrow_interval(self):
        tensor = tp.empty([400])
        init.trunc_normal_(tensor, 0.0, 1.0, -0.2, 0.2, self._generator())

        self.assertGreaterEqual(float(tensor.min()), -0.2)
        self.assertLessEqual(float(tensor.max()), 0.2)

    def test_trunc_normal_rejects_inverted_bounds(self):
        with self.assertRaises(RuntimeError):
            init.trunc_normal_(tp.empty([5]), 0.0, 1.0, 1.0, -1.0)

    def test_trunc_normal_warns_when_the_mean_is_far_from_the_bounds(self):
        with self.assertWarns(UserWarning):
            init.trunc_normal_(tp.empty([10]), mean=100.0, std=1.0, a=-1.0, b=1.0)

    def test_generators_make_initialization_reproducible(self):
        first = tp.empty([4, 4])
        second = tp.empty([4, 4])
        init.uniform_(first, generator=self._generator(3))
        init.uniform_(second, generator=self._generator(3))
        self.assertTrue(bool((first == second).all()))

        third = tp.empty([4, 4])
        fourth = tp.empty([4, 4])
        init.trunc_normal_(third, generator=self._generator(3))
        init.trunc_normal_(fourth, generator=self._generator(3))
        self.assertTrue(bool((third == fourth).all()))

    # ------------------------------------------------------------------
    # eye and dirac
    # ------------------------------------------------------------------

    def test_eye_requires_two_dimensions(self):
        for shape in ([5], [2, 2, 2]):
            with self.assertRaises(ValueError):
                init.eye_(tp.empty(shape))

    def test_eye_handles_rectangular_matrices(self):
        wide = tp.zeros([3, 5])
        init.eye_(wide)
        self.assertEqual(float(wide.sum()), 3.0)
        self.assertEqual([float(wide[i, i]) for i in range(3)], [1.0, 1.0, 1.0])

        tall = tp.zeros([5, 3])
        init.eye_(tall)
        self.assertEqual(float(tall.sum()), 3.0)

    def test_dirac_has_one_nonzero_per_preserved_channel(self):
        cases = [
            ((4, 3, 5), 2),
            ((6, 4, 3, 3), 3),
            ((4, 5, 3, 3, 3), 2),
        ]
        for shape, groups in cases:
            tensor = tp.zeros(shape)
            init.dirac_(tensor, groups)
            channels_per_group = shape[0] // groups
            expected = min(channels_per_group, shape[1]) * groups
            self.assertEqual(int((tensor != 0).sum()), expected)
            self.assertEqual(float(tensor.sum()), float(expected))

    def test_dirac_requires_three_to_five_dimensions(self):
        for shape in ([3], [3, 4], [2, 2, 2, 2, 2, 2]):
            with self.assertRaises(ValueError):
                init.dirac_(tp.zeros(shape))

    def test_dirac_rejects_groups_that_do_not_divide_channels(self):
        with self.assertRaises(ValueError):
            init.dirac_(tp.zeros([3, 4, 3]), groups=2)

    def test_dirac_clears_previous_contents(self):
        tensor = tp.ones([4, 4, 3, 3])
        init.dirac_(tensor)
        self.assertEqual(float(tensor.sum()), 4.0)

    def test_dirac_preserves_identity_under_convolution(self):
        import tensorplay.nn.functional as F

        channels, kernel, size = 3, 3, 5
        weight = tp.zeros([channels, channels, kernel])
        init.dirac_(weight)
        values = tp.randn(2, channels, size)
        self.assertTrue(bool(tp.allclose(F.conv1d(values, weight, padding=1), values)))

        spatial = tp.randn(2, channels, size, size)
        weight2d = tp.zeros([channels, channels, kernel, kernel])
        init.dirac_(weight2d)
        self.assertTrue(
            bool(tp.allclose(F.conv2d(spatial, weight2d, padding=1), spatial))
        )

    # ------------------------------------------------------------------
    # fan computation, xavier and kaiming
    # ------------------------------------------------------------------

    def test_fan_in_out_counts_channels_and_receptive_field(self):
        self.assertEqual(
            init._calculate_fan_in_and_fan_out(tp.empty([5, 3, 2, 2])), (12, 20)
        )
        self.assertEqual(
            init._calculate_fan_in_and_fan_out(tp.empty([5, 3])), (3, 5)
        )

    def test_fan_in_out_rejects_rank_one(self):
        with self.assertRaises(ValueError):
            init._calculate_fan_in_and_fan_out(tp.empty([3]))

    def test_xavier_uniform_respects_the_gain_bound(self):
        tensor = tp.empty([20, 30])
        init.xavier_uniform_(tensor, gain=2.0, generator=self._generator())

        bound = 2.0 * math.sqrt(6.0 / (20 + 30))
        self.assertLessEqual(float(tensor.abs().max()), bound)

    def test_xavier_normal_matches_the_expected_std(self):
        tensor = tp.empty([30, 30])
        init.xavier_normal_(tensor, generator=self._generator())

        expected = math.sqrt(2.0 / (30 + 30))
        self.assertLess(abs(float(tensor.std()) / expected - 1.0), 0.2)

    def test_xavier_rejects_low_rank_tensors(self):
        with self.assertRaises(ValueError):
            init.xavier_uniform_(tp.empty([5]))
        with self.assertRaises(ValueError):
            init.xavier_normal_(tp.empty([5]))

    def test_kaiming_uniform_respects_the_negative_slope(self):
        tensor = tp.empty([20, 30])
        init.kaiming_uniform_(tensor, a=0.5, generator=self._generator())

        gain = math.sqrt(2.0 / (1.0 + 0.5**2))
        bound = gain * math.sqrt(3.0 / 30)
        self.assertLessEqual(float(tensor.abs().max()), bound)

    def test_kaiming_uniform_fan_out_mode_uses_the_output_fan(self):
        tensor = tp.empty([20, 30])
        init.kaiming_uniform_(
            tensor, mode="fan_out", nonlinearity="relu", generator=self._generator()
        )

        bound = math.sqrt(2.0) * math.sqrt(3.0 / 20)
        self.assertLessEqual(float(tensor.abs().max()), bound)

    def test_kaiming_normal_matches_the_expected_std(self):
        tensor = tp.empty([30, 30])
        init.kaiming_normal_(tensor, generator=self._generator())

        expected = math.sqrt(2.0 / 30)
        self.assertLess(abs(float(tensor.std()) / expected - 1.0), 0.2)

    def test_kaiming_rejects_low_rank_tensors(self):
        with self.assertRaises(ValueError):
            init.kaiming_uniform_(tp.empty([5]))
        with self.assertRaises(ValueError):
            init.kaiming_normal_(tp.empty([5]))

    def test_kaiming_warns_on_zero_element_tensors(self):
        with self.assertWarns(UserWarning):
            init.kaiming_uniform_(tp.empty([0, 3]))
        with self.assertWarns(UserWarning):
            init.kaiming_normal_(tp.empty([0, 3]))

    # ------------------------------------------------------------------
    # sparse
    # ------------------------------------------------------------------

    def test_sparse_requires_two_dimensions(self):
        with self.assertRaises(ValueError):
            init.sparse_(tp.empty([9]), 0.5)

    def test_sparse_zeroes_a_fraction_of_every_column(self):
        tensor = tp.zeros([10, 8])
        init.sparse_(tensor, 0.4, generator=self._generator())

        expected = math.ceil(0.4 * 10)
        for column in range(8):
            self.assertEqual(int((tensor[:, column] == 0).sum()), expected)

    def test_sparse_nonzero_values_are_small(self):
        tensor = tp.zeros([40, 40])
        init.sparse_(tensor, 0.5, std=0.01, generator=self._generator())

        nonzero = tensor[tensor != 0]
        self.assertLess(abs(float(nonzero.std()) / 0.01 - 1.0), 0.3)

    def test_sparse_extremes(self):
        dense = tp.zeros([8, 8])
        init.sparse_(dense, 0.0, generator=self._generator())
        self.assertEqual(int((dense == 0).sum()), 0)

        empty = tp.ones([8, 8])
        init.sparse_(empty, 1.0, generator=self._generator())
        self.assertTrue(bool((empty == 0).all()))

    # ------------------------------------------------------------------
    # orthogonal
    # ------------------------------------------------------------------

    def test_orthogonal_rows_are_orthonormal(self):
        tensor = tp.empty([6, 6])
        init.orthogonal_(tensor, generator=self._generator())

        product = tp.mm(tensor.T, tensor)
        self.assertLess(float((product - tp.eye(6)).abs().max()), 1e-4)

    def test_orthogonal_wide_matrix_columns_are_orthonormal(self):
        tensor = tp.empty([4, 6])
        init.orthogonal_(tensor, generator=self._generator())

        self.assertEqual(tuple(tensor.shape), (4, 6))
        product = tp.mm(tensor, tensor.T)
        self.assertLess(float((product - tp.eye(4)).abs().max()), 1e-4)

    def test_orthogonal_applies_gain(self):
        tensor = tp.empty([6, 6])
        init.orthogonal_(tensor, gain=2.0, generator=self._generator())

        product = tp.mm(tensor, tensor.T)
        self.assertLess(float((product - 4.0 * tp.eye(6)).abs().max()), 1e-3)

    def test_orthogonal_rejects_rank_one(self):
        with self.assertRaises(ValueError):
            init.orthogonal_(tp.empty([5]))

    # ------------------------------------------------------------------
    # shared conventions
    # ------------------------------------------------------------------

    def test_initializers_preserve_dtype(self):
        for dtype in (tp.float32, tp.float64):
            for name in ("uniform_", "normal_", "xavier_uniform_", "kaiming_normal_"):
                tensor = tp.empty([8, 8], dtype=dtype)
                getattr(init, name)(tensor)
                self.assertEqual(tensor.dtype, dtype)

    def test_initializers_return_the_same_tensor(self):
        tensor = tp.empty([8, 8])
        for name in ("uniform_", "normal_", "trunc_normal_", "xavier_uniform_"):
            self.assertIs(getattr(init, name)(tensor), tensor)

    def test_zero_element_tensors_are_accepted(self):
        init.uniform_(tp.empty([0]))
        init.normal_(tp.empty([0]))
        init.constant_(tp.empty([0]), 1.0)
        init.ones_(tp.empty([0]))
        init.zeros_(tp.empty([0]))
        init.trunc_normal_(tp.empty([0]))
        init.eye_(tp.empty([0, 0]))
        init.sparse_(tp.empty([0, 0]), 0.2)
        init.dirac_(tp.empty([0, 0, 1]))
        init.orthogonal_(tp.empty([0, 3]))


if __name__ == '__main__':
    unittest.main()
