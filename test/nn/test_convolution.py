"""Direct evaluations of the convolution operators.

Every expected value here comes from a small NumPy implementation written
against the mathematical definition, so the suite does not depend on another
deep-learning framework.  The cases cover the rank-1/2/3 forward and
transposed operators, grouping, dilation, word paddings, the exposed
``unfold``/``fold``/``conv_tbc`` helpers and the argument validation.
"""

import itertools
import unittest

import numpy as np

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F


def _tuple(value, rank):
    if isinstance(value, (tuple, list)):
        return tuple(value)
    return (value,) * rank


def _conv_ref(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """Numpy reference for a cross-correlation of arbitrary rank."""
    rank = x.ndim - 2
    stride = _tuple(stride, rank)
    padding = _tuple(padding, rank)
    dilation = _tuple(dilation, rank)

    batch, in_channels = x.shape[0], x.shape[1]
    out_channels = weight.shape[0]
    per_group = in_channels // groups
    out_per_group = out_channels // groups

    out_spatial = []
    for axis in range(rank):
        reach = dilation[axis] * (weight.shape[2 + axis] - 1)
        span = x.shape[2 + axis] + 2 * padding[axis] - reach
        out_spatial.append((span - 1) // stride[axis] + 1)
    out_spatial = tuple(out_spatial)

    padded = np.pad(
        x,
        [(0, 0), (0, 0)] + [(size, size) for size in padding],
        mode="constant",
    )
    out = np.zeros((batch, out_channels) + out_spatial, dtype=np.float64)
    windows = [
        tuple(
            slice(
                position * stride[axis],
                position * stride[axis] + dilation[axis] * (weight.shape[2 + axis] - 1) + 1,
                dilation[axis],
            )
            for axis, position in enumerate(positions)
        )
        for positions in itertools.product(
            *[range(size) for size in out_spatial]
        )
    ]
    for sample in range(batch):
        for group in range(groups):
            channels = slice(group * per_group, (group + 1) * per_group)
            for local_out in range(out_per_group):
                channel = group * out_per_group + local_out
                patch = padded[sample, channels]
                kernel = weight[channel]
                for positions, window in zip(
                    itertools.product(*[range(size) for size in out_spatial]),
                    windows,
                ):
                    value = np.sum(patch[(slice(None),) + window] * kernel)
                    out[(sample, channel) + positions] = value
                if bias is not None:
                    out[(sample, channel)] += bias[channel]
    return out


def _conv_transpose_ref(
    x, weight, bias=None, stride=1, padding=0, output_padding=0,
    dilation=1, groups=1,
):
    """Numpy reference for the gradient-of-convolution definition."""
    rank = x.ndim - 2
    stride = _tuple(stride, rank)
    padding = _tuple(padding, rank)
    output_padding = _tuple(output_padding, rank)
    dilation = _tuple(dilation, rank)

    batch, in_channels = x.shape[0], x.shape[1]
    out_channels = weight.shape[1] * groups
    out_per_group = out_channels // groups
    in_per_group = in_channels // groups

    out_spatial = []
    for axis in range(rank):
        reach = dilation[axis] * (weight.shape[2 + axis] - 1)
        size = (
            (x.shape[2 + axis] - 1) * stride[axis]
            - 2 * padding[axis]
            + reach
            + 1
            + output_padding[axis]
        )
        out_spatial.append(size)
    out_spatial = tuple(out_spatial)

    out = np.zeros((batch, out_channels) + out_spatial, dtype=np.float64)
    for sample in range(batch):
        for group in range(groups):
            in_slice = slice(group * in_per_group, (group + 1) * in_per_group)
            out_slice = slice(group * out_per_group, (group + 1) * out_per_group)
            for local_in in range(in_per_group):
                channel_in = group * in_per_group + local_in
                for positions in itertools.product(
                    *[range(size) for size in x.shape[2:]]
                ):
                    scalar = x[(sample, channel_in) + positions]
                    for local_out in range(out_per_group):
                        channel_out = group * out_per_group + local_out
                        kernel = weight[(channel_in, local_out)]
                        for kernel_positions in itertools.product(
                            *[range(size) for size in weight.shape[2:]]
                        ):
                            target = tuple(
                                positions[axis] * stride[axis]
                                - padding[axis]
                                + kernel_positions[axis] * dilation[axis]
                                for axis in range(rank)
                            )
                            if all(
                                0 <= target[axis] < out_spatial[axis]
                                for axis in range(rank)
                            ):
                                out[(sample, channel_out) + target] += (
                                    scalar * kernel[kernel_positions]
                                )
    if bias is not None:
        out += np.asarray(bias).reshape((1, out_channels) + (1,) * rank)
    return out


def _numpy(tensor):
    return tensor.detach().numpy()


class TestConvForward(unittest.TestCase):
    def test_conv1d_plain(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((2, 3, 9))
        w = rng.standard_normal((4, 3, 3))
        b = rng.standard_normal(4)

        out = F.conv1d(tp.tensor(x), tp.tensor(w), tp.tensor(b))
        expected = _conv_ref(x, w, b)
        self.assertTrue(np.allclose(_numpy(out), expected, atol=1e-12))
        self.assertEqual(tuple(out.shape), expected.shape)

    def test_conv1d_stride_padding_dilation(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal((1, 2, 12))
        w = rng.standard_normal((3, 2, 3))
        b = rng.standard_normal(3)

        out = F.conv1d(
            tp.tensor(x), tp.tensor(w), tp.tensor(b),
            stride=2, padding=2, dilation=2,
        )
        expected = _conv_ref(x, w, b, stride=2, padding=2, dilation=2)
        self.assertTrue(np.allclose(_numpy(out), expected, atol=1e-12))

    def test_conv2d_plain(self):
        rng = np.random.default_rng(2)
        x = rng.standard_normal((2, 3, 6, 5))
        w = rng.standard_normal((4, 3, 3, 2))
        b = rng.standard_normal(4)

        out = F.conv2d(tp.tensor(x), tp.tensor(w), tp.tensor(b))
        expected = _conv_ref(x, w, b)
        self.assertTrue(np.allclose(_numpy(out), expected, atol=1e-12))
        self.assertEqual(tuple(out.shape), expected.shape)

    def test_conv2d_asymmetric_parameters(self):
        rng = np.random.default_rng(3)
        x = rng.standard_normal((2, 2, 9, 8))
        w = rng.standard_normal((3, 2, 3, 2))
        b = rng.standard_normal(3)

        out = F.conv2d(
            tp.tensor(x), tp.tensor(w), tp.tensor(b),
            stride=(2, 3), padding=(1, 2), dilation=(1, 2),
        )
        expected = _conv_ref(
            x, w, b, stride=(2, 3), padding=(1, 2), dilation=(1, 2)
        )
        self.assertTrue(np.allclose(_numpy(out), expected, atol=1e-12))

    def test_conv3d_plain(self):
        rng = np.random.default_rng(4)
        x = rng.standard_normal((1, 3, 5, 4, 6))
        w = rng.standard_normal((2, 3, 2, 3, 2))
        b = rng.standard_normal(2)

        out = F.conv3d(tp.tensor(x), tp.tensor(w), tp.tensor(b))
        expected = _conv_ref(x, w, b)
        self.assertTrue(np.allclose(_numpy(out), expected, atol=1e-12))
        self.assertEqual(tuple(out.shape), expected.shape)

    def test_conv3d_stride_padding_dilation(self):
        rng = np.random.default_rng(5)
        x = rng.standard_normal((1, 2, 7, 6, 5))
        w = rng.standard_normal((3, 2, 2, 2, 2))
        b = rng.standard_normal(3)

        out = F.conv3d(
            tp.tensor(x), tp.tensor(w), tp.tensor(b),
            stride=2, padding=1, dilation=(1, 2, 1),
        )
        expected = _conv_ref(
            x, w, b, stride=2, padding=1, dilation=(1, 2, 1)
        )
        self.assertTrue(np.allclose(_numpy(out), expected, atol=1e-12))

    def test_conv2d_without_bias(self):
        rng = np.random.default_rng(6)
        x = rng.standard_normal((2, 3, 5, 5))
        w = rng.standard_normal((4, 3, 3, 3))

        out = F.conv2d(tp.tensor(x), tp.tensor(w))
        expected = _conv_ref(x, w)
        self.assertTrue(np.allclose(_numpy(out), expected, atol=1e-12))
        self.assertEqual(out.dtype, tp.float64)

    def test_conv2d_float64_preserves_dtype(self):
        rng = np.random.default_rng(7)
        x = rng.standard_normal((1, 2, 5, 5))
        w = rng.standard_normal((3, 2, 3, 3))
        out = F.conv2d(
            tp.tensor(x, dtype=tp.float64),
            tp.tensor(w, dtype=tp.float64),
        )
        self.assertEqual(out.dtype, tp.float64)
        self.assertTrue(
            np.allclose(_numpy(out), _conv_ref(x, w), atol=1e-12)
        )

    def test_conv2d_groups_match_independent_groups(self):
        rng = np.random.default_rng(8)
        x = rng.standard_normal((2, 4, 5, 5))
        w = rng.standard_normal((6, 2, 3, 3))
        b = rng.standard_normal(6)

        out = F.conv2d(tp.tensor(x), tp.tensor(w), tp.tensor(b), groups=2)
        expected = _conv_ref(x, w, b, groups=2)
        self.assertTrue(np.allclose(_numpy(out), expected, atol=1e-12))

        # The two channel groups are independent.
        first = F.conv2d(
            tp.tensor(x[:, :2]), tp.tensor(w[:3]), tp.tensor(b[:3])
        )
        second = F.conv2d(
            tp.tensor(x[:, 2:]), tp.tensor(w[3:]), tp.tensor(b[3:])
        )
        self.assertTrue(
            np.allclose(_numpy(out)[:, :3], _numpy(first), atol=1e-12)
        )
        self.assertTrue(
            np.allclose(_numpy(out)[:, 3:], _numpy(second), atol=1e-12)
        )

    def test_depthwise_convolution(self):
        rng = np.random.default_rng(9)
        x = rng.standard_normal((2, 4, 6, 6))
        w = rng.standard_normal((4, 1, 3, 3))
        b = rng.standard_normal(4)

        out = F.conv2d(tp.tensor(x), tp.tensor(w), tp.tensor(b), groups=4)
        expected = _conv_ref(x, w, b, groups=4)
        self.assertTrue(np.allclose(_numpy(out), expected, atol=1e-12))

    def test_one_by_one_convolution_is_a_matrix_product(self):
        rng = np.random.default_rng(10)
        x = rng.standard_normal((2, 3, 4, 5))
        w = rng.standard_normal((6, 3, 1, 1))
        b = rng.standard_normal(6)

        out = F.conv2d(tp.tensor(x), tp.tensor(w), tp.tensor(b))
        flat = x.transpose(0, 2, 3, 1).reshape(-1, 3)
        expected = (flat @ w[:, :, 0, 0].T + b).reshape(2, 4, 5, 6)
        expected = expected.transpose(0, 3, 1, 2)
        self.assertTrue(np.allclose(_numpy(out), expected, atol=1e-12))

    def test_same_padding_keeps_the_spatial_size(self):
        for rank, shape, kernel in (
            (1, (1, 2, 7), 3),
            (2, (1, 2, 5, 6), (3, 3)),
            (3, (1, 2, 4, 5, 3), (3, 3, 3)),
        ):
            with self.subTest(rank=rank):
                conv = {1: F.conv1d, 2: F.conv2d, 3: F.conv3d}[rank]
                x = tp.randn(*shape)
                w = tp.randn((4, 2) + _tuple(kernel, rank))
                out = conv(x, w, padding="same")
                self.assertEqual(tuple(out.shape), (shape[0], 4) + shape[2:])

    def test_same_padding_with_odd_kernel_matches_a_symmetric_pad(self):
        rng = np.random.default_rng(11)
        x = rng.standard_normal((1, 2, 7, 6))
        w = rng.standard_normal((3, 2, 3, 3))
        b = rng.standard_normal(3)

        out = F.conv2d(
            tp.tensor(x), tp.tensor(w), tp.tensor(b), padding="same"
        )
        expected = _conv_ref(x, w, b, padding=1)
        self.assertTrue(np.allclose(_numpy(out), expected, atol=1e-12))

    def test_same_padding_with_even_kernel_pads_the_trailing_side(self):
        rng = np.random.default_rng(12)
        x = rng.standard_normal((1, 2, 6, 6))
        w = rng.standard_normal((3, 2, 2, 2))
        b = rng.standard_normal(3)

        out = F.conv2d(
            tp.tensor(x), tp.tensor(w), tp.tensor(b), padding="same"
        )
        # A leading pad of zero with one trailing cell is the layout used for
        # even kernels: pad the input on the right, then convolve plainly.
        expected = _conv_ref(
            np.pad(x, [(0, 0), (0, 0), (0, 1), (0, 1)]), w, b, padding=0
        )
        self.assertTrue(np.allclose(_numpy(out), expected, atol=1e-12))
        self.assertEqual(tuple(out.shape), (1, 3, 6, 6))

    def test_valid_padding_matches_no_padding(self):
        x = tp.randn(1, 2, 6, 7)
        w = tp.randn(3, 2, 3, 3)
        self.assertTrue(
            tp.allclose(
                F.conv2d(x, w, padding="valid"),
                F.conv2d(x, w, padding=0),
                atol=1e-7,
            )
        )

    def test_noncontiguous_weight(self):
        x = tp.randn(1, 2, 6, 6)
        padded = tp.randn(3, 2, 3, 6)
        weight = padded[:, :, :, ::2]
        self.assertFalse(weight.is_contiguous())
        self.assertTrue(
            tp.allclose(
                F.conv2d(x, weight),
                F.conv2d(x, weight.contiguous()),
                atol=1e-6,
            )
        )

    def test_conv_tbc_matches_conv1d(self):
        rng = np.random.default_rng(13)
        x = rng.standard_normal((7, 2, 3))
        w = rng.standard_normal((3, 3, 4))
        b = rng.standard_normal(4)

        out = F.conv_tbc(tp.tensor(x), tp.tensor(w), tp.tensor(b), pad=1)
        # The helper convolves along time and keeps the (T, B, C) layout.
        expected = _conv_ref(
            x.transpose(1, 2, 0), w.transpose(2, 1, 0), b, padding=1
        )
        expected = expected.transpose(2, 0, 1)
        self.assertTrue(np.allclose(_numpy(out), expected, atol=1e-12))
        self.assertEqual(tuple(out.shape), (7, 2, 4))

    def test_unfold_extracts_the_same_patches(self):
        rng = np.random.default_rng(14)
        x = rng.standard_normal((1, 2, 5, 5))

        blocks = _numpy(F.unfold(tp.tensor(x), 3))
        self.assertEqual(blocks.shape, (1, 2 * 3 * 3, 3 * 3))
        expected = []
        for row in range(3):
            for column in range(3):
                patch = x[:, :, row:row + 3, column:column + 3]
                expected.append(patch.reshape(1, -1))
        expected = np.stack(expected, axis=-1)
        self.assertTrue(np.allclose(blocks, expected, atol=1e-12))

    def test_unfold_and_fold_round_trip_a_single_cell_kernel(self):
        x = tp.randn(1, 3, 4, 5)
        blocks = F.unfold(x, 1)
        self.assertEqual(tuple(blocks.shape), (1, 3, 20))
        self.assertTrue(tp.allclose(F.fold(blocks, (4, 5), 1), x, atol=1e-6))


class TestConvTranspose(unittest.TestCase):
    def test_conv_transpose1d_plain(self):
        rng = np.random.default_rng(20)
        x = rng.standard_normal((2, 3, 5))
        w = rng.standard_normal((3, 4, 3))
        b = rng.standard_normal(4)

        out = F.conv_transpose1d(
            tp.tensor(x), tp.tensor(w), tp.tensor(b)
        )
        expected = _conv_transpose_ref(x, w, b)
        self.assertTrue(np.allclose(_numpy(out), expected, atol=1e-12))
        self.assertEqual(tuple(out.shape), expected.shape)

    def test_conv_transpose2d_plain(self):
        rng = np.random.default_rng(21)
        x = rng.standard_normal((2, 3, 4, 5))
        w = rng.standard_normal((3, 4, 2, 3))
        b = rng.standard_normal(4)

        out = F.conv_transpose2d(
            tp.tensor(x), tp.tensor(w), tp.tensor(b)
        )
        expected = _conv_transpose_ref(x, w, b)
        self.assertTrue(np.allclose(_numpy(out), expected, atol=1e-12))
        self.assertEqual(tuple(out.shape), expected.shape)

    def test_conv_transpose3d_plain(self):
        rng = np.random.default_rng(22)
        x = rng.standard_normal((1, 2, 3, 4, 3))
        w = rng.standard_normal((2, 3, 2, 2, 2))
        b = rng.standard_normal(3)

        out = F.conv_transpose3d(
            tp.tensor(x), tp.tensor(w), tp.tensor(b)
        )
        expected = _conv_transpose_ref(x, w, b)
        self.assertTrue(np.allclose(_numpy(out), expected, atol=1e-12))
        self.assertEqual(tuple(out.shape), expected.shape)

    def test_conv_transpose2d_stride_padding_output_padding(self):
        rng = np.random.default_rng(23)
        x = rng.standard_normal((1, 2, 5, 4))
        w = rng.standard_normal((2, 3, 3, 3))
        b = rng.standard_normal(3)

        out = F.conv_transpose2d(
            tp.tensor(x), tp.tensor(w), tp.tensor(b),
            stride=2, padding=1, output_padding=1, dilation=2,
        )
        expected = _conv_transpose_ref(
            x, w, b, stride=2, padding=1, output_padding=1, dilation=2
        )
        self.assertTrue(np.allclose(_numpy(out), expected, atol=1e-12))
        self.assertEqual(tuple(out.shape), expected.shape)

    def test_conv_transpose2d_groups(self):
        rng = np.random.default_rng(24)
        x = rng.standard_normal((1, 4, 4, 4))
        w = rng.standard_normal((4, 3, 3, 3))
        b = rng.standard_normal(6)

        out = F.conv_transpose2d(
            tp.tensor(x), tp.tensor(w), tp.tensor(b), groups=2
        )
        expected = _conv_transpose_ref(x, w, b, groups=2)
        self.assertTrue(np.allclose(_numpy(out), expected, atol=1e-12))

    def test_conv_transpose2d_output_size_matches_the_formula(self):
        for stride, padding, output_padding, kernel, size in (
            (1, 0, 0, 3, 6),
            (2, 0, 0, 3, 11),
            (2, 1, 1, 3, 12),
            (3, 2, 2, 4, 15),
        ):
            with self.subTest(stride=stride, padding=padding):
                module = nn.ConvTranspose2d(
                    2, 3, kernel,
                    stride=stride, padding=padding,
                    output_padding=output_padding,
                )
                out = module(tp.randn(1, 2, 5, 5))
                expected = (
                    (5 - 1) * stride - 2 * padding + kernel + output_padding
                )
                self.assertEqual(tuple(out.shape), (1, 3, expected, expected))

    def test_conv_transpose_module_accepts_an_output_size(self):
        module = nn.ConvTranspose2d(2, 3, 3, stride=2)
        out = module(tp.randn(1, 2, 5, 5), output_size=(11, 11))
        self.assertEqual(tuple(out.shape), (1, 3, 11, 11))

    def test_conv_transpose_module_rejects_an_impossible_output_size(self):
        module = nn.ConvTranspose2d(2, 3, 3, stride=2)
        with self.assertRaisesRegex(ValueError, "valid sizes range"):
            module(tp.randn(1, 2, 5, 5), output_size=(3, 3))

    def test_conv_transpose2d_without_bias(self):
        rng = np.random.default_rng(25)
        x = rng.standard_normal((1, 2, 4, 4))
        w = rng.standard_normal((2, 3, 2, 2))

        out = F.conv_transpose2d(tp.tensor(x), tp.tensor(w))
        expected = _conv_transpose_ref(x, w)
        self.assertTrue(np.allclose(_numpy(out), expected, atol=1e-12))


class TestConvGradients(unittest.TestCase):
    @staticmethod
    def _numeric_grad(function, arrays, eps=1e-6):
        grads = []
        for chosen, array in enumerate(arrays):
            grad = np.zeros_like(array)
            iterator = np.nditer(array, flags=["multi_index"])
            for _ in iterator:
                index = iterator.multi_index
                plus = [item.copy() for item in arrays]
                minus = [item.copy() for item in arrays]
                plus[chosen][index] += eps
                minus[chosen][index] -= eps
                grad[index] = (function(*plus) - function(*minus)) / (2 * eps)
            grads.append(grad)
        return grads

    def test_conv2d_gradients_match_central_differences(self):
        rng = np.random.default_rng(30)
        x = rng.standard_normal((1, 2, 4, 4))
        w = rng.standard_normal((2, 2, 2, 2))
        b = rng.standard_normal(2)
        upstream = rng.standard_normal(
            _conv_ref(x, w, b, stride=2, padding=1).shape
        )

        def loss(xx, ww, bb):
            return np.sum(
                _conv_ref(xx, ww, bb, stride=2, padding=1) * upstream
            )

        x_t = tp.tensor(x, requires_grad=True)
        w_t = tp.tensor(w, requires_grad=True)
        b_t = tp.tensor(b, requires_grad=True)
        out = F.conv2d(x_t, w_t, b_t, stride=2, padding=1)
        (out * tp.tensor(upstream)).sum().backward()

        expected_x, expected_w, expected_b = self._numeric_grad(
            loss, [x, w, b]
        )
        self.assertTrue(
            np.allclose(_numpy(x_t.grad), expected_x, atol=1e-6)
        )
        self.assertTrue(
            np.allclose(_numpy(w_t.grad), expected_w, atol=1e-6)
        )
        self.assertTrue(
            np.allclose(_numpy(b_t.grad), expected_b, atol=1e-6)
        )

    def test_conv2d_grouped_weight_gradient(self):
        rng = np.random.default_rng(31)
        x = rng.standard_normal((1, 4, 4, 4))
        w = rng.standard_normal((4, 2, 2, 2))
        upstream = rng.standard_normal((1, 4, 3, 3))

        def loss(xx, ww):
            return np.sum(_conv_ref(xx, ww, groups=2) * upstream)

        w_t = tp.tensor(w, requires_grad=True)
        out = F.conv2d(tp.tensor(x), w_t, groups=2)
        (out * tp.tensor(upstream)).sum().backward()

        _, expected_w = self._numeric_grad(loss, [x, w])
        self.assertTrue(
            np.allclose(_numpy(w_t.grad), expected_w, atol=1e-6)
        )

    def test_conv_transpose2d_input_gradient(self):
        rng = np.random.default_rng(32)
        x = rng.standard_normal((1, 2, 3, 3))
        w = rng.standard_normal((2, 3, 2, 2))
        upstream = rng.standard_normal(
            _conv_transpose_ref(x, w, stride=2).shape
        )

        def loss(xx):
            return np.sum(_conv_transpose_ref(xx, w, stride=2) * upstream)

        x_t = tp.tensor(x, requires_grad=True)
        out = F.conv_transpose2d(x_t, tp.tensor(w), stride=2)
        (out * tp.tensor(upstream)).sum().backward()

        (expected_x,) = self._numeric_grad(loss, [x])
        self.assertTrue(
            np.allclose(_numpy(x_t.grad), expected_x, atol=1e-6)
        )


class TestConvValidation(unittest.TestCase):
    def test_input_channels_must_match_the_weight(self):
        with self.assertRaisesRegex(RuntimeError, "to have 4 channels"):
            F.conv2d(tp.randn(1, 3, 5, 5), tp.randn(2, 4, 3, 3))

    def test_input_channels_must_be_divisible_by_groups(self):
        with self.assertRaisesRegex(RuntimeError, "groups=2"):
            F.conv2d(tp.randn(1, 3, 5, 5), tp.randn(2, 3, 3, 3), groups=2)

    def test_output_channels_must_be_divisible_by_groups(self):
        with self.assertRaisesRegex(RuntimeError, "divisible by 2"):
            F.conv2d(tp.randn(1, 4, 5, 5), tp.randn(3, 2, 3, 3), groups=2)

    def test_bias_length_must_match_output_channels(self):
        with self.assertRaisesRegex(RuntimeError, "expected bias"):
            F.conv2d(
                tp.randn(1, 3, 5, 5), tp.randn(2, 3, 3, 3), tp.randn(3)
            )

    def test_kernel_may_not_be_larger_than_the_padded_input(self):
        with self.assertRaisesRegex(RuntimeError, "Kernel size can't be greater"):
            F.conv2d(tp.randn(1, 3, 2, 2), tp.randn(2, 3, 3, 3))

    def test_input_rank_is_checked(self):
        with self.assertRaisesRegex(RuntimeError, "Expected 3D input"):
            F.conv1d(tp.randn(1, 3, 5, 5), tp.randn(2, 3, 3))

    def test_stride_must_be_positive(self):
        with self.assertRaisesRegex(RuntimeError, "non-positive stride"):
            F.conv2d(tp.randn(1, 3, 5, 5), tp.randn(2, 3, 3, 3), stride=0)

    def test_padding_must_not_be_negative(self):
        with self.assertRaisesRegex(RuntimeError, "negative padding"):
            F.conv2d(tp.randn(1, 3, 5, 5), tp.randn(2, 3, 3, 3), padding=-1)

    def test_same_padding_requires_unit_stride(self):
        with self.assertRaisesRegex(ValueError, "not supported for strided"):
            F.conv2d(
                tp.randn(1, 3, 6, 6), tp.randn(2, 3, 3, 3),
                stride=2, padding="same",
            )

    def test_padding_word_is_validated(self):
        with self.assertRaisesRegex(ValueError, "invalid padding string"):
            F.conv2d(
                tp.randn(1, 3, 6, 6), tp.randn(2, 3, 3, 3), padding="bogus"
            )

    def test_module_checks_the_input_channels(self):
        with self.assertRaisesRegex(RuntimeError, "to have 3 channels"):
            nn.Conv2d(3, 2, 3)(tp.randn(1, 4, 5, 5))

    def test_module_constructor_checks_groups(self):
        with self.assertRaisesRegex(ValueError, "divisible by groups"):
            nn.Conv2d(3, 4, 3, groups=2)

    def test_unfold_requires_three_or_four_dimensions(self):
        with self.assertRaisesRegex(ValueError, "expected 3D"):
            F.unfold(tp.randn(2, 5), 3)

    def test_fold_requires_two_or_three_dimensions(self):
        with self.assertRaisesRegex(ValueError, "expected 2D"):
            F.fold(tp.randn(1, 2, 4, 4), (3, 3), 2)

    def test_conv_tbc_checks_the_weight_rank(self):
        with self.assertRaisesRegex(ValueError, "must have 3 dims"):
            F.conv_tbc(tp.randn(4, 2, 3), tp.randn(3, 3))

    def test_conv_tbc_checks_the_channel_count(self):
        with self.assertRaisesRegex(ValueError, "input channels"):
            F.conv_tbc(tp.randn(4, 2, 3), tp.randn(3, 4, 5))


if __name__ == "__main__":
    unittest.main()
