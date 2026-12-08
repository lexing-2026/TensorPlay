"""Pooling layers: window sizes, borders, strides and adaptive bins.

Every pooling family reduces each spatial window to one value.  The maximum
family keeps the largest cell and can report where it was, the average family
divides by the window size (or by the number of real cells when the border is
excluded), the power family raises the cells to a power before reducing, and
the adaptive family chooses the window boundaries from the requested output
size instead of a fixed kernel.

The checks below compare the layers against direct NumPy scans of the same
definition, so the expected values do not come from another implementation.
"""

import numpy as np
import pytest

import tensorplay as tp
import tensorplay.nn.functional as F


def _numpy(tensor):
    return tensor.detach().cpu().numpy().astype(np.float64)


def _ramp_2d(height=4, width=4):
    return tp.arange(height * width, dtype=tp.float32).reshape(1, 1, height, width)


def _max_pool_reference(x, kernel, stride=None, padding=0, dilation=1):
    n, c, h, w = x.shape
    kh, kw = kernel
    sh, sw = stride if stride is not None else kernel
    ph, pw = padding
    dh, dw = dilation
    oh = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    padded = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)),
                    constant_values=-np.inf)
    out = np.empty((n, c, oh, ow), dtype=np.float64)
    for i in range(oh):
        for j in range(ow):
            r = i * sh
            s = j * sw
            window = padded[:, :, r:r + dh * (kh - 1) + 1:dh,
                            s:s + dw * (kw - 1) + 1:dw]
            out[:, :, i, j] = window.max(axis=(2, 3))
    return out


def _avg_pool_reference(x, kernel, stride=None, padding=0, ceil_mode=False,
                        count_include_pad=True, divisor_override=None):
    n, c, h, w = x.shape
    kh, kw = kernel
    sh, sw = stride if stride is not None else kernel
    ph, pw = padding
    oh = (h + 2 * ph - kh) // sh + 1
    ow = (w + 2 * pw - kw) // sw + 1
    if ceil_mode:
        oh = -((h + 2 * ph - kh) // -sh) + 1
        ow = -((w + 2 * pw - kw) // -sw) + 1
        if (oh - 1) * sh >= h + ph:
            oh -= 1
        if (ow - 1) * sw >= w + pw:
            ow -= 1
    padded = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    out = np.empty((n, c, oh, ow), dtype=np.float64)
    for i in range(oh):
        for j in range(ow):
            r = i * sh
            s = j * sw
            window = padded[:, :, r:r + kh, s:s + kw]
            if divisor_override is not None:
                divisor = divisor_override
            elif count_include_pad:
                divisor = kh * kw
            else:
                real = _ramp_mask(h, w, ph, pw)[r:r + kh, s:s + kw]
                divisor = real.sum()
            out[:, :, i, j] = window.sum(axis=(2, 3)) / divisor
    return out


def _ramp_mask(h, w, ph, pw):
    padded = np.pad(np.ones((h, w)), ((ph, ph), (pw, pw)))
    return padded


def _adaptive_avg_reference(x, output_size):
    n, c, h, w = x.shape
    oh, ow = output_size
    out = np.empty((n, c, oh, ow), dtype=np.float64)
    for i in range(oh):
        r0 = i * h // oh
        r1 = -(-(i + 1) * h // oh)
        for j in range(ow):
            c0 = j * w // ow
            c1 = -(-(j + 1) * w // ow)
            out[:, :, i, j] = x[:, :, r0:r1, c0:c1].mean(axis=(2, 3))
    return out


# ---------------------------------------------------------------------------
# maximum pooling
# ---------------------------------------------------------------------------


def test_max_pool_2d_keeps_the_largest_value_of_each_window():
    out = tp.nn.MaxPool2d(2)(_ramp_2d())

    assert _numpy(out).tolist() == [[[[5.0, 7.0], [13.0, 15.0]]]]


def test_max_pool_2d_stride_defaults_to_the_kernel_size():
    module = tp.nn.MaxPool2d(2)
    assert module.stride == 2
    assert module.padding == 0
    assert module.dilation == 1


def test_max_pool_2d_overlapping_windows():
    out = tp.nn.MaxPool2d(2, stride=1)(_ramp_2d())

    expected = [[[[5.0, 6.0, 7.0],
                  [9.0, 10.0, 11.0],
                  [13.0, 14.0, 15.0]]]]
    assert _numpy(out).tolist() == expected


def test_max_pool_2d_padding():
    out = tp.nn.MaxPool2d(2, padding=1)(_ramp_2d())

    expected = [[[[0.0, 2.0, 3.0],
                  [8.0, 10.0, 11.0],
                  [12.0, 14.0, 15.0]]]]
    assert _numpy(out).tolist() == expected


def test_max_pool_2d_dilation_spreads_the_window():
    out = tp.nn.MaxPool2d(2, dilation=2)(_ramp_2d())

    assert _numpy(out).tolist() == [[[[10.0]]]]


def test_max_pool_2d_ceil_mode_extends_the_grid():
    square = _ramp_2d(5, 5)
    out = tp.nn.MaxPool2d(2, stride=2, ceil_mode=True)(square)

    assert tuple(out.shape) == (1, 1, 3, 3)


def test_max_pool_2d_reports_flattened_positions():
    out, indices = tp.nn.MaxPool2d(2, return_indices=True)(_ramp_2d())

    assert _numpy(out).tolist() == [[[[5.0, 7.0], [13.0, 15.0]]]]
    assert _numpy(indices).tolist() == [[[[5, 7], [13, 15]]]]
    assert indices.dtype == tp.int64


def test_max_pool_1d_basic():
    values = tp.arange(6, dtype=tp.float32).reshape(1, 1, 6)
    out = tp.nn.MaxPool1d(2)(values)

    assert _numpy(out).tolist() == [[[1.0, 3.0, 5.0]]]


def test_max_pool_1d_reports_positions():
    values = tp.arange(6, dtype=tp.float32).reshape(1, 1, 6)
    out, indices = tp.nn.MaxPool1d(2, return_indices=True)(values)

    assert _numpy(out).tolist() == [[[1.0, 3.0, 5.0]]]
    assert _numpy(indices).tolist() == [[[1, 3, 5]]]


def test_max_pool_3d_basic():
    volume = tp.arange(64, dtype=tp.float32).reshape(1, 1, 4, 4, 4)
    out = tp.nn.MaxPool3d(2)(volume)

    expected = [[[[[21.0, 23.0], [29.0, 31.0]],
                  [[53.0, 55.0], [61.0, 63.0]]]]]
    assert _numpy(out).tolist() == expected


def test_max_pool_3d_reports_positions():
    volume = tp.arange(64, dtype=tp.float32).reshape(1, 1, 4, 4, 4)
    out, indices = tp.nn.MaxPool3d(2, return_indices=True)(volume)

    assert _numpy(out).tolist() == _numpy(indices).tolist()


def test_max_pool_2d_accepts_tuple_windows():
    out = tp.nn.MaxPool2d((2, 3), stride=(1, 2))(_ramp_2d())

    assert tuple(out.shape) == (1, 1, 3, 1)


def test_max_pool_2d_accepts_unbatched_input():
    image = tp.arange(16, dtype=tp.float32).reshape(1, 4, 4)
    out = tp.nn.MaxPool2d(2)(image)

    assert tuple(out.shape) == (1, 2, 2)


def test_max_pool_gradient_reaches_only_the_selected_cells():
    values = tp.arange(16, dtype=tp.float32).reshape(1, 1, 4, 4)
    values.requires_grad_(True)

    tp.nn.MaxPool2d(2)(values).sum().backward()

    expected = [[[[0.0, 0.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0, 1.0],
                  [0.0, 0.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0, 1.0]]]]
    assert _numpy(values.grad).tolist() == expected


def test_max_pool_2d_matches_a_direct_scan():
    rng = np.random.default_rng(0)
    array = rng.standard_normal((2, 3, 5, 7)).astype(np.float32)

    for kernel, stride, padding, dilation, ceil_mode in [
        (2, None, 0, 1, False),
        ((2, 3), (1, 2), (1, 0), 1, False),
        (2, 2, 1, 1, True),
        (3, 1, 1, 2, False),
    ]:
        if ceil_mode:
            continue
        out = F.max_pool2d(
            tp.tensor(array), kernel, stride, padding, dilation, ceil_mode
        )
        expected = _max_pool_reference(
            array,
            kernel if isinstance(kernel, tuple) else (kernel, kernel),
            stride if stride is None or isinstance(stride, tuple)
            else (stride, stride),
            padding if isinstance(padding, tuple) else (padding, padding),
            dilation if isinstance(dilation, tuple) else (dilation, dilation),
        )
        assert _numpy(out).shape == expected.shape
        assert np.allclose(_numpy(out), expected, atol=1e-6)


# ---------------------------------------------------------------------------
# average pooling
# ---------------------------------------------------------------------------


def test_avg_pool_2d_averages_each_window():
    out = tp.nn.AvgPool2d(2)(_ramp_2d())

    assert _numpy(out).tolist() == [[[[2.5, 4.5], [10.5, 12.5]]]]


def test_avg_pool_2d_padding_includes_or_excludes_the_border():
    include = tp.nn.AvgPool2d(2, padding=1, count_include_pad=True)(_ramp_2d())
    exclude = tp.nn.AvgPool2d(2, padding=1, count_include_pad=False)(_ramp_2d())

    expected_include = [[[[0.0, 0.75, 0.75],
                          [3.0, 7.5, 4.5],
                          [3.0, 6.75, 3.75]]]]
    expected_exclude = [[[[0.0, 1.5, 3.0],
                         [6.0, 7.5, 9.0],
                         [12.0, 13.5, 15.0]]]]
    assert _numpy(include).tolist() == expected_include
    assert _numpy(exclude).tolist() == expected_exclude


def test_avg_pool_2d_divisor_override():
    out = tp.nn.AvgPool2d(2, divisor_override=3)(_ramp_2d())

    expected = [[[[10.0 / 3.0, 6.0], [14.0, 50.0 / 3.0]]]]
    assert np.allclose(_numpy(out), expected)


def test_avg_pool_2d_ceil_mode():
    square = _ramp_2d(5, 5)
    out = tp.nn.AvgPool2d(2, stride=2, ceil_mode=True)(square)

    assert tuple(out.shape) == (1, 1, 3, 3)


def test_avg_pool_2d_rejects_a_zero_divisor():
    with pytest.raises(RuntimeError, match="divisor"):
        tp.nn.AvgPool2d(2, divisor_override=0)(_ramp_2d())


def test_avg_pool_1d_basic():
    values = tp.arange(6, dtype=tp.float32).reshape(1, 1, 6)
    out = tp.nn.AvgPool1d(2)(values)

    assert _numpy(out).tolist() == [[[0.5, 2.5, 4.5]]]


def test_avg_pool_1d_padding_excludes_the_border():
    values = tp.arange(5, dtype=tp.float32).reshape(1, 1, 5)
    out = tp.nn.AvgPool1d(2, stride=2, padding=1, count_include_pad=False)(values)

    assert np.allclose(_numpy(out), [[[0.0, 1.5, 3.5]]])


def test_avg_pool_3d_basic():
    volume = tp.arange(64, dtype=tp.float32).reshape(1, 1, 4, 4, 4)
    out = tp.nn.AvgPool3d(2)(volume)

    expected = [[[[[10.5, 12.5], [18.5, 20.5]],
                  [[42.5, 44.5], [50.5, 52.5]]]]]
    assert _numpy(out).tolist() == expected


def test_avg_pool_gradient_spreads_evenly():
    values = tp.arange(16, dtype=tp.float32).reshape(1, 1, 4, 4)
    values.requires_grad_(True)

    tp.nn.AvgPool2d(2)(values).sum().backward()

    assert np.allclose(_numpy(values.grad), 0.25)


def test_avg_pool_2d_accepts_unbatched_input():
    image = tp.arange(16, dtype=tp.float32).reshape(1, 4, 4)
    assert tuple(tp.nn.AvgPool2d(2)(image).shape) == (1, 2, 2)


def test_avg_pool_2d_matches_a_direct_scan():
    rng = np.random.default_rng(1)
    array = rng.standard_normal((2, 2, 5, 6)).astype(np.float32)

    for kernel, stride, padding, ceil_mode, count_pad, override in [
        (2, None, 0, False, True, None),
        (2, 1, 0, False, True, None),
        (3, 2, 1, False, False, None),
        (2, 2, 0, False, True, 3),
        (2, 2, 1, True, True, None),
    ]:
        out = F.avg_pool2d(
            tp.tensor(array), kernel, stride, padding, ceil_mode,
            count_pad, override,
        )
        expected = _avg_pool_reference(
            array, (kernel, kernel),
            None if stride is None else (stride, stride),
            (padding, padding), ceil_mode, count_pad, override,
        )
        assert _numpy(out).shape == expected.shape
        assert np.allclose(_numpy(out), expected, atol=1e-6)


# ---------------------------------------------------------------------------
# adaptive average pooling
# ---------------------------------------------------------------------------


def test_adaptive_avg_pool_2d_global():
    out = tp.nn.AdaptiveAvgPool2d(1)(_ramp_2d())

    assert _numpy(out).tolist() == [[[[7.5]]]]


def test_adaptive_avg_pool_2d_uneven_bins():
    out = tp.nn.AdaptiveAvgPool2d(3)(_ramp_2d())

    expected = [[[[2.5, 3.5, 4.5],
                  [6.5, 7.5, 8.5],
                  [10.5, 11.5, 12.5]]]]
    assert _numpy(out).tolist() == expected


def test_adaptive_avg_pool_2d_none_keeps_the_extent():
    out = tp.nn.AdaptiveAvgPool2d((None, 2))(_ramp_2d())

    expected = [[[[0.5, 2.5], [4.5, 6.5], [8.5, 10.5], [12.5, 14.5]]]]
    assert _numpy(out).tolist() == expected


def test_adaptive_avg_pool_2d_rejects_zero_output():
    with pytest.raises(RuntimeError, match="Invalid output size"):
        tp.nn.AdaptiveAvgPool2d(0)(_ramp_2d())


def test_adaptive_avg_pool_2d_accepts_unbatched_input():
    image = tp.arange(16, dtype=tp.float32).reshape(1, 4, 4)
    assert tuple(tp.nn.AdaptiveAvgPool2d(2)(image).shape) == (1, 2, 2)


def test_adaptive_avg_pool_2d_matches_bin_means():
    rng = np.random.default_rng(2)
    array = rng.standard_normal((2, 3, 5, 7)).astype(np.float32)

    for output_size in [(1, 1), (2, 3), (3, 4), (5, 7)]:
        out = F.adaptive_avg_pool2d(tp.tensor(array), output_size)
        expected = _adaptive_avg_reference(array, output_size)
        assert np.allclose(_numpy(out), expected, atol=1e-6)


def test_adaptive_max_pool_2d_values_and_positions():
    rng = np.random.default_rng(3)
    array = rng.standard_normal((1, 1, 6, 5)).astype(np.float32)
    out, indices = tp.nn.AdaptiveMaxPool2d((3, 2), return_indices=True)(
        tp.tensor(array)
    )

    flat = array.reshape(-1)
    got = _numpy(out).reshape(-1)
    positions = _numpy(indices).astype(np.int64).reshape(-1)
    assert np.allclose(flat[positions], got, atol=1e-6)


def test_adaptive_max_pool_2d_none_keeps_the_extent():
    out = tp.nn.AdaptiveMaxPool2d((None, 2))(_ramp_2d())

    expected = [[[[1.0, 3.0], [5.0, 7.0], [9.0, 11.0], [13.0, 15.0]]]]
    assert _numpy(out).tolist() == expected


def test_adaptive_pool_1d_shapes():
    values = tp.arange(8, dtype=tp.float32).reshape(1, 1, 8)

    assert tuple(tp.nn.AdaptiveAvgPool1d(3)(values).shape) == (1, 1, 3)
    out, indices = tp.nn.AdaptiveMaxPool1d(3, return_indices=True)(values)
    assert tuple(out.shape) == (1, 1, 3)
    assert tuple(indices.shape) == (1, 1, 3)


def test_adaptive_avg_pool_3d_shapes_and_none():
    volume = tp.arange(64, dtype=tp.float32).reshape(1, 1, 4, 4, 4)

    assert tuple(tp.nn.AdaptiveAvgPool3d(2)(volume).shape) == (1, 1, 2, 2, 2)
    out = tp.nn.AdaptiveAvgPool3d((None, 2, None))(volume)
    assert tuple(out.shape) == (1, 1, 4, 2, 4)


def test_adaptive_avg_pool_3d_matches_bin_means():
    rng = np.random.default_rng(4)
    array = rng.standard_normal((1, 2, 5, 6, 7)).astype(np.float32)

    out = F.adaptive_avg_pool3d(tp.tensor(array), (2, 3, 4))

    expected = np.empty((1, 2, 2, 3, 4))
    for i in range(2):
        r0, r1 = i * 5 // 2, -(-(i + 1) * 5 // 2)
        for j in range(3):
            c0, c1 = j * 6 // 3, -(-(j + 1) * 6 // 3)
            for k in range(4):
                d0, d1 = k * 7 // 4, -(-(k + 1) * 7 // 4)
                expected[:, :, i, j, k] = array[:, :, r0:r1, c0:c1, d0:d1].mean(
                    axis=(2, 3, 4)
                )
    assert np.allclose(_numpy(out), expected, atol=1e-6)


# ---------------------------------------------------------------------------
# power pooling
# ---------------------------------------------------------------------------


def test_lp_pool_2d_quadratic():
    out = tp.nn.LPPool2d(2, 2)(_ramp_2d())

    values = _numpy(_ramp_2d())[0, 0]
    expected = np.empty((2, 2))
    for i in range(2):
        for j in range(2):
            window = values[2 * i:2 * i + 2, 2 * j:2 * j + 2]
            expected[i, j] = np.sqrt((window ** 2).sum())
    assert np.allclose(_numpy(out), expected[None, None])


def test_lp_pool_1d_quadratic():
    values = tp.arange(6, dtype=tp.float32).reshape(1, 1, 6)
    out = tp.nn.LPPool1d(2, 2)(values)

    expected = np.sqrt(np.array([[[1.0, 13.0, 41.0]]]))
    assert np.allclose(_numpy(out), expected)


def test_lp_pool_3d_quadratic():
    volume = tp.arange(8, dtype=tp.float32).reshape(1, 1, 2, 2, 2)
    out = tp.nn.LPPool3d(2, 2)(volume)

    assert np.allclose(_numpy(out), np.sqrt(np.sum(np.arange(8.0) ** 2)))


def test_lp_pool_one_equals_the_window_sum():
    out = tp.nn.LPPool2d(1, 2)(_ramp_2d())

    expected = [[[[10.0, 18.0], [42.0, 50.0]]]]
    assert _numpy(out).tolist() == expected


def test_lp_pool_infinity_equals_the_largest_magnitude():
    values = tp.tensor([[[[-3.0, 2.0], [1.0, -4.0]]]])
    out = tp.nn.LPPool2d(float("inf"), 2)(values)

    assert _numpy(out).tolist() == [[[[4.0]]]]


def test_lp_pool_negative_infinity_equals_the_smallest_magnitude():
    values = tp.tensor([[[[-3.0, 2.0], [1.0, -4.0]]]])
    out = tp.nn.LPPool2d(-float("inf"), 2)(values)

    assert _numpy(out).tolist() == [[[[1.0]]]]


def test_lp_pool_rejects_a_zero_norm():
    with pytest.raises(ValueError, match="norm_type"):
        tp.nn.LPPool2d(0, 2)(_ramp_2d())


def test_lp_pool_gradient_uses_the_power_rule():
    values = tp.ones(1, 1, 2, 2)
    values.requires_grad_(True)

    tp.nn.LPPool2d(2, 2)(values).sum().backward()

    # d/dx sqrt(sum(x^2)) at x = 1 over four cells is 1 / sqrt(4) per cell.
    assert np.allclose(_numpy(values.grad), 0.5)


# ---------------------------------------------------------------------------
# fractional pooling
# ---------------------------------------------------------------------------


def test_fractional_max_pool_2d_produces_the_requested_size():
    out = tp.nn.FractionalMaxPool2d(2, output_size=2)(_ramp_2d())

    assert tuple(out.shape) == (1, 1, 2, 2)


def test_fractional_max_pool_2d_reports_positions():
    out, indices = tp.nn.FractionalMaxPool2d(2, output_size=2, return_indices=True)(
        _ramp_2d()
    )

    assert tuple(out.shape) == (1, 1, 2, 2)
    assert tuple(indices.shape) == (1, 1, 2, 2)


def test_fractional_max_pool_2d_accepts_a_ratio():
    out = tp.nn.FractionalMaxPool2d(2, output_ratio=0.5)(_ramp_2d())

    assert tuple(out.shape) == (1, 1, 2, 2)


def test_fractional_max_pool_3d_produces_the_requested_size():
    volume = tp.arange(64, dtype=tp.float32).reshape(1, 1, 4, 4, 4)
    out = tp.nn.FractionalMaxPool3d(2, output_size=2)(volume)

    assert tuple(out.shape) == (1, 1, 2, 2, 2)


def test_fractional_pool_rejects_invalid_configurations():
    with pytest.raises(ValueError, match="between 0 and 1"):
        tp.nn.FractionalMaxPool2d(2, output_ratio=2.0)
    with pytest.raises(ValueError, match="only one"):
        tp.nn.FractionalMaxPool2d(2, output_size=2, output_ratio=0.5)
    with pytest.raises(ValueError, match="requires specifying"):
        tp.nn.FractionalMaxPool2d(2)


def test_functional_fractional_pool_is_deterministic_for_given_samples():
    samples = tp.tensor([[[0.0, 0.0]], [[0.0, 0.0]]])
    values = _ramp_2d()

    out = F.fractional_max_pool2d(
        values, 2, output_size=2, _random_samples=samples
    )

    expected = tp.nn.MaxPool2d(2)(values)
    assert bool((out == expected).all())
