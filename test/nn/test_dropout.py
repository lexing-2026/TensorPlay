"""Element-wise and channel-wise dropout.

Dropout zeroes a random subset of its input during training and rescales the
surviving values by ``1 / (1 - p)`` so the expected value is unchanged.  The
channel-wise variants (``Dropout1d`` / ``Dropout2d`` / ``Dropout3d``) keep or
drop whole feature maps instead of individual elements, and the alpha variants
keep the self-normalizing statistics of a zero-mean, unit-variance input.

The tests below pin down the probability contract, the scaling, the expected
statistics, the channel granularity, the batch-dimension quirks of the channel
variants, and the in-place / eval-mode behaviour.
"""

import warnings

import pytest

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F


DROP_CLASSES = [
    (nn.Dropout, "Dropout"),
    (nn.Dropout1d, "Dropout1d"),
    (nn.Dropout2d, "Dropout2d"),
    (nn.Dropout3d, "Dropout3d"),
    (nn.AlphaDropout, "AlphaDropout"),
    (nn.FeatureAlphaDropout, "FeatureAlphaDropout"),
]


def _channel_values(output, batch, channels):
    """Return the set of values in each channel of a channel-wise result."""
    values = []
    for b in range(batch):
        for c in range(channels):
            values.append(sorted(output[b, c].flatten().tolist()))
    return values


# ---------------------------------------------------------------------------
# probability contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("module_cls", [cls for cls, _ in DROP_CLASSES])
@pytest.mark.parametrize("probability", [-0.1, 1.1], ids=["negative", "above_one"])
def test_out_of_range_probability_is_rejected(module_cls, probability):
    with pytest.raises(ValueError, match="between 0 and 1"):
        module_cls(probability)


@pytest.mark.parametrize("probability", [-0.1, 1.1], ids=["negative", "above_one"])
def test_functional_dropout_rejects_out_of_range_probability(probability):
    with pytest.raises(ValueError, match="between 0 and 1"):
        F.dropout(tp.ones(1), probability)


def test_functional_channel_dropout_rejects_out_of_range_probability():
    with pytest.raises(ValueError, match="between 0 and 1"):
        F.dropout2d(tp.ones(2, 2, 2, 2), 1.1)
    with pytest.raises(ValueError, match="between 0 and 1"):
        F.dropout3d(tp.ones(2, 2, 2, 2, 2), -0.1)


# ---------------------------------------------------------------------------
# identity paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module_cls,shape",
    [
        (nn.Dropout, (20, 20)),
        (nn.Dropout1d, (4, 3, 8)),
        (nn.Dropout2d, (4, 3, 8, 8)),
        (nn.Dropout3d, (4, 3, 4, 8, 8)),
        (nn.AlphaDropout, (20, 20)),
        (nn.FeatureAlphaDropout, (4, 3, 8, 8)),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_eval_mode_is_an_identity(module_cls, shape):
    module = module_cls(0.5).eval()
    inputs = tp.randn(*shape)

    assert bool((module(inputs) == inputs).all())


@pytest.mark.parametrize(
    "module_cls,shape",
    [
        (nn.Dropout, (20, 20)),
        (nn.Dropout1d, (4, 3, 8)),
        (nn.Dropout2d, (4, 3, 8, 8)),
        (nn.Dropout3d, (4, 3, 4, 8, 8)),
        (nn.AlphaDropout, (20, 20)),
        (nn.FeatureAlphaDropout, (4, 3, 8, 8)),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_zero_probability_is_an_identity(module_cls, shape):
    inputs = tp.randn(*shape)

    assert bool((module_cls(0.0)(inputs) == inputs).all())


@pytest.mark.parametrize(
    "module_cls,shape",
    [
        (nn.Dropout, (20, 20)),
        (nn.Dropout1d, (4, 3, 8)),
        (nn.Dropout2d, (4, 3, 8, 8)),
        (nn.Dropout3d, (4, 3, 4, 8, 8)),
        (nn.AlphaDropout, (20, 20)),
        (nn.FeatureAlphaDropout, (4, 3, 8, 8)),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_full_probability_zeroes_everything(module_cls, shape):
    output = module_cls(1.0)(tp.ones(*shape))

    assert bool((output == 0).all())


def test_full_probability_gives_a_zero_gradient():
    inputs = tp.ones(10, requires_grad=True)

    nn.Dropout(1.0)(inputs).sum().backward()

    assert inputs.grad.tolist() == [0.0] * 10


def test_eval_mode_wins_over_full_probability():
    inputs = tp.ones(10)

    assert bool((nn.Dropout(1.0).eval()(inputs) == inputs).all())


def test_dropout_accepts_an_empty_input():
    empty = tp.tensor([])

    output = F.dropout(empty)

    assert tuple(output.shape) == (0,)


# ---------------------------------------------------------------------------
# scaling and statistics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module_cls,shape",
    [
        (nn.Dropout, (1000,)),
        (nn.Dropout1d, (50, 4, 8)),
        (nn.Dropout2d, (50, 4, 8, 8)),
        (nn.Dropout3d, (50, 4, 4, 8, 8)),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_surviving_values_are_scaled_by_the_inverse_keep_probability(
    module_cls, shape
):
    output = module_cls(0.5)(tp.ones(*shape))

    # Every element is either dropped or scaled from 1.0 to 1 / (1 - p).
    assert bool(((output == 0) | (output == 2.0)).all())


def test_dropout_preserves_the_mean_in_expectation():
    inputs = tp.ones(20000)

    output = nn.Dropout(0.2)(inputs)

    assert abs(float(output.mean()) - 1.0) < 0.02


def test_dropout_gradient_has_the_scaled_mean():
    inputs = tp.ones(20000, requires_grad=True)

    nn.Dropout(0.2)(inputs).backward(tp.ones(20000))

    assert abs(float(inputs.grad.mean()) - 1.0) < 0.02


def test_dropout_output_and_gradient_are_contiguous():
    inputs = tp.ones(4, 8, 16, requires_grad=True)

    output = nn.Dropout(0.3)(inputs)
    output.backward(tp.ones(4, 8, 16))

    assert output.is_contiguous()
    assert inputs.grad.is_contiguous()


def test_dropout_preserves_the_dtype():
    for dtype in (tp.float32, tp.float64):
        inputs = tp.randn(20, 4, dtype=dtype)

        assert nn.Dropout(0.5)(inputs).dtype == dtype


def test_inplace_dropout_returns_the_same_tensor():
    inputs = tp.ones(100)

    output = nn.Dropout(0.5, inplace=True)(inputs)

    assert output is inputs


def test_functional_inplace_dropout_returns_the_same_tensor():
    inputs = tp.ones(100)

    assert F.dropout(inputs, 0.5, True, True) is inputs


# ---------------------------------------------------------------------------
# shape checks of the channel variants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape", [(2,), (1, 2, 2, 2)], ids=["1d", "4d"]
)
def test_dropout1d_rejects_inputs_without_one_spatial_dimension(shape):
    with pytest.raises(RuntimeError, match="Expected 2D or 3D input"):
        nn.Dropout1d(0.5)(tp.rand(*shape))


def test_dropout1d_drops_whole_channels():
    output = nn.Dropout1d(0.5)(tp.ones(10, 4, 2))

    for values in _channel_values(output, 10, 4):
        assert values in ([0.0, 0.0], [2.0, 2.0])


def test_dropout1d_unbatched_matches_batched():
    inputs = tp.randn(50, 2)

    tp.manual_seed(7)
    unbatched = nn.Dropout1d(0.5)(inputs.clone())
    tp.manual_seed(7)
    batched = nn.Dropout1d(0.5)(inputs.clone().unsqueeze(0)).squeeze(0)

    assert bool((unbatched == batched).all())


def test_dropout1d_unbatched_drops_whole_channels():
    output = nn.Dropout1d(0.5)(tp.ones(4, 8))

    assert sorted(int(output[c].count_nonzero()) for c in range(4)) in (
        [0, 0, 0, 0],
        [0, 0, 0, 8],
        [0, 0, 8, 8],
        [0, 8, 8, 8],
        [8, 8, 8, 8],
    )


def test_dropout2d_drops_whole_channels():
    output = nn.Dropout2d(0.5)(tp.ones(10, 4, 2, 2))

    for values in _channel_values(output, 10, 4):
        assert values in ([0.0] * 4, [2.0] * 4)


def test_dropout2d_warns_on_a_5d_input():
    with pytest.warns(UserWarning, match="Received a 5-D input to dropout2d"):
        nn.Dropout2d(0.5)(tp.rand(1, 2, 2, 2, 2))


def test_dropout2d_warns_on_a_2d_input():
    with pytest.warns(UserWarning, match="Received a 2-D input to dropout2d"):
        nn.Dropout2d(0.5)(tp.rand(1, 2))


def test_dropout2d_warns_on_a_3d_input():
    with pytest.warns(UserWarning, match="channel-wise 1D dropout behavior"):
        nn.Dropout2d(0.5)(tp.rand(1, 2, 2))


def test_dropout2d_on_a_3d_input_matches_dropout1d():
    inputs = tp.ones(4, 8, 3)

    tp.manual_seed(5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        as_2d = nn.Dropout2d(0.5)(inputs.clone())
    tp.manual_seed(5)
    as_1d = nn.Dropout1d(0.5)(inputs.clone())

    assert bool((as_2d == as_1d).all())


def test_dropout3d_drops_whole_channels():
    output = nn.Dropout3d(0.5)(tp.ones(10, 4, 2, 2, 2))

    for values in _channel_values(output, 10, 4):
        assert values in ([0.0] * 8, [2.0] * 8)


def test_dropout3d_warns_on_a_6d_input():
    with pytest.warns(UserWarning, match="Received a 6-D input to dropout3d"):
        nn.Dropout3d(0.5)(tp.rand(1, 2, 2, 2, 2, 2))


def test_dropout3d_warns_on_a_3d_input():
    with pytest.warns(UserWarning, match="Received a 3-D input to dropout3d"):
        nn.Dropout3d(0.5)(tp.rand(1, 2, 2))


def test_dropout3d_accepts_an_unbatched_input():
    output = nn.Dropout3d(0.5)(tp.ones(4, 2, 2, 2))

    assert tuple(output.shape) == (4, 2, 2, 2)
    assert sorted(int(output[c].count_nonzero()) for c in range(4)) in (
        [0, 0, 0, 0],
        [0, 0, 0, 8],
        [0, 0, 8, 8],
        [0, 8, 8, 8],
        [8, 8, 8, 8],
    )


def test_dropout3d_unbatched_matches_batched():
    inputs = tp.randn(50, 2, 2, 2)

    tp.manual_seed(11)
    unbatched = nn.Dropout3d(0.5)(inputs.clone())
    tp.manual_seed(11)
    batched = nn.Dropout3d(0.5)(inputs.clone().unsqueeze(0)).squeeze(0)

    assert bool((unbatched == batched).all())


# ---------------------------------------------------------------------------
# alpha variants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("probability", [0.2, 0.5, 0.8])
def test_alpha_dropout_preserves_mean_and_standard_deviation(probability):
    inputs = tp.randn(8000)
    mean = float(inputs.mean())
    std = float(inputs.std())

    output = nn.AlphaDropout(probability)(inputs)

    assert abs(float(output.mean()) - mean) < 0.1
    assert abs(float(output.std()) - std) < 0.1


@pytest.mark.parametrize("probability", [0.2, 0.5, 0.8])
def test_feature_alpha_dropout_preserves_mean_and_standard_deviation(probability):
    inputs = tp.randn(500, 20, 8, 8)
    mean = float(inputs.mean())
    std = float(inputs.std())

    output = nn.FeatureAlphaDropout(probability)(inputs)

    assert abs(float(output.mean()) - mean) < 0.1
    assert abs(float(output.std()) - std) < 0.1


def test_alpha_dropout_supports_backward():
    inputs = tp.randn(100, requires_grad=True)

    nn.AlphaDropout(0.2)(inputs).sum().backward()

    assert tuple(inputs.grad.shape) == (100,)


def test_alpha_dropout_zero_probability_is_an_identity():
    inputs = tp.ones(5)

    assert bool((nn.AlphaDropout(0.0)(inputs) == 1.0).all())


def test_feature_alpha_dropout_masks_whole_channels():
    output = nn.FeatureAlphaDropout(0.5)(tp.ones(4, 6, 2, 2))

    # Each channel is shifted by one constant, so it holds at most two values:
    # the kept value and the dropped value.
    for c in range(4):
        assert output[c].unique().numel() <= 2


def test_alpha_dropout_inplace_through_the_functional_form():
    inputs = tp.randn(20)

    assert F.alpha_dropout(inputs, 0.5, True, True) is inputs


def test_feature_alpha_dropout_inplace_through_the_functional_form():
    inputs = tp.randn(4, 6, 2, 2)

    assert F.feature_alpha_dropout(inputs, 0.5, True, True) is inputs


# ---------------------------------------------------------------------------
# representation
# ---------------------------------------------------------------------------


def test_repr_reports_probability_and_inplace():
    assert repr(nn.Dropout(0.2)) == "Dropout(p=0.2, inplace=False)"
    assert repr(nn.Dropout(0.2, True)) == "Dropout(p=0.2, inplace=True)"
    assert repr(nn.Dropout2d(0.25)) == "Dropout2d(p=0.25, inplace=False)"
