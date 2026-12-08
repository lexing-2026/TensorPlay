"""Rearranging tensors by naming their axes.

The reference values come from plain NumPy: a rearrangement is a permutation,
a reshape, or both, so each pattern is checked against ``np.transpose`` /
``np.reshape`` rather than against a second pattern engine.
"""

import numpy as np
import pytest

import tensorplay as tp
import tensorplay.func as func
from tensorplay._transforms.einops.rearrange import rearrange as rearrange_impl


def _numpy(tensor):
    return tensor.detach().numpy()


IDENTITY_PATTERNS = [
    "...->...",
    "a b c d e-> a b c d e",
    "a b c d e ...-> ... a b c d e",
    "a b c d e ...-> a ... b c d e",
    "... a b c d e -> ... a b c d e",
    "a ... e-> a ... e",
    "a ... -> a ... ",
    "a ... c d e -> a (...) c d e",
]

EQUIVALENT_PATTERNS = [
    ("a b c d e -> (a b) c d e", "a b ... -> (a b) ... "),
    ("a b c d e -> a b (c d) e", "... c d e -> ... (c d) e"),
    ("a b c d e -> a b c d e", "... -> ... "),
    ("a b c d e -> (a b c d e)", "... ->  (...)"),
    ("a b c d e -> b (c d e) a", "a b ... -> b (...) a"),
    ("a b c d e -> b (a c d) e", "a b ... e -> b (a ...) e"),
]


@pytest.mark.parametrize("pattern", IDENTITY_PATTERNS)
def test_identity_patterns_leave_the_tensor_unchanged(pattern):
    values = np.arange(2 * 3 * 4 * 5 * 6, dtype=np.float64).reshape(2, 3, 4, 5, 6)
    x = tp.tensor(values)

    out = func.rearrange(x, pattern)

    assert tuple(out.shape) == tuple(values.shape)
    np.testing.assert_array_equal(_numpy(out), values)


@pytest.mark.parametrize("left_pattern,right_pattern", EQUIVALENT_PATTERNS)
def test_equivalent_patterns_agree(left_pattern, right_pattern):
    values = np.arange(2 * 3 * 4 * 5 * 6, dtype=np.float64).reshape(2, 3, 4, 5, 6)
    x = tp.tensor(values)

    left = func.rearrange(x, left_pattern)
    right = func.rearrange(x, right_pattern)

    assert tuple(left.shape) == tuple(right.shape)
    np.testing.assert_array_equal(_numpy(left), _numpy(right))


def test_rearrange_is_reexported_from_func():
    assert func.rearrange is rearrange_impl


@pytest.mark.parametrize(
    "pattern",
    [
        "a b c d e f -> a b c d e f",
        "b a c d e f -> a b d e f c",
        "a b c d e f -> f e d c b a",
        "a b c d e f -> (f e) d (c b a)",
        "a b c d e f -> (f e d c b a)",
    ],
)
def test_rearrange_consistency_keeps_every_value(pattern):
    shape = (1, 2, 3, 5, 7, 11)
    values = np.arange(int(np.prod(shape))).reshape(shape)
    x = tp.tensor(values)

    out = func.rearrange(x, pattern)

    # The result is a permutation of the input, with the same dtype.
    assert sorted(_numpy(out).ravel().tolist()) == sorted(values.ravel().tolist())
    assert out.dtype == x.dtype


def test_grouping_preserves_the_reading_order():
    shape = (1, 2, 3, 5, 7, 11)
    values = np.arange(int(np.prod(shape))).reshape(shape)
    x = tp.tensor(values)

    out = func.rearrange(x, "a b c d e f -> a (b) (c d e) f")

    np.testing.assert_array_equal(_numpy(out).ravel(), values.ravel())


def test_long_axis_names_are_accepted():
    shape = (1, 2, 3, 5, 7, 11)
    values = np.arange(int(np.prod(shape))).reshape(shape)
    x = tp.tensor(values)

    out = func.rearrange(
        x, "a aa aa1 a1a1 aaaa a11 -> a aa aa1 a1a1 aaaa a11"
    )

    np.testing.assert_array_equal(_numpy(out), values)


def test_reversing_twice_returns_the_original():
    shape = (1, 2, 3, 5, 7, 11)
    values = np.arange(int(np.prod(shape))).reshape(shape)
    x = tp.tensor(values)

    forward = func.rearrange(x, "a b c d e f -> f e d c b a")
    backward = func.rearrange(forward, "f e d c b a -> a b c d e f")

    np.testing.assert_array_equal(_numpy(backward), values)


def test_split_then_merge_round_trips():
    shape = (1, 2, 3, 5, 7, 11)
    values = np.arange(int(np.prod(shape))).reshape(shape)
    x = tp.tensor(values)

    merged = func.rearrange(x, "a b c d e f -> (f d) c (e b) a")
    restored = func.rearrange(
        merged, "(f d) c (e b) a -> a b c d e f", b=2, d=5
    )

    np.testing.assert_array_equal(_numpy(restored), values)


def test_split_accepts_known_sizes_for_the_merged_axes():
    shape = (1, 2, 3, 5, 7, 11)
    values = np.arange(int(np.prod(shape))).reshape(shape)
    sizes = dict(zip("abcdef", shape))
    x = tp.tensor(values)

    merged = func.rearrange(x, "a b c d e f -> (f d) c (e b) a", **sizes)
    restored = func.rearrange(merged, "(f d) c (e b) a -> a b c d e f", **sizes)

    np.testing.assert_array_equal(_numpy(restored), values)


def test_axis_swap_moves_values_to_the_matching_positions():
    values = np.arange(2 * 3 * 4).reshape(2, 3, 4)
    x = tp.tensor(values)

    out = func.rearrange(x, "a b c -> b c a")

    np.testing.assert_array_equal(_numpy(out), np.transpose(values, (1, 2, 0)))
    assert float(x[1, 2, 3]) == float(out[2, 3, 1])
    assert float(x[0, 1, 2]) == float(out[1, 2, 0])


def test_random_permutations_match_numpy_transpose():
    rng = np.random.default_rng(0)
    for n_axes in range(1, 8):
        values = np.arange(2**n_axes).reshape((2,) * n_axes)
        permutation = rng.permutation(n_axes)
        left = " ".join(f"i{axis}" for axis in range(n_axes))
        right = " ".join(f"i{axis}" for axis in permutation)
        x = tp.tensor(values)

        out = func.rearrange(x, f"{left} -> {right}")

        np.testing.assert_array_equal(
            _numpy(out), np.transpose(values, permutation)
        )


def test_reversed_axis_names_behave_like_a_bit_shuffle():
    rng = np.random.default_rng(1)
    for n_axes in range(1, 8):
        values = np.arange(2**n_axes).reshape((2,) * n_axes)
        permutation = rng.permutation(n_axes)
        left = " ".join(f"i{axis}" for axis in range(n_axes)[::-1])
        right = " ".join(f"i{axis}" for axis in permutation[::-1])
        x = tp.tensor(values)

        out = func.rearrange(x, f"{left} -> {right}")

        expected = np.zeros_like(values)
        for original_axis, result_axis in enumerate(permutation):
            expected |= ((values >> original_axis) & 1) << result_axis
        np.testing.assert_array_equal(_numpy(out), expected)


@pytest.mark.parametrize("count", [1, 2, 5])
@pytest.mark.parametrize("shape", [(), (1,), (1, 1), (2, 3, 5, 7), (1,) * 6])
def test_a_sequence_of_tensors_is_stacked(count, shape):
    size = int(np.prod(shape))
    values = [np.arange(i, i + size).reshape(shape) for i in range(count)]

    out = func.rearrange([tp.tensor(v) for v in values], "...->...")

    expected = np.stack(values, axis=0)
    assert tuple(out.shape) == tuple(expected.shape)
    np.testing.assert_array_equal(_numpy(out), expected)


def test_anonymous_axes_insert_new_dimensions():
    values = np.arange(2 * 3 * 4 * 5, dtype=np.float64).reshape(2, 3, 4, 5)
    x = tp.tensor(values)

    out = func.rearrange(x, "b h w c -> b 1 h w 1 c")

    expected = values[:, None, :, :, None, :]
    np.testing.assert_array_equal(_numpy(out), expected)


def test_literal_one_axes_are_removed():
    values = np.arange(2 * 1 * 3 * 4 * 1 * 5, dtype=np.float64).reshape(
        2, 1, 3, 4, 1, 5
    )
    x = tp.tensor(values)

    out = func.rearrange(x, "b 1 h w 1 c -> b h w c")

    np.testing.assert_array_equal(_numpy(out), values.reshape(2, 3, 4, 5))


def test_zero_dimensional_tensors_pass_through():
    x = tp.tensor(1)

    direct = func.rearrange(x, "->")
    with_ellipsis = func.rearrange(x, "... -> ...")

    assert tuple(direct.shape) == ()
    assert tuple(with_ellipsis.shape) == ()
    assert int(direct) == 1


def test_collapsed_ellipsis_collects_interior_axes():
    values = np.arange(2 * 3 * 4 * 5 * 6, dtype=np.float64).reshape(2, 3, 4, 5, 6)
    x = tp.tensor(values)

    # ``b (...)` groups one named axis with every axis the ellipsis stands
    # for, so the trailing three dimensions merge into a single one.
    out = func.rearrange(x, "a b ... -> a (b ...)")

    expected = np.transpose(values, (0, 1, 2, 3, 4)).reshape(2, 3 * 4 * 5 * 6)
    np.testing.assert_array_equal(_numpy(out), expected)


def test_a_parenthesised_ellipsis_may_not_appear_on_the_left():
    x = tp.zeros(1, 1, 1, 1, 1)

    # A collapsed ellipsis is allowed on the right ...
    func.rearrange(x, "... ->  (...)")
    # ... but not on the left.
    with pytest.raises(ValueError, match="not allowed"):
        func.rearrange(x, "(...) -> (...)")
    with pytest.raises(ValueError, match="not allowed"):
        func.rearrange(x, "a b c d (...) ->  a b c ... d")


def test_more_named_axes_than_dimensions_is_rejected():
    x = tp.randn(1, 2, 3)

    with pytest.raises(ValueError, match="expected 2 dims"):
        func.rearrange(x, "a b -> b a")
    with pytest.raises(ValueError, match="expected 4 dims"):
        func.rearrange(x, "a b c d -> c d b a")


def test_ellipsis_cannot_expand_a_zero_dimensional_tensor():
    x = tp.tensor(1)

    with pytest.raises(ValueError, match="at least 1 dims"):
        func.rearrange(x, "a ... -> ... a")


def test_a_pattern_without_an_arrow_is_rejected():
    with pytest.raises(ValueError, match="must contain '->'"):
        func.rearrange(tp.ones(2, 3), "a b")


def test_duplicate_axes_on_the_left_are_rejected():
    with pytest.raises(ValueError, match="duplicate axis b"):
        func.rearrange(tp.ones(2, 3, 4), "b b d -> b d")


def test_duplicate_axes_on_the_right_are_rejected():
    with pytest.raises(ValueError, match="duplicate axis c"):
        func.rearrange(tp.ones(2, 3, 4), "b c d -> b c c")


def test_an_unknown_axis_on_the_right_is_rejected():
    with pytest.raises(ValueError, match="Identifier 'e' on the right side"):
        func.rearrange(tp.ones(2, 3, 4), "b c d -> b c e")


def test_an_axis_cannot_be_created_from_nothing():
    with pytest.raises(ValueError, match="expected 0 dims"):
        func.rearrange(tp.ones(2), "-> a")


def test_split_factors_must_divide_the_axis():
    with pytest.raises(ValueError, match="not divisible"):
        func.rearrange(tp.arange(24.0).reshape(6, 4), "(b c) d -> b c d", b=5)


def test_anonymous_axis_length_must_be_positive():
    x = tp.arange(24.0).reshape(6, 4)

    with pytest.raises(ValueError, match="positive integer"):
        func.rearrange(x, "(b c) d -> b c d 0")
    with pytest.raises(ValueError, match="Unknown character"):
        func.rearrange(x, "(b c) d -> b c d -1")


def test_two_ellipses_are_rejected():
    with pytest.raises(ValueError, match="only one ellipsis"):
        func.rearrange(tp.ones(2, 3), "... ... -> ...")


def test_basic_merge_pattern():
    x = tp.randn(2, 3, 4)

    out = func.rearrange(x, "b h w -> h (b w)")

    assert tuple(out.shape) == (3, 8)
    np.testing.assert_array_equal(
        _numpy(out), np.transpose(_numpy(x), (1, 0, 2)).reshape(3, 8)
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
