"""Shape manipulation for the numpy-compatible array type.

Reshaping, joining and splitting are pure index bookkeeping, so the reference
is always ``numpy`` applied to the same values.
"""

import numpy as real_np
import pytest

import tensorplay._numpy as np


def _array(value):
    return real_np.asarray(value.tolist() if hasattr(value, "tolist") else value)


def _check(got, want):
    got = _array(got)
    want = real_np.asarray(want)
    assert got.shape == want.shape, (got.shape, want.shape)
    assert real_np.array_equal(got, want), (got, want)


VECTOR = real_np.arange(6.0)
MATRIX = real_np.arange(24.0).reshape(4, 6)


@pytest.mark.parametrize(
    "fn_name,values",
    [
        ("atleast_1d", 3.0),
        ("atleast_2d", VECTOR),
        ("atleast_3d", VECTOR),
    ],
)
def test_atleast_family(fn_name, values):
    reference = getattr(real_np, fn_name)(values)
    got = getattr(np, fn_name)(np.array(values))
    _check(got, reference)


def test_atleast_1d_leaves_higher_rank_inputs_alone():
    _check(np.atleast_1d(np.array(MATRIX)), real_np.atleast_1d(MATRIX))


def test_broadcast_shapes():
    assert tuple(np.broadcast_shapes((3, 1), (1, 4))) == (3, 4)
    with pytest.raises(RuntimeError):
        np.broadcast_shapes((2, 3), (4, 5))


def test_broadcast_arrays():
    first = real_np.ones((3, 1))
    second = real_np.arange(4.0).reshape(1, 4)

    got = np.broadcast_arrays(np.array(first), np.array(second))
    want = real_np.broadcast_arrays(first, second)

    assert len(got) == len(want)
    for part_got, part_want in zip(got, want):
        _check(part_got, part_want)


def test_broadcast_to():
    _check(np.broadcast_to(np.array(VECTOR), (2, 6)), real_np.broadcast_to(VECTOR, (2, 6)))


def test_split_returns_equal_parts():
    parts = np.split(np.array(VECTOR), 3)
    expected = real_np.split(VECTOR, 3)

    assert len(parts) == len(expected)
    for part, want in zip(parts, expected):
        _check(part, want)


def test_split_requires_equal_parts():
    with pytest.raises(ValueError):
        np.split(np.array(VECTOR), 4)


def test_array_split_returns_uneven_parts():
    parts = np.array_split(np.array(VECTOR), 4)
    expected = real_np.array_split(VECTOR, 4)

    assert len(parts) == len(expected)
    for part, want in zip(parts, expected):
        _check(part, want)


def test_split_at_explicit_positions():
    parts = np.split(np.array(VECTOR), [2, 5])
    expected = real_np.split(VECTOR, [2, 5])

    for part, want in zip(parts, expected):
        _check(part, want)


def test_horizontal_and_vertical_split():
    wide = MATRIX.reshape(4, 6)
    for name in ("hsplit", "vsplit"):
        got = getattr(np, name)(np.array(wide), 2)
        want = getattr(real_np, name)(wide, 2)
        for part, expected in zip(got, want):
            _check(part, expected)


def test_dsplit_splits_the_last_axis():
    cube = real_np.arange(24.0).reshape(2, 3, 4)
    got = np.dsplit(np.array(cube), 2)
    want = real_np.dsplit(cube, 2)

    for part, expected in zip(got, want):
        _check(part, expected)


def test_join_family():
    pair = [VECTOR, VECTOR + 10.0]
    for name in ("stack", "hstack", "vstack", "column_stack", "dstack"):
        got = getattr(np, name)([np.array(v) for v in pair])
        want = getattr(real_np, name)(pair)
        _check(got, want)


def test_row_stack_is_an_alias_of_vstack():
    pair = [np.array(VECTOR), np.array(VECTOR)]

    _check(np.row_stack(pair), real_np.vstack([VECTOR, VECTOR]))


def test_concatenate_along_an_axis():
    first = real_np.ones((2, 3))
    second = real_np.zeros((2, 2))

    _check(
        np.concatenate([np.array(first), np.array(second)], axis=1),
        real_np.concatenate([first, second], axis=1),
    )


def test_tile():
    _check(np.tile(np.array(VECTOR), 2), real_np.tile(VECTOR, 2))
    _check(np.tile(np.array(VECTOR), (2, 1)), real_np.tile(VECTOR, (2, 1)))


def test_repeat():
    _check(np.repeat(np.array(VECTOR), 2), real_np.repeat(VECTOR, 2))
    _check(
        np.repeat(np.array(MATRIX), 2, axis=1),
        real_np.repeat(MATRIX, 2, axis=1),
    )
    _check(
        np.repeat(np.array(VECTOR), [1, 2, 0, 1, 0, 2]),
        real_np.repeat(VECTOR, [1, 2, 0, 1, 0, 2]),
    )


def test_ravel_and_reshape():
    _check(np.ravel(np.array(MATRIX)), real_np.ravel(MATRIX))
    _check(np.reshape(np.array(MATRIX), (3, 8)), real_np.reshape(MATRIX, (3, 8)))
    _check(np.reshape(np.array(MATRIX), (-1,)), real_np.reshape(MATRIX, (-1,)))


def test_transpose_and_swapaxes():
    cube = real_np.arange(24.0).reshape(2, 3, 4)
    _check(np.transpose(np.array(cube)), real_np.transpose(cube))
    _check(np.swapaxes(np.array(cube), 0, 2), real_np.swapaxes(cube, 0, 2))


def test_moveaxis():
    cube = real_np.arange(24.0).reshape(2, 3, 4)

    for source, destination in [(0, -1), (2, 0), (1, 2)]:
        _check(
            np.moveaxis(np.array(cube), source, destination),
            real_np.moveaxis(cube, source, destination),
        )


def test_rollaxis():
    cube = real_np.arange(24.0).reshape(2, 3, 4)

    for axis, start in [(2, 0), (0, 2), (1, 0), (-1, 1)]:
        _check(
            np.rollaxis(np.array(cube), axis, start),
            real_np.rollaxis(cube, axis, start),
        )


def test_roll_without_an_axis_flattens_first():
    _check(np.roll(np.array(VECTOR), 2), real_np.roll(VECTOR, 2))
    _check(np.roll(np.array(VECTOR), -2), real_np.roll(VECTOR, -2))


def test_roll_along_one_axis():
    _check(np.roll(np.array(MATRIX), 2, axis=1), real_np.roll(MATRIX, 2, axis=1))


def test_roll_with_several_shifts_and_axes():
    cube = real_np.arange(24.0).reshape(2, 3, 4)

    _check(
        np.roll(np.array(cube), (1, 2), axis=(0, 2)),
        real_np.roll(cube, (1, 2), axis=(0, 2)),
    )


def test_rot90():
    for k in (1, 2, 3):
        _check(
            np.rot90(np.array(MATRIX), k=k),
            real_np.rot90(MATRIX, k=k),
        )


def test_flip_family():
    for name in ("flip", "fliplr", "flipud"):
        got = getattr(np, name)(np.array(MATRIX))
        want = getattr(real_np, name)(MATRIX)
        _check(got, want)


def test_diag_extracts_and_builds_diagonals():
    _check(np.diag(np.array(MATRIX)), real_np.diag(MATRIX))
    _check(np.diag(np.array(VECTOR)), real_np.diag(VECTOR))
    _check(np.diag(np.array(VECTOR), k=1), real_np.diag(VECTOR, k=1))


def test_diagonal_with_an_offset():
    _check(np.diagonal(np.array(MATRIX), offset=1), real_np.diagonal(MATRIX, offset=1))


def test_diagflat_builds_a_square_matrix():
    _check(np.diagflat(np.array(VECTOR)), real_np.diagflat(VECTOR))
    _check(np.diagflat(np.array(VECTOR), k=-1), real_np.diagflat(VECTOR, k=-1))


def test_tri_family():
    _check(np.tri(3, 4), real_np.tri(3, 4))
    _check(np.tri(3, 4, k=1), real_np.tri(3, 4, k=1))
    _check(np.tril(np.array(MATRIX), k=-1), real_np.tril(MATRIX, k=-1))
    _check(np.triu(np.array(MATRIX), k=1), real_np.triu(MATRIX, k=1))


def test_meshgrid():
    x = real_np.array([0.0, 1.0, 2.0])
    y = real_np.array([3.0, 4.0])

    got = np.meshgrid(np.array(x), np.array(y))
    want = real_np.meshgrid(x, y)

    for part_got, part_want in zip(got, want):
        _check(part_got, part_want)


def test_vander():
    _check(np.vander(np.array(VECTOR), 4), real_np.vander(VECTOR, 4))
    _check(
        np.vander(np.array(VECTOR), 4, increasing=True),
        real_np.vander(VECTOR, 4, increasing=True),
    )


def test_pad_with_a_constant():
    block = MATRIX[:2, :3]
    _check(np.pad(np.array(block), 1), real_np.pad(block, 1))
    _check(
        np.pad(np.array(VECTOR), (2, 1), constant_values=-1.0),
        real_np.pad(VECTOR, (2, 1), constant_values=-1.0),
    )


def test_pad_rejects_non_constant_modes():
    with pytest.raises(NotImplementedError):
        np.pad(np.array(VECTOR), 1, mode="edge")


def test_append():
    _check(
        np.append(np.array(VECTOR), np.array(VECTOR)),
        real_np.append(VECTOR, VECTOR),
    )
    _check(np.append(np.array(VECTOR), 99.0), real_np.append(VECTOR, 99.0))


def test_resize():
    _check(np.resize(np.array(VECTOR), (2, 4)), real_np.resize(VECTOR, (2, 4)))
    _check(np.resize(np.array(VECTOR), 3), real_np.resize(VECTOR, 3))


def test_expand_dims_and_squeeze():
    expanded = np.expand_dims(np.array(MATRIX), axis=1)
    _check(expanded, real_np.expand_dims(MATRIX, axis=1))

    squeezed = np.squeeze(np.array(real_np.ones((1, 3, 1))))
    _check(squeezed, real_np.squeeze(real_np.ones((1, 3, 1))))


def test_shape_and_size_report_the_layout():
    a = np.array(MATRIX)
    assert tuple(np.shape(a)) == MATRIX.shape
    assert int(np.ndim(a)) == MATRIX.ndim
    assert int(np.size(a)) == MATRIX.size


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
