"""Shape manipulation and view semantics.

The suite separates two concerns that are easy to conflate:

* *what* a shape operation produces, checked against a NumPy reference;
* *whether* it aliases the input, checked through ``data_ptr`` and by writing
  through the result.  ``view`` must reject a non-contiguous input while
  ``reshape`` is allowed to copy, and every view must share storage.
"""

import numpy as np
import pytest

import tensorplay as tp


def _numpy(tensor):
    return tensor.cpu().numpy()


@pytest.fixture
def matrix():
    return tp.arange(12).reshape(3, 4)


@pytest.fixture
def cube():
    return tp.arange(24).reshape(2, 3, 4)


def test_reshape_preserves_values(matrix):
    np.testing.assert_array_equal(_numpy(matrix.reshape(4, 3)), _numpy(matrix).reshape(4, 3))
    np.testing.assert_array_equal(_numpy(matrix.reshape(2, 6)), _numpy(matrix).reshape(2, 6))
    np.testing.assert_array_equal(_numpy(matrix.reshape(-1)), _numpy(matrix).ravel())
    np.testing.assert_array_equal(_numpy(matrix.reshape(-1, 2)), _numpy(matrix).reshape(-1, 2))
    np.testing.assert_array_equal(_numpy(matrix.reshape((4, 3))), _numpy(matrix).reshape(4, 3))


def test_reshape_rejects_two_inferred_dimensions(matrix):
    with pytest.raises(RuntimeError):
        matrix.reshape(-1, -1)


def test_view_shares_storage(matrix):
    flat = matrix.view(-1)
    assert flat.data_ptr() == matrix.data_ptr()
    flat[0] = 99
    assert matrix[0, 0].item() == 99


def test_view_rejects_non_contiguous_input(cube):
    transposed = cube.transpose(0, 1)
    assert not transposed.is_contiguous()
    with pytest.raises(RuntimeError):
        transposed.view(-1)
    # reshape is allowed to make the copy that view refuses.
    assert tuple(transposed.reshape(-1).shape) == (24,)


def test_contiguous_materializes_a_copy(cube):
    transposed = cube.transpose(0, 1)
    contiguous = transposed.contiguous()
    assert contiguous.is_contiguous()
    np.testing.assert_array_equal(_numpy(contiguous), _numpy(transposed))
    # A tensor that is already contiguous is returned unchanged.
    assert cube.contiguous() is cube


def test_permute_matches_numpy(cube):
    np.testing.assert_array_equal(
        _numpy(cube.permute(2, 0, 1)), np.transpose(_numpy(cube), (2, 0, 1))
    )


def test_transpose_swapaxes_and_swapdims_agree(cube):
    expected = np.swapaxes(_numpy(cube), 0, 2)
    for result in (
        cube.transpose(0, 2),
        cube.swapaxes(0, 2),
        cube.swapdims(0, 2),
    ):
        np.testing.assert_array_equal(_numpy(result), expected)


def test_t_is_2d_transpose():
    matrix = tp.arange(6).reshape(2, 3)
    np.testing.assert_array_equal(_numpy(matrix.t()), _numpy(matrix).T)
    np.testing.assert_array_equal(_numpy(matrix.mT), _numpy(matrix).T)


def test_squeeze_and_unsqueeze():
    tensor = tp.ones(1, 3, 1)
    assert tuple(tensor.squeeze().shape) == (3,)
    assert tuple(tensor.squeeze(0).shape) == (3, 1)
    assert tuple(tensor.squeeze(2).shape) == (1, 3)
    # Squeezing a non-singleton dimension is a no-op.
    assert tuple(tensor.squeeze(1).shape) == (1, 3, 1)

    vector = tp.arange(3)
    assert tuple(vector.unsqueeze(0).shape) == (1, 3)
    assert tuple(vector.unsqueeze(1).shape) == (3, 1)
    assert tuple(vector.unsqueeze(-1).shape) == (3, 1)


def test_squeeze_in_place():
    tensor = tp.ones(1, 3)
    returned = tensor.squeeze_()
    assert returned is tensor
    assert tuple(tensor.shape) == (3,)


def test_expand_broadcasts_without_copying():
    row = tp.tensor([1.0, 2.0, 3.0])
    expanded = row.expand(2, 3)
    np.testing.assert_array_equal(_numpy(expanded), np.broadcast_to(_numpy(row), (2, 3)))
    assert expanded.data_ptr() == row.data_ptr()

    column = tp.ones(2, 1)
    assert tuple(column.expand(2, 5).shape) == (2, 5)
    assert tuple(column.expand(-1, 5).shape) == (2, 5)


def test_expand_rejects_non_singleton_growth():
    with pytest.raises(RuntimeError):
        tp.ones(2, 3).expand(3, 3)


def test_flatten_and_ravel(matrix):
    np.testing.assert_array_equal(_numpy(matrix.flatten()), _numpy(matrix).ravel())
    np.testing.assert_array_equal(_numpy(matrix.flatten(0, 1)), _numpy(matrix).ravel())
    np.testing.assert_array_equal(_numpy(matrix.flatten(-2, -1)), _numpy(matrix).ravel())
    np.testing.assert_array_equal(_numpy(tp.ravel(matrix)), _numpy(matrix).ravel())


def test_unflatten(cube):
    result = cube.unflatten(0, (1, 2))
    assert tuple(result.shape) == (1, 2, 3, 4)
    np.testing.assert_array_equal(_numpy(result), _numpy(cube).reshape(1, 2, 3, 4))


def test_narrow_and_select(matrix):
    np.testing.assert_array_equal(_numpy(matrix.narrow(1, 1, 2)), _numpy(matrix)[:, 1:3])
    np.testing.assert_array_equal(_numpy(matrix.narrow(0, -2, 1)), _numpy(matrix)[-2:-1])
    np.testing.assert_array_equal(_numpy(matrix.select(1, 2)), _numpy(matrix)[:, 2])
    assert tuple(matrix.narrow(1, 1, 0).shape) == (3, 0)


def test_narrow_out_of_range_raises(matrix):
    with pytest.raises(RuntimeError):
        matrix.narrow(0, 2, 5)


def test_select_out_of_range_raises(matrix):
    with pytest.raises(IndexError):
        matrix.select(0, 3)


def test_unbind(matrix):
    columns = matrix.unbind(1)
    assert len(columns) == 4
    for position, column in enumerate(columns):
        np.testing.assert_array_equal(_numpy(column), _numpy(matrix)[:, position])


def test_chunk_and_split():
    vector = tp.arange(5)
    chunks = vector.chunk(3)
    assert [tuple(part.shape) for part in chunks] == [(2,), (2,), (1,)]
    np.testing.assert_array_equal(
        np.concatenate([_numpy(part) for part in chunks]), _numpy(vector)
    )

    matrix = tp.arange(12).reshape(3, 4)
    halves = matrix.split(2, 1)
    assert [tuple(part.shape) for part in halves] == [(3, 2), (3, 2)]

    parts = matrix.split([1, 3], 1)
    assert [tuple(part.shape) for part in parts] == [(3, 1), (3, 3)]


def test_chunk_zero_raises():
    with pytest.raises(RuntimeError):
        tp.arange(5).chunk(0)


def test_split_sizes_must_sum_to_dimension(matrix):
    with pytest.raises(RuntimeError):
        matrix.split([1, 2], 1)


def test_cat_and_stack():
    left = tp.arange(6).reshape(2, 3)
    right = tp.ones(1, 3)
    np.testing.assert_array_equal(_numpy(tp.cat([left, right], 0)), np.concatenate([_numpy(left), _numpy(right)], 0))
    np.testing.assert_array_equal(_numpy(tp.cat([left, left], 1)), np.concatenate([_numpy(left), _numpy(left)], 1))

    stacked = tp.stack([left, left], 0)
    assert tuple(stacked.shape) == (2, 2, 3)
    np.testing.assert_array_equal(_numpy(stacked), np.stack([_numpy(left), _numpy(left)], 0))
    assert tuple(tp.stack([left, left], -1).shape) == (2, 3, 2)


def test_cat_and_stack_shape_mismatch_raise():
    with pytest.raises(RuntimeError):
        tp.cat([tp.ones(2, 3), tp.ones(2, 4)], 0)
    with pytest.raises(RuntimeError):
        tp.stack([tp.ones(3), tp.ones(4)], 0)


def test_movedim():
    cube = tp.arange(24).reshape(2, 3, 4)
    np.testing.assert_array_equal(_numpy(tp.movedim(cube, 0, 2)), np.moveaxis(_numpy(cube), 0, 2))
    np.testing.assert_array_equal(_numpy(tp.movedim(cube, 1, 0)), np.moveaxis(_numpy(cube), 1, 0))


def test_repeat_and_tile():
    vector = tp.tensor([1, 2])
    assert vector.repeat(3).tolist() == [1, 2, 1, 2, 1, 2]
    assert vector.tile(2).tolist() == [1, 2, 1, 2]

    matrix = tp.tensor([[1, 2]])
    assert matrix.repeat(2, 3).tolist() == [[1, 2, 1, 2, 1, 2], [1, 2, 1, 2, 1, 2]]
    assert matrix.tile(2, 1).tolist() == [[1, 2], [1, 2]]


def test_as_strided():
    base = tp.arange(10)
    strided = tp.as_strided(base, (2, 2), (3, 1), 3)
    expected = np.lib.stride_tricks.as_strided(_numpy(base)[3:], (2, 2), (3 * 8, 8))
    np.testing.assert_array_equal(_numpy(strided), expected)


def test_diagonal():
    matrix = tp.arange(12).reshape(3, 4)
    np.testing.assert_array_equal(_numpy(matrix.diagonal()), np.diagonal(_numpy(matrix)))
    np.testing.assert_array_equal(_numpy(matrix.diagonal(1)), np.diagonal(_numpy(matrix), 1))
    np.testing.assert_array_equal(_numpy(matrix.diagonal(-1)), np.diagonal(_numpy(matrix), -1))

    cube = tp.arange(24).reshape(2, 3, 4)
    np.testing.assert_array_equal(_numpy(cube.diagonal(0, 1, 2)), np.diagonal(_numpy(cube), 0, 1, 2))


def test_triu_and_tril():
    matrix = tp.ones(3, 3)
    np.testing.assert_array_equal(_numpy(matrix.triu()), np.triu(np.ones((3, 3))))
    np.testing.assert_array_equal(_numpy(matrix.triu(1)), np.triu(np.ones((3, 3)), 1))
    np.testing.assert_array_equal(_numpy(matrix.tril()), np.tril(np.ones((3, 3))))
    np.testing.assert_array_equal(_numpy(matrix.tril(-1)), np.tril(np.ones((3, 3)), -1))


def test_reshape_and_permute_gradients():
    source = tp.arange(6).reshape(2, 3).to(tp.float32).requires_grad_(True)
    source.permute(1, 0).reshape(6).sum().backward()
    assert source.grad.tolist() == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]


def test_expand_gradient_accumulates():
    source = tp.tensor([1.0, 2.0]).requires_grad_(True)
    source.expand(3, 2).sum().backward()
    assert source.grad.tolist() == [3.0, 3.0]


def test_transpose_is_a_view():
    base = tp.arange(6)
    transposed = base.reshape(2, 3).transpose(0, 1)
    assert transposed.data_ptr() == base.data_ptr()
    transposed[0, 0] = 42
    assert base[0].item() == 42
