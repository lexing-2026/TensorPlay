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


def test_T_reverses_every_dimension(cube):
    np.testing.assert_array_equal(_numpy(cube.T), np.transpose(_numpy(cube)))
    np.testing.assert_array_equal(_numpy(cube.mT), np.swapaxes(_numpy(cube), -2, -1))


def test_T_of_a_vector_is_the_vector():
    vector = tp.arange(3)
    np.testing.assert_array_equal(_numpy(vector.T), _numpy(vector))
    assert tp.tensor(3.0).T.dim() == 0


def test_matrix_attributes_share_storage(matrix):
    transposed = matrix.T
    assert transposed.data_ptr() == matrix.data_ptr()
    np.testing.assert_array_equal(_numpy(transposed), _numpy(matrix).T)


def test_H_is_the_conjugate_transpose_for_a_matrix():
    values = np.array([[1.0 + 1.0j, 2.0], [0.0, 3.0 - 1.0j]])
    matrix = tp.tensor(values.copy())
    np.testing.assert_array_equal(_numpy(matrix.H), values.conj().T)
    np.testing.assert_array_equal(_numpy(matrix.mH), values.conj().T)
    # A real matrix is unchanged by the conjugation.
    real = tp.arange(6).reshape(2, 3)
    np.testing.assert_array_equal(_numpy(real.H), _numpy(real).T)


def test_H_requires_a_matrix():
    with pytest.raises(RuntimeError):
        tp.arange(3).H
    with pytest.raises(RuntimeError):
        tp.arange(24).reshape(2, 3, 4).H
    with pytest.raises(RuntimeError):
        tp.arange(3).mH


def test_view_as_and_reshape_as(matrix):
    other = tp.zeros(4, 3)
    np.testing.assert_array_equal(
        _numpy(matrix.view_as(other)), _numpy(matrix).reshape(4, 3)
    )
    np.testing.assert_array_equal(
        _numpy(matrix.reshape_as(other)), _numpy(matrix).reshape(4, 3)
    )
    # view_as demands the same element count.
    with pytest.raises(RuntimeError):
        tp.arange(6).view_as(tp.zeros(4, 2))


def test_reshape_as_copies_a_non_contiguous_input(cube):
    transposed = cube.transpose(0, 1)
    reshaped = transposed.reshape_as(tp.zeros(3, 2, 4))
    np.testing.assert_array_equal(
        _numpy(reshaped), _numpy(transposed).reshape(3, 2, 4)
    )


def test_expand_as_matches_broadcast():
    row = tp.tensor([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(
        _numpy(row.expand_as(tp.zeros(2, 3))),
        np.broadcast_to(_numpy(row), (2, 3)),
    )


def test_broadcast_to_and_broadcast_tensors():
    row = tp.ones(1, 3)
    np.testing.assert_array_equal(
        _numpy(tp.broadcast_to(row, (4, 3))),
        np.broadcast_to(_numpy(row), (4, 3)),
    )
    first, second = tp.broadcast_tensors(tp.ones(2, 1), tp.ones(3))
    assert tuple(first.shape) == (2, 3)
    assert tuple(second.shape) == (2, 3)
    np.testing.assert_array_equal(
        _numpy(first), np.broadcast_to(np.ones((2, 1)), (2, 3))
    )


def test_broadcast_to_rejects_shrinking():
    with pytest.raises(RuntimeError):
        tp.broadcast_to(tp.ones(2, 3), (3,))


def test_broadcast_shapes():
    assert tuple(tp.broadcast_shapes((2, 1, 4), (3, 1))) == (2, 3, 4)
    assert tuple(tp.broadcast_shapes((5, 1), (1, 5))) == (5, 5)
    with pytest.raises(RuntimeError):
        tp.broadcast_shapes((2, 3), (4, 5))


def test_atleast_helpers():
    scalar = tp.tensor(1.0)
    assert tuple(tp.atleast_1d(scalar).shape) == (1,)
    assert tuple(tp.atleast_2d(tp.ones(3)).shape) == (1, 3)
    assert tuple(tp.atleast_3d(tp.ones(3)).shape) == (1, 3, 1)
    assert tuple(tp.atleast_3d(tp.ones(2, 3)).shape) == (2, 3, 1)
    # An input that already has the requested rank is returned unchanged.
    assert tuple(tp.atleast_1d(tp.ones(2, 3)).shape) == (2, 3)
    pair = tp.atleast_1d(tp.tensor(1.0), tp.tensor(2.0))
    assert len(pair) == 2
    assert all(tuple(part.shape) == (1,) for part in pair)


def test_unfold_matches_a_sliding_window(cube):
    windows = cube.unfold(2, 2, 1)
    values = _numpy(cube)
    expected = np.stack(
        [values[..., i : i + 2] for i in range(values.shape[-1] - 1)], axis=-2
    )
    np.testing.assert_array_equal(_numpy(windows), expected)
    assert windows.data_ptr() == cube.data_ptr()


def test_unfold_step_and_errors(cube):
    strided = cube.unfold(0, 2, 2)
    assert tuple(strided.shape) == (1, 3, 4, 2)
    with pytest.raises(RuntimeError):
        cube.unfold(0, 2, 0)
    with pytest.raises(RuntimeError):
        cube.unfold(0, 3, 1)


def test_tensor_split_sections_and_indices():
    vector = tp.arange(5)
    parts = vector.tensor_split(3)
    assert [tuple(part.shape) for part in parts] == [(2,), (2,), (1,)]
    np.testing.assert_array_equal(
        np.concatenate([_numpy(part) for part in parts]), _numpy(vector)
    )
    parts = vector.tensor_split([1, 3])
    assert [tuple(part.shape) for part in parts] == [(1,), (2,), (2,)]
    with pytest.raises(RuntimeError):
        vector.tensor_split(0)


def test_hsplit_vsplit_dsplit():
    matrix = tp.arange(6).reshape(2, 3)
    assert [tuple(part.shape) for part in matrix.hsplit(3)] == [(2, 1)] * 3
    assert [tuple(part.shape) for part in matrix.vsplit(2)] == [(1, 3)] * 2
    cube = tp.arange(24).reshape(2, 2, 6)
    assert [tuple(part.shape) for part in cube.dsplit(3)] == [(2, 2, 2)] * 3
    np.testing.assert_array_equal(
        np.concatenate([_numpy(part) for part in matrix.hsplit(3)], axis=1),
        _numpy(matrix),
    )


def test_transpose_negative_axes(cube):
    np.testing.assert_array_equal(
        _numpy(cube.transpose(-1, -3)), np.transpose(_numpy(cube), (2, 1, 0))
    )


def test_transpose_requires_a_complete_permutation(cube):
    with pytest.raises(TypeError):
        cube.transpose(0)
    with pytest.raises(RuntimeError):
        cube.permute(0, 0, 1)


def test_squeeze_all_singletons():
    tensor = tp.ones(1, 1, 1)
    assert tensor.squeeze().dim() == 0
    assert tuple(tp.ones(2, 3).squeeze(0).shape) == (2, 3)
    assert tuple(tp.ones(1, 2, 1).squeeze(-1).shape) == (1, 2)


def test_squeeze_and_unsqueeze_dimension_errors():
    with pytest.raises(IndexError):
        tp.ones(2, 3).squeeze(5)
    with pytest.raises(IndexError):
        tp.ones(2, 3).unsqueeze(4)


def test_flatten_bounds_and_ranges(cube):
    assert tuple(cube.flatten(1, 2).shape) == (2, 12)
    assert tuple(cube.flatten(-2, -1).shape) == (2, 12)
    assert tuple(cube.flatten(0, 0).shape) == (2, 3, 4)
    with pytest.raises(RuntimeError):
        cube.flatten(2, 1)


def test_unflatten_product_mismatch(cube):
    with pytest.raises(RuntimeError):
        cube.unflatten(0, (3, 1))
    assert tuple(cube.unflatten(-1, (2, 2)).shape) == (2, 3, 2, 2)


def test_unbind_negative_dimension(cube):
    planes = cube.unbind(-1)
    assert len(planes) == 4
    for position, plane in enumerate(planes):
        np.testing.assert_array_equal(_numpy(plane), _numpy(cube)[..., position])
    assert tuple(cube.unbind(0)[0].shape) == (3, 4)


def test_select_negative_index(matrix):
    np.testing.assert_array_equal(_numpy(matrix.select(1, -1)), _numpy(matrix)[:, -1])
    np.testing.assert_array_equal(_numpy(matrix.select(-2, 1)), _numpy(matrix)[1])


def test_narrow_negative_bounds(matrix):
    np.testing.assert_array_equal(_numpy(matrix.narrow(1, -3, 2)), _numpy(matrix)[:, -3:-1])
    np.testing.assert_array_equal(_numpy(matrix.narrow(0, -1, 1)), _numpy(matrix)[-1:])
    with pytest.raises(RuntimeError):
        matrix.narrow(1, 3, 2)


def test_chunk_uses_ceiling_division():
    assert [tuple(part.shape) for part in tp.arange(10).chunk(4)] == [
        (3,),
        (3,),
        (3,),
        (1,),
    ]
    assert [tuple(part.shape) for part in tp.arange(3).chunk(5)] == [
        (1,),
        (1,),
        (1,),
    ]


def test_split_accepts_sizes_or_a_count():
    by_size = tp.arange(6).split([2, 4])
    assert [tuple(part.shape) for part in by_size] == [(2,), (4,)]
    by_count = tp.arange(6).split(2)
    assert [tuple(part.shape) for part in by_count] == [(2,), (2,), (2,)]


def test_storage_offset_of_a_slice(matrix):
    row = matrix[1]
    assert row.storage_offset() == 4
    assert row.data_ptr() - matrix.data_ptr() == 4 * 8
    assert tuple(row.narrow(0, 1, 2).shape) == (2,)


def test_ravel_shares_a_contiguous_input(cube):
    flat = tp.ravel(cube)
    assert flat.data_ptr() == cube.data_ptr()
    transposed = cube.transpose(0, 1)
    copied = tp.ravel(transposed)
    np.testing.assert_array_equal(_numpy(copied), _numpy(transposed).ravel())


def test_resize_and_resize_as():
    tensor = tp.arange(4)
    assert tensor.resize_(6) is tensor
    assert tuple(tensor.shape) == (6,)
    # The pre-existing elements are kept; the extras are uninitialized.
    assert tensor.tolist()[:4] == [0, 1, 2, 3]
    assert tensor.resize_as_(tp.zeros(2, 3)) is tensor
    assert tuple(tensor.shape) == (2, 3)


def test_as_strided_method_defaults_and_offset():
    base = tp.arange(10)
    strided = base.as_strided((3, 3), (3, 1))
    np.testing.assert_array_equal(
        _numpy(strided),
        np.lib.stride_tricks.as_strided(_numpy(base), (3, 3), (3 * 8, 8)),
    )
    offset = base.as_strided((2, 2), (2, 1), 4)
    np.testing.assert_array_equal(
        _numpy(offset),
        np.lib.stride_tricks.as_strided(_numpy(base)[4:], (2, 2), (2 * 8, 8)),
    )


def test_view_dtype_reinterprets_the_bytes():
    floats = tp.tensor([1.0, 2.0], dtype=tp.float32)
    bits = floats.view(tp.int32)
    assert bits.tolist() == [1065353216, 1073741824]
    restored = bits.view(tp.float32)
    np.testing.assert_array_equal(_numpy(restored), _numpy(floats))
    # A wider element type halves the trailing dimension.
    paired = floats.view(tp.int64)
    assert tuple(paired.shape) == (1,)
    np.testing.assert_array_equal(_numpy(paired.view(tp.float32)), _numpy(floats))


def test_view_dtype_rejects_an_indivisible_last_dimension():
    with pytest.raises(RuntimeError):
        tp.ones(3, dtype=tp.float32).view(tp.float64)


def test_diagonal_negative_offsets(cube):
    for offset in (-2, -1, 0, 1, 2):
        np.testing.assert_array_equal(
            _numpy(cube.diagonal(offset, 1, 2)),
            np.diagonal(_numpy(cube), offset, 1, 2),
        )


def test_movedim_negative_axes_and_errors(cube):
    np.testing.assert_array_equal(
        _numpy(tp.movedim(cube, -1, 0)), np.moveaxis(_numpy(cube), -1, 0)
    )
    with pytest.raises(RuntimeError):
        tp.movedim(cube, [0, 1], [0])


def test_reshape_of_a_scalar():
    scalar = tp.tensor(3.0)
    assert tuple(scalar.reshape(1).shape) == (1,)
    assert scalar.reshape(()).dim() == 0


def test_contiguous_of_a_permuted_view(cube):
    permuted = cube.permute(2, 0, 1)
    made = permuted.contiguous()
    assert made.is_contiguous()
    assert made.data_ptr() != cube.data_ptr()
    np.testing.assert_array_equal(
        _numpy(made), np.transpose(_numpy(cube), (2, 0, 1))
    )
