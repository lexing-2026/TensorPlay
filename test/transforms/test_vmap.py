"""Vectorizing map: batching semantics, nesting and randomness.

The expected values are computed with plain NumPy loops over the leading
axis, so the tests state the meaning of ``vmap`` rather than trusting a
second implementation.
"""

import numpy as np
import pytest

import tensorplay as tp
import tensorplay.func as func


def _numpy(tensor):
    return tensor.detach().numpy()


def test_maps_a_one_dimensional_function():
    x = tp.tensor(np.arange(6, dtype=np.float64).reshape(3, 2))

    out = func.vmap(lambda row: row * 2)(x)

    expected = np.array([[0.0, 2.0], [4.0, 6.0], [8.0, 10.0]])
    np.testing.assert_allclose(_numpy(out), expected)


def test_maps_matrix_rows():
    x = tp.tensor(np.arange(12, dtype=np.float64).reshape(2, 2, 3))

    out = func.vmap(lambda block: block.sum(axis=-1))(x)

    expected = np.arange(12).reshape(2, 2, 3).sum(axis=-1)
    np.testing.assert_allclose(_numpy(out), expected)
    assert tuple(out.shape) == (2, 2)


def test_multiple_outputs_as_tuple():
    x = tp.tensor(np.arange(6, dtype=np.float64).reshape(3, 2))

    first, second = func.vmap(lambda row: (row.sum(), row * 2))(x)

    matrix = np.arange(6, dtype=np.float64).reshape(3, 2)
    np.testing.assert_allclose(_numpy(first), matrix.sum(axis=1))
    np.testing.assert_allclose(_numpy(second), matrix * 2)


def test_multiple_outputs_as_list():
    x = tp.ones(3, 2)

    out = func.vmap(lambda row: [row, row + 1])(x)

    assert isinstance(out, list)
    assert len(out) == 2
    np.testing.assert_allclose(_numpy(out[0]), np.ones((3, 2)))
    np.testing.assert_allclose(_numpy(out[1]), np.full((3, 2), 2.0))


def test_dict_output():
    x = tp.tensor(np.arange(6, dtype=np.float64).reshape(3, 2))

    out = func.vmap(lambda row: {"sum": row.sum(), "twice": row * 2})(x)

    matrix = np.arange(6, dtype=np.float64).reshape(3, 2)
    np.testing.assert_allclose(_numpy(out["sum"]), matrix.sum(axis=1))
    np.testing.assert_allclose(_numpy(out["twice"]), matrix * 2)


def test_dict_input():
    x = tp.tensor(np.arange(6, dtype=np.float64).reshape(3, 2))

    out = func.vmap(lambda item: item["value"] * 2)({"value": x})

    np.testing.assert_allclose(
        _numpy(out), np.arange(6, dtype=np.float64).reshape(3, 2) * 2
    )


def test_in_dims_negative():
    x = tp.tensor(np.arange(6, dtype=np.float64).reshape(3, 2))

    out = func.vmap(lambda column: column * 2, in_dims=-1)(x)

    # The mapped axis is the trailing one, so the batch is the two columns.
    np.testing.assert_allclose(
        _numpy(out), (np.arange(6).reshape(3, 2) * 2).T
    )
    assert tuple(out.shape) == (2, 3)


def test_in_dims_tuple_with_a_static_input():
    x = tp.tensor(np.arange(6, dtype=np.float64).reshape(3, 2))
    offset = tp.tensor([10.0, 20.0])

    out = func.vmap(
        lambda row, static: row + static, in_dims=(0, None)
    )(x, offset)

    expected = np.arange(6).reshape(3, 2) + np.array([10.0, 20.0])
    np.testing.assert_allclose(_numpy(out), expected)


def test_multiple_batched_inputs():
    x = tp.tensor(np.arange(6, dtype=np.float64).reshape(3, 2))
    y = tp.tensor(np.arange(3, dtype=np.float64))

    out = func.vmap(lambda row, scalar: row * scalar)(x, y)

    expected = np.arange(6).reshape(3, 2) * np.arange(3)[:, None]
    np.testing.assert_allclose(_numpy(out), expected)


def test_out_dims_moves_the_batch_axis():
    x = tp.tensor(np.arange(6, dtype=np.float64).reshape(3, 2))

    out = func.vmap(lambda row: row * 2, out_dims=1)(x)

    assert tuple(out.shape) == (2, 3)
    np.testing.assert_allclose(_numpy(out), (np.arange(6).reshape(3, 2) * 2).T)


def test_out_dims_negative():
    x = tp.ones(3, 2)

    out = func.vmap(lambda row: row * 2, out_dims=-1)(x)

    assert tuple(out.shape) == (2, 3)


def test_out_dims_tuple_for_multiple_outputs():
    x = tp.ones(3, 2)

    vector, scalar = func.vmap(
        lambda row: (row, row.sum()), out_dims=(0, 0)
    )(x)

    assert tuple(vector.shape) == (3, 2)
    assert tuple(scalar.shape) == (3,)


def test_single_sample_batch():
    x = tp.ones(1, 2)

    out = func.vmap(lambda row: row + 1)(x)

    assert tuple(out.shape) == (1, 2)
    np.testing.assert_allclose(_numpy(out), np.full((1, 2), 2.0))


def test_empty_batch():
    x = tp.ones(0, 2)

    out = func.vmap(lambda row: row + 1)(x)

    assert tuple(out.shape) == (0, 2)
    assert _numpy(out).size == 0


def test_scalar_per_sample_output():
    x = tp.tensor(np.arange(6, dtype=np.float64).reshape(3, 2))

    out = func.vmap(lambda row: row.sum())(x)

    np.testing.assert_allclose(_numpy(out), np.arange(6).reshape(3, 2).sum(axis=1))


def test_matches_manual_loop():
    rng = np.random.default_rng(0)
    matrix = rng.standard_normal((4, 3))
    weights = rng.standard_normal((3, 2))
    x = tp.tensor(matrix)

    out = func.vmap(lambda row: row @ tp.tensor(weights))(x)

    np.testing.assert_allclose(_numpy(out), matrix @ weights)


def test_gradients_flow_to_the_input():
    x = tp.ones(3, requires_grad=True)

    out = func.vmap(lambda row: (row * row).sum())(x)
    out.sum().backward()

    np.testing.assert_allclose(_numpy(x.grad), np.full(3, 2.0))


def test_grad_of_per_sample_loss():
    x = tp.tensor(np.arange(1.0, 4.0), requires_grad=True)

    loss = func.vmap(lambda row: (row ** 3).sum())(x).sum()
    loss.backward()

    np.testing.assert_allclose(_numpy(x.grad), 3.0 * np.arange(1.0, 4.0) ** 2)


def test_nested_vmap():
    x = tp.ones(2, 3)

    out = func.vmap(func.vmap(lambda value: value + 1))(x)

    np.testing.assert_allclose(_numpy(out), np.full((2, 3), 2.0))


def test_nested_vmap_matches_a_single_map():
    rng = np.random.default_rng(1)
    matrix = rng.standard_normal((2, 3))
    x = tp.tensor(matrix)

    nested = func.vmap(func.vmap(lambda value: value * 3))(x)
    flat = func.vmap(lambda value: value * 3)(x)

    np.testing.assert_allclose(_numpy(nested), _numpy(flat))


def test_nested_vmap_with_out_dims():
    x = tp.ones(2, 3)

    out = func.vmap(func.vmap(lambda value: value + 1), out_dims=1)(x)

    assert tuple(out.shape) == (3, 2)
    np.testing.assert_allclose(_numpy(out), np.full((3, 2), 2.0))


def test_chunk_vmap_equals_vmap():
    rng = np.random.default_rng(2)
    matrix = rng.standard_normal((5, 2))
    x = tp.tensor(matrix)

    chunked = func.chunk_vmap(lambda row: row * 2, chunks=2)(x)
    plain = func.vmap(lambda row: row * 2)(x)

    np.testing.assert_allclose(_numpy(chunked), _numpy(plain))
    np.testing.assert_allclose(_numpy(chunked), matrix * 2)


def test_vmap_chunk_size_equals_vmap():
    x = tp.tensor(np.arange(10, dtype=np.float64).reshape(5, 2))

    chunked = func.vmap(lambda row: row + 1, chunk_size=2)(x)
    plain = func.vmap(lambda row: row + 1)(x)

    np.testing.assert_allclose(_numpy(chunked), _numpy(plain))


def test_randomness_error_is_the_default():
    with pytest.raises(RuntimeError, match="randomness=error"):
        func.vmap(lambda row: tp.rand(2))(tp.ones(3))


def test_randomness_same_broadcasts_one_draw():
    with tp.random.fork_rng(devices=[]):
        tp.manual_seed(7)
        out = func.vmap(lambda row: tp.rand(2), randomness="same")(tp.ones(4))

    rows = _numpy(out)
    for other in rows[1:]:
        np.testing.assert_allclose(other, rows[0])


def test_randomness_different_draws_per_sample():
    tp.manual_seed(11)
    out = _numpy(func.vmap(lambda row: tp.rand(3), randomness="different")(tp.ones(4)))

    assert out.shape == (4, 3)
    assert len({tuple(np.round(row, 6)) for row in out}) == 4


def test_linear_layer_math_with_matmul():
    # The mapped computation is expressed with matmul so the batching rule
    # dispatches it; the layer semantics are the same as an unbatched call.
    tp.manual_seed(3)
    weight = tp.randn(2, 3)
    bias = tp.randn(2)
    matrix = np.random.default_rng(3).standard_normal((4, 3)).astype(np.float32)
    x = tp.tensor(matrix)

    out = func.vmap(lambda row: row @ weight.T + bias)(x)
    expected = np.stack(
        [
            _numpy(tp.tensor(row) @ weight.T + bias)
            for row in matrix
        ]
    )

    np.testing.assert_allclose(_numpy(out), expected, atol=1e-6)


def test_kwargs_are_passed():
    x = tp.ones(3)

    out = func.vmap(lambda row, scale=1.0: row * scale)(x, scale=2.0)

    np.testing.assert_allclose(_numpy(out), np.full(3, 2.0))


def test_in_place_kernels_are_not_available():
    with pytest.raises(NotImplementedError, match="add_"):
        func.vmap(lambda row: row.add_(1))(tp.ones(3, 2))


def test_mismatched_batch_sizes_are_rejected():
    with pytest.raises(ValueError, match="same size in the mapped dimension"):
        func.vmap(lambda a, b: a + b)(tp.ones(3), tp.ones(4))


def test_in_dims_length_must_match_the_inputs():
    with pytest.raises(ValueError, match="in_dims is not compatible"):
        func.vmap(lambda a: a, in_dims=(0, 0))(tp.ones(3))


def test_in_dims_list_is_rejected():
    with pytest.raises(ValueError, match="in_dims to be an int or a tuple"):
        func.vmap(lambda a: a, in_dims=[0])(tp.ones(3, 2))


def test_zero_dimensional_input_is_rejected():
    with pytest.raises(ValueError, match="dimensionality 0"):
        func.vmap(lambda value: value * 2)(tp.tensor(3.0))


def test_in_dim_out_of_range_is_rejected():
    with pytest.raises(ValueError, match="in_dim=5"):
        func.vmap(lambda a: a, in_dims=5)(tp.ones(3, 2))


def test_out_dim_out_of_range_is_rejected():
    with pytest.raises(ValueError, match="out_dim=5"):
        func.vmap(lambda a: a * 2, out_dims=5)(tp.ones(3, 2))


def test_out_dims_list_is_rejected():
    with pytest.raises(ValueError, match="out_dims is not compatible"):
        func.vmap(lambda a: a * 2, out_dims=[1])(tp.ones(3, 2))


def test_out_dim_out_of_range_for_a_scalar_output():
    with pytest.raises(ValueError, match="out_dim=1"):
        func.vmap(lambda a: a.sum(), out_dims=1)(tp.ones(3, 2))


def test_non_tensor_output_is_rejected():
    with pytest.raises(ValueError, match="non-Tensor"):
        func.vmap(lambda a: a.shape)(tp.ones(3, 2))


def test_chunk_size_must_be_positive():
    with pytest.raises(ValueError, match="chunk_size"):
        func.vmap(lambda a: a * 2, chunk_size=0)(tp.ones(3, 2))


def test_chunk_vmap_chunks_must_be_positive():
    with pytest.raises(ValueError, match="chunks should be greater than 0"):
        func.chunk_vmap(lambda a: a * 2, chunks=0)(tp.ones(3, 2))


def test_randomness_value_is_validated():
    with pytest.raises(RuntimeError, match="Only allowed values for randomness"):
        func.vmap(lambda a: a * 2, randomness="bogus")(tp.ones(3))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
