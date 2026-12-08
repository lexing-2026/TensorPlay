"""Tensor factories: shape, dtype, device, filling and ``out=`` behaviour.

The factory family is the entry point of every computation, so the checks here
are deliberately narrow: each factory must produce the requested shape and
dtype, fill with the documented value, and reuse the storage it is handed
through ``out=``.  Random factories are checked for their range and shape only,
which keeps the suite deterministic without seeding the generator.
"""

import numpy as np
import pytest

import tensorplay as tp


FLOAT_DTYPES = (tp.float16, tp.bfloat16, tp.float32, tp.float64)
INT_DTYPES = (tp.int8, tp.int16, tp.int32, tp.int64)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES + INT_DTYPES)
def test_zeros_ones_full_shape_and_dtype(dtype):
    assert tuple(tp.zeros((2, 3), dtype=dtype).shape) == (2, 3)
    assert tuple(tp.ones((2, 3), dtype=dtype).shape) == (2, 3)
    assert tp.zeros((2, 3), dtype=dtype).dtype == dtype
    assert tp.ones((2, 3), dtype=dtype).dtype == dtype
    assert tp.full((2, 3), 7, dtype=dtype).dtype == dtype


def test_zeros_and_ones_fill_value():
    assert tp.zeros(4).tolist() == [0.0, 0.0, 0.0, 0.0]
    assert tp.ones(4).tolist() == [1.0, 1.0, 1.0, 1.0]
    assert tp.full((2, 2), 3.5).tolist() == [[3.5, 3.5], [3.5, 3.5]]


def test_empty_reports_requested_shape():
    empty = tp.empty((3, 2), dtype=tp.int32)
    assert tuple(empty.shape) == (3, 2)
    assert empty.dtype == tp.int32


def test_scalar_shape():
    zero = tp.zeros(())
    assert tuple(zero.shape) == ()
    assert zero.item() == 0.0
    assert tp.full((), 5).item() == 5


def test_default_dtypes():
    # Floating factories default to single precision, integral ones to int64.
    assert tp.zeros(2).dtype == tp.float32
    assert tp.ones(2).dtype == tp.float32
    assert tp.empty(2).dtype == tp.float32
    assert tp.rand(2).dtype == tp.float32
    assert tp.randn(2).dtype == tp.float32
    assert tp.linspace(0, 1, 3).dtype == tp.float32
    assert tp.eye(2).dtype == tp.float32
    assert tp.arange(3).dtype == tp.int64
    assert tp.randint(0, 3, (2,)).dtype == tp.int64
    assert tp.full((2,), 4).dtype == tp.int64


def test_arange_endpoint_and_step():
    assert tp.arange(5).tolist() == [0, 1, 2, 3, 4]
    assert tp.arange(2, 10, 2).tolist() == [2, 4, 6, 8]
    assert tp.arange(5, 0, -1).tolist() == [5, 4, 3, 2, 1]
    assert tp.arange(0, 1, 0.25).tolist() == [0.0, 0.25, 0.5, 0.75]


def test_arange_excludes_endpoint():
    # A stop that is not reachable by the step is never included.
    assert tp.arange(0, 10, 3).tolist() == [0, 3, 6, 9]


def test_linspace_and_logspace_endpoints():
    lin = tp.linspace(0.0, 1.0, 5)
    assert lin.tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert lin[0].item() == 0.0
    assert lin[-1].item() == 1.0

    log = tp.logspace(0.0, 2.0, 3)
    np.testing.assert_allclose(log.numpy(), [1.0, 10.0, 100.0], rtol=1e-6)


def test_eye_is_identity_and_rectangular():
    assert tp.eye(3).tolist() == [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    rect = tp.eye(2, 3)
    assert tuple(rect.shape) == (2, 3)
    np.testing.assert_array_equal(rect.numpy(), np.eye(2, 3))


@pytest.mark.parametrize("shape", [(4,), (2, 3), (2, 1, 3)])
def test_rand_and_randn_shape_and_bounds(shape):
    uniform = tp.rand(*shape)
    assert tuple(uniform.shape) == shape
    values = uniform.numpy()
    assert (values >= 0.0).all() and (values < 1.0).all()

    normal = tp.randn(*shape)
    assert tuple(normal.shape) == shape
    assert np.isfinite(normal.numpy()).all()


def test_randint_range_and_shape():
    sample = tp.randint(0, 5, (20,), dtype=tp.int64)
    assert tuple(sample.shape) == (20,)
    values = sample.numpy()
    assert (values >= 0).all() and (values < 5).all()


def test_randperm_is_a_permutation():
    perm = tp.randperm(16)
    assert tuple(perm.shape) == (16,)
    assert sorted(perm.tolist()) == list(range(16))


def test_normal_reports_shape():
    assert tuple(tp.normal(0.0, 1.0, (3, 4)).shape) == (3, 4)


@pytest.mark.parametrize(
    "factory",
    [tp.zeros_like, tp.ones_like, tp.empty_like],
)
def test_like_factories_preserve_metadata(factory):
    source = tp.ones((2, 3), dtype=tp.int16)
    result = factory(source)
    assert result.dtype == tp.int16
    assert tuple(result.shape) == (2, 3)


def test_full_like_uses_source_dtype():
    source = tp.ones((2, 2), dtype=tp.int16)
    filled = tp.full_like(source, 9)
    assert filled.dtype == tp.int16
    assert filled.tolist() == [[9, 9], [9, 9]]


def test_new_factories_carry_dtype():
    source = tp.ones(2, dtype=tp.int16)
    assert source.new_zeros(3).dtype == tp.int16
    assert source.new_ones(3).dtype == tp.int16
    assert source.new_empty(3).dtype == tp.int16
    assert source.new_full((3,), 5).dtype == tp.int16
    assert source.new_tensor([1, 2, 3]).dtype == tp.int16


@pytest.mark.parametrize(
    "factory",
    [
        lambda out: tp.zeros(3, out=out),
        lambda out: tp.ones(3, out=out),
        lambda out: tp.full((3,), 2.0, out=out),
        lambda out: tp.arange(0, 3, out=out),
        lambda out: tp.linspace(0, 1, 3, out=out),
        lambda out: tp.eye(3, out=out),
        lambda out: tp.rand(3, out=out),
        lambda out: tp.randn(3, out=out),
    ],
)
def test_out_reuses_storage(factory):
    out = tp.empty(3)
    result = factory(out)
    assert result is out
    assert result.data_ptr() == out.data_ptr()


def test_zeros_accepts_list_shape():
    assert tuple(tp.zeros([2, 3]).shape) == (2, 3)


def test_requires_grad_flag():
    tensor = tp.zeros(3, requires_grad=True)
    assert tensor.requires_grad
    assert tensor.dtype == tp.float32


@pytest.mark.parametrize(
    "bad_call",
    [
        lambda: tp.zeros(-1),
        lambda: tp.ones((2, -3)),
        lambda: tp.eye(-1),
        lambda: tp.arange(0, 1, 0),
        lambda: tp.randint(5, 1, (3,)),
    ],
)
def test_invalid_arguments_raise(bad_call):
    with pytest.raises(RuntimeError):
        bad_call()


def test_from_numpy_and_as_tensor():
    array = np.array([[1, 2], [3, 4]], dtype=np.int32)
    tensor = tp.from_numpy(array)
    assert tensor.dtype == tp.int32
    np.testing.assert_array_equal(tensor.numpy(), array)

    assert tp.as_tensor([1, 2, 3]).dtype == tp.int64
    assert tp.as_tensor(np.array([1.5], dtype=np.float32)).dtype == tp.float32


def test_empty_strided_reports_the_requested_geometry():
    tensor = tp.empty_strided((2, 3), (1, 2))
    assert tuple(tensor.shape) == (2, 3)
    assert tuple(tp.stride(tensor)) == (1, 2)


def test_varargs_size_factories():
    assert tuple(tp.empty(2, 3).shape) == (2, 3)
    assert tuple(tp.zeros(2, 3).shape) == (2, 3)
    assert tuple(tp.ones(2, 3).shape) == (2, 3)
    assert tuple(tp.rand(2, 3).shape) == (2, 3)
    assert tuple(tp.randn(2, 3).shape) == (2, 3)


def test_empty_shape_tuple_builds_a_scalar():
    for factory in (tp.zeros, tp.ones, tp.empty, tp.rand, tp.randn):
        tensor = factory(())
        assert tuple(tensor.shape) == ()
        assert tensor.numel() == 1


def test_full_infers_a_float_dtype_from_a_float_fill():
    filled = tp.full((2,), 1.5)
    assert filled.dtype == tp.float32
    assert filled.tolist() == [1.5, 1.5]


def test_arange_float_bounds_use_the_default_float_dtype():
    got = tp.arange(0.0, 1.0, 0.25)
    assert got.dtype == tp.float32
    np.testing.assert_allclose(got.numpy(), [0.0, 0.25, 0.5, 0.75])
    single = tp.arange(3.0)
    assert single.dtype == tp.float32
    assert single.tolist() == [0.0, 1.0, 2.0]


def test_arange_with_no_reachable_value_is_empty():
    assert tp.arange(0, 0).numel() == 0
    assert tp.arange(3, 0).numel() == 0
    assert tp.arange(0, 5, -1).numel() == 0


def test_arange_accepts_an_explicit_dtype():
    got = tp.arange(0, 4, dtype=tp.float64)
    assert got.dtype == tp.float64
    assert got.tolist() == [0.0, 1.0, 2.0, 3.0]


def test_arange_can_require_a_gradient():
    got = tp.arange(0, 3, 1, dtype=tp.float64, requires_grad=True)
    assert got.requires_grad
    got.sum().backward()
    assert got.grad.tolist() == [1.0, 1.0, 1.0]


def test_arange_of_whole_numbers_cannot_require_a_gradient():
    with pytest.raises(RuntimeError):
        tp.arange(0, 3, requires_grad=True)


def test_linspace_with_one_step_is_the_start():
    got = tp.linspace(2.0, 7.0, 1)
    assert got.numel() == 1
    assert got.item() == 2.0


def test_linspace_descends_when_the_bounds_are_swapped():
    got = tp.linspace(1.0, 0.0, 3)
    np.testing.assert_allclose(got.numpy(), [1.0, 0.5, 0.0])


def test_linspace_honours_an_explicit_dtype():
    got = tp.linspace(0.0, 1.0, 3, dtype=tp.float64)
    assert got.dtype == tp.float64
    np.testing.assert_allclose(got.numpy(), [0.0, 0.5, 1.0])


def test_logspace_accepts_another_base():
    got = tp.logspace(0.0, 3.0, 4, base=2.0)
    np.testing.assert_allclose(got.numpy(), [1.0, 2.0, 4.0, 8.0], rtol=1e-6)


def test_eye_places_ones_along_the_main_diagonal_of_a_wide_rectangle():
    got = tp.eye(2, 4)
    np.testing.assert_array_equal(got.numpy(), np.eye(2, 4))
    assert got.sum().item() == 2.0


def test_eye_accepts_a_tall_rectangle():
    got = tp.eye(4, 2)
    np.testing.assert_array_equal(got.numpy(), np.eye(4, 2))


def test_eye_carries_dtype_and_requires_grad():
    assert tp.eye(2, dtype=tp.float64).dtype == tp.float64
    marked = tp.eye(2, requires_grad=True)
    assert marked.requires_grad


def test_tril_and_triu_default_to_the_main_diagonal():
    data = np.arange(9, dtype=np.float32).reshape(3, 3)
    x = tp.tensor(data.copy())
    np.testing.assert_array_equal(tp.tril(x).numpy(), np.tril(data))
    np.testing.assert_array_equal(tp.triu(x).numpy(), np.triu(data))


def test_tril_and_triu_accept_an_offset():
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    x = tp.tensor(data.copy())
    for offset in (-1, 0, 1):
        np.testing.assert_array_equal(tp.tril(x, offset).numpy(),
                                      np.tril(data, offset))
        np.testing.assert_array_equal(tp.triu(x, offset).numpy(),
                                      np.triu(data, offset))


def test_tril_and_triu_keep_the_dtype():
    x = tp.ones((2, 2), dtype=tp.int32)
    assert tp.tril(x).dtype == tp.int32
    assert tp.triu(x).dtype == tp.int32
    assert tp.tril(tp.ones((2, 2), dtype=tp.bool)).dtype == tp.bool


def test_randint_treats_the_high_bound_as_exclusive():
    values = tp.randint(-3, 3, (200,), dtype=tp.int64).numpy()
    assert (values >= -3).all() and (values < 3).all()


def test_randint_with_an_empty_size_is_empty():
    assert tp.randint(0, 5, (0,)).numel() == 0
    assert tuple(tp.randint(0, 5, (0, 2)).shape) == (0, 2)


def test_randperm_carries_the_requested_dtype():
    perm = tp.randperm(8, dtype=tp.int32)
    assert perm.dtype == tp.int32
    assert sorted(perm.tolist()) == list(range(8))


def test_randperm_of_nothing_is_empty():
    assert tp.randperm(0).numel() == 0


def test_rand_and_randn_build_scalars_from_an_empty_size():
    assert tuple(tp.rand(()).shape) == ()
    assert tuple(tp.randn(()).shape) == ()
    assert 0.0 <= tp.rand(()).item() < 1.0


def test_bernoulli_follows_the_given_probability():
    zeros = tp.bernoulli(tp.zeros(32))
    assert zeros.tolist() == [0.0] * 32
    ones = tp.bernoulli(tp.ones(16))
    assert ones.tolist() == [1.0] * 16


def test_like_factories_accept_a_dtype_override():
    source = tp.ones((2, 3), dtype=tp.int32)
    assert tp.zeros_like(source, dtype=tp.float64).dtype == tp.float64
    assert tp.ones_like(source, dtype=tp.float64).dtype == tp.float64


def test_random_like_factories_keep_the_source_shape():
    source = tp.zeros((2, 3), dtype=tp.int32)
    uniform = tp.rand_like(source, dtype=tp.float64)
    assert tuple(uniform.shape) == (2, 3)
    assert uniform.dtype == tp.float64
    assert ((uniform.numpy() >= 0.0) & (uniform.numpy() < 1.0)).all()

    float_source = tp.zeros((2, 3), dtype=tp.float64)
    normal = tp.randn_like(float_source)
    assert tuple(normal.shape) == (2, 3)
    assert np.isfinite(normal.numpy()).all()

    integers = tp.randint_like(source, 0, 4)
    assert tuple(integers.shape) == (2, 3)
    values = integers.numpy()
    assert (values >= 0).all() and (values < 4).all()


def test_a_normal_like_factory_refuses_a_whole_number_source():
    source = tp.zeros((2, 3), dtype=tp.int32)
    with pytest.raises(NotImplementedError):
        tp.randn_like(source)


def test_new_factories_report_the_requested_shape_and_value():
    source = tp.ones(2, dtype=tp.int16)
    assert tuple(source.new_zeros((3, 2)).shape) == (3, 2)
    filled = source.new_full((2,), 7)
    assert filled.tolist() == [7, 7]
    assert filled.dtype == tp.int16
    assert source.new_empty(0).numel() == 0


def _aligned(values, dtype):
    """A numpy array whose buffer is 64-byte aligned and shares with ``raw``."""
    raw = np.zeros(len(values) + 16, dtype=dtype)
    offset = (-raw.ctypes.data % 64) // raw.itemsize
    view = raw[offset:offset + len(values)]
    view[:] = values
    assert view.ctypes.data % 64 == 0
    return view


def test_from_numpy_shares_the_buffer():
    array = _aligned([1.0, 2.0, 3.0], np.float32)
    tensor = tp.from_numpy(array)
    array[1] = 9.0
    np.testing.assert_array_equal(tensor.numpy(), [1.0, 9.0, 3.0])


def test_as_tensor_shares_when_the_dtype_matches_and_copies_otherwise():
    array = _aligned([1, 2, 3], np.int32)
    shared = tp.as_tensor(array)
    array[0] = 5
    np.testing.assert_array_equal(shared.numpy(), [5, 2, 3])
    converted = tp.as_tensor(array, dtype=tp.float64)
    array[0] = 7
    assert converted.dtype == tp.float64
    assert converted.tolist() == [5.0, 2.0, 3.0]


def test_a_python_sequence_infers_a_dtype():
    assert tp.tensor([1, 2, 3]).dtype == tp.int64
    assert tp.tensor([1.0, 2.0]).dtype == tp.float32
    assert tp.tensor([[1.0, 2.0], [3.0, 4.0]]).dtype == tp.float32


def test_normal_with_tensor_parameters_takes_their_shape():
    mean = tp.zeros(3, 4, dtype=tp.float64)
    std = tp.ones(3, 4, dtype=tp.float64)
    got = tp.normal(mean, std)
    assert tuple(got.shape) == (3, 4)
    assert got.dtype == tp.float64
    # A scalar pair with an explicit size samples that many values.
    assert tuple(tp.normal(0.0, 1.0, (2, 3)).shape) == (2, 3)
