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
