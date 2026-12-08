"""Complex tensor construction, decompositions and arithmetic.

Complex support is checked along three axes:

* the real/imaginary decomposition (``real``, ``imag``, ``view_as_real``,
  ``view_as_complex``) preserves the scalar layout and narrows the dtype;
* elementwise math matches a NumPy reference computed in double precision;
* gradients flow through the complex autograd path with the expected
  conjugation convention.
"""

import numpy as np
import pytest

import tensorplay as tp


def _numpy(tensor):
    return tensor.cpu().numpy()


def _complex(real, imag, dtype=tp.complex64):
    return tp.complex(
        tp.tensor(real, dtype=tp.float32 if dtype == tp.complex64 else tp.float64),
        tp.tensor(imag, dtype=tp.float32 if dtype == tp.complex64 else tp.float64),
    )


SAMPLE = ([1.0, 3.0, -2.0], [2.0, -1.0, 0.5])
NUMPY_SAMPLE = np.array([1 + 2j, 3 - 1j, -2 + 0.5j], dtype=np.complex64)


@pytest.mark.parametrize("dtype", [tp.complex64, tp.complex128])
def test_construction_and_decomposition(dtype):
    tensor = _complex(*SAMPLE, dtype=dtype)
    assert tensor.dtype == dtype
    np.testing.assert_allclose(_numpy(tensor), NUMPY_SAMPLE.astype(_numpy(tensor).dtype))

    real = tp.real(tensor)
    imag = tp.imag(tensor)
    real_dtype = tp.float32 if dtype == tp.complex64 else tp.float64
    assert real.dtype == real_dtype
    assert imag.dtype == real_dtype
    np.testing.assert_allclose(_numpy(real), NUMPY_SAMPLE.real.astype(_numpy(real).dtype))
    np.testing.assert_allclose(_numpy(imag), NUMPY_SAMPLE.imag.astype(_numpy(imag).dtype))


def test_real_and_imaginary_of_real_input():
    real_input = tp.tensor([1.0, -2.0])
    np.testing.assert_array_equal(_numpy(tp.real(real_input)), _numpy(real_input))
    np.testing.assert_array_equal(_numpy(tp.imag(real_input)), [0.0, 0.0])


@pytest.mark.parametrize("dtype", [tp.complex64, tp.complex128])
def test_view_as_real_roundtrip(dtype):
    tensor = _complex(*SAMPLE, dtype=dtype)
    pairs = tp.view_as_real(tensor)
    real_dtype = tp.float32 if dtype == tp.complex64 else tp.float64
    assert pairs.dtype == real_dtype
    assert tuple(pairs.shape) == (3, 2)
    np.testing.assert_allclose(_numpy(pairs[:, 0]), _numpy(tp.real(tensor)))
    np.testing.assert_allclose(_numpy(pairs[:, 1]), _numpy(tp.imag(tensor)))

    restored = tp.view_as_complex(pairs)
    assert restored.dtype == dtype
    np.testing.assert_allclose(_numpy(restored), _numpy(tensor))


def test_view_as_real_rejects_real_input():
    with pytest.raises(RuntimeError):
        tp.view_as_real(tp.ones(2))


def test_view_as_complex_requires_last_dimension_of_two():
    with pytest.raises(RuntimeError):
        tp.view_as_complex(tp.ones(2, 3))


def test_conj_matches_numpy():
    tensor = _complex(*SAMPLE)
    np.testing.assert_allclose(_numpy(tp.conj(tensor)), np.conj(NUMPY_SAMPLE))
    np.testing.assert_allclose(_numpy(tp.conj_physical(tensor)), np.conj(NUMPY_SAMPLE))


def test_conj_of_real_is_identity():
    real_input = tp.tensor([1.0, -2.0])
    np.testing.assert_array_equal(_numpy(tp.conj(real_input)), _numpy(real_input))


def test_abs_is_magnitude():
    tensor = _complex(*SAMPLE)
    magnitude = tensor.abs()
    assert magnitude.dtype == tp.float32
    np.testing.assert_allclose(_numpy(magnitude), np.abs(NUMPY_SAMPLE), rtol=1e-6)


def test_angle_matches_numpy():
    tensor = _complex(*SAMPLE)
    angle = tp.angle(tensor)
    assert angle.dtype == tp.float32
    np.testing.assert_allclose(_numpy(angle), np.angle(NUMPY_SAMPLE), rtol=1e-6)


def test_polar_inverts_abs_and_angle():
    tensor = _complex(*SAMPLE)
    restored = tp.polar(tensor.abs(), tp.angle(tensor))
    assert restored.dtype == tp.complex64
    np.testing.assert_allclose(_numpy(restored), _numpy(tensor), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "operator,reference",
    [
        ("add", np.add),
        ("sub", np.subtract),
        ("mul", np.multiply),
        ("div", np.divide),
    ],
)
def test_binary_arithmetic(operator, reference):
    left = _complex(*SAMPLE)
    right = _complex([0.5, -1.0, 2.0], [1.0, 2.0, -0.5])
    result = getattr(tp, operator)(left, right)
    assert result.dtype == tp.complex64
    np.testing.assert_allclose(
        _numpy(result), reference(NUMPY_SAMPLE, _numpy(right)), rtol=1e-5
    )


def test_multiplication_by_real_scalar():
    tensor = _complex(*SAMPLE)
    result = tensor * 2.0
    assert result.dtype == tp.complex64
    np.testing.assert_allclose(_numpy(result), NUMPY_SAMPLE * 2.0, rtol=1e-6)


def test_division_by_real_scalar():
    tensor = _complex(*SAMPLE)
    np.testing.assert_allclose(_numpy(tensor / 2.0), NUMPY_SAMPLE / 2.0, rtol=1e-6)


def test_negation_and_sum():
    tensor = _complex(*SAMPLE)
    np.testing.assert_allclose(_numpy(-tensor), -NUMPY_SAMPLE, rtol=1e-6)
    assert tensor.sum().dtype == tp.complex64
    np.testing.assert_allclose(tensor.sum().item(), NUMPY_SAMPLE.sum(), rtol=1e-6)
    np.testing.assert_allclose(tensor.mean().item(), NUMPY_SAMPLE.mean(), rtol=1e-6)


def test_matmul():
    left = tp.eye(2, dtype=tp.complex64) * (1 + 1j)
    right = tp.ones(2, 2, dtype=tp.complex64) * (1 - 1j)
    result = left.matmul(right)
    expected = np.eye(2, dtype=np.complex64) * (1 + 1j) @ np.ones((2, 2), dtype=np.complex64) * (1 - 1j)
    assert result.dtype == tp.complex64
    np.testing.assert_allclose(_numpy(result), expected, rtol=1e-6)


def test_shape_operations_preserve_complex():
    tensor = tp.arange(6, dtype=tp.float32).to(tp.complex64)
    assert tensor.reshape(2, 3).dtype == tp.complex64
    assert tensor.reshape(2, 3).transpose(0, 1).dtype == tp.complex64
    assert tensor.reshape(2, 3).permute(1, 0).dtype == tp.complex64
    assert tensor.reshape(2, 3)[0].dtype == tp.complex64


def test_equality_is_supported_ordering_is_not():
    tensor = _complex(*SAMPLE)
    assert (tensor == tensor).dtype == tp.bool
    assert (tensor == tensor).tolist() == [True, True, True]
    with pytest.raises(NotImplementedError):
        tensor < tensor


def test_is_complex_predicate():
    assert tp.is_complex(_complex(*SAMPLE))
    assert not tp.is_complex(tp.ones(2))


def test_numpy_roundtrip():
    tensor = _complex(*SAMPLE)
    array = _numpy(tensor)
    restored = tp.from_numpy(array)
    assert restored.dtype == tp.complex64
    np.testing.assert_allclose(_numpy(restored), array)


def test_complex_autograd_gradient():
    real = tp.tensor(SAMPLE[0]).requires_grad_(True)
    imag = tp.tensor(SAMPLE[1]).requires_grad_(True)
    tensor = tp.complex(real, imag)
    (tensor * tp.conj(tensor)).sum().real.backward()
    # The squared magnitude differentiates to twice the value itself.
    np.testing.assert_allclose(_numpy(real.grad), 2 * np.array(SAMPLE[0], dtype=np.float32))
    np.testing.assert_allclose(_numpy(imag.grad), 2 * np.array(SAMPLE[1], dtype=np.float32))
