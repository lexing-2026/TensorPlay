"""Array-protocol round trips and the requires-grad guard.

These checks do not depend on any other array library: the conversion target
is real ``numpy`` and the error text is this project's own.
"""

import numpy as real_np
import pytest

import tensorplay as tp


def test_numpy_conversion_returns_a_numpy_array():
    tensor = tp.ones((2, 2))

    array = tensor.numpy()

    assert isinstance(array, real_np.ndarray)
    assert array.shape == (2, 2)
    assert real_np.all(array == 1)


def test_numpy_conversion_does_not_copy_the_values_into_the_wrong_dtype():
    tensor = tp.tensor([[1.0, 2.0], [3.0, 4.0]])

    array = tensor.numpy()

    assert array.dtype == real_np.float32
    real_np.testing.assert_array_equal(array, [[1.0, 2.0], [3.0, 4.0]])


def test_numpy_conversion_rejects_a_tensor_that_requires_grad():
    tensor = tp.ones((2, 2), requires_grad=True)

    with pytest.raises(RuntimeError, match="Can't call numpy\\(\\) on Tensor that requires grad"):
        tensor.numpy()


def test_detached_tensor_converts():
    tensor = tp.ones((2, 2), requires_grad=True)

    array = tensor.detach().numpy()

    assert isinstance(array, real_np.ndarray)
    assert real_np.all(array == 1)


def test_as_tensor_accepts_a_numpy_array():
    array = real_np.array([[1.0, 2.0], [3.0, 4.0]], dtype=real_np.float32)

    tensor = tp.as_tensor(array)

    real_np.testing.assert_array_equal(tensor.numpy(), array)
