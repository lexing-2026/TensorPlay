"""Legacy linear-algebra entry points.

The norm aliases, ``matrix_H``, the two error sums and the Householder QR
trio predate the ``linalg`` namespace.  They are still part of the public
surface, so the suite checks them against their NumPy definitions and the
Householder identities instead of the newer spellings.
"""

import numpy as np
import pytest

import tensorplay as tp


def _tensor(array):
    return tp.tensor(np.asarray(array, dtype=np.float64))


def _numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _assert_close(actual, expected, *, rtol=1e-12, atol=1e-12):
    np.testing.assert_allclose(_numpy(actual), _numpy(expected),
                               rtol=rtol, atol=atol)


# ---- nuclear_norm ----------------------------------------------------------

@pytest.mark.parametrize("shape", [(4, 3), (3, 4), (1, 1), (5, 5)])
def test_nuclear_norm_sums_the_singular_values(shape):
    matrix = np.random.default_rng(0).standard_normal(shape)

    got = tp.nuclear_norm(_tensor(matrix))

    assert got.shape == ()
    _assert_close(got, np.linalg.norm(matrix, "nuc"))


def test_nuclear_norm_batches_over_the_last_two_dimensions():
    batch = np.random.default_rng(1).standard_normal((2, 3, 4))

    got = tp.nuclear_norm(_tensor(batch))

    assert got.shape == (2,)
    _assert_close(got, np.linalg.norm(batch, "nuc", axis=(-2, -1)))


def test_nuclear_norm_honours_keepdim():
    batch = np.random.default_rng(2).standard_normal((3, 2, 4))

    got = tp.nuclear_norm(_tensor(batch), keepdim=True)

    assert got.shape == (3, 1, 1)
    _assert_close(got, np.linalg.norm(batch, "nuc", axis=(-2, -1), keepdims=True))


def test_nuclear_norm_accepts_an_explicit_dimension_pair():
    batch = np.random.default_rng(3).standard_normal((2, 3, 4))

    got = tp.nuclear_norm(_tensor(batch), dim=(1, 2))

    assert got.shape == (2,)
    _assert_close(got, np.linalg.norm(batch, "nuc", axis=(1, 2)))


def test_nuclear_norm_rejects_a_single_dimension():
    with pytest.raises((ValueError, RuntimeError)):
        tp.nuclear_norm(_tensor(np.eye(3)), dim=0)


def test_nuclear_norm_rejects_a_vector():
    with pytest.raises(RuntimeError):
        tp.nuclear_norm(_tensor([1.0, 2.0]))


# ---- frobenius_norm --------------------------------------------------------

@pytest.mark.parametrize("dim,axis", [
    (0, 0),
    (-1, -1),
    ((0, 1), (0, 1)),
    ((-2, -1), (-2, -1)),
])
def test_frobenius_norm_matches_the_euclidean_norm(dim, axis):
    volume = np.random.default_rng(4).standard_normal((2, 3, 4))

    got = tp.frobenius_norm(_tensor(volume), dim)

    _assert_close(got, np.linalg.norm(volume, axis=axis))


@pytest.mark.parametrize("dim,axis", [(1, 1), ((1, 2), (1, 2)), (-2, -2)])
def test_frobenius_norm_honours_keepdim(dim, axis):
    volume = np.random.default_rng(5).standard_normal((2, 3, 4))

    got = tp.frobenius_norm(_tensor(volume), dim, keepdim=True)

    _assert_close(got, np.linalg.norm(volume, axis=axis, keepdims=True))


def test_frobenius_norm_requires_a_dimension():
    with pytest.raises(TypeError):
        tp.frobenius_norm(_tensor(np.eye(3)))


def test_frobenius_norm_rejects_an_out_of_range_dimension():
    with pytest.raises((IndexError, RuntimeError)):
        tp.frobenius_norm(_tensor(np.eye(3)), 5)


# ---- matrix_H --------------------------------------------------------------

def test_matrix_H_transposes_a_real_matrix():
    matrix = np.arange(6, dtype=np.float64).reshape(2, 3)

    got = tp.matrix_H(_tensor(matrix))

    assert got.shape == (3, 2)
    _assert_close(got, matrix.T)


def test_matrix_H_conjugates_a_complex_matrix():
    matrix = np.array([[1 + 2j, 3 - 1j], [4 + 0j, 5 - 2j]])

    got = tp.matrix_H(tp.tensor(matrix))

    _assert_close(got, matrix.conj().T)


def test_matrix_H_keeps_an_integral_dtype():
    matrix = np.array([[1, 2], [3, 4]])

    got = tp.matrix_H(tp.tensor(matrix))

    assert got.dtype == tp.int64
    np.testing.assert_array_equal(_numpy(got), matrix.T)


def test_matrix_H_applied_twice_returns_the_original():
    matrix = np.array([[1 + 2j, 3 - 1j], [4 + 0j, 5 - 2j]])
    operand = tp.tensor(matrix)

    _assert_close(tp.matrix_H(tp.matrix_H(operand)), matrix)


def test_matrix_H_passes_a_scalar_through():
    _assert_close(tp.matrix_H(tp.tensor(3.5)), 3.5)


@pytest.mark.parametrize("shape", [(3,), (2, 2, 2)])
def test_matrix_H_rejects_non_matrices(shape):
    with pytest.raises(RuntimeError):
        tp.matrix_H(_tensor(np.zeros(shape)))


# ---- sum_abs_error / sum_squared_error -------------------------------------

def test_sum_abs_error_totals_every_element():
    left = np.random.default_rng(6).standard_normal((3, 4))
    right = np.random.default_rng(7).standard_normal((3, 4))

    got = tp.sum_abs_error(_tensor(left), _tensor(right))

    _assert_close(got, np.abs(left - right).sum())


def test_sum_squared_error_totals_every_element():
    left = np.random.default_rng(8).standard_normal((3, 4))
    right = np.random.default_rng(9).standard_normal((3, 4))

    got = tp.sum_squared_error(_tensor(left), _tensor(right))

    _assert_close(got, ((left - right) ** 2).sum())


@pytest.mark.parametrize("name,transform", [
    ("sum_abs_error", np.abs),
    ("sum_squared_error", lambda difference: difference ** 2),
])
@pytest.mark.parametrize("dim,axis", [(0, 0), (1, 1), ((0, 1), (0, 1)), ((), None)])
def test_the_error_sums_follow_the_reduction_dimension(name, transform, dim, axis):
    left = np.random.default_rng(10).standard_normal((2, 3))
    right = np.random.default_rng(11).standard_normal((2, 3))
    terms = transform(left - right)

    got = getattr(tp, name)(_tensor(left), _tensor(right), dim=dim)

    expected = terms.sum() if axis is None else terms.sum(axis=axis)
    _assert_close(got, expected)


@pytest.mark.parametrize("name", ["sum_abs_error", "sum_squared_error"])
def test_the_error_sums_honour_keepdim(name):
    left = np.random.default_rng(12).standard_normal((2, 3))
    right = np.random.default_rng(13).standard_normal((2, 3))

    got = getattr(tp, name)(_tensor(left), _tensor(right), dim=1, keepdim=True)

    assert got.shape == (2, 1)


@pytest.mark.parametrize("name", ["sum_abs_error", "sum_squared_error"])
def test_the_error_sums_keep_an_integral_dtype(name):
    left = tp.tensor([[1, 2], [3, 4]], dtype=tp.int32)
    right = tp.tensor([[4, 2], [1, 0]], dtype=tp.int32)

    got = getattr(tp, name)(left, right)

    assert got.dtype == tp.int64


@pytest.mark.parametrize("name", ["sum_abs_error", "sum_squared_error"])
def test_the_error_sums_require_matching_shapes(name):
    with pytest.raises(RuntimeError):
        getattr(tp, name)(_tensor(np.zeros((2, 3))), _tensor(np.zeros(3)))


# ---- Householder QR --------------------------------------------------------

@pytest.mark.parametrize("shape", [(6, 3), (3, 3), (8, 5)])
def test_geqrf_puts_the_triangular_factor_in_the_upper_triangle(shape):
    matrix = np.random.default_rng(14).standard_normal(shape)
    columns = shape[1]

    packed, tau = tp.geqrf(_tensor(matrix))

    assert packed.shape == shape
    assert tau.shape == (columns,)
    _, expected = np.linalg.qr(matrix)
    _assert_close(np.triu(_numpy(packed)[:columns, :columns]), expected)


@pytest.mark.parametrize("shape", [(6, 3), (3, 3), (8, 5)])
def test_orgqr_rebuilds_the_orthonormal_factor(shape):
    matrix = np.random.default_rng(15).standard_normal(shape)

    packed, tau = tp.geqrf(_tensor(matrix))
    got = tp.orgqr(packed, tau)

    expected, _ = np.linalg.qr(matrix)
    assert got.shape == expected.shape
    _assert_close(got, expected)


@pytest.mark.parametrize("shape", [(7, 4), (4, 4), (9, 2)])
def test_orgqr_columns_are_orthonormal(shape):
    matrix = np.random.default_rng(16).standard_normal(shape)

    packed, tau = tp.geqrf(_tensor(matrix))
    orthogonal = _numpy(tp.orgqr(packed, tau))

    np.testing.assert_allclose(orthogonal.T @ orthogonal, np.eye(shape[1]),
                               rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("shape", [(6, 3), (3, 3), (8, 5)])
def test_the_factors_reconstruct_the_input(shape):
    matrix = np.random.default_rng(17).standard_normal(shape)
    columns = shape[1]

    packed, tau = tp.geqrf(_tensor(matrix))
    orthogonal = tp.orgqr(packed, tau)
    triangular = np.triu(_numpy(packed)[:columns, :columns])

    _assert_close(_numpy(orthogonal) @ triangular, matrix)


@pytest.mark.parametrize("transpose", [False, True])
def test_ormqr_applies_the_orthonormal_factor_from_the_left(transpose):
    matrix = np.random.default_rng(18).standard_normal((6, 3))
    other = np.random.default_rng(19).standard_normal((6, 2))

    packed, tau = tp.geqrf(_tensor(matrix))
    got = tp.ormqr(packed, tau, _tensor(other), transpose=transpose)

    full, _ = np.linalg.qr(matrix, mode="complete")
    expected = (full.T if transpose else full) @ other
    _assert_close(got, expected)


@pytest.mark.parametrize("transpose", [False, True])
def test_ormqr_can_apply_the_factor_from_the_right(transpose):
    matrix = np.random.default_rng(20).standard_normal((6, 3))
    other = np.random.default_rng(21).standard_normal((2, 6))

    packed, tau = tp.geqrf(_tensor(matrix))
    got = tp.ormqr(packed, tau, _tensor(other), left=False, transpose=transpose)

    full, _ = np.linalg.qr(matrix, mode="complete")
    expected = other @ (full.T if transpose else full)
    _assert_close(got, expected)


def test_ormqr_batches_over_the_leading_dimension():
    batch = np.random.default_rng(22).standard_normal((3, 5, 2))
    other = np.random.default_rng(23).standard_normal((3, 5, 2))

    packed, tau = tp.geqrf(_tensor(batch))
    got = tp.ormqr(packed, tau, _tensor(other))

    expected = np.stack([np.linalg.qr(matrix, mode="complete")[0] @ vector
                         for matrix, vector in zip(batch, other)])
    _assert_close(got, expected)


def test_orgqr_rejects_a_mismatched_reflector_count():
    packed, _ = tp.geqrf(_tensor(np.random.default_rng(24).standard_normal((5, 3))))

    with pytest.raises(RuntimeError):
        tp.orgqr(packed, tp.zeros(2))


def test_orgqr_rejects_a_wide_input():
    with pytest.raises(RuntimeError):
        tp.orgqr(tp.zeros(2, 4), tp.zeros(2))


def test_ormqr_rejects_an_other_that_does_not_match_the_factor():
    packed, tau = tp.geqrf(_tensor(np.random.default_rng(25).standard_normal((5, 3))))

    with pytest.raises(RuntimeError):
        tp.ormqr(packed, tau, tp.zeros(4, 1))


def test_geqrf_rejects_a_vector():
    with pytest.raises(RuntimeError):
        tp.geqrf(_tensor([1.0, 2.0]))


def test_the_qr_trio_preserves_a_reduced_float_dtype():
    matrix = tp.tensor(np.random.default_rng(26).standard_normal((5, 3)),
                       dtype=tp.float32)

    packed, tau = tp.geqrf(matrix)
    orthogonal = tp.orgqr(packed, tau)

    assert packed.dtype == tp.float32
    assert tau.dtype == tp.float32
    assert orthogonal.dtype == tp.float32
