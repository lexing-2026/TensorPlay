"""The linear-algebra namespace checked against real numpy.

Every factorisation is compared entry by entry when its output is unique
(``cholesky``, ``inv``) and by reconstruction when a sign or phase is free
(``eig``, ``svd``, ``qr``).
"""

import numpy as real_np
import pytest

import tensorplay._numpy as np


def _close(got, want, rtol=1e-5, atol=1e-8):
    got = real_np.asarray(got.tolist() if hasattr(got, "tolist") else got)
    want = real_np.asarray(want.tolist() if hasattr(want, "tolist") else want)
    return real_np.allclose(got, want, rtol=rtol, atol=atol, equal_nan=True)


def _check(got, want, rtol=1e-5, atol=1e-8):
    assert _close(got, want, rtol=rtol, atol=atol), (got, want)


def _matrix(values):
    return np.array(real_np.array(values, dtype=real_np.float64))


SPD = [[4.0, 1.0], [1.0, 3.0]]
GENERAL = [[3.0, 1.0], [1.0, 2.0]]
GENERAL_ARRAY = real_np.array(GENERAL)


def test_det_matches_numpy():
    _check(np.linalg.det(_matrix(GENERAL)), real_np.linalg.det(GENERAL_ARRAY))


def test_det_of_a_batch():
    batch = real_np.stack([real_np.eye(2) * 2.0, real_np.eye(2) * 3.0])
    got = np.linalg.det(np.array(batch))
    _check(got, real_np.linalg.det(batch))


def test_det_rejects_a_non_square_matrix():
    with pytest.raises(RuntimeError, match="square"):
        np.linalg.det(np.array(real_np.ones((2, 3))))


def test_slogdet_returns_sign_and_log_abs_det():
    sign, logabs = np.linalg.slogdet(_matrix(GENERAL))
    want_sign, want_log = real_np.linalg.slogdet(GENERAL_ARRAY)
    _check(sign, want_sign)
    _check(logabs, want_log)


def test_inv_matches_numpy():
    _check(np.linalg.inv(_matrix(GENERAL)), real_np.linalg.inv(GENERAL_ARRAY))


def test_inv_times_matrix_is_the_identity():
    inverse = np.linalg.inv(_matrix(GENERAL))
    product = np.matmul(inverse, _matrix(GENERAL))
    _check(product, real_np.eye(2))


def test_inv_rejects_a_singular_matrix():
    singular = _matrix([[1.0, 2.0], [2.0, 4.0]])
    with pytest.raises(RuntimeError, match="singular"):
        np.linalg.inv(singular)


def test_solve_with_a_vector_rhs():
    rhs = real_np.array([1.0, 2.0])
    got = np.linalg.solve(_matrix(GENERAL), np.array(rhs))
    _check(got, real_np.linalg.solve(GENERAL_ARRAY, rhs))


def test_solve_with_a_matrix_rhs():
    rhs = real_np.eye(2)
    got = np.linalg.solve(_matrix(GENERAL), np.array(rhs))
    _check(got, real_np.linalg.solve(GENERAL_ARRAY, rhs))


def test_solve_rejects_a_singular_matrix():
    singular = _matrix([[1.0, 2.0], [2.0, 4.0]])
    with pytest.raises(RuntimeError, match="singular"):
        np.linalg.solve(singular, np.array(real_np.array([1.0, 2.0])))


def test_eigvals_match_numpy_up_to_order():
    got = real_np.asarray(np.linalg.eigvals(_matrix(GENERAL)).tolist())
    want = real_np.linalg.eigvals(GENERAL_ARRAY)
    _check(real_np.sort(got.real), real_np.sort(want.real))


def test_eig_reconstructs_the_matrix():
    values, vectors = np.linalg.eig(_matrix(GENERAL))
    values = real_np.asarray(values.tolist())
    vectors = real_np.asarray(vectors.tolist())

    reconstructed = vectors @ real_np.diag(values) @ real_np.linalg.inv(vectors)
    _check(reconstructed, GENERAL_ARRAY)


def test_eigh_returns_ascending_eigenvalues():
    values, _ = np.linalg.eigh(_matrix(SPD))
    values = real_np.asarray(values.tolist())
    want = real_np.linalg.eigh(real_np.array(SPD))[0]

    _check(values, want)
    assert real_np.all(real_np.diff(values) >= -1e-12)


def test_eigh_vectors_reconstruct_the_matrix():
    values, vectors = np.linalg.eigh(_matrix(SPD))
    values = real_np.asarray(values.tolist())
    vectors = real_np.asarray(vectors.tolist())

    reconstructed = vectors @ real_np.diag(values) @ vectors.T
    _check(reconstructed, real_np.array(SPD))


def test_eigvalsh_matches_numpy():
    _check(np.linalg.eigvalsh(_matrix(SPD)), real_np.linalg.eigvalsh(real_np.array(SPD)))


def test_eigh_honours_the_triangle_argument():
    upper = real_np.array([[2.0, 1.0], [0.0, 2.0]])
    values, _ = np.linalg.eigh(np.array(upper), UPLO="U")
    want, _ = real_np.linalg.eigh(upper, UPLO="U")
    _check(values, want)


def test_cholesky_matches_numpy():
    factor = np.linalg.cholesky(_matrix(SPD))
    want = real_np.linalg.cholesky(real_np.array(SPD))
    _check(factor, want)


def test_cholesky_factor_is_lower_triangular():
    factor = real_np.asarray(np.linalg.cholesky(_matrix(SPD)).tolist())
    assert real_np.allclose(real_np.triu(factor, 1), 0.0)


def test_cholesky_rejects_a_non_positive_definite_matrix():
    indefinite = _matrix([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(RuntimeError, match="positive-definite"):
        np.linalg.cholesky(indefinite)


def test_norm_default_is_the_frobenius_norm():
    _check(np.linalg.norm(_matrix(GENERAL)), real_np.linalg.norm(GENERAL_ARRAY))


@pytest.mark.parametrize("order", [1, 2, real_np.inf, -real_np.inf, "fro", "nuc"])
def test_matrix_norm_orders(order):
    got = np.linalg.norm(_matrix(GENERAL), ord=order)
    want = real_np.linalg.norm(GENERAL_ARRAY, ord=order)
    _check(got, want)


@pytest.mark.parametrize("order", [1, 2, 3, real_np.inf, -real_np.inf])
def test_vector_norm_orders(order):
    vector = real_np.array([1.5, -2.0, 3.5])
    _check(
        np.linalg.norm(np.array(vector), ord=order),
        real_np.linalg.norm(vector, ord=order),
    )


def test_norm_over_an_axis():
    matrix = real_np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    for axis in (0, 1):
        _check(
            np.linalg.norm(np.array(matrix), axis=axis),
            real_np.linalg.norm(matrix, axis=axis),
        )


def test_norm_keepdims():
    matrix = real_np.ones((2, 3))
    _check(
        np.linalg.norm(np.array(matrix), axis=1, keepdims=True),
        real_np.linalg.norm(matrix, axis=1, keepdims=True),
    )


def test_norm_rejects_an_invalid_order():
    with pytest.raises(RuntimeError, match="invalid ord"):
        np.linalg.norm(_matrix(GENERAL), ord=3)


def test_matrix_rank_full_and_deficient():
    _check(np.linalg.matrix_rank(_matrix(GENERAL)), real_np.linalg.matrix_rank(GENERAL_ARRAY))
    deficient = real_np.array([[1.0, 2.0], [2.0, 4.0]])
    _check(
        np.linalg.matrix_rank(np.array(deficient)),
        real_np.linalg.matrix_rank(deficient),
    )


def test_matrix_rank_with_a_tolerance():
    nearly = real_np.array([[1.0, 2.0], [2.0, 4.0 + 1e-3]])
    _check(
        np.linalg.matrix_rank(np.array(nearly), tol=0.1),
        real_np.linalg.matrix_rank(nearly, tol=0.1),
    )


@pytest.mark.parametrize("power", [0, 1, 3, -1, -2])
def test_matrix_power(power):
    got = np.linalg.matrix_power(_matrix(GENERAL), power)
    _check(got, real_np.linalg.matrix_power(GENERAL_ARRAY, power))


def test_cond_default_and_p2():
    _check(np.linalg.cond(_matrix(GENERAL)), real_np.linalg.cond(GENERAL_ARRAY))
    _check(
        np.linalg.cond(_matrix(GENERAL), p=2),
        real_np.linalg.cond(GENERAL_ARRAY, p=2),
    )


def test_pinv_matches_numpy():
    _check(np.linalg.pinv(_matrix(GENERAL)), real_np.linalg.pinv(GENERAL_ARRAY))


def test_pinv_of_a_wide_matrix():
    wide = real_np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    _check(np.linalg.pinv(np.array(wide)), real_np.linalg.pinv(wide))


def test_pinv_satisfies_the_penrose_condition():
    wide = real_np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    pseudo = real_np.asarray(np.linalg.pinv(np.array(wide)).tolist())
    _check(pseudo @ wide @ pseudo, pseudo)


def test_qr_reconstructs_a_tall_matrix():
    tall = real_np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    q, r = np.linalg.qr(np.array(tall))
    q = real_np.asarray(q.tolist())
    r = real_np.asarray(r.tolist())

    _check(q @ r, tall)


def test_qr_reduced_shapes():
    tall = real_np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    q, r = np.linalg.qr(np.array(tall), mode="reduced")
    q = real_np.asarray(q.tolist())
    r = real_np.asarray(r.tolist())

    assert q.shape == (3, 2)
    assert r.shape == (2, 2)
    _check(q.T @ q, real_np.eye(2))


def test_qr_complete_shapes():
    tall = real_np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    q, r = np.linalg.qr(np.array(tall), mode="complete")
    q = real_np.asarray(q.tolist())
    r = real_np.asarray(r.tolist())

    assert q.shape == (3, 3)
    assert r.shape == (3, 2)
    _check(q @ q.T, real_np.eye(3))


def test_qr_rejects_an_unknown_mode():
    with pytest.raises(ValueError, match="mode must be"):
        np.linalg.qr(_matrix(GENERAL), mode="raw")


def test_svd_reconstructs_the_matrix():
    u, singular, vh = np.linalg.svd(_matrix(GENERAL))
    u = real_np.asarray(u.tolist())
    singular = real_np.asarray(singular.tolist())
    vh = real_np.asarray(vh.tolist())

    _check(u @ real_np.diag(singular) @ vh, GENERAL_ARRAY)


def test_svd_singular_values_match_numpy():
    _, singular, _ = np.linalg.svd(_matrix(GENERAL))
    want = real_np.linalg.svd(GENERAL_ARRAY)[1]
    _check(singular, want)


def test_svd_compute_uv_false():
    singular = np.linalg.svd(_matrix(GENERAL), compute_uv=False)
    want = real_np.linalg.svd(GENERAL_ARRAY, compute_uv=False)
    _check(singular, want)


def test_svd_full_matrices_shapes():
    tall = real_np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    u, singular, vh = np.linalg.svd(np.array(tall), full_matrices=True)
    u = real_np.asarray(u.tolist())
    vh = real_np.asarray(vh.tolist())

    assert u.shape == (3, 3)
    assert vh.shape == (2, 2)
    _check(u @ real_np.pad(real_np.diag(real_np.asarray(singular.tolist())), ((0, 1), (0, 0))) @ vh, tall)


def test_lstsq_returns_the_least_squares_solution():
    tall = real_np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    rhs = real_np.array([1.0, 2.0, 5.0])
    solution = np.linalg.lstsq(np.array(tall), np.array(rhs), rcond=None)[0]
    _check(solution, real_np.linalg.lstsq(tall, rhs, rcond=None)[0])


def test_multi_dot_matches_the_chained_product():
    chain = [GENERAL_ARRAY, real_np.array([[1.0, 2.0], [0.0, 1.0]]), GENERAL_ARRAY]
    got = np.linalg.multi_dot([np.array(m) for m in chain])
    _check(got, real_np.linalg.multi_dot(chain))


def test_tensorinv_inverts_the_combined_axes():
    identity = real_np.eye(4).reshape(2, 2, 2, 2)
    got = np.linalg.tensorinv(np.array(identity))
    _check(got, real_np.linalg.tensorinv(identity))


def test_tensorsolve_recovers_the_unknown():
    a = real_np.eye(4).reshape(2, 2, 2, 2)
    b = real_np.array([[1.0, 2.0], [3.0, 4.0]])
    got = np.linalg.tensorsolve(np.array(a), np.array(b))
    _check(got, real_np.linalg.tensorsolve(a, b))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
