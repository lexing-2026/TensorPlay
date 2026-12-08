"""Statistics and products for the numpy-compatible array type.

The reference values are computed by ``numpy`` on the same numbers.  Where
the shape conventions deliberately differ the test compares the values through
a flat view and documents the shape in the test itself.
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
    assert real_np.allclose(got, want, rtol=1e-6, atol=1e-9), (got, want)


def _check_values(got, want):
    """Compare the selected numbers, allowing a leading axis of length one."""

    got = _array(got).reshape(-1)
    want = real_np.asarray(want).reshape(-1)
    assert real_np.allclose(got, want, rtol=1e-6, atol=1e-9), (got, want)


A = real_np.array([1.0, 2.0, 3.0])
B = real_np.array([4.0, 5.0, 6.0])
M = real_np.arange(6.0).reshape(2, 3)


def test_dot_products():
    _check(np.dot(np.array(A), np.array(B)), real_np.dot(A, B))
    _check(np.dot(np.array(M), np.array(A)), real_np.dot(M, A))
    _check(
        np.dot(np.array(M), np.array(M.reshape(3, 2))),
        real_np.dot(M, M.reshape(3, 2)),
    )


def test_vdot_and_inner():
    _check(np.vdot(np.array(A), np.array(B)), real_np.vdot(A, B))
    _check(np.inner(np.array(A), np.array(B)), real_np.inner(A, B))


def test_outer_product():
    _check(np.outer(np.array(A), np.array(B)), real_np.outer(A, B))


def test_matmul():
    _check(
        np.matmul(np.array(M), np.array(M.reshape(3, 2))),
        real_np.matmul(M, M.reshape(3, 2)),
    )


def test_tensordot():
    _check(
        np.tensordot(np.array(M), np.array(M.reshape(3, 2)), axes=1),
        real_np.tensordot(M, M.reshape(3, 2), axes=1),
    )


def test_kron_product():
    _check(np.kron(np.array(A), np.array(B)), real_np.kron(A, B))


def test_trace():
    matrix = real_np.arange(9.0).reshape(3, 3)

    _check(np.trace(np.array(matrix)), real_np.trace(matrix))
    _check(np.trace(np.array(matrix), offset=1), real_np.trace(matrix, offset=1))


def test_cross_product():
    _check(np.cross(np.array(A), np.array(B)), real_np.cross(A, B))


@pytest.mark.parametrize("mode", ["full", "same", "valid"])
def test_convolve(mode):
    _check(
        np.convolve(np.array(A), np.array(B), mode=mode),
        real_np.convolve(A, B, mode=mode),
    )


@pytest.mark.parametrize("mode", ["full", "same", "valid"])
def test_correlate(mode):
    _check(
        np.correlate(np.array(A), np.array(B), mode=mode),
        real_np.correlate(A, B, mode=mode),
    )


def test_gcd_and_lcm():
    first = real_np.array([12, 18])
    second = real_np.array([8, 24])

    _check(np.gcd(np.array(first), np.array(second)), real_np.gcd(first, second))
    _check(np.lcm(np.array(first), np.array(second)), real_np.lcm(first, second))


def test_diff():
    _check(np.diff(np.array(A)), real_np.diff(A))
    _check(np.diff(np.array(A), n=2), real_np.diff(A, n=2))


def test_gradient():
    values = real_np.array([1.0, 2.0, 4.0, 7.0])

    _check(np.gradient(np.array(values)), real_np.gradient(values))


def test_cumulative_operations():
    _check(np.cumsum(np.array(M)), real_np.cumsum(M))
    _check(np.cumsum(np.array(M), axis=0), real_np.cumsum(M, axis=0))
    _check(np.cumprod(np.array(A)), real_np.cumprod(A))


def test_average_with_and_without_weights():
    _check(np.average(np.array(M)), real_np.average(M))
    _check(np.average(np.array(M), axis=0), real_np.average(M, axis=0))

    weights = real_np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    _check(
        np.average(np.array(M), weights=np.array(weights)),
        real_np.average(M, weights=weights),
    )


def test_cov_and_corrcoef():
    _check(np.cov(np.array(M)), real_np.cov(M))
    _check(np.corrcoef(np.array(M)), real_np.corrcoef(M))


def test_std_and_var():
    _check(np.std(np.array(M)), real_np.std(M))
    _check(np.std(np.array(M), ddof=1), real_np.std(M, ddof=1))
    _check(np.var(np.array(M), axis=1), real_np.var(M, axis=1))


def test_ptp():
    _check(np.ptp(np.array(M)), real_np.ptp(M))
    _check(np.ptp(np.array(M), axis=0), real_np.ptp(M, axis=0))


def test_count_nonzero():
    values = real_np.array([[0.0, 1.0, 0.0], [2.0, 0.0, 3.0]])

    _check(np.count_nonzero(np.array(values)), real_np.count_nonzero(values))
    _check(
        np.count_nonzero(np.array(values), axis=1),
        real_np.count_nonzero(values, axis=1),
    )


def test_percentile_values():
    # A scalar level keeps a length-one leading axis in this namespace.
    _check_values(np.percentile(np.array(M), 25), real_np.percentile(M, 25))
    _check(np.percentile(np.array(M), 50, axis=0), real_np.percentile(M, 50, axis=0))


def test_percentile_of_several_levels():
    _check(
        np.percentile(np.array(M), [25, 50, 75]),
        real_np.percentile(M, [25, 50, 75]),
    )


def test_quantile_values():
    _check_values(np.quantile(np.array(M), 0.3), real_np.quantile(M, 0.3))
    _check(
        np.quantile(np.array(M), [0.25, 0.75], axis=0),
        real_np.quantile(M, [0.25, 0.75], axis=0),
    )


def test_percentile_method():
    _check_values(
        np.percentile(np.array(M), 40, method="lower"),
        real_np.percentile(M, 40, method="lower"),
    )


def test_median():
    _check_values(np.median(np.array(M)), real_np.median(M))
    _check(np.median(np.array(M), axis=0), real_np.median(M, axis=0))


def test_histogram_with_a_bin_count():
    values = real_np.arange(6.0).reshape(2, 3)

    counts, edges = np.histogram(np.array(values), bins=3)
    want_counts, want_edges = real_np.histogram(values, bins=3)

    _check(counts, want_counts)
    _check(edges, want_edges)


def test_histogram_with_explicit_edges():
    values = real_np.arange(6.0).reshape(2, 3)
    bins = real_np.array([0.0, 2.0, 4.0, 6.0])

    counts, edges = np.histogram(np.array(values), bins=np.array(bins))
    want_counts, want_edges = real_np.histogram(values, bins=bins)

    _check(counts, want_counts)
    _check(edges, want_edges)


def test_histogram_density():
    values = real_np.arange(6.0).reshape(2, 3)

    counts, edges = np.histogram(np.array(values), bins=3, density=True)
    want_counts, want_edges = real_np.histogram(values, bins=3, density=True)

    _check(counts, want_counts)
    _check(edges, want_edges)


def test_histogram2d_with_explicit_bin_counts():
    first = real_np.array([1.0, 2.0, 3.0])
    second = real_np.array([1.0, 2.0, 3.0])

    counts, x_edges, y_edges = np.histogram2d(
        np.array(first), np.array(second), bins=[2, 2]
    )
    want_counts, want_x, want_y = real_np.histogram2d(
        first, second, bins=[2, 2]
    )

    _check(counts, want_counts)
    _check(x_edges, want_x)
    _check(y_edges, want_y)


def test_histogramdd_with_explicit_bin_counts():
    sample = real_np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])

    counts, edges = np.histogramdd(np.array(sample), bins=[2, 2])
    want_counts, want_edges = real_np.histogramdd(sample, bins=[2, 2])

    _check(counts, want_counts)
    assert len(edges) == len(want_edges)
    for edge, want_edge in zip(edges, want_edges):
        _check(edge, want_edge)


def test_bincount():
    values = real_np.array([0, 1, 1, 3])

    _check(np.bincount(np.array(values)), real_np.bincount(values))
    _check(
        np.bincount(np.array(values), minlength=6),
        real_np.bincount(values, minlength=6),
    )


def test_bincount_with_weights():
    values = real_np.array([0, 1, 1, 3])
    weights = real_np.array([0.5, 1.0, 2.0, 3.0])

    _check(
        np.bincount(np.array(values), np.array(weights)),
        real_np.bincount(values, weights),
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
