"""The numpy-compatible surface: array algebra checked against real numpy.

``tensorplay._numpy`` re-implements the numpy module namespace on top of
tensorplay tensors, so every function has a reference answer that is computed
directly by numpy.  The checks below walk the namespace by family: creation,
element-wise maths, reductions, shape manipulation, selection, linear algebra,
random and the transforms.
"""

import numpy as real_np
import pytest

import tensorplay._numpy as np


def _close(got, want, rtol=1e-5, atol=1e-7):
    got = real_np.asarray(got.tolist() if hasattr(got, "tolist") else got)
    want = real_np.asarray(want.tolist() if hasattr(want, "tolist") else want)
    return real_np.allclose(got, want, rtol=rtol, atol=atol, equal_nan=True)


def _check(got, want, rtol=1e-5, atol=1e-7):
    assert _close(got, want, rtol=rtol, atol=atol), (got, want)


# ---- creation --------------------------------------------------------------

def test_zeros_ones_full_and_eye():
    _check(np.zeros((2, 3)), real_np.zeros((2, 3)))
    _check(np.ones((3,)), real_np.ones((3,)))
    _check(np.full((2, 2), 4.5), real_np.full((2, 2), 4.5))
    _check(np.eye(3), real_np.eye(3))
    _check(np.identity(4), real_np.identity(4))


def test_eye_offsets():
    for offset in (-2, -1, 0, 1, 2):
        _check(np.eye(4, k=offset), real_np.eye(4, k=offset))


def test_linspace_logspace_and_geomspace():
    _check(np.linspace(0.0, 1.0, 6), real_np.linspace(0.0, 1.0, 6))
    _check(np.linspace(2.0, -1.0, 5), real_np.linspace(2.0, -1.0, 5))
    _check(np.logspace(0.0, 3.0, 5), real_np.logspace(0.0, 3.0, 5))
    _check(np.geomspace(1.0, 16.0, 5), real_np.geomspace(1.0, 16.0, 5))


def test_arange_forms():
    _check(np.arange(5), real_np.arange(5))
    _check(np.arange(2, 9, 3), real_np.arange(2, 9, 3))
    _check(np.arange(1.5, 3.0, 0.25), real_np.arange(1.5, 3.0, 0.25))


def test_astype_and_asarray():
    a = np.array([1.5, 2.5])
    _check(a.astype("float32"), real_np.array([1.5, 2.5], dtype="float32"))
    b = np.asarray(real_np.array([[1, 2], [3, 4]], dtype="int64"))
    _check(b, real_np.array([[1, 2], [3, 4]], dtype="int64"))


def test_can_cast_and_result_type():
    assert np.can_cast("float32", "float64")
    assert not np.can_cast("float64", "float32")
    got = np.result_type("float32", "int64")
    want = real_np.result_type(real_np.float32, real_np.int64)
    assert got.name == want.name


def test_finfo_and_iinfo():
    assert np.finfo("float32").eps == real_np.finfo(real_np.float32).eps
    assert np.iinfo("int32").max == real_np.iinfo(real_np.int32).max
    assert np.finfo("float64").max == real_np.finfo(real_np.float64).max


# ---- element-wise maths ----------------------------------------------------

def test_unary_ufuncs():
    x = real_np.array([0.25, 0.5, 1.5, 4.0])
    a = np.array(x)
    for name in ("sqrt", "exp", "log", "sin", "cos", "tan", "arctan",
                 "sinh", "cosh", "tanh", "square"):
        _check(getattr(np, name)(a), getattr(real_np, name)(x), rtol=1e-5)


def test_binary_ufuncs_broadcast():
    x = real_np.array([[1.0, 2.0], [3.0, 4.0]])
    y = real_np.array([0.5, 2.0])
    a, b = np.array(x), np.array(y)
    _check(a + b, x + y)
    _check(a - b, x - y)
    _check(a * b, x * y)
    _check(a / b, x / y)
    _check(a ** b, x ** y)


def test_power_mod_and_divmod():
    a = np.array([5.0, -5.0, 7.0])
    b = np.array([2.0, 3.0, 4.0])
    xa = real_np.array([5.0, -5.0, 7.0])
    xb = real_np.array([2.0, 3.0, 4.0])
    _check(np.mod(a, b), real_np.mod(xa, xb))
    _check(np.fmod(a, b), real_np.fmod(xa, xb))
    quotient, remainder = np.divmod(a, b)
    q_want, r_want = real_np.divmod(xa, xb)
    _check(quotient, q_want)
    _check(remainder, r_want)


def test_comparisons_and_logical_operators():
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([2.0, 2.0, 2.0])
    xa = real_np.array([1.0, 2.0, 3.0])
    xb = real_np.array([2.0, 2.0, 2.0])
    for name in ("equal", "not_equal", "less", "less_equal", "greater",
                 "greater_equal"):
        _check(getattr(np, name)(a, b), getattr(real_np, name)(xa, xb))
    _check(np.logical_and(a < b, b > 1.0), real_np.logical_and(xa < xb, xb > 1.0))
    _check(np.logical_not(a == b), real_np.logical_not(xa == xb))


def test_bitwise_operators_on_whole_numbers():
    a = np.array([0b1100, 0b1010], dtype="int32")
    b = np.array([0b1010, 0b0110], dtype="int32")
    xa = real_np.array([0b1100, 0b1010], dtype="int32")
    xb = real_np.array([0b1010, 0b0110], dtype="int32")
    _check(a & b, real_np.bitwise_and(xa, xb))
    _check(a | b, real_np.bitwise_or(xa, xb))
    _check(a ^ b, real_np.bitwise_xor(xa, xb))
    _check(~a, real_np.invert(xa))


def test_round_clip_and_nan_to_num():
    x = real_np.array([-1.7, -0.2, 0.4, 1.6])
    a = np.array(x)
    _check(np.round(a), real_np.round(x))
    _check(np.clip(a, -1.0, 1.0), real_np.clip(x, -1.0, 1.0))
    y = real_np.array([real_np.nan, real_np.inf, -real_np.inf, 1.0])
    _check(np.nan_to_num(np.array(y)), real_np.nan_to_num(y))


# ---- reductions ------------------------------------------------------------

def test_sum_and_prod_over_axes():
    x = real_np.arange(12, dtype=real_np.float64).reshape(3, 4)
    a = np.array(x)
    for axis in (None, 0, 1):
        _check(np.sum(a, axis=axis), real_np.sum(x, axis=axis))
        _check(np.prod(a, axis=axis), real_np.prod(x, axis=axis))


def test_mean_std_var_over_axes():
    x = real_np.arange(12, dtype=real_np.float64).reshape(3, 4) * 0.5
    a = np.array(x)
    for axis in (None, 0, 1):
        _check(np.mean(a, axis=axis), real_np.mean(x, axis=axis))
        _check(np.std(a, axis=axis), real_np.std(x, axis=axis))
        _check(np.var(a, axis=axis), real_np.var(x, axis=axis))


def test_cumulative_accumulations():
    x = real_np.array([1.0, 2.0, 3.0, 4.0])
    a = np.array(x)
    _check(np.cumsum(a), real_np.cumsum(x))
    _check(np.cumprod(a), real_np.cumprod(x))
    matrix = real_np.array([[1.0, 2.0], [3.0, 4.0]])
    m = np.array(matrix)
    _check(np.cumsum(m, axis=0), real_np.cumsum(matrix, axis=0))
    _check(np.cumsum(m, axis=1), real_np.cumsum(matrix, axis=1))


def test_extrema_and_their_indices():
    x = real_np.array([[3.0, 1.0, 4.0], [1.0, 5.0, 9.0]])
    a = np.array(x)
    for axis in (None, 0, 1):
        _check(np.min(a, axis=axis), real_np.min(x, axis=axis))
        _check(np.max(a, axis=axis), real_np.max(x, axis=axis))
        _check(np.amin(a, axis=axis), real_np.amin(x, axis=axis))
        _check(np.amax(a, axis=axis), real_np.amax(x, axis=axis))
        _check(np.ptp(a, axis=axis), real_np.ptp(x, axis=axis))
    for axis in (None, 0, 1):
        assert np.argmax(a, axis=axis).tolist() == real_np.argmax(x, axis=axis).tolist()
        assert np.argmin(a, axis=axis).tolist() == real_np.argmin(x, axis=axis).tolist()


def test_boolean_reductions():
    x = real_np.array([[0.0, 1.0], [2.0, 0.0]])
    a = np.array(x)
    _check(np.any(a, axis=0), real_np.any(x, axis=0))
    _check(np.all(a, axis=0), real_np.all(x, axis=0))
    assert np.count_nonzero(a) == real_np.count_nonzero(x)
    assert np.count_nonzero(a, axis=1).tolist() == real_np.count_nonzero(
        x, axis=1).tolist()


def test_average_with_weights():
    x = real_np.array([1.0, 2.0, 3.0])
    weights = real_np.array([1.0, 1.0, 2.0])
    _check(np.average(np.array(x), weights=np.array(weights)),
           real_np.average(x, weights=weights))


def test_median_and_percentiles():
    x = real_np.array([[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]])
    a = np.array(x)
    _check(np.median(a), real_np.median(x))
    _check(np.median(a, axis=0), real_np.median(x, axis=0))
    _check(np.quantile(a, 0.25), real_np.quantile(x, 0.25))
    _check(np.percentile(a, 75), real_np.percentile(x, 75))


# ---- shape manipulation ----------------------------------------------------

def test_reshape_ravel_and_flatten():
    x = real_np.arange(12).reshape(3, 4)
    a = np.array(x)
    _check(a.reshape(4, 3), x.reshape(4, 3))
    _check(np.reshape(a, (2, 6)), real_np.reshape(x, (2, 6)))
    _check(np.ravel(a), real_np.ravel(x))
    _check(a.flatten(), x.flatten())


def test_transpose_swapaxes_and_moveaxis():
    x = real_np.arange(24).reshape(2, 3, 4)
    a = np.array(x)
    _check(np.transpose(a, (2, 0, 1)), real_np.transpose(x, (2, 0, 1)))
    _check(np.swapaxes(a, 0, 2), real_np.swapaxes(x, 0, 2))
    _check(np.moveaxis(a, 0, -1), real_np.moveaxis(x, 0, -1))


def test_squeeze_expand_and_atleast():
    x = real_np.zeros((1, 3, 1))
    a = np.array(x)
    assert np.squeeze(a).shape == real_np.squeeze(x).shape
    assert np.expand_dims(a, 0).shape == real_np.expand_dims(x, 0).shape
    assert np.atleast_1d(np.array(3.0)).shape == real_np.atleast_1d(3.0).shape
    assert np.atleast_2d(np.array([1.0, 2.0])).shape == real_np.atleast_2d(
        [1.0, 2.0]).shape
    assert np.atleast_3d(np.array([[1.0, 2.0]])).shape == real_np.atleast_3d(
        [[1.0, 2.0]]).shape


def test_flip_and_rotation():
    x = real_np.arange(12).reshape(3, 4)
    a = np.array(x)
    _check(np.flip(a), real_np.flip(x))
    _check(np.flip(a, axis=1), real_np.flip(x, axis=1))
    _check(np.flipud(a), real_np.flipud(x))
    _check(np.fliplr(a), real_np.fliplr(x))
    for k in (1, 2, 3):
        _check(np.rot90(a, k), real_np.rot90(x, k))


def test_broadcast_to_and_broadcast_arrays():
    a = np.array([1.0, 2.0, 3.0])
    x = real_np.array([1.0, 2.0, 3.0])
    _check(np.broadcast_to(a, (2, 3)), real_np.broadcast_to(x, (2, 3)))
    pair = np.broadcast_arrays(a, np.array([[1.0], [2.0]]))
    ref = real_np.broadcast_arrays(x, real_np.array([[1.0], [2.0]]))
    for got, want in zip(pair, ref):
        _check(got, want)


def test_tile_and_repeat():
    a = np.array([[1.0, 2.0]])
    x = real_np.array([[1.0, 2.0]])
    _check(np.tile(a, (3, 2)), real_np.tile(x, (3, 2)))
    _check(np.repeat(a, 2, axis=0), real_np.repeat(x, 2, axis=0))
    _check(np.repeat(a, 3), real_np.repeat(x, 3))


def test_pad_constant_keeps_the_edge_mode_unimplemented():
    a = np.array([1.0, 2.0])
    x = real_np.array([1.0, 2.0])
    _check(np.pad(a, (1, 2), mode="constant", constant_values=0.0),
           real_np.pad(x, (1, 2), mode="constant", constant_values=0.0))
    with pytest.raises(NotImplementedError):
        np.pad(a, (1, 1), mode="edge")


def test_diagonal_trace_and_diagflat():
    x = real_np.arange(9).reshape(3, 3)
    a = np.array(x)
    _check(np.diagonal(a), real_np.diagonal(x))
    _check(np.trace(a), real_np.trace(x))
    _check(np.diagflat(np.array([1, 2, 3])), real_np.diagflat([1, 2, 3]))
    _check(np.diag(a), real_np.diag(x))


# ---- joining and splitting -------------------------------------------------

def test_concatenate_and_stack():
    x1 = real_np.array([[1.0, 2.0]])
    x2 = real_np.array([[3.0, 4.0]])
    a1, a2 = np.array(x1), np.array(x2)
    _check(np.concatenate([a1, a2], axis=0), real_np.concatenate([x1, x2], 0))
    _check(np.vstack([a1, a2]), real_np.vstack([x1, x2]))
    _check(np.hstack([a1, a2]), real_np.hstack([x1, x2]))
    _check(np.stack([a1, a2], axis=1), real_np.stack([x1, x2], axis=1))
    _check(np.column_stack([a1[0], a2[0]]),
           real_np.column_stack([x1[0], x2[0]]))


def test_split_family():
    x = real_np.arange(12).reshape(3, 4)
    a = np.array(x)
    for got, want in zip(np.split(a, 3), real_np.split(x, 3)):
        _check(got, want)
    for got, want in zip(np.hsplit(a, 2), real_np.hsplit(x, 2)):
        _check(got, want)
    for got, want in zip(np.vsplit(a, 3), real_np.vsplit(x, 3)):
        _check(got, want)
    for got, want in zip(np.array_split(a, 5), real_np.array_split(x, 5)):
        _check(got, want)


# ---- selection and searching ----------------------------------------------

def test_where_and_choose():
    condition = real_np.array([[True, False], [False, True]])
    x = real_np.array([[1.0, 2.0], [3.0, 4.0]])
    _check(np.where(np.array(condition), np.array(x), 0.0),
           real_np.where(condition, x, 0.0))
    choices = [real_np.array([1.0, 2.0]), real_np.array([3.0, 4.0])]
    index = real_np.array([0, 1])
    _check(np.choose(np.array(index), [np.array(c) for c in choices]),
           real_np.choose(index, choices))


def test_nonzero_and_argwhere():
    x = real_np.array([[0, 1], [2, 0]])
    a = np.array(x)
    got = np.nonzero(a)
    want = real_np.nonzero(x)
    for g, w in zip(got, want):
        assert g.tolist() == w.tolist()
    assert np.argwhere(a).tolist() == real_np.argwhere(x).tolist()
    assert np.flatnonzero(a).tolist() == real_np.flatnonzero(x).tolist()


def test_sort_argsort_and_searchsorted():
    x = real_np.array([3.0, 1.0, 2.0])
    a = np.array(x)
    _check(np.sort(a), real_np.sort(x))
    assert np.argsort(a).tolist() == real_np.argsort(x).tolist()
    ordered = np.array(real_np.array([1.0, 2.0, 3.0]))
    probes = np.array([0.0, 1.5, 4.0])
    assert np.searchsorted(ordered, probes).tolist() == real_np.searchsorted(
        real_np.array([1.0, 2.0, 3.0]), real_np.array([0.0, 1.5, 4.0])).tolist()


def test_unique_and_bincount():
    x = real_np.array([2, 1, 2, 3, 1, 2])
    a = np.array(x)
    _check(np.unique(a), real_np.unique(x))
    weights = real_np.array([1, 1, 1, 2, 1, 1])
    _check(np.bincount(np.array(x), weights=np.array(weights)),
           real_np.bincount(x, weights=weights))


def test_take_and_put():
    x = real_np.array([10.0, 20.0, 30.0, 40.0])
    a = np.array(x)
    indices = real_np.array([3, 0, 2])
    _check(np.take(a, np.array(indices)), real_np.take(x, indices))
    target = np.array(x)
    np.put(target, np.array(indices), np.array([1.0, 2.0, 3.0]))
    want = x.copy()
    real_np.put(want, indices, [1.0, 2.0, 3.0])
    _check(target, want)


def test_clip_and_rounding_helpers():
    x = real_np.array([-0.6, 0.4, 1.5])
    a = np.array(x)
    _check(np.floor(a), real_np.floor(x))
    _check(np.ceil(a), real_np.ceil(x))
    _check(np.trunc(a), real_np.trunc(x))


# ---- linear algebra --------------------------------------------------------

def test_dot_matmul_and_einsum():
    x = real_np.array([[1.0, 2.0], [3.0, 4.0]])
    y = real_np.array([[0.0, 1.0], [1.0, 0.0]])
    a, b = np.array(x), np.array(y)
    _check(np.dot(a, b), real_np.dot(x, y))
    _check(np.matmul(a, b), real_np.matmul(x, y))
    _check(np.einsum("ij,jk->ik", a, b),
           real_np.einsum("ij,jk->ik", x, y))
    _check(np.inner(a, b), real_np.inner(x, y))
    _check(np.outer(a.reshape(-1), b.reshape(-1)), real_np.outer(x, y))


def test_tensordot_and_kron():
    x = real_np.array([[1.0, 2.0], [3.0, 4.0]])
    y = real_np.array([1.0, 2.0])
    _check(np.tensordot(np.array(x), np.array(y), axes=1),
           real_np.tensordot(x, y, axes=1))
    _check(np.kron(np.array(x), np.array(y)), real_np.kron(x, y))


def test_linalg_norms():
    x = real_np.array([[1.0, -2.0], [3.0, 4.0]])
    a = np.array(x)
    for order in (1, 2, real_np.inf, -real_np.inf, "fro"):
        _check(np.linalg.norm(a, order), [real_np.linalg.norm(x, order)])


def test_linalg_solve_and_inverse():
    x = real_np.array([[2.0, 1.0], [1.0, 3.0]])
    rhs = real_np.array([1.0, 2.0])
    a, b = np.array(x), np.array(rhs)
    _check(np.linalg.solve(a, b), real_np.linalg.solve(x, rhs))
    _check(np.linalg.inv(a), real_np.linalg.inv(x))
    _check(np.linalg.det(a), [real_np.linalg.det(x)])


def test_linalg_eig_and_svd():
    x = real_np.array([[2.0, 1.0], [1.0, 2.0]])
    a = np.array(x)
    values, vectors = np.linalg.eigh(a)
    want_values, want_vectors = real_np.linalg.eigh(x)
    _check(values, want_values)
    _check(np.abs(vectors), real_np.abs(want_vectors))
    singular = np.linalg.svd(a, compute_uv=False)
    _check(singular, real_np.linalg.svd(x, compute_uv=False))


def test_linalg_cholesky_and_rank():
    x = real_np.array([[4.0, 2.0], [2.0, 3.0]])
    a = np.array(x)
    _check(np.linalg.cholesky(a), real_np.linalg.cholesky(x))
    assert np.linalg.matrix_rank(a) == real_np.linalg.matrix_rank(x)


# ---- random and transforms -------------------------------------------------

def test_seeded_random_is_reproducible():
    np.random.seed(1234)
    first = np.random.rand(3, 4)
    np.random.seed(1234)
    second = np.random.rand(3, 4)
    _check(first, second)
    assert ((first >= 0.0) & (first < 1.0)).all()


def test_random_families_report_shape():
    np.random.seed(7)
    assert tuple(np.random.randn(2, 3).shape) == (2, 3)
    assert tuple(np.random.randint(0, 5, (4,)).shape) == (4,)
    assert tuple(np.random.uniform(-1.0, 1.0, (5,)).shape) == (5,)
    assert tuple(np.random.normal(0.0, 1.0, (2, 2)).shape) == (2, 2)


def test_shuffle_preserves_the_elements():
    np.random.seed(11)
    values = np.arange(10)
    result = np.random.shuffle(values)
    assert result is None
    assert sorted(values.tolist()) == list(range(10))


def test_round_trip_transforms():
    x = real_np.array([1.0, 2.0, 3.0, 4.0])
    a = np.array(x)
    spectrum = np.fft.rfft(a)
    _check(np.fft.irfft(spectrum, n=4), x, rtol=1e-5)
    _check(np.fft.fft(np.fft.ifft(a)).real, x, rtol=1e-5)


def test_comparison_helpers():
    x = real_np.array([1.0, 2.0, 3.0])
    a = np.array(x)
    assert np.allclose(a, np.array(x))
    assert not np.allclose(a, np.array([1.0, 2.0, 9.0]))
    assert np.array_equal(a, np.array(x))
    assert np.array_equiv(np.array(1.0), np.array([1.0, 1.0]))
    _check(np.isclose(a, np.array([1.0, 2.0, 3.5])),
           real_np.isclose(x, [1.0, 2.0, 3.5]))


def test_diff_and_gradient():
    x = real_np.array([1.0, 4.0, 9.0, 16.0])
    a = np.array(x)
    _check(np.diff(a), real_np.diff(x))
    _check(np.diff(a, n=2), real_np.diff(x, n=2))
    _check(np.gradient(a), real_np.gradient(x))


def test_histogram_and_meshgrid():
    x = real_np.array([0.1, 0.4, 0.6, 0.9])
    got_counts, got_edges = np.histogram(np.array(x), bins=2, range=(0.0, 1.0))
    want_counts, want_edges = real_np.histogram(x, bins=2, range=(0.0, 1.0))
    _check(got_counts, want_counts)
    _check(got_edges, want_edges)

    axes = real_np.array([1.0, 2.0])
    other = real_np.array([3.0, 4.0, 5.0])
    grids = np.meshgrid(np.array(axes), np.array(other), indexing="ij")
    want = real_np.meshgrid(axes, other, indexing="ij")
    for got, ref in zip(grids, want):
        _check(got, ref)
