"""einsum: the values it produces, the layout it hands back, and what it says
when it is misused.

The cases follow the shapes of the upstream test suite one for one: a hand
written battery over vectors / matrices / higher ranks / diagonals / ellipsis,
the subscript-list spelling, randomly generated equations, the output layout,
corner cases with scalars and empty dimensions, and the error messages.
"""

import random

import numpy as np
import pytest
import torch

import tensorplay as tp


DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


def _np(t):
    return t.detach().cpu().numpy()


def _tp(array, device, dtype=None):
    a = np.asarray(array) if dtype is None else np.asarray(array, dtype=dtype)
    return tp.tensor(a).to(device)


def _ref(array, device):
    return torch.tensor(np.asarray(array)).to(device)


def _randn(shape, dtype, seed):
    rng = np.random.RandomState(seed)
    if np.dtype(dtype).kind == "c":
        return (rng.randn(*shape) + 1j * rng.randn(*shape)).astype(dtype)
    return rng.randn(*shape).astype(dtype)


def _strided(shape, dtype, seed):
    """A value whose elements are not laid out in row-major order."""
    base = _randn(tuple(3 * s for s in shape), dtype, seed)
    return base[::3, ::3][:, : shape[1]] if len(shape) == 2 else base


def _check(device, *args, rtol=None, atol=None):
    """The same call through both implementations, compared element by element.

    Tensors are written as plain arrays so that one description of a call
    feeds both sides.
    """
    kind = np.result_type(*[a.dtype for a in args if isinstance(a, np.ndarray)])
    if rtol is None:
        rtol = 1e-12 if np.dtype(kind).itemsize > 8 else 1e-4
    if atol is None:
        atol = 1e-12 if np.dtype(kind).itemsize > 8 else 1e-4
    got_args, ref_args = [], []
    for a in args:
        if isinstance(a, np.ndarray):
            got_args.append(_tp(a, device))
            ref_args.append(_ref(a, device))
        else:
            got_args.append(a)
            ref_args.append(a)
    got = _np(tp.einsum(*got_args))
    want = _np(torch.einsum(*ref_args))
    assert got.shape == want.shape, (got.shape, want.shape)
    np.testing.assert_allclose(got, want, rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# The hand written battery.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_einsum_battery(device, dtype):
    x = _randn((5,), dtype, 1)
    y = _randn((7,), dtype, 2)
    A = _randn((3, 5), dtype, 3)
    B = _randn((2, 5), dtype, 4)
    C = _randn((2, 3, 5), dtype, 5)
    D = _randn((2, 5, 7), dtype, 6)
    E = _randn((7, 9), dtype, 7)
    F = _randn((2, 3, 3, 5), dtype, 8)
    G = _randn((5, 4, 6), dtype, 9)
    H = _randn((4, 4), dtype, 10)
    I = _randn((2, 3, 2), dtype, 11)

    # Vector operations
    _check(device, "i->", x)                     # sum
    _check(device, "i,i->", x, x)                # dot
    _check(device, "i,i->i", x, x)               # element-wise product
    _check(device, "i,j->ij", x, y)              # outer

    # Matrix operations
    _check(device, "ij->ji", A)                  # transpose
    _check(device, "ij->j", A)                   # row sum
    _check(device, "ij->i", A)                   # column sum
    _check(device, "ij,ij->ij", A, A)            # element-wise product
    _check(device, "ij,j->i", A, x)              # matrix times vector
    _check(device, "ij,kj->ik", A, B)            # matrix product
    _check(device, "ij,ab->ijab", A, E)          # matrix outer product

    # Tensor operations
    _check(device, "Aij,Ajk->Aik", C, D)         # batched matrix product
    _check(device, "ijk,jk->i", C, A)            # rank-three times matrix
    _check(device, "aij,jk->aik", D, E)
    _check(device, "abCd,dFg->abCFg", F, G)      # two rank-four operands
    _check(device, "ijk,jk->ik", C, A)           # with a repeated index
    _check(device, "ijk,jk->ij", C, A)
    _check(device, "ijk,ik->j", C, B)            # non contiguous operands
    _check(device, "ijk,ik->jk", C, B)

    # Diagonals
    _check(device, "ii", H)                      # trace
    _check(device, "ii->i", H)                   # diagonal
    _check(device, "iji->j", I)                  # diagonal of a rank-three value
    _check(device, "ngrg...->nrg...", _randn((2, 1, 3, 1, 4), dtype, 12))

    # Ellipsis
    _check(device, "i...->...", H)
    _check(device, "ki,...k->i...", A.T, B)
    _check(device, "k...,jk->...", A.T, B)
    _check(device, "...ik, ...j -> ...ij", C, x)
    _check(device, "Bik,k...j->i...j", C, _randn((5, 3), dtype, 13))
    _check(device, "i...j, ij... -> ...ij", C, _randn((2, 5, 2, 3), dtype, 14))

    # Bilinear form with operands that are not contiguous
    l = _strided((5, 10), dtype, 15)
    r = _strided((5, 20), dtype, 16)
    w = _randn((15, 10, 20), dtype, 17)
    _check(device, "bn,anm,bm->ba", l, w, r)

    # Strided operands
    _check(device, "bn,Anm,bm->bA", l[:, ::2], w[:, ::2, ::2], r[:, ::2])

    # Several operands at once
    _check(device, "...,be,b...,beg,gi,bc...->bi...", A, B, C, D, E, F)


# ---------------------------------------------------------------------------
# The subscript list spelling.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_einsum_sublist_format(device, dtype):
    x = _randn((5,), dtype, 21)
    y = _randn((7,), dtype, 22)
    A = _randn((3, 5), dtype, 23)
    B = _randn((2, 5), dtype, 24)
    C = _randn((2, 1, 3, 1, 4), dtype, 25)

    _check(device, x, [0])
    _check(device, x, [0], [])
    _check(device, x, [0], y, [1], [0, 1])
    _check(device, A, [0, 1], [1, 0])
    _check(device, A, [0, 1], x, [1], [0])
    _check(device, A, [0, 1], B, [2, 1])
    _check(device, A, [0, 1], B, [2, 1], [0, 2])
    _check(device, C, [0, 1, 2, 1, Ellipsis], [0, 2, 1, Ellipsis])
    _check(device, A.T, [0, 1], B, [Ellipsis, 0])
    _check(device, A.T, [0, 1], B, [Ellipsis, 0], [1, Ellipsis])
    _check(device, A.T, [0, Ellipsis], B, [1, 0], [Ellipsis])

    # Bilinear form with operands that are not contiguous, subscripts above 25
    l = _strided((5, 10), dtype, 26)
    r = _strided((5, 20), dtype, 27)
    w = _randn((15, 10, 20), dtype, 28)
    _check(device, l, [40, 41], w, [2, 41, 50], r, [40, 50], [40, 2])


# ---------------------------------------------------------------------------
# Randomly generated equations.
# ---------------------------------------------------------------------------

def _label_name(label):
    if label == ...:
        return "..."
    if label < 26:
        return chr(ord("A") + label)
    return chr(ord("a") + label - 26)


def _generate(rng, n_labels=5, min_ops=1, max_ops=4, min_dims=1, max_dims=3,
              min_size=1, max_size=8, max_out_dim=3, enable_diagonals=True,
              ellipsis_prob=0.5, broadcasting_prob=0.1, dtype=np.float64,
              seed=0):
    """One random call: (arglist for the equation form, arglist for the lists).

    Operands are built with the labels they were given, so a label repeated
    inside one operand really does name a diagonal, and a size of one among
    shared labels really does broadcast.
    """
    all_labels = list(range(52))
    rng.shuffle(all_labels)
    possible = all_labels[:n_labels]
    label_size = {label: int(rng.randint(min_size, max_size + 1)) for label in range(52)}
    ell_pool = [int(rng.randint(min_size, max_size + 1))
                for _ in range(max(1, max_dims - min_dims))]

    operands, sublists = [], []
    ell_size = 0
    valid_labels = set()
    for _ in range(int(rng.randint(min_ops, max_ops))):
        n_dim = int(rng.randint(min_dims, max_dims))
        if enable_diagonals:
            labels = [possible[int(rng.randint(0, len(possible)))] for _ in range(n_dim)]
        else:
            labels = [possible[i] for i in rng.permutation(len(possible))[:n_dim]]
        valid_labels.update(labels)
        shape = [label_size[label] for label in labels]
        # Broadcasting is a property of a label, not of one position: every
        # place the label appears inside an operand has to end up the same
        # size, or the operand would be asking for two sizes at once.
        broadcast_labels = {
            label for label in set(labels) if rng.rand() < broadcasting_prob
        }
        for k, label in enumerate(labels):
            if label in broadcast_labels:
                shape[k] = 1
        sublist = list(labels)
        if n_dim < max_dims and rng.rand() < ellipsis_prob:
            ell_num_dim = int(rng.randint(1, max_dims - n_dim + 1))
            ell_size = max(ell_size, ell_num_dim)
            ell_shape = ell_pool[-ell_num_dim:]
            ell_index = int(rng.randint(0, n_dim))
            shape[ell_index:ell_index] = ell_shape
            sublist.insert(ell_index, ...)
        operands.append(_randn(tuple(shape), dtype, seed + len(operands)))
        sublists.append(sublist)
    return operands, sublists, valid_labels, ell_size, rng


@pytest.mark.parametrize("device", ["cpu"])
def test_einsum_random(device):
    rng = np.random.RandomState(20240607)
    random.seed(20240607)
    max_out_dim = 3

    for i in range(500):
        operands, sublists, valid_labels, ell_size, rng = _generate(
            rng, dtype=np.float64, seed=1000 * i
        )
        equation = ",".join("".join(_label_name(l) for l in s) for s in sublists)

        # Equation form, then the list form, both without an explicit output.
        _check(device, equation, *operands)
        args = [v for pair in zip(operands, sublists) for v in pair]
        _check(device, *args)

        # An explicit output: a random subset of the labels that appear, with
        # the ellipsis (when one is in play) allowed anywhere in it.
        num_out = int(rng.randint(0, min(max_out_dim, len(valid_labels)) + 1)) - ell_size
        out_sublist = []
        if num_out > 0:
            picked = rng.permutation(sorted(valid_labels))[:num_out]
            out_sublist = [int(l) for l in picked]
        out_sublist.insert(random.randint(0, len(out_sublist)), ...)
        explicit = equation + "->" + "".join(_label_name(l) for l in out_sublist)
        _check(device, explicit, *operands)
        _check(device, *args, out_sublist)


# ---------------------------------------------------------------------------
# The layout of the answer.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES)
def test_einsum_output_layout(device):
    """A product written with the output's own order comes back laid out that way.

    The answer has to be usable as the matrix product it stands for, down to
    the strides: a reordering view of some other buffer would read the same
    numbers and still be a different piece of memory, which the callers that
    go on to write into it would notice.
    """
    batch, in_dim, out_dim = 2, 3, 5
    x = _tp(_randn((batch, in_dim), np.float32, 31), device)
    w = _tp(_randn((out_dim, in_dim), np.float32, 32), device)

    result = tp.einsum("fd,bd->bf", w, x)
    expected = x.matmul(w.t())
    np.testing.assert_allclose(_np(result), _np(expected), rtol=1e-5, atol=1e-5)
    assert result.is_contiguous()
    assert tuple(result.stride()) == tuple(expected.stride())


# ---------------------------------------------------------------------------
# Corner cases.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES)
def test_einsum_corner_cases(device):
    def check(equation, *operands, expected_output):
        tensors = [
            _tp(operand, device, np.float32) if not isinstance(operand, tuple)
            else _tp(_randn(operand, np.float32, 41), device, np.float32)
            for operand in operands
        ]
        output = tp.einsum(equation, tensors)
        np.testing.assert_allclose(
            _np(output).reshape(np.shape(expected_output)).tolist()
            if np.shape(_np(output)) != np.shape(expected_output) else _np(output),
            np.asarray(expected_output, dtype=np.float32),
            rtol=1e-6, atol=1e-6,
        )

    # Equation variations that name no dimension at all
    check(" ", 1, expected_output=1)
    check(" -> ", 1, expected_output=1)
    check(" , ", 2, 2, expected_output=4)
    check(" , , ", 2, 2, 2, expected_output=8)
    check(" , -> ", 2, 2, expected_output=4)
    check(" i ", [1], expected_output=[1])
    check(" i -> ", [1], expected_output=1)
    check(" i -> i ", [1], expected_output=[1])
    check(" i , i ", [2], [2], expected_output=4)
    check(" i , i -> i ", [2], [2], expected_output=[4])

    # Dimensions of size zero
    check("i", [], expected_output=[])
    check(" i j -> j", [[], []], expected_output=[])
    check("ij->i", [[], []], expected_output=[0.0, 0.0])
    check(" i j k  ,  k  -> i j ", (3, 0, 6), (6,), expected_output=[[], [], []])

    # Broadcasting
    check("i,j", [2], [1, 2], expected_output=[[2, 4]])
    check("i,ij->ij", [1, 2], [[1, 2, 3], [2, 3, 4]], expected_output=[[1, 2, 3], [4, 6, 8]])

    # Ellipsis broadcasting
    check("...", 1, expected_output=1)
    check("...->", 1, expected_output=1)
    check("...->...", 1, expected_output=1)
    check("...", [1], expected_output=[1])
    check("...->", [1], expected_output=1)
    check("z...->z", [1], expected_output=[1])
    check("Z...->...Z", [1], expected_output=[1])
    check("...a->", [[2], [4]], expected_output=6)
    check("a...b->ab", [[[1], [2]], [[3], [4]]], expected_output=[[3], [7]])


# ---------------------------------------------------------------------------
# Messages.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES)
def test_einsum_error_cases(device):
    def check(*args, regex, exception=RuntimeError):
        def convert(a):
            if isinstance(a, (np.ndarray, np.generic)):
                return _tp(a, device, np.float32)
            if isinstance(a, (list, tuple)):
                return [convert(v) for v in a]
            return a

        converted = [convert(a) for a in args]
        with pytest.raises(exception, match=r"einsum\(\):.*" + regex):
            tp.einsum(*converted)

    x = _randn((2,), np.float32, 51)
    y = _randn((2, 3), np.float32, 52)

    check("", [], regex=r"at least one operand", exception=ValueError)
    check(". ..", [x], regex=r"found \'.\' for operand 0 that is not part of any ellipsis")
    check("... ...", [x], regex=r"found \'.\' for operand 0 for which an ellipsis was already found")
    check("1", [x], regex=r"invalid subscript given at index 0")
    check(",", [x], regex=r"fewer operands were provided than specified in the equation")
    check("", [x, x], regex=r"more operands were provided than specified in the equation")
    check(
        "", [x],
        regex=r"the number of subscripts in the equation \(0\) does not match the number "
        r"of dimensions \(1\) for operand 0 and no ellipsis was given",
    )
    check(
        "ai", [x],
        regex=r"the number of subscripts in the equation \(2\) does not match the number "
        r"of dimensions \(1\) for operand 0 and no ellipsis was given",
    )
    check(
        "ai...", [x],
        regex=r"the number of subscripts in the equation \(2\) is more than the number "
        r"of dimensions \(1\) for operand 0",
    )
    check("a->... .", [x], regex=r"found \'.\' for output but an ellipsis \(\.\.\.\) was already found")
    check("a->..", [x], regex=r"found \'.\' for output that is not part of any ellipsis \(\.\.\.\)")
    check("a->1", [x], regex=r"invalid subscript given at index 3")
    check("a->aa", [x], regex=r"output subscript a appears more than once in the output")
    check("a->i", [x], regex=r"output subscript i does not appear in the equation for any input operand")
    check("aa", [y], regex=r"subscript a is repeated for operand 0 but the sizes don\'t match, 3 != 2")
    check("...,...", [x, y], regex=r"does not broadcast")
    check("a,a", [x, _randn((3,), np.float32, 53)], regex=r"does not broadcast")
    check(
        "a, ba", [x, y],
        regex=r"subscript a has size 3 for operand 1 which does not broadcast with previously"
        r" seen size 2",
    )

    check(_tp(x, device, np.float32), [-1],
          regex=r"not within the valid range \[0, 52\)", exception=ValueError)
    check(_tp(x, device, np.float32), [52],
          regex=r"not within the valid range \[0, 52\)", exception=ValueError)
