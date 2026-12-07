"""Sample-input generators shared by the operator definitions."""

import tensorplay as tp

__all__ = [
    "rand_in",
    "sample_inputs_elementwise_unary",
    "sample_inputs_elementwise_binary",
    "sample_inputs_binary_int",
    "sample_inputs_reduction",
    "sample_inputs_reduction_dim",
    "check_reference",
]


def rand_in(shape, device, dtype, low, high, requires_grad=False):
    """Returns a random tensor uniformly sampled from ``[low, high)``."""
    if dtype == tp.bool:
        t = tp.randint(0, 2, shape, device=device, dtype=tp.int64).to(dtype)
    elif dtype in (tp.complex64, tp.complex128):
        real = (high - low) * tp.rand(*shape, device=device, dtype=tp.float64) + low
        imag = (high - low) * tp.rand(*shape, device=device, dtype=tp.float64) + low
        t = tp.complex(real, imag).to(dtype)
    else:
        t = (high - low) * tp.rand(*shape, device=device, dtype=dtype) + low
    if requires_grad and tp.is_floating_point(t):
        t.requires_grad_(True)
    return t


def _domain(op_info):
    """Returns the sampling interval for an op, defaulting to a safe range."""
    if op_info.domain is not None:
        return op_info.domain
    return (-4.0, 4.0)


def sample_inputs_elementwise_unary(op_info, device, dtype, requires_grad):
    low, high = _domain(op_info)
    from tensorplay.testing._internal.opinfo.core import SampleInput

    yield SampleInput(
        rand_in((8,), device, dtype, low, high, requires_grad),
        name="basic",
    )
    yield SampleInput(
        rand_in((4, 3), device, dtype, low, high, requires_grad),
        name="2d",
    )

    # A non-contiguous input catches kernels that assume contiguous memory.
    base = rand_in((8, 4), device, dtype, low, high, requires_grad)
    yield SampleInput(base.transpose(0, 1), name="noncontiguous")

    # A zero-dimensional input checks scalar handling.
    yield SampleInput(
        rand_in((), device, dtype, low, high, requires_grad),
        name="scalar",
    )


def sample_inputs_elementwise_binary(op_info, device, dtype, requires_grad):
    low, high = _domain(op_info)
    from tensorplay.testing._internal.opinfo.core import SampleInput

    a = rand_in((4, 3), device, dtype, low, high, requires_grad)
    b = rand_in((4, 3), device, dtype, low, high, requires_grad)
    yield SampleInput(a, args=(b,), name="basic")

    b2 = rand_in((3,), device, dtype, low, high, requires_grad)
    yield SampleInput(a, args=(b2,), name="broadcast")

    scalar = rand_in((), device, dtype, low, high, requires_grad)
    yield SampleInput(a, args=(scalar,), name="scalar_rhs")
    yield SampleInput(scalar, args=(a,), name="scalar_lhs")


def sample_inputs_binary_int(op_info, device, dtype, requires_grad):
    """Two same-shape non-negative integer operands for bitwise operators."""
    from tensorplay.testing._internal.opinfo.core import SampleInput

    for shape in ((4,), (3, 5), (2, 3, 4)):
        a = tp.randint(0, 64, shape, device=device, dtype=dtype)
        b = tp.randint(0, 64, shape, device=device, dtype=dtype)
        yield SampleInput(a, args=(b,), name=f"int_{len(shape)}d")


def sample_inputs_reduction(op_info, device, dtype, requires_grad):
    low, high = _domain(op_info)
    from tensorplay.testing._internal.opinfo.core import SampleInput

    yield SampleInput(
        rand_in((4, 3), device, dtype, low, high, requires_grad),
        name="all",
    )
    yield SampleInput(
        rand_in((4, 3), device, dtype, low, high, requires_grad),
        kwargs={"dim": 1},
        name="dim1",
    )
    yield SampleInput(
        rand_in((2, 3, 4), device, dtype, low, high, requires_grad),
        kwargs={"dim": 0},
        name="dim0_3d",
    )


def sample_inputs_reduction_dim(op_info, device, dtype, requires_grad):
    """Like :func:`sample_inputs_reduction`, but always names a dimension.

    Operators such as ``cumsum`` and ``logsumexp`` have no whole-tensor form,
    so every sample has to carry an explicit ``dim``.
    """
    low, high = _domain(op_info)
    from tensorplay.testing._internal.opinfo.core import SampleInput

    yield SampleInput(
        rand_in((4, 3), device, dtype, low, high, requires_grad),
        kwargs={"dim": 1},
        name="dim1",
    )
    yield SampleInput(
        rand_in((2, 3, 4), device, dtype, low, high, requires_grad),
        kwargs={"dim": 0},
        name="dim0_3d",
    )
    yield SampleInput(
        rand_in((5,), device, dtype, low, high, requires_grad),
        kwargs={"dim": -1},
        name="negative_dim",
    )


def _to_numpy(x):
    if isinstance(x, tp.Tensor):
        return x.detach().cpu().numpy()
    return x


def check_reference(test_case, op_info, sample, device, dtype, rtol=1e-4, atol=1e-5):
    """Asserts that ``op_info.op`` matches its NumPy reference on ``sample``.

    Keyword arguments of the sample are forwarded to the reference as well,
    so a reduction along ``dim`` is compared with the reference reduction
    along the same axis.  The check is skipped when the operator has no
    reference or NumPy is unavailable.
    """
    if op_info.ref is None:
        return
    try:
        import numpy as np
    except ImportError:
        return

    from tensorplay.testing import assert_close

    actual = sample.call(op_info.op).detach().cpu()
    ref = op_info.ref(
        _to_numpy(sample.input),
        *(_to_numpy(a) for a in sample.args),
        **sample.kwargs,
    )
    assert_close(
        actual,
        tp.as_tensor(np.asarray(ref)),
        rtol=rtol,
        atol=atol,
        check_dtype=False,
        equal_nan=True,
    )
