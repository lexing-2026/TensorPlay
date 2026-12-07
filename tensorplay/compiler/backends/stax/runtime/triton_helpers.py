"""Small helpers for asking a backend what it will accept.

A launch carries two different kinds of name: the names the kernel declares as
parameters, and the names the backend reads as options.  Which names are which
is not knowable by reading the launch -- a name is a parameter or an option
depending on the backend that will run it -- so it is asked.

The backend is reached by asking it to parse options, which is the only thing
it exposes for the purpose.  A name it does not recognize is an error rather
than something to pass along, because a launch whose extra names nobody reads
is a launch that quietly does not do what it says.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import sympy

import tensorplay as tp


from .triton_compat import JITFunction, _log2, builtins_use_semantic_kwarg, libdevice, math, tl, triton
from .triton_compat import math as tl_math

_skip_gpu_driver_setup: ContextVar[bool] = ContextVar(
    "_skip_gpu_driver_setup", default=False
)


@contextmanager
def skip_gpu_driver_setup():
    token = _skip_gpu_driver_setup.set(True)
    try:
        yield
    finally:
        _skip_gpu_driver_setup.reset(token)


def _triton_jit(fn):
    return fn if triton is None else triton.jit(fn)


def set_driver_to_cpu():
    """Make the host backend the one launches are made through.

    A host backend may not be installed at all, which is not fatal here: a
    kernel that cannot be launched is still worth writing, and refusing to
    write it would turn a missing optional piece into a failure to compile.
    """

    import warnings

    import triton.backends
    import triton.runtime.driver

    driver = triton.runtime.driver
    backend = triton.backends.backends.get("cpu", None)
    if backend is None:
        warnings.warn(
            "could not find an active host backend; generated kernels will not "
            "be executable"
        )
        return
    if isinstance(driver.active, backend.driver):
        return
    driver.set_active(backend.driver())


def _is_backend_active(name, backend):
    """Whether this backend is the one the machine can run.

    The backend knows whether it has a device, but it can be wrong about it
    when the check runs in a subprocess where the device is not visible to
    the library that would find it.  So where the answer would be surprising,
    the device is asked directly instead.
    """

    if backend.driver.is_active():
        return True
    if name == "nvidia":
        return tp.cuda.is_available() and tp.version.hip is None
    if name == "amd":
        return tp.cuda.is_available() and tp.version.hip is not None
    return False


def set_driver_to_gpu():
    """Make the device backend the one launches are made through.

    Compiling and launching name a target, and the runtime has to be holding
    the matching driver before it will.  Which backend that is depends on the
    machine, so it is asked for rather than assumed -- and a backend already
    active is left alone, because setting one up again is not free.
    """

    if _skip_gpu_driver_setup.get():
        return

    import triton
    import triton.backends
    import triton.runtime.driver

    driver = triton.runtime.driver
    for name, backend in triton.backends.backends.items():
        if name == "cpu" or not _is_backend_active(name, backend):
            continue
        # The active driver may be a lazy proxy, in which case the object it
        # stands for is what tells whether it is already this backend's.
        active = driver.active
        if isinstance(active, backend.driver) or (
            hasattr(active, "_obj")
            and isinstance(active._obj, backend.driver)
        ):
            return
        driver.set_active(backend.driver())
        return
    raise RuntimeError("could not find an active device backend")


def get_backend_options_for_target(target, options=None):
    """Every option name the backend for ``target`` recognizes."""

    options = {} if options is None else dict(options)
    backend = triton.compiler.compiler.make_backend(target)
    return backend.parse_options(options).__dict__


def _is_concrete_backend_option_value(value) -> bool:
    """Whether a value is fixed now rather than worked out during the launch.

    An option the backend reads while it is launching has to be a value, not
    an expression: there is nothing to evaluate an expression against at that
    point.  So a symbolic value -- anything standing for a number, whether this
    project's own or a symbolic library's -- is not one.
    """

    if isinstance(
        value,
        (
            tp.Tensor,
            tp.SymInt,
            tp.SymFloat,
            tp.SymBool,
            sympy.Expr,
        ),
    ):
        return False
    if isinstance(value, (tuple, list)):
        return all(_is_concrete_backend_option_value(item) for item in value)
    if isinstance(value, dict):
        return all(
            _is_concrete_backend_option_value(key)
            and _is_concrete_backend_option_value(item)
            for key, item in value.items()
        )
    return True


def try_filter_backend_options_for_target(target, options, kernel_arg_names=()):
    """Split launch names into the ones the backend reads as options.

    A name the backend does not read and the kernel does not declare belongs to
    neither, and is an error: passing it along would let a launch name something
    that nothing reads, and the kernel would run with an option the caller
    believed it had set.  The check is skipped entirely when there is nothing
    to split, which is the common case -- a launch that sets no options.
    """

    parsed_options = get_backend_options_for_target(target)
    kernel_arg_names = tuple(kernel_arg_names)
    filtered_options = {
        name: value for name, value in options.items() if name in parsed_options
    }
    invalid_options = [
        name
        for name in options
        if name not in parsed_options and name not in kernel_arg_names
    ]
    if invalid_options:
        raise RuntimeError(
            "launch names must be kernel parameters or backend options: "
            f"{sorted(invalid_options)!r}"
        )
    dynamic_options = [
        name
        for name, value in filtered_options.items()
        if not _is_concrete_backend_option_value(value)
    ]
    if dynamic_options:
        raise RuntimeError(
            f"backend options must be values, not expressions: {sorted(dynamic_options)!r}"
        )
    return filtered_options

def get_constexprs(kernel: JITFunction) -> list[int]:
    """Which of a kernel's parameters were fixed when it was written.

    Returned as positions rather than names, because that is what a launch needs
    to decide: a parameter at one of these positions is not a value the caller
    passes, whatever the launch is called and whatever order the names are
    written in.
    """

    return [p.num for p in kernel.params if p.is_constexpr]


@_triton_jit
def promote_to_tensor(x):
    return x + tl.zeros((1,), tl.int1)


@_triton_jit
def fp8e4m3fn_to_float32(x):
    x_u32 = x.to(tl.uint32)
    sign = (x_u32 & 0x80) << 24
    exp = (x_u32 >> 3) & 0xF
    mant = x_u32 & 0x7

    normal_bits = sign | ((exp + 120) << 23) | (mant << 20)
    normal = normal_bits.to(tl.float32, bitcast=True)

    subnormal_abs = mant.to(tl.float32) * 0.001953125
    subnormal_bits = subnormal_abs.to(tl.uint32, bitcast=True) | sign
    subnormal = subnormal_bits.to(tl.float32, bitcast=True)

    nan = (sign | 0x7FF00000).to(tl.float32, bitcast=True)
    result = tl.where(exp == 0, subnormal, normal)
    return tl.where((exp == 0xF) & (mant == 0x7), nan, result)


@_triton_jit
def div_floor_integer(a, b):
    quot = a // b
    remainder = a % b
    fixed = tl.where(remainder != 0, quot - 1, quot)
    return tl.where((a < 0) != (b < 0), fixed, quot)


@_triton_jit
def remainder_integer(a, b):
    remainder = a % b
    return tl.where((remainder != 0) & ((a < 0) != (b < 0)), remainder + b, remainder)


@_triton_jit
def pow_integer(base, exponent):
    exponent_dtype: tl.constexpr = tl.core.get_int_dtype(
        exponent.dtype.primitive_bitwidth, signed=False
    )
    exp = exponent.to(exponent_dtype)
    result = tl.full(base.shape, 1, base.dtype)
    for _ in tl.static_range(exponent_dtype.primitive_bitwidth):
        result = tl.where((exp & 1) != 0, result * base, result)
        exp = exp >> 1
        base = base * base
    return result


@_triton_jit
def is_floating(x):
    return promote_to_tensor(x).dtype.is_floating()


@_triton_jit
def _prod_accumulate(a, b):
    return a * b


@_triton_jit
def prod(input, axis):
    return tl.reduce(input, axis, _prod_accumulate)


@_triton_jit
def prod_inner_tree(input, axis, reduction_ordering: tl.constexpr):
    return tl.reduce(input, axis, _prod_accumulate, reduction_ordering=reduction_ordering)


@_triton_jit
def minimum(a, b):
    return tl.minimum(a, b, propagate_nan=tl.PropagateNan.ALL)


@_triton_jit
def maximum(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@_triton_jit
def _minimum_reduce(a, b):
    value = minimum(a, b)
    if is_floating(a):
        value = tl.where(a == b, b, value)
    return value


@_triton_jit
def _maximum_reduce(a, b):
    value = maximum(a, b)
    if is_floating(a):
        value = tl.where(a == b, b, value)
    return value


@_triton_jit
def fmaximum(a, b):
    return tl.maximum(a, b)


@_triton_jit
def min2(a, dim):
    return tl.reduce(a, dim, minimum)


@_triton_jit
def max2(a, dim):
    return tl.reduce(a, dim, maximum)


@_triton_jit
def min2_strict(a, dim):
    return tl.reduce(a, dim, _minimum_reduce)


@_triton_jit
def max2_strict(a, dim):
    return tl.reduce(a, dim, _maximum_reduce)


@_triton_jit
def fmax2(a, dim):
    return tl.reduce(a, dim, fmaximum)


@_triton_jit
def minimum_with_index(a_value, a_index, b_value, b_index):
    mask = a_value < b_value
    equal = a_value == b_value
    if is_floating(a_value):
        a_isnan = a_value != a_value
        b_isnan = b_value != b_value
        mask |= a_isnan & (not b_isnan)
        equal |= a_isnan & b_isnan
    mask |= equal & (a_index < b_index)
    return tl.where(mask, a_value, b_value), tl.where(mask, a_index, b_index)


@_triton_jit
def maximum_with_index(a_value, a_index, b_value, b_index):
    mask = a_value > b_value
    equal = a_value == b_value
    if is_floating(a_value):
        a_isnan = a_value != a_value
        b_isnan = b_value != b_value
        mask |= a_isnan & (not b_isnan)
        equal |= a_isnan & b_isnan
    mask |= equal & (a_index < b_index)
    return tl.where(mask, a_value, b_value), tl.where(mask, a_index, b_index)


@_triton_jit
def min_with_index(value, index, dim):
    return tl.reduce((value, index), dim, minimum_with_index)


@_triton_jit
def max_with_index(value, index, dim):
    return tl.reduce((value, index), dim, maximum_with_index)


@_triton_jit
def exp(x, use_fast_math: tl.constexpr):
    if use_fast_math:
        return math.exp(x)
    return libdevice.exp(x)


@_triton_jit
def online_softmax_reduce(
    lhs_max,
    lhs_sum,
    dim,
    use_fast_math: tl.constexpr,
    strict_signed_zero: tl.constexpr,
):
    if strict_signed_zero:
        out_max = max2_strict(lhs_max, dim)
    else:
        out_max = max2(lhs_max, dim)
    out_max_keepdim = tl.expand_dims(out_max, dim)
    delta = tl.where(out_max_keepdim == float("-inf"), 0, lhs_max - out_max_keepdim)
    out_sum = tl.sum(lhs_sum * exp(delta, use_fast_math), dim)
    return out_max, out_sum


@_triton_jit
def online_softmax_combine(
    lhs_max,
    lhs_sum,
    rhs_max,
    use_fast_math: tl.constexpr,
    strict_signed_zero: tl.constexpr,
):
    if strict_signed_zero:
        out_max = _maximum_reduce(lhs_max, rhs_max)
    else:
        out_max = maximum(lhs_max, rhs_max)
    lhs_scale = tl.where(
        out_max == float("-inf"), 1.0, exp(lhs_max - out_max, use_fast_math)
    )
    rhs_scale = tl.where(
        out_max == float("-inf"), 1.0, exp(rhs_max - out_max, use_fast_math)
    )
    out_sum = lhs_sum * lhs_scale + rhs_scale
    return out_max, out_sum


@_triton_jit
def online_softmax_combine_with_sum(
    lhs_max,
    lhs_sum,
    rhs_max,
    rhs_sum,
    use_fast_math: tl.constexpr,
    strict_signed_zero: tl.constexpr,
):
    if strict_signed_zero:
        out_max = _maximum_reduce(lhs_max, rhs_max)
    else:
        out_max = maximum(lhs_max, rhs_max)
    lhs_scale = tl.where(
        out_max == float("-inf"), 1.0, exp(lhs_max - out_max, use_fast_math)
    )
    rhs_scale = tl.where(
        out_max == float("-inf"), 1.0, exp(rhs_max - out_max, use_fast_math)
    )
    out_sum = lhs_sum * lhs_scale + rhs_sum * rhs_scale
    return out_max, out_sum


@triton.jit
def welford_reduce(value, mean, m2, weight, first_iteration):
    if first_iteration:
        new_weight = tl.full(weight.shape, 1, weight.dtype)
        new_mean = value
        new_m2 = tl.zeros_like(m2)
    else:
        delta = value - mean
        new_weight = weight + 1
        new_mean = mean + delta / new_weight
        new_m2 = m2 + delta * (value - new_mean)
    return new_mean, new_m2, new_weight


@triton.jit
def welford_combine(mean_1, m2_1, weight_1, mean_2, m2_2, weight_2):
    delta = tl.where(mean_1 == mean_2, 0.0, mean_2 - mean_1)
    new_weight = weight_1 + weight_2
    w2_over_w = tl.where(new_weight == 0.0, 0.0, weight_2 / new_weight)
    return (
        mean_1 + delta * w2_over_w,
        m2_1 + m2_2 + delta * delta * weight_1 * w2_over_w,
        new_weight,
    )


@triton.jit
def welford(mean, m2, weight, dim):
    return tl.reduce((mean, m2, weight), dim, welford_combine)


@triton.jit
def device_assert_then(cond, msg, r):
    tl.device_assert(cond, msg)
    return r


@triton.jit
def _random_4x_to_block(r0, r1, r2, r3):
    # Lanes are laid out by logical offset, so the stream drawn does not depend
    # on the block size.
    size: tl.constexpr = r0.numel
    return tl.reshape(tl.join(tl.join(r0, r2), tl.join(r1, r3)), [size * 4])


@triton.jit
def rand4x(seed, offsets, BLOCK: tl.constexpr):
    offsets = offsets.to(tl.uint32)
    seed = tl.min(seed + offsets * 0, axis=0)
    if BLOCK >= 4 and BLOCK % 4 == 0:
        base = tl.min(offsets, axis=0)
        reduced_offsets = base // 4 + tl.arange(0, BLOCK // 4)
        r0, r1, r2, r3 = tl.rand4x(seed, reduced_offsets)
        return _random_4x_to_block(r0, r1, r2, r3)
    return tl.rand(seed, offsets)


@triton.jit
def randn4x(seed, offsets, BLOCK: tl.constexpr):
    offsets = offsets.to(tl.uint32)
    seed = tl.min(seed + offsets * 0, axis=0)
    if BLOCK >= 4 and BLOCK % 4 == 0:
        base = tl.min(offsets, axis=0)
        reduced_offsets = base // 4 + tl.arange(0, BLOCK // 4)
        r0, r1, r2, r3 = tl.randn4x(seed, reduced_offsets)
        return _random_4x_to_block(r0, r1, r2, r3)
    return tl.randn(seed, offsets)


@triton.jit
def randint64(seed, offset, low, high):
    r0, r1, _r2, _r3 = tl.randint4x(seed, offset)
    r0 = r0.to(tl.uint64)
    r1 = r1.to(tl.uint64)
    result = r0 | (r1 << 32)
    size = high - low
    result = result % size.to(tl.uint64)
    result = result.to(tl.int64) + low
    return result


@triton.jit
def _any_combine(a, b):
    return a | b


@triton.jit
def any(a, dim):
    return tl.reduce(a, dim, _any_combine)


@triton.jit
def bucketize_binary_search(
    values: tl.tensor,
    boundaries_ptr: tl.tensor,
    BOUNDARIES_SIZE: int,
    BOUNDARIES_UNDERLYING_NUMEL: int,
    BOUNDARIES_STRIDE: int,
    boundary_indices: tl.tensor,
    indexing_dtype: tl.dtype,
    right: "bool",  # the jit cannot read an unquoted bool annotation
    sorter_ptr: tl.tensor,
    SORTER_STRIDE: int,
    sorter_indices: tl.tensor,
):
    """The bucket each of ``values`` falls in, by binary search of one set of
    boundaries per value.

    ``boundary_indices`` points each value at the first element of its set in
    the flat boundaries buffer; ``right`` closes the intervals on the left.  A
    ``sorter_ptr`` (with its stride and indices) reads unsorted boundaries in
    sorted order.  The result is in ``indexing_dtype``.
    """

    low = tl.zeros(values.shape, dtype=indexing_dtype)
    high = tl.full(values.shape, BOUNDARIES_SIZE, dtype=indexing_dtype)

    full_range = BOUNDARIES_SIZE + 1
    while full_range > 1:
        mid = (high + low) // 2
        mask = (
            (mid * BOUNDARIES_STRIDE + boundary_indices) < BOUNDARIES_UNDERLYING_NUMEL
        ).logical_and(mid < BOUNDARIES_SIZE)
        mid_indices = (
            mid
            if sorter_ptr is None or SORTER_STRIDE is None
            else tl.load(
                sorter_ptr + sorter_indices + SORTER_STRIDE * mid,
                mask=mask,
                other=0,
            )
        )

        bucket_upper_bound = tl.load(
            boundaries_ptr + boundary_indices + BOUNDARIES_STRIDE * mid_indices,
            mask=mask,
            other=0,
        )
        if right:
            is_above = values >= bucket_upper_bound
        else:
            is_above = values > bucket_upper_bound

        if is_floating(values):
            is_above = is_above | (values != values)

        low = tl.where(is_above & mask, mid + 1, low)
        high = tl.where(is_above, high, mid)

        full_range = (full_range + 1) // 2

    return low


@triton.jit
def pack_value_flag(
    value,
    flag,
    DTYPE_VALUE_AS_UINT: tl.constexpr,
    DTYPE_PACK: tl.constexpr,
):
    # ``tensor.to`` does not unwrap a constexpr type itself.
    DTYPE_VALUE_AS_UINT = tl.core._unwrap_if_constexpr(DTYPE_VALUE_AS_UINT)
    bitwidth = DTYPE_VALUE_AS_UINT.primitive_bitwidth
    uv = value.to(DTYPE_VALUE_AS_UINT, bitcast=True).to(DTYPE_PACK)
    return flag.to(DTYPE_PACK) | (uv << bitwidth)


@triton.jit
def unpack_value(
    pack,
    DTYPE_VALUE,
    DTYPE_VALUE_AS_UINT,
):
    DTYPE_VALUE = tl.core._unwrap_if_constexpr(DTYPE_VALUE)
    DTYPE_VALUE_AS_UINT = tl.core._unwrap_if_constexpr(DTYPE_VALUE_AS_UINT)
    bitwidth = DTYPE_VALUE_AS_UINT.primitive_bitwidth
    value_uint = (pack >> bitwidth).to(DTYPE_VALUE_AS_UINT)
    return value_uint.to(DTYPE_VALUE, bitcast=True)


@triton.jit
def unpack_flag(pack, DTYPE_FLAG):
    return pack.to(DTYPE_FLAG)


@triton.jit
def exclusive_scan_decoupled_lookback(
    scratch_base,
    block_value,
    index,
    combine_fn,
    DTYPE_VALUE_AS_UINT: tl.constexpr,
    DTYPE_PACK: tl.constexpr,
    USE_SPLIT_FLAG_SLOTS: tl.constexpr = False,
):
    """The combination of every earlier block's value, by decoupled look-back.

    Each block publishes its own value, then walks back over the blocks before
    it until one has published an inclusive prefix, and finally publishes its
    own inclusive prefix.  A value and its flag are packed into one unsigned
    word of twice the value's width, so values are at most 32 bits wide.
    When USE_SPLIT_FLAG_SLOTS is True, each block uses three 64-bit slots with
    32-bit flag atomics on the low word of slot 0 to avoid 64-bit global atomics.
    """

    # Published first, so the blocks after this one are never left waiting.
    DTYPE_VALUE = block_value.dtype
    scratch_base_dtype = tl.core._unwrap_if_constexpr(scratch_base.dtype.element_ty)
    DTYPE_PACK_UNWRAPPED = tl.core._unwrap_if_constexpr(DTYPE_PACK)
    pack_and_scratch_same_width = (
        DTYPE_PACK_UNWRAPPED.primitive_bitwidth
        == scratch_base_dtype.primitive_bitwidth
    )
    scratch_u32 = scratch_base.to(tl.pointer_type(tl.uint32))
    pack = pack_value_flag(
        block_value,
        tl.full(block_value.shape, 1, DTYPE_VALUE_AS_UINT),
        DTYPE_VALUE_AS_UINT,
        DTYPE_PACK,
    )
    if index > 0:
        if USE_SPLIT_FLAG_SLOTS:
            if pack_and_scratch_same_width:
                scratch_pack = pack.to(scratch_base_dtype, bitcast=True)
            else:
                scratch_pack = pack.to(scratch_base_dtype)
            tl.store(
                scratch_base + 3 * index + 1,
                scratch_pack,
                cache_modifier=".cg",
            )
            tl.debug_barrier()
            flag_one = tl.full([], 1, tl.uint32)
            tl.atomic_xchg(scratch_u32 + 6 * index, flag_one, sem="release")
        else:
            tl.atomic_xchg(scratch_base + index, pack, sem="relaxed")

    exclusive_prefix = tl.zeros([], DTYPE_VALUE)
    prefix_valid = False
    test_target = index - 1
    while test_target >= 0:
        flag = tl.full([], 0, DTYPE_VALUE_AS_UINT)
        while flag == 0:
            if USE_SPLIT_FLAG_SLOTS:
                flag_u32 = tl.atomic_add(
                    scratch_u32 + 6 * test_target, 0, sem="acquire"
                )
                flag = flag_u32.to(DTYPE_VALUE_AS_UINT)
            else:
                pack = tl.atomic_add(scratch_base + test_target, 0, sem="relaxed")
                flag = unpack_flag(pack, DTYPE_VALUE_AS_UINT)

        if USE_SPLIT_FLAG_SLOTS:
            scratch_pack = tl.load(
                scratch_base + 3 * test_target + flag.to(tl.int32), volatile=True
            )
            if pack_and_scratch_same_width:
                pack = scratch_pack.to(DTYPE_PACK, bitcast=True)
            else:
                pack = scratch_pack.to(DTYPE_PACK)
        value = unpack_value(pack, DTYPE_VALUE, DTYPE_VALUE_AS_UINT)
        if prefix_valid:
            exclusive_prefix = combine_fn(value, exclusive_prefix)
        else:
            exclusive_prefix = value
            prefix_valid = True

        if flag == 2:
            test_target = -1
        else:
            test_target = test_target - 1

    if prefix_valid:
        inclusive_prefix = combine_fn(exclusive_prefix, block_value)
    else:
        inclusive_prefix = block_value
    pack = pack_value_flag(
        inclusive_prefix,
        tl.full([], 2, DTYPE_VALUE_AS_UINT),
        DTYPE_VALUE_AS_UINT,
        DTYPE_PACK,
    )
    if USE_SPLIT_FLAG_SLOTS:
        if pack_and_scratch_same_width:
            scratch_pack = pack.to(scratch_base_dtype, bitcast=True)
        else:
            scratch_pack = pack.to(scratch_base_dtype)
        tl.store(
            scratch_base + 3 * index + 2,
            scratch_pack,
            cache_modifier=".cg",
        )
        tl.debug_barrier()
        flag_two = tl.full([], 2, tl.uint32)
        tl.atomic_xchg(scratch_u32 + 6 * index, flag_two, sem="release")
    else:
        tl.atomic_xchg(scratch_base + index, pack, sem="relaxed")
    return exclusive_prefix


@triton.jit
def exclusive_scan_decoupled_lookback_64(scratch_base, block_value, index, combine_fn):
    """The decoupled look-back for 64-bit values, which cannot be packed with
    their flag: each block keeps a 32-bit flag in the low word of slot 0 and
    64-bit aggregate/prefix payloads in slots 1 and 2."""

    scratch_u32 = scratch_base.to(tl.pointer_type(tl.uint32))
    if index > 0:
        block_value_u64 = block_value.to(tl.uint64, bitcast=True)
        tl.store(scratch_base + 3 * index + 1, block_value_u64, cache_modifier=".cg")
        tl.debug_barrier()
        flag_one = tl.full([], 1, tl.uint32)
        tl.atomic_xchg(scratch_u32 + 6 * index, flag_one, sem="release")

    exclusive_prefix = tl.zeros([], block_value.dtype)
    prefix_valid = False
    test_target = index - 1
    while test_target >= 0:
        flag = tl.full([], 0, tl.uint32)
        while flag == 0:
            flag = tl.atomic_add(scratch_u32 + 6 * test_target, 0, sem="acquire")

        value_u64 = tl.load(
            scratch_base + 3 * test_target + flag.to(tl.int32), volatile=True
        )
        value = value_u64.to(block_value.dtype, bitcast=True)
        if prefix_valid:
            exclusive_prefix = combine_fn(value, exclusive_prefix)
        else:
            exclusive_prefix = value
            prefix_valid = True

        if flag == 2:
            test_target = tl.full([], -1, index.dtype)
        else:
            test_target = test_target - 1

    if prefix_valid:
        inclusive_prefix = combine_fn(exclusive_prefix, block_value)
    else:
        inclusive_prefix = block_value
    inclusive_prefix_u64 = inclusive_prefix.to(tl.uint64, bitcast=True)
    tl.store(scratch_base + 3 * index + 2, inclusive_prefix_u64, cache_modifier=".cg")
    tl.debug_barrier()
    flag_two = tl.full([], 2, tl.uint32)
    tl.atomic_xchg(scratch_u32 + 6 * index, flag_two, sem="release")

    return exclusive_prefix


@triton.jit
def frexp(x):
    zero = x == 0
    not_finite = libdevice.isinf(x).to(tl.int1) | libdevice.isnan(x).to(tl.int1)
    special = zero | not_finite
    safe_x = tl.where(special, 1.0, x)
    y = libdevice.ilogb(safe_x) + 1
    exponent = tl.where(special, 0, y)
    mantissa = tl.where(zero, 0, tl.where(not_finite, x, libdevice.ldexp(safe_x, -y)))
    return mantissa, exponent


@triton.jit
def _compare_and_swap_with_index(
    x,
    idxs,
    rnumel,
    flip,
    i: tl.constexpr,
    n_dims: tl.constexpr,
    stable: tl.constexpr,
    descending: tl.constexpr,
):
    n_outer: tl.constexpr = x.numel >> n_dims
    shape: tl.constexpr = [n_outer * 2**i, 2, 2 ** (n_dims - i - 1)]

    idtype = tl.core.get_int_dtype(bitwidth=x.dtype.primitive_bitwidth, signed=True)

    y = tl.reshape(x, shape)
    iy = y.to(idtype, bitcast=True)
    # The left and right halves, ``2**(n_dims - i - 1)`` apart.
    right_mask = tl.arange(0, 2)[None, :, None].to(idtype)
    left_mask = (1 - right_mask).to(idtype)
    ileft = tl.broadcast_to(tl.sum(iy * left_mask, 1).to(idtype)[:, None, :], shape)
    iright = tl.broadcast_to(tl.sum(iy * right_mask, 1).to(idtype)[:, None, :], shape)
    ileft = tl.reshape(ileft, x.shape)
    iright = tl.reshape(iright, x.shape)
    left = ileft.to(x.dtype, bitcast=True)
    right = iright.to(x.dtype, bitcast=True)

    y_idx = tl.reshape(idxs, shape)
    left_idx = tl.broadcast_to(
        tl.sum(y_idx * left_mask.to(y_idx.dtype), 1)[:, None, :], shape
    )
    right_idx = tl.broadcast_to(
        tl.sum(y_idx * right_mask.to(y_idx.dtype), 1)[:, None, :], shape
    )
    left_idx = tl.reshape(left_idx, x.shape)
    right_idx = tl.reshape(right_idx, x.shape)

    if rnumel is None:
        left_valid_mask = tl.full(x.shape, True, tl.int1)
        right_valid_mask = tl.full(x.shape, True, tl.int1)
    else:
        left_valid_mask = left_idx < rnumel
        right_valid_mask = right_idx < rnumel

    ix = x.to(idtype, bitcast=True)

    # A sort places NaN above every number, while every comparison with NaN is
    # false: descending checks the right one for NaN, ascending the left.
    left_isnan = left != left
    right_isnan = right != right

    if descending:
        cond = left < right
        if is_floating(left):
            if not stable:
                cond = cond | right_isnan
            else:
                cond = cond | (right_isnan & (~left_isnan))

    else:
        cond = left > right
        if is_floating(left):
            if not stable:
                cond = cond | left_isnan
            else:
                cond = cond | (left_isnan & (~right_isnan))

    if stable:
        # Equal values keep the order of their positions.
        eq = left == right
        if is_floating(left):
            eq = eq | (left_isnan & right_isnan)
        cond = cond | (eq & (left_idx > right_idx))

    cond = (right_valid_mask > left_valid_mask) | (
        (right_valid_mask == left_valid_mask) & cond
    )
    cond = (cond ^ flip).to(tl.int1)
    ret = ix ^ tl.where(cond, ileft ^ iright, tl.zeros_like(ix))
    new_idxs = idxs ^ tl.where(cond, left_idx ^ right_idx, tl.zeros_like(idxs))

    return ret.to(x.dtype, bitcast=True), new_idxs


@triton.jit
def _bitonic_merge_with_index(
    x,
    idxs,
    rnumel,
    stage: tl.constexpr,
    alternating: tl.constexpr,
    n_dims: tl.constexpr,
    stable: tl.constexpr,
    descending: tl.constexpr,
):
    n_outer: tl.constexpr = x.numel >> n_dims
    tl.static_assert(stage <= n_dims)
    # ``flip`` says which runs are put in descending order at this stage: none
    # of them, or every other run of ``2**stage``.
    if alternating:
        shape: tl.constexpr = [n_outer * 2 ** (n_dims - 1 - stage), 2, 2**stage]
        flip = tl.reshape(
            tl.broadcast_to(tl.arange(0, 2)[None, :, None], shape), x.shape
        )
    else:
        flip = False
    for i in tl.static_range(stage):
        x, idxs = _compare_and_swap_with_index(
            x, idxs, rnumel, flip, i + (n_dims - stage), n_dims, stable, descending
        )
    return x, idxs


@triton.jit
def sort_with_index(
    x,
    idxs,
    rnumel,
    dim: tl.constexpr = None,
    stable: tl.constexpr = tl.constexpr(False),
    descending: tl.constexpr = tl.constexpr(False),
):
    """``x`` sorted along its last axis by bitonic merges, with ``idxs``
    carried along; positions at or past ``rnumel`` sort last."""

    x, idxs = tl.broadcast(x, idxs)
    _dim: tl.constexpr = len(x.shape) - 1 if dim is None else dim
    tl.static_assert(
        _dim == len(x.shape) - 1, "only minor dimension is currently supported"
    )
    n_dims: tl.constexpr = _log2(x.shape[_dim])

    for i in tl.static_range(1, n_dims + 1):
        x, idxs = _bitonic_merge_with_index(
            x,
            idxs,
            rnumel,
            i,
            alternating=i < n_dims,
            n_dims=n_dims,
            stable=stable,
            descending=descending,
        )
    return x, idxs


@triton.jit
def select_one(x, mask, dim, keep_dims=False):
    idtype = tl.core.get_int_dtype(x.dtype.primitive_bitwidth, signed=False)
    ix = x.to(idtype, bitcast=True)
    iy = tl.sum(ix * mask, dim, keep_dims=keep_dims)
    return iy.to(idtype).to(x.dtype, bitcast=True)


@triton.jit
def x_grid_barrier(sem):
    """Waits until every block of the grid that shares this block's y and z
    program ids has arrived.

    ``sem`` is a 32-bit semaphore initialized to zero or ``0x80000000``, one per
    y/z program id.
    """

    # Stores made before the barrier are visible after it.
    tl.debug_barrier()

    one_i32 = 1
    one_u32 = one_i32.to(tl.uint32)
    expected = tl.num_programs(0).to(tl.uint32)
    if tl.program_id(0) == 0:
        nb = 0x80000000 - (expected - one_u32)
    else:
        nb = one_u32

    old_arrive = tl.atomic_add(sem, nb, sem="release")

    bar_flipped = False
    while not bar_flipped:
        current_arrive = tl.atomic_add(sem, 0, sem="acquire")
        bar_flipped = ((old_arrive ^ current_arrive) & 0x80000000) != 0

    tl.debug_barrier()


def triton_builtin(f):
    """Marks ``f`` as a builtin the kernel compiler evaluates at compile time."""

    if builtins_use_semantic_kwarg:

        def wrapper(*args, _semantic, **kwargs):
            kwargs["_builder"] = _semantic
            return f(*args, **kwargs)

    else:
        wrapper = f

    wrapper.__triton_builtin__ = True
    return wrapper


@triton_builtin
def constexpr_next_power_of_2(n: tl.constexpr, *, _builder: object = None) -> tl.constexpr:
    """The next power of two of a compile-time constant."""

    if not isinstance(n, tl.constexpr):
        raise AssertionError(f"Expected tl.constexpr, got {type(n)}")
    return tl.constexpr(triton.next_power_of_2(n.value))


@triton_builtin
def if_mask(mask, val, *, _builder: object = None) -> tl.constexpr:
    """``val``, or nothing when there is no mask: a load given ``other``
    without a mask does not compile."""

    if isinstance(mask, tl.constexpr) and mask.value is None:
        return tl.constexpr(None)
    return val


@triton.jit
def inline_asm_pack(x, pack: tl.constexpr):
    """``x`` flattened and padded with zeros to a multiple of ``pack``."""

    result = x.ravel()
    # A block at least ``pack`` long is already a multiple (both are powers of
    # two); only a shorter one is padded.
    n_pad: tl.constexpr = _log2(pack) - _log2(result.numel)
    for _ in tl.static_range(n_pad):
        result = tl.reshape(tl.join(result, tl.zeros_like(result)), (result.shape[0] * 2,))
    return result


@triton.jit
def inline_asm_unpack(x, orig, pack: tl.constexpr):
    """The padding of ``inline_asm_pack`` removed, in ``orig``'s shape."""

    result = x
    n_pad: tl.constexpr = _log2(pack) - _log2(orig.numel)
    for _ in tl.static_range(n_pad):
        result, _ = tl.split(tl.reshape(result, (result.shape[0] // 2, 2)))
    return tl.reshape(result, orig.shape)

