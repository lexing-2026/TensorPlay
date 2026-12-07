from __future__ import annotations

"""Hints about how a kernel is to be shaped, asked for rather than measured.

These are the choices a kernel could make many ways -- how wide a tile is,
which loop a reduction is carried out over -- written down so that two kernels
that should be shaped alike are.  They are hints and not measurements: nothing
about what is computed rests on them.
"""

import enum
import functools
import os
import typing
from enum import Enum, auto

import tensorplay
import tensorplay.version
from .device_compiler import has_triton_package


class ReductionHint(enum.Enum):
    """Which loop a reduction is to be carried out over, when that is a choice.

    A reduction can be done inside one iteration or spread over several and
    combined afterwards, and which is better depends on how much there is of
    each: a short reduction is cheapest done whole, a long one is cheapest
    spread out.  ``INNER`` is the first and ``DEFAULT`` is to let the extents
    decide.
    """

    INNER = 0
    OUTER = 1
    OUTER_TINY = 1
    DEFAULT = 3


class TileHint(enum.Enum):
    """Whether a tile is to be square, where that is a choice."""

    SQUARE = 0
    DEFAULT = 1


def _uses_maca(props) -> bool:
    """Whether this device is driven by the MetaX stack.

    The stack answers through the CUDA interface, so it is told apart by the
    name its devices report; the environment its runtime requires is a second
    signal, for a device that names itself differently.
    """

    name = (getattr(props, "name", "") or "").lower()
    return "metax" in name or bool(os.environ.get("MACA_PATH"))


class DeviceProperties(typing.NamedTuple):
    """Device properties, held so that reading them needs no device module."""

    type: str  # type: ignore[assignment]
    index: int  # type: ignore[assignment]
    multi_processor_count: int
    cc: int
    major: int | None = None
    regs_per_multiprocessor: int | None = None
    max_threads_per_multi_processor: int | None = None
    max_threads_per_block: int | None = None
    warp_size: int | None = None

    @property
    def warp_size_or_default(self) -> int:
        if self.warp_size is not None:
            return self.warp_size
        if self.type in ("cuda", "hip"):
            raise RuntimeError(f"{self.type} device properties must report warp_size")
        return 64 if self.type == "maca" else 32

    @classmethod
    @functools.cache
    def create(cls, device) -> DeviceProperties:
        import tensorplay
        import tensorplay.version
        from .benchmarking import get_interface_for_device

        device_type = device.type

        if tensorplay.version.hip and device_type == "cuda":
            device_type = "hip"

        device_interface = get_interface_for_device(device)
        props = device_interface.get_device_properties(device)

        # The MetaX stack answers through the CUDA interface, but its
        # kernel-writing runtime registers a device kind of its own, and a
        # launch has to be compiled for that kind rather than the interface the
        # stack happens to present.
        if device_type == "cuda" and _uses_maca(props):
            device_type = "maca"

        try:
            multi_processor_count = props.multi_processor_count
        except AttributeError:
            if device_type == "xpu":
                multi_processor_count = props.gpu_subslice_count
            elif device_type == "mtia":
                multi_processor_count = 64
            else:
                raise
        return cls(
            type=device_type,
            index=device.index,
            multi_processor_count=multi_processor_count,
            cc=device_interface.get_compute_capability(device),
            major=getattr(props, "major", None),
            regs_per_multiprocessor=getattr(props, "regs_per_multiprocessor", None),
            max_threads_per_multi_processor=getattr(
                props, "max_threads_per_multi_processor", None
            ),
            max_threads_per_block=getattr(props, "max_threads_per_block", 1024),
            warp_size=getattr(
                props,
                "warp_size",
                (32 if device_type != "maca" else 64)
                if device_type != "cpu"
                else None,
            ),
        )


class TritonMeta(typing.TypedDict, total=False):
    """Metadata bag threaded from Triton codegen into the runtime launcher.

    total=False because the key set is populated incrementally across codegen
    (signature/device/constants/configs first, then backend/ROCm/tlx extras)
    and the whole bag is forwarded verbatim to external Triton APIs, which
    tolerate and ignore keys they do not recognize. `device` is typed as the
    codegen-time DeviceProperties; CachingAutotuner rewrites it to the integer
    device index before reaching Triton, and the runtime read sites that expect
    that int narrow it with an explicit cast.
    """

    signature: dict[str, typing.Any]
    device: DeviceProperties
    device_type: str
    constants: dict[str, typing.Any]
    configs: list[typing.Any]
    native_matmul: bool
    launch_cooperative_grid: bool
    enable_fp_fusion: bool
    launch_pdl: bool
    disable_ftz: bool
    matrix_instr_nonkdim: int
    waves_per_eu: int
    kpack: int
    restore_value: tuple[str, ...]
    reset_to_zero: tuple[str, ...]
    backend_options: dict[str, typing.Any]


# ---------------------------------------------------------------------------
# 把「哪些参数有哪种性质」写成发射器能读的形式
# ---------------------------------------------------------------------------
#
# 三种写法都把同一件事说出来：某个参数是 16 的倍数、某个恒为 1、某个指针
# 只碰 4G 以内。区别只在它们放在参数列表里的哪一层。装着的发射器认哪一种，
# 决定了这里该返回哪一种；返回另一种，参数的性质就会被读成没有。

def _is_corex() -> bool:
    return bool(
        getattr(tensorplay.version, "corex", None)
        or getattr(tensorplay.version, "corex_arch", None)
    )


try:
    import triton
    import triton.backends.compiler
    import triton.compiler.compiler

    if hasattr(triton.backends.compiler, "AttrsDescriptor"):
        from triton.backends.compiler import AttrsDescriptor

        def AttrsDescriptorWrapper(
            divisible_by_16=None,
            equal_to_1=None,
            pointer_range_32=None,
            corex_stride=None,
        ):
            """每一层的性质，逐个参数写出来。"""

            if hasattr(AttrsDescriptor, "from_dict"):
                arg_properties = {
                    "tt.divisibility": divisible_by_16,
                    "tt.equal_to": equal_to_1,
                }
                if corex_stride:
                    arg_properties["tt.corex_stride"] = corex_stride
                return AttrsDescriptor.from_dict(
                    {"arg_properties": arg_properties, "cls": AttrsDescriptor.__name__}
                )
            d = AttrsDescriptor()
            if divisible_by_16 is not None:
                d.divisibility_16 = divisible_by_16
            if equal_to_1 is not None:
                d.equal_to_1 = equal_to_1
            if pointer_range_32 is not None:
                d.pointer_range_32 = pointer_range_32
            return d

    elif hasattr(triton.compiler.compiler, "AttrsDescriptor"):
        from triton.compiler.compiler import AttrsDescriptor

        def AttrsDescriptorWrapper(
            divisible_by_16=None,
            equal_to_1=None,
            pointer_range_32=None,
            corex_stride=None,
        ):
            """同一件事，写成每个参数下标的集合。

            这一代的发射器把两种性质各收一张表，表里放参数的下标；表本身
            就是它要的形式，所以原样传进去，而不是再把性质名包在外面。
            第三种性质它不认识，所以只由认得的那一代去写。
            """

            return AttrsDescriptor(
                divisible_by_16=divisible_by_16,
                equal_to_1=equal_to_1,
            )

    else:

        def AttrsDescriptorWrapper(
            divisible_by_16=None,
            equal_to_1=None,
            pointer_range_32=None,
            corex_stride=None,
        ):
            """同一件事，写成按参数下标归拢的属性表。

            一个参数可以同时有多种性质，所以各类性质分开归拢再并到一起，
            而不是各写一张表。
            """

            divisibility = 4 if _is_corex() else 16
            result = {
                (x,): [["tt.divisibility", divisibility]]
                for x in (divisible_by_16 or ())
            }
            for x in pointer_range_32 or ():
                key = (x,)
                if key in result:
                    result[key].append(["tt.pointer_range", 32])
                else:
                    result[key] = [["tt.pointer_range", 32]]
            if corex_stride:
                for x, stride in corex_stride.items():
                    key = (x,)
                    entry = ["tt.corex_stride", int(stride)]
                    if key in result:
                        result[key].append(entry)
                    else:
                        result[key] = [entry]
            return result

except ImportError:

    class AttrsDescriptorWrapper:
        """没有发射器可问时，性质就只留在调用它的地方，不外传。

        返回一个空属性表，而不是报错：调用方问的是参数有什么性质，答案是
        「没有可用的性质」——这与「性质为空」在发射器那里是同一件事。
        """

        def __init__(
            self,
            divisible_by_16=None,
            equal_to_1=None,
            pointer_range_32=None,
            corex_stride=None,
        ):
            self.divisible_by_16 = divisible_by_16
            self.equal_to_1 = equal_to_1
            self.pointer_range_32 = pointer_range_32
            self.corex_stride = corex_stride


TRITON_MAX_BLOCK = {
    "X": 8192 if tensorplay.version.hip else 4096,
    "Y": 1024,
    "Z": 1024,
    "R0_": 4096 * 16,  # * 16 is multi-kernel only
    "R1_": 2048 * 16,  # * 16 is multi-kernel only
}

TRITON_MAX_RSPLIT = 64

TRITON_MAX_TENSOR_NUMEL = 1 << 20

TRITON_DOT_MIN_BLOCK = 16

TRITON_DEFAULT_BLOCK_SIZES = {
    "XBLOCK": 128,
    "YBLOCK": 1,
    "ZBLOCK": 1,
    "R0_BLOCK": 1,
}

TRITON_DEFAULT_RSPLIT = 1

TRITON_DEFAULT_RSPLIT_SIZE = 1

def native_matmul_block_numel(
    kwargs: typing.Mapping[str, int], r0_block: int | None = None
) -> int:
    return (
        kwargs.get("XBLOCK", 1)
        * kwargs.get("YBLOCK", 1)
        * kwargs.get("ZBLOCK", 1)
        * (kwargs.get("R0_BLOCK", 1) if r0_block is None else r0_block)
    )

def native_matmul_persistent_rblock(r0_block: int) -> int:
    return max(r0_block, TRITON_DOT_MIN_BLOCK)

class HeuristicType(Enum):
    PERSISTENT_REDUCTION = auto()
    POINTWISE = auto()
    REDUCTION = auto()
    SPLIT_SCAN = auto()
    TEMPLATE = auto()
    USER_AUTOTUNE = auto()
    FIXED = auto()

class AutotuneHint(Enum):
    ONE_ELEMENT_PER_THREAD = 0

    # Triton codegen tries to codegen set of AutotuneHints.
    # Enum.__repr__ looks like "<AutotuneHint.ELEMENTS_PER_WARP_32: 0>""
    # which isn't valid python.
    # Enum.__str__ will just return "AutotuneHint.ELEMENTS_PER_WARP_32".
    __repr__ = Enum.__str__

def get_warp_size(device) -> int:
    """Return the wave/warp size in threads for the given device.

    Reads from tensorplay.cuda.get_device_properties(device).warp_size via the cached
    DeviceProperties.create(). Correct on both AMD (64 for CDNA/gfx9, 32 for
    RDNA/gfx10+) and NVIDIA (always 32). Missing cuda/hip warp_size metadata is
    treated as an error rather than silently falling back.
    """
    return DeviceProperties.create(device).warp_size_or_default

class TpMeta(typing.TypedDict, total=False):
    """The kernel-config / heuristics metadata bag.

    Produced on the codegen side (TritonKernel.tp_meta_common /
    tp_meta_per_kernel plus the codegen_kernel literal) and consumed by
    the runtime autotuning machinery in triton_heuristics.py,
    coordinate_descent_tuner.py, and autotune_cache.py. Every key is optional
    (total=False): consumers read via .get(...) with defaults, and several keys
    are injected only on specific paths (reductions, combo kernels, fixed grids).
    Dynamically keyed nested bags (e.g. combo_grid_meta) stay typed dict[str,
    Any] because their keys are computed at runtime. The codegen-side producers
    still build this bag as a plain dict[str, Any], so the write side is not yet
    checked against this TypedDict; typing the producers is left as a follow-up.
    """

    # Global config snapshot (tp_meta_common / tp_meta_from_config)
    backend_hash: str | None
    assert_indirect_indexing: bool
    autotune_local_cache: bool
    autotune_pointwise: bool
    autotune_remote_cache: bool | None
    bundled_autotune_remote_cache: bool | None
    force_disable_caches: bool
    dynamic_scale_rblock: bool
    incremental_autotune: bool
    max_autotune: bool
    max_autotune_pointwise: bool
    min_split_scan_rblock: int
    spill_threshold: int
    store_cubin: bool
    deterministic: bool
    batch_invariant: bool
    force_filter_reduction_configs: bool
    mix_order_reduction_allow_multi_stages: bool
    dynamic_disable_pipelining: bool
    are_deterministic_algorithms_enabled: bool
    is_hip: bool | None
    is_fbcode: bool
    profile_bandwidth: bool
    profile_bandwidth_regex: str
    profile_bandwidth_output: str
    profile_bandwidth_with_do_bench_using_profiling: bool
    coordinate_descent_tuning: bool
    coordinate_descent_search_radius: int
    coordinate_descent_check_all_directions: bool

    # Per-kernel metadata (tp_meta_per_kernel)
    no_x_dim: bool
    atomic_add_found: bool
    num_load: int
    num_store: int
    num_reduction: int
    autotune_hints: typing.Any
    RSPLIT_SIZE: int
    has_loadstore_with_contiguous_rdim: bool
    tma_min_block_sizes: dict[str, int]
    uses_tma: bool
    uses_device_tma: bool
    host_tma_descriptor_args: dict[str, dict[str, typing.Any]]
    tiling_scores: typing.Any
    min_xblock: int
    min_rblock: int
    persistent_reduction: bool
    native_matmul_persistent_rblock: int
    add_persistent_rblock: bool
    max_persistent_rblock: int
    strict_reduction_rblock: int
    kernel_num_gb: float
    kernel_flop: int

    # Kernel identity / launch (codegen_kernel literal)
    grid_type: str
    kernel_name: str
    mutated_arg_names: typing.Any
    optimize_mem: bool

    # Injected at runtime (CachingAutotuner, reduction heuristics, combo kernels)
    warp_size: int | None
    max_threads_per_block: int | None
    reduction_hint: typing.Any
    combo_grid_meta: dict[str, typing.Any]
    combo_tuning_groups: typing.Any
    combo_coordesc_field_order: list[str]
    combo_coordesc_field_limits: dict[str, int]
    combo_warp_stage_candidates: typing.Any
    extra_launcher_args: typing.Any
    fixed_grid: typing.Any
    precomputed_grids: typing.Any
    config_args: typing.Any
    use_fast_triton_launcher: bool

class HalideInputSpec(typing.NamedTuple):
    ctype: str
    name: str
    shape: list[str] | None = None
    stride: list[str] | None = None
    offset: str | None = None
    alias_of: str | None = None

    def bindings_type(self) -> str:
        if self.ctype in ("tensorplay::Half*", "tensorplay::BFloat16*"):
            return "uint16_t*"  # half not defined
        return self.ctype

    def halide_type(self) -> str:
        if self.ctype == "tensorplay::Half*":
            return "halide_type_t(halide_type_float, 16)"  # half not defined
        if self.ctype == "tensorplay::BFloat16*":
            return "halide_type_t(halide_type_bfloat, 16)"  # half not defined
        return f"halide_type_of<{self.ctype.replace('*', '')}>()"

    def is_scalar(self) -> bool:
        return self.shape is None

    def is_buffer(self) -> bool:
        return self.shape is not None

class HalideMeta(typing.NamedTuple):
    argtypes: list[HalideInputSpec]
    target: str
    scheduler: str | None = None
    scheduler_flags: dict[str, int | str] | None = None
    cuda_device: int | None = None

    def args(self) -> list[str]:
        """Command line args to pass to halide generator"""
        args = [f"target={self.target}"]
        if self.scheduler:
            args.append(f"autoscheduler={self.scheduler}")
        if self.scheduler_flags:
            if not self.scheduler:
                raise AssertionError("scheduler_flags requires scheduler to be set")
            for k, v in self.scheduler_flags.items():
                args.append(f"autoscheduler.{k}={v}")
        return args

    def is_cuda(self) -> bool:
        return self.cuda_device is not None
