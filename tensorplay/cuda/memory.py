# mypy: allow-untyped-defs
r"""CUDA memory allocation and accounting helpers.

The native runtime exposes the ``allocated``/``reserved`` current and peak
counters, their resets, a fragmentation-aware statistics matrix, and a
segment/slice layout snapshot of the allocator. Optional allocation history
recording attaches call-site frames to live blocks and to alloc/free events;
see :func:`_record_memory_history` and :func:`_snapshot`.
"""

import collections
import contextlib
import ctypes
import pickle
import sys
from typing import Any

import tensorplay
from tensorplay._C import _cuda as _lcuda

from . import _get_device_index, is_initialized
from ._memory_viz import memory as _memory, segments as _segments


__all__ = [
    "caching_allocator_alloc",
    "caching_allocator_delete",
    "caching_allocator_disabled",
    "caching_allocator_enable",
    "get_per_process_memory_fraction",
    "set_per_process_memory_fraction",
    "empty_cache",
    "memory_stats",
    "memory_stats_as_nested_dict",
    "reset_accumulated_memory_stats",
    "reset_peak_memory_stats",
    "host_memory_stats",
    "host_memory_stats_as_nested_dict",
    "reset_accumulated_host_memory_stats",
    "reset_peak_host_memory_stats",
    "memory_allocated",
    "max_memory_allocated",
    "memory_reserved",
    "max_memory_reserved",
    "memory_snapshot",
    "memory_summary",
    "list_gpu_processes",
    "mem_get_info",
    "get_allocator_backend",
    "CUDAPluggableAllocator",
    "change_current_allocator",
    "MemPool",
    "use_mem_pool",
]


def empty_cache() -> None:
    r"""Release all unoccupied cached memory currently held by the caching
    allocator so that those can be used in other GPU application and visible in
    `nvidia-smi`.

    .. note::
        :func:`~tensorplay.cuda.empty_cache` doesn't increase the amount of GPU
        memory available for TensorPlay. However, it may help reduce fragmentation
        of GPU memory in certain cases.
    """
    if is_initialized():
        _lcuda.empty_cache()


def _recurse_add_to_result(result, prefix, obj, format_key):
    if isinstance(obj, dict):
        if prefix:
            prefix += "."
        for key, value in obj.items():
            _recurse_add_to_result(result, prefix + format_key(key), value, format_key)
    else:
        result.append((prefix, obj))


def memory_stats_as_nested_dict(device: Any = None) -> dict[str, Any]:
    r"""Return the result of :func:`~tensorplay.cuda.memory_stats` as a nested dictionary.

    The native allocator reports the fragmentation-aware matrix directly
    (segments, free-block histogram, pending cross-stream blocks, graph
    pools, capture state); it is exposed under ``"allocator"`` alongside the
    """
    if not is_initialized():
        return {}
    idx = _get_device_index(device, optional=True)
    allocator_native: dict[str, Any] = {}
    try:
        native = _lcuda.memory_stats(idx)
        allocator_native = dict(native) if isinstance(native, dict) else {}
    except Exception:
        allocator_native = {}

    def _stat_pool_group(prefix: str, fallback_cur: int = 0, fallback_peak: int = 0):
        group: dict[str, dict[str, int]] = {}
        for pool in ("all", "small_pool", "large_pool"):
            cur_default = fallback_cur if pool == "all" else 0
            peak_default = fallback_peak if pool == "all" else 0
            group[pool] = {
                "current": int(allocator_native.get(f"{prefix}.{pool}.current", cur_default)),
                "peak": int(allocator_native.get(f"{prefix}.{pool}.peak", peak_default)),
                "allocated": int(allocator_native.get(f"{prefix}.{pool}.allocated", 0)),
                "freed": int(allocator_native.get(f"{prefix}.{pool}.freed", 0)),
            }
        return group

    alloc_cur = _lcuda.memory_allocated(idx)
    alloc_peak = _lcuda.max_memory_allocated(idx)
    res_cur = _lcuda.memory_reserved(idx)
    res_peak = _lcuda.max_memory_reserved(idx)

    allocated_bytes = _stat_pool_group("allocated_bytes", alloc_cur, alloc_peak)
    reserved_bytes = _stat_pool_group("reserved_bytes", res_cur, res_peak)
    active_bytes = _stat_pool_group("active_bytes", alloc_cur, alloc_peak)
    allocation = _stat_pool_group("allocation")
    segment = _stat_pool_group("segment")
    active = _stat_pool_group("active")

    return {
        "allocator": {
            **allocator_native,
            "allocation": allocation,
            "segment": segment,
            "active": active,
            "active_bytes": active_bytes,
        },
        "allocated_bytes": allocated_bytes,
        "reserved_bytes": reserved_bytes,
        "allocation": allocation,
        "segment": segment,
        "active": active,
        "active_bytes": active_bytes,
        "num_alloc_retries": int(allocator_native.get("num_alloc_retries", 0)),
        "num_ooms": int(allocator_native.get("num_ooms", 0)),
        "max_split_size": int(allocator_native.get("max_split_size", 0)),
    }

def memory_stats(device: Any = None) -> dict[str, Any]:
    r"""Return a dictionary of CUDA memory allocator statistics for a given device.

    The return value of this function is a dictionary of statistics, each of
    the full key layout; keys that are not tracked by this TensorPlay build
    are always reported as zero.

    Args:
        device (tensorplay.Device or int, optional): selected device. Returns
            statistics for the current device, given by
            :func:`~tensorplay.cuda.current_device`, if :attr:`device` is
            ``None`` (default).
    """
    result = []

    def _format_key(key):
        if isinstance(key, str):
            return key
        if isinstance(key, tuple):
            return "_".join(str(part) for part in key)
        return str(key)

    stats = memory_stats_as_nested_dict(device=device)
    _recurse_add_to_result(result, "", stats, _format_key)
    result.sort()

    out = collections.OrderedDict(result)
    # The fragmentation-aware native matrix stays addressable as a
    allocator = stats.get("allocator")
    if isinstance(allocator, dict):
        out["allocator"] = collections.OrderedDict(allocator)
    return out


def reset_accumulated_memory_stats(device: Any = None) -> None:
    r"""Reset the "accumulated" (historical) stats tracked by the CUDA memory allocator.

    Args:
        device (tensorplay.Device or int, optional): selected device. Resets
            statistics for the current device if :attr:`device` is ``None``.
    """
    idx = _get_device_index(device, optional=True)
    _lcuda.reset_accumulated_memory_stats(idx)


def reset_peak_memory_stats(device: Any = None) -> None:
    r"""Reset the "peak" stats tracked by the CUDA memory allocator.

    Peak stats correspond to the `"peak"` key in each individual stat dict.

    Args:
        device (tensorplay.Device or int, optional): selected device. Returns
            statistic for the current device, given by
            :func:`~tensorplay.cuda.current_device`, if :attr:`device` is
            ``None`` (default).
    """
    idx = _get_device_index(device, optional=True)
    _lcuda.reset_peak_memory_stats(idx)


def host_memory_stats() -> dict[str, Any]:
    r"""Return a dictionary of pinned (host) allocator statistics."""
    result = []
    stats = host_memory_stats_as_nested_dict()
    _recurse_add_to_result(result, "", stats, str)
    result.sort()
    return collections.OrderedDict(result)


def host_memory_stats_as_nested_dict() -> dict[str, Any]:
    r"""Return the result of :func:`~tensorplay.cuda.host_memory_stats` as a nested dictionary."""
    return {}


def reset_accumulated_host_memory_stats() -> None:
    r"""Reset the "accumulated" (historical) stats tracked by the host memory allocator."""
    pass


def reset_peak_host_memory_stats() -> None:
    r"""Reset the "peak" stats tracked by the host memory allocator."""
    pass


def memory_allocated(device: Any = None) -> int:
    r"""Return the current GPU memory occupied by tensors in bytes for a given device.

    Args:
        device (tensorplay.Device or int, optional): selected device. Returns
            statistic for the current device, given by
            :func:`~tensorplay.cuda.current_device`, if :attr:`device` is
            ``None`` (default).
    """
    return memory_stats(device=device).get("allocated_bytes.all.current", 0)


def max_memory_allocated(device: Any = None) -> int:
    r"""Return the maximum GPU memory occupied by tensors in bytes for a given device.

    By default, this returns the peak allocated memory since the beginning of
    this program. :func:`~tensorplay.cuda.reset_peak_memory_stats` can be used to
    reset the starting point in tracking this metric.

    Args:
        device (tensorplay.Device or int, optional): selected device. Returns
            statistic for the current device, given by
            :func:`~tensorplay.cuda.current_device`, if :attr:`device` is
            ``None`` (default).
    """
    return memory_stats(device=device).get("allocated_bytes.all.peak", 0)


def memory_reserved(device: Any = None) -> int:
    r"""Return the current GPU memory managed by the caching allocator in bytes for a given device.

    Args:
        device (tensorplay.Device or int, optional): selected device. Returns
            statistic for the current device, given by
            :func:`~tensorplay.cuda.current_device`, if :attr:`device` is
            ``None`` (default).
    """
    return memory_stats(device=device).get("reserved_bytes.all.current", 0)


def max_memory_reserved(device: Any = None) -> int:
    r"""Return the maximum GPU memory managed by the caching allocator in bytes for a given device.

    Args:
        device (tensorplay.Device or int, optional): selected device. Returns
            statistic for the current device, given by
            :func:`~tensorplay.cuda.current_device`, if :attr:`device` is
            ``None`` (default).
    """
    return memory_stats(device=device).get("reserved_bytes.all.peak", 0)


def memory_snapshot(mempool_id=None, include_traces=True):
    r"""Return a snapshot of the CUDA memory allocator state across all devices.

    The result is a list of segment dictionaries. Each segment describes one
    backing allocation and carries its address-ordered block slices, where a
    slice is either live (``active_allocated``), free but still fenced by a
    recorded stream event (``active_pending_free``), or cached and immediately
    reusable (``inactive``). Interpreting the output requires familiarity with
    the allocator internals.

    Args:
        mempool_id: Optional graph memory pool id. When given, only segments
            carved by that pool are returned. A pool id of ``0`` selects the
            process-wide pool.
        include_traces: When ``False``, per-block ``frames`` lists are emptied
            and only the layout is returned. When ``True`` (default) the
            recorded allocation call sites are attached when history context
            capture was enabled.

    .. note::
        See :ref:`cuda-memory-management` for more details about GPU memory
        management.
    """
    segments = list(_lcuda.memory_snapshot(-1))
    if not include_traces:
        for segment in segments:
            segment["frames"] = []
            for block in segment["blocks"]:
                block["frames"] = []
    if mempool_id is None:
        return segments
    pool_id = mempool_id[0] if isinstance(mempool_id, (tuple, list)) else mempool_id
    return [s for s in segments if s["segment_pool_id"][0] == pool_id]


def _record_memory_history(
    enabled: Any = "all",
    context: Any = "all",
    stacks: str = "all",
    max_entries: int = sys.maxsize,
    device: Any = None,
    clear_history: bool = False,
    compile_context: bool = False,
    global_record_annotations: bool = False,
    skip_actions=None,
    record_pinned_host_memory: bool = False,
    record_cuda: bool = True,
):
    r"""Enable, disable, or clear recording of allocation history.

    While enabled, every allocation and free is appended to a ring buffer of
    at most ``max_entries`` events. When ``context`` selects stack capture,
    the calling thread's Python frames are attached to live allocations and to
    the recorded events, so :func:`_snapshot` can attribute memory to the code
    that allocated it.

    Args:
        enabled: ``None`` disables recording; ``"state"`` keeps context for
            currently live allocations; ``"all"`` also keeps the full
            alloc/free event history.
        context: ``None``, ``"state"``, ``"alloc"``, or ``"all"``: which
            events carry a stack.
        stacks: ``"python"`` records interpreter frames; ``"all"`` is accepted
            as a synonym (native frames are not collected by this build).
        max_entries: ring-buffer capacity; older events are overwritten.
        device: accepted for compatibility; recording is process wide.
        clear_history: drop previously recorded events first.
        compile_context: accepted for compatibility.
        global_record_annotations: accepted for compatibility.
        skip_actions: action names to omit (``"alloc"``, ``"free_requested"``,
            ``"free_completed"``, ``"segment_alloc"``, ``"segment_free"``,
            ``"oom"``, ``"snapshot"``, ``"annotate"``).
        record_pinned_host_memory: also record pinned host allocations.
        record_cuda: record device allocations.
    """
    if enabled is not None and enabled not in ("state", "all"):
        raise ValueError("enabled must be None, 'state', or 'all'")
    if context is not None and context not in ("state", "alloc", "all"):
        raise ValueError("context must be None, 'state', 'alloc', or 'all'")
    if stacks not in ("python", "all"):
        raise ValueError("stacks must be 'python' or 'all'")
    _lcuda.record_memory_history(
        enabled is not None,
        context,
        stacks,
        int(max_entries),
        bool(clear_history),
        bool(compile_context),
        bool(global_record_annotations),
        list(skip_actions or []),
        bool(record_pinned_host_memory),
        bool(record_cuda),
        record_all=enabled == "all",
    )


def _snapshot(device: Any = None, augment_with_fx_traces=False):
    r"""Return the allocator state, recorded history, and configuration.

    The dictionary contains ``segments`` (segment/block layout with optional
    ``frames``), ``device_traces`` (one event list per device),
    ``allocator_settings``, ``external_annotations``, ``host_segments``, and
    ``host_traces``.
    """
    snapshot = _lcuda.memory_snapshot_dict()
    if augment_with_fx_traces:
        # FX stack augmentation needs a graph trace table, which this build
        # does not produce; the raw frames are still returned.
        pass
    return snapshot


def _dump_snapshot(filename="dump_snapshot.pickle", augment_with_fx_traces=False):
    r"""Pickle :func:`_snapshot` to ``filename`` for offline analysis."""
    snapshot = _snapshot(augment_with_fx_traces=augment_with_fx_traces)
    with open(filename, "wb") as handle:
        pickle.dump(snapshot, handle)


def _allocation_traceback(data_ptr: int):
    r"""Return the allocation frames for a live pointer, or ``None``."""
    return _lcuda.allocation_traceback(int(data_ptr))


def _annotate_tensor(tensor, metadata: str):
    r"""Attach ``metadata`` to the allocation backing ``tensor``.

    The annotation is recorded as its own trace event keyed to the base address
    of the storage, so views and tensors with a nonzero storage offset annotate
    the same allocation.
    """
    if not tensor.is_cuda:
        raise ValueError(f"expected a CUDA tensor, got device {tensor.device}")
    _lcuda.annotate_memory(
        int(tensor.untyped_storage().data_ptr()), str(metadata)
    )


def _set_memory_metadata(metadata: str):
    r"""Set the calling thread's metadata string for subsequent trace events."""
    _lcuda.set_memory_metadata(str(metadata))


def _get_memory_metadata() -> str:
    r"""Return the calling thread's metadata string."""
    return _lcuda.get_memory_metadata()


def _memory_metadata_supported() -> bool:
    r"""Whether trace metadata is recorded by this allocator."""
    return bool(_lcuda.memory_metadata_supported())


def _save_segment_usage(filename="output.svg", snapshot=None):
    if snapshot is None:
        snapshot = _snapshot()
    with open(filename, "w") as handle:
        handle.write(_segments(snapshot))


def _save_memory_usage(filename="output.svg", snapshot=None):
    if snapshot is None:
        snapshot = _snapshot()
    with open(filename, "w") as handle:
        handle.write(_memory(snapshot))


def memory_summary(device: Any = None, abbreviated: bool = False) -> str:
    r"""Return a human-readable printout of the current memory allocator statistics for a given device.

    This can be useful to display periodically during training, or when
    handling out-of-memory exceptions.

    Args:
        device (tensorplay.Device or int, optional): selected device. Returns
            printout for the current device, given by
            :func:`~tensorplay.cuda.current_device`, if :attr:`device` is
            ``None`` (default).
        abbreviated (bool, optional): whether to return an abbreviated summary
            (default: False).
    """
    device = _get_device_index(device, optional=True)
    stats = memory_stats(device=device)

    def _format_size(sz, pref_sz):
        prefixes = ["B  ", "KiB", "MiB", "GiB", "TiB", "PiB"]
        prefix = prefixes[0]
        for new_prefix in prefixes[1:]:
            if pref_sz < 768 * 1024:
                break
            prefix = new_prefix
            sz //= 1024
            pref_sz /= 1024
        return f"{sz:6d} {prefix}"

    def _format_count(cnt, pref_cnt):
        prefixes = [" ", "K", "M"]
        prefix = prefixes[0]
        for new_prefix in prefixes[1:]:
            if pref_cnt < 750 * 1000:
                break
            prefix = new_prefix
            cnt //= 1000
            pref_cnt /= 1000
        return f"{cnt:7d} {prefix} "

    metrics_to_display = [
        ("allocated_bytes", "Allocated memory", _format_size),
        ("active_bytes", "Active memory", _format_size),
        ("requested_bytes", "Requested memory", _format_size),
        ("reserved_bytes", "GPU reserved memory", _format_size),
        ("inactive_split_bytes", "Non-releasable memory", _format_size),
        ("allocation", "Allocations", _format_count),
        ("active", "Active allocs", _format_count),
        ("segment", "GPU reserved segments", _format_count),
        ("inactive_split", "Non-releasable allocs", _format_count),
    ]

    lines = []
    lines.append("=" * 75)
    lines.append(" {_:16} TensorPlay CUDA memory summary, device ID {device:<17d} ")
    lines.append("-" * 75)
    lines.append(
        "  {_:9} CUDA OOMs: {num_ooms:<12d} | {_:6} cudaMalloc retries: {num_alloc_retries:<8d}  "
    )
    lines.append("=" * 75)
    lines.append(
        "        Metric         | Cur Usage  | Peak Usage | Tot Alloc  | Tot Freed  "
    )

    for metric_key, metric_name, formatter in metrics_to_display:
        lines.append("-" * 75)
        submetrics = [("all", metric_name)]
        if not abbreviated:
            submetrics.append(("large_pool", "      from large pool"))
            submetrics.append(("small_pool", "      from small pool"))

        current_prefval, peak_prefval, allocated_prefval, freed_prefval = (
            None,
            None,
            None,
            None,
        )

        for submetric_key, submetric_name in submetrics:
            prefix = metric_key + "." + submetric_key + "."

            current = stats[prefix + "current"]
            peak = stats[prefix + "peak"]
            allocated = stats[prefix + "allocated"]
            freed = stats[prefix + "freed"]

            if current_prefval is None:
                current_prefval = current
                peak_prefval = peak
                allocated_prefval = allocated
                freed_prefval = freed

            lines.append(
                f" {submetric_name:<21} | {formatter(current, current_prefval)} | {formatter(peak, peak_prefval)} | "
                f"{formatter(allocated, allocated_prefval)} | {formatter(freed, freed_prefval)} ",
            )

    metrics_to_display = [
        ("oversize_allocations", "Oversize allocations", _format_count),
        ("oversize_segments", "Oversize GPU segments", _format_count),
    ]

    for metric_key, metric_name, formatter in metrics_to_display:
        lines.append("-" * 75)

        prefix = metric_key + "."

        current = stats[prefix + "current"]
        peak = stats[prefix + "peak"]
        allocated = stats[prefix + "allocated"]
        freed = stats[prefix + "freed"]

        lines.append(
            f" {metric_name:<21} | {formatter(current, current)} | {formatter(peak, peak)} | "
            f"{formatter(allocated, allocated)} | {formatter(freed, freed)} ",
        )

    lines.append("=" * 75)

    fmt_dict = {"_": "", "device": device}
    for k, v in stats.items():
        fmt_dict[k.replace(".", "-")] = v
    return "|" + "|\n|".join(lines).format(**fmt_dict) + "|\n"


def list_gpu_processes(device: Any = None) -> str:
    r"""Return a human-readable printout of the running processes and their GPU memory use for a given device."""
    try:
        import pynvml
    except ModuleNotFoundError:
        return "pynvml module not found, please install nvidia-ml-py"
    from pynvml import NVMLError_DriverNotLoaded

    try:
        pynvml.nvmlInit()
    except NVMLError_DriverNotLoaded:
        return "cuda driver can't be loaded, is cuda enabled?"

    from . import _get_nvml_device_index

    device_idx = _get_nvml_device_index(device)
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)
    procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)

    lines = []
    lines.append(f"GPU:{device_idx}")
    if len(procs) == 0:
        lines.append("no processes are running")
    for p in procs:
        mem = p.usedGpuMemory / (1024 * 1024)
        pid = p.pid
        lines.append(f"process {pid:>10d} uses {mem:>12.3f} MB GPU memory")
    return "\n".join(lines)


def mem_get_info(device: Any = None) -> tuple[int, int]:
    r"""Return the global free and total GPU memory for a given device using cudaMemGetInfo."""
    from . import cudart

    rt = cudart()
    if rt is None:
        raise RuntimeError("cudart is not available in this TensorPlay build")
    if device is None:
        from . import current_device

        device = current_device()
    device = _get_device_index(device, optional=True)
    return rt.cudaMemGetInfo(device)


def caching_allocator_alloc(size, device: Any = None, stream=None):
    r"""Perform a memory allocation using the CUDA memory allocator.

    Not exposed by this TensorPlay build.
    """
    raise RuntimeError(
        "caching_allocator_alloc is not supported by this TensorPlay build"
    )


def caching_allocator_delete(mem_ptr):
    r"""Delete memory allocated using the CUDA memory allocator."""
    raise RuntimeError(
        "caching_allocator_delete is not supported by this TensorPlay build"
    )


def caching_allocator_enable(value: bool = True) -> None:
    r"""Enable or disable the CUDA memory allocator. On by default."""
    pass


@contextlib.contextmanager
def caching_allocator_disabled():
    r"""Context manager that temporarily disables the CUDA caching allocator."""
    # The allocator cannot be disabled in this build; retain the context API.
    yield


def set_per_process_memory_fraction(fraction, device: Any = None) -> None:
    r"""Set memory fraction for a process.

    Allowed reserved memory equals ``total_memory * fraction``. Exceeding the
    limit triggers cache reclamation and raises an out-of-memory error if the
    allocation still does not fit.

    Args:
        fraction(float): Range: 0~1. Allowed memory equals total_memory * fraction.
        device (tensorplay.Device or int, optional): selected device.
    """
    if not isinstance(fraction, float):
        raise TypeError("Invalid type for fraction argument, must be `float`")
    if fraction < 0 or fraction > 1:
        raise ValueError(f"Invalid fraction value: {fraction}. Allowed range: 0~1")
    idx = _get_device_index(device, optional=True)
    _lcuda.set_per_process_memory_fraction(fraction, idx)


def get_per_process_memory_fraction(device: Any = None) -> float:
    r"""Get memory fraction for a process on the specified CUDA device."""
    idx = _get_device_index(device, optional=True)
    return float(_lcuda.get_per_process_memory_fraction(idx))


def _set_allocator_settings(env: str) -> None:
    r"""Update CUDA caching allocator configuration settings at runtime.

    Supported comma-separated ``key:value`` options include
    ``expandable_segments:<True|False>``, ``max_split_size_mb:<int>``, and
    ``garbage_collection_threshold:<float>``.
    """
    _lcuda.set_allocator_settings(env)


_ACTIVE_PLUGGABLE_ALLOCATOR = None


def get_allocator_backend() -> str:
    r"""Returns the active CUDA allocator backend: ``'native'`` or ``'pluggable'``."""
    fn = getattr(tensorplay._C, "_cuda_getAllocatorBackend", None)
    if fn is None:
        return "native"
    return fn()


class _CUDAAllocator:
    r"""Wrapper around a native CUDA allocator handle."""

    def __init__(self, allocator):
        self._allocator = allocator

    def allocator(self):
        return self._allocator


class CUDAPluggableAllocator(_CUDAAllocator):
    r"""CUDA memory allocator dynamically loaded from a shared library.

    The shared library must export C functions with signatures:
      - ``void* alloc_fn(size_t size, int device, cudaStream_t stream)``
      - ``void free_fn(void* ptr, size_t size, int device, cudaStream_t stream)``
    """

    def __init__(
        self,
        path_to_so_file: str,
        alloc_fn_name: str = "my_alloc",
        free_fn_name: str = "my_free",
    ):
        custom_fn = getattr(tensorplay._C, "_cuda_customAllocator", None)
        if custom_fn is None:
            raise RuntimeError(
                "pluggable CUDA allocators are not supported by this TensorPlay build"
            )
        cdll = ctypes.CDLL(path_to_so_file)
        alloc_sym = getattr(cdll, alloc_fn_name)
        free_sym = getattr(cdll, free_fn_name)
        alloc_ptr = ctypes.cast(alloc_sym, ctypes.c_void_p).value
        free_ptr = ctypes.cast(free_sym, ctypes.c_void_p).value
        if not alloc_ptr:
            raise AssertionError(f"alloc_fn '{alloc_fn_name}' resolved to NULL")
        if not free_ptr:
            raise AssertionError(f"free_fn '{free_fn_name}' resolved to NULL")
        self._cdll = cdll
        self._allocator = custom_fn(alloc_ptr, free_ptr)


def change_current_allocator(allocator) -> None:
    r"""Replace the active process-wide CUDA memory allocator.

    Must be called before any CUDA allocation has initialized the current
    allocator; otherwise raises ``RuntimeError``.
    """
    global _ACTIVE_PLUGGABLE_ALLOCATOR
    swap_fn = getattr(tensorplay._C, "_cuda_changeCurrentAllocator", None)
    if swap_fn is None:
        raise RuntimeError(
            "pluggable CUDA allocators are not supported by this TensorPlay build"
        )
    raw = allocator.allocator() if isinstance(allocator, _CUDAAllocator) else allocator
    swap_fn(raw)
    _ACTIVE_PLUGGABLE_ALLOCATOR = allocator


def _get_current_allocator() -> _CUDAAllocator:
    r"""Return the currently active custom CUDA allocator handle, if any."""
    get_fn = getattr(tensorplay._C, "_cuda_getAllocator", None)
    if get_fn is None:
        return _CUDAAllocator(None)
    return _CUDAAllocator(get_fn())


class MemPool:
    r"""Private memory pool managed by the CUDA caching allocator.

    Args:
        allocator (optional): A :class:`CUDAPluggableAllocator` (or its
            ``allocator()`` handle) used to service allocations routed to this
            pool. If ``None``, uses the built-in caching allocator.
        use_on_oom (bool): Allow default-pool allocations to reclaim unused
            cached segments from this pool on out-of-memory before failing.
        no_split (bool): Disable block splitting when reusing cached blocks
            inside this pool.
    """

    def __init__(
        self,
        allocator=None,
        use_on_oom: bool = False,
        no_split: bool = False,
    ):
        pool_cls = getattr(tensorplay._C, "_MemPool", None)
        if pool_cls is None:
            raise RuntimeError("MemPool is not supported by this TensorPlay build")
        raw = allocator.allocator() if isinstance(allocator, _CUDAAllocator) else allocator
        self._keepalive = allocator
        self._pool = pool_cls(raw, True, bool(use_on_oom), bool(no_split))

    @property
    def id(self) -> tuple[int, int]:
        r"""Return the ``(pool_id, device_index)`` identifier of this pool."""
        return self._pool.id

    @property
    def allocator(self):
        r"""Return the custom allocator associated with this pool, or ``None``."""
        return self._pool.allocator

    def use_count(self) -> int:
        r"""Return the live reference count of this memory pool."""
        return self._pool.use_count()

    def snapshot(self, include_traces: bool = True):
        r"""Return the allocator segment snapshot filtered to this pool."""
        return memory_snapshot(mempool_id=self.id, include_traces=include_traces)


@contextlib.contextmanager
def use_mem_pool(pool: MemPool, device=None):
    r"""Context manager routing current-thread CUDA allocations to ``pool``.

    Args:
        pool (MemPool): Target memory pool.
        device (Device or int, optional): Device index to route. Defaults to
            the current CUDA device.
    """
    begin_fn = getattr(tensorplay._C, "_cuda_beginAllocateCurrentThreadToPool", None)
    end_fn = getattr(tensorplay._C, "_cuda_endAllocateCurrentThreadToPool", None)
    release_fn = getattr(tensorplay._C, "_cuda_releaseMemPool", None)
    if begin_fn is None or end_fn is None or release_fn is None:
        raise RuntimeError("MemPool is not supported by this TensorPlay build")
    device_index = (
        tensorplay.cuda.current_device()
        if device is None
        else _get_device_index(device)
    )
    pool_id = pool.id
    begin_fn(device_index, pool_id)
    try:
        yield
    finally:
        end_fn(device_index, pool_id)
        release_fn(device_index, pool_id)
