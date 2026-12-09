"""Symmetric-memory rendezvous, collective and workspace helpers.

The module keeps a small amount of process-wide state (cached handles, the
allocation registry, the selected backend and the signal-pad size).  Every test
starts from a clean slate and the previous state is restored afterwards.
"""

from types import SimpleNamespace

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.distributed import _symmetric_memory as symmetric
from tensorplay.distributed._symmetric_memory import _nccl
from tensorplay.distributed._symmetric_memory import _nvshmem_triton
from tensorplay.distributed._symmetric_memory import _rocshmem_triton
from tensorplay.distributed._symmetric_memory import _shmem_triton
from tensorplay.distributed._symmetric_memory import _triton_kernels
from tensorplay.distributed._symmetric_memory import _shmem_triton_utils


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch, single_rank_group):
    saved = {
        "backend": symmetric._backend,
        "pad": symmetric._signal_pad_size,
        "class_pad": symmetric._SymmetricMemory.signal_pad_size,
        "enabled": set(symmetric._group_enabled),
        "test": (symmetric._test_enabled, symmetric._test_groups),
        "pools": dict(symmetric._mem_pools),
        "streams": dict(symmetric._backend_streams),
    }
    symmetric._tensor_handles.clear()
    symmetric._symmetric_tensors.clear()
    symmetric._workspace.clear()
    symmetric._backend = None
    symmetric._signal_pad_size = 0
    symmetric._SymmetricMemory.signal_pad_size = 0
    symmetric._group_enabled.clear()
    symmetric._test_enabled = False
    symmetric._test_groups = None
    try:
        yield
    finally:
        symmetric._tensor_handles.clear()
        symmetric._symmetric_tensors.clear()
        symmetric._workspace.clear()
        symmetric._backend = saved["backend"]
        symmetric._signal_pad_size = saved["pad"]
        symmetric._SymmetricMemory.signal_pad_size = saved["class_pad"]
        symmetric._group_enabled.clear()
        symmetric._group_enabled.update(saved["enabled"])
        symmetric._test_enabled, symmetric._test_groups = saved["test"]
        symmetric._mem_pools.clear()
        symmetric._mem_pools.update(saved["pools"])
        symmetric._backend_streams.clear()
        symmetric._backend_streams.update(saved["streams"])


class Group:
    """Stand-in group that reports its size and rank without a real group."""

    def __init__(self, size, rank=0):
        self._size = size
        self._rank = rank

    def size(self):
        return self._size

    def rank(self):
        return self._rank


# --- group helpers ---------------------------------------------------------


def test_group_name_accepts_strings():
    assert symmetric._group_name("worker") == "worker"


def test_group_name_reads_the_group_attribute():
    group = SimpleNamespace(group_name="dp")

    assert symmetric._group_name(group) == "dp"


def test_group_name_rejects_other_objects():
    with pytest.raises(TypeError, match="unsupported group type"):
        symmetric._group_name(5)


def test_group_size_falls_back_to_one():
    assert symmetric._group_size(None) == 1
    assert symmetric._group_size(SimpleNamespace(size=None)) == 1


def test_group_size_reads_callable_and_plain_sizes():
    assert symmetric._group_size(SimpleNamespace(size=lambda: 3)) == 3
    assert symmetric._group_size(SimpleNamespace(size=4)) == 4
    assert symmetric._group_size(SimpleNamespace(size=0)) == 1


def test_group_size_of_a_missing_name_is_an_error():
    with pytest.raises(ValueError):
        symmetric._group_size("missing-group")


def test_group_rank_defaults_and_reads_callables():
    assert symmetric._group_rank(None) == 0
    assert symmetric._group_rank(SimpleNamespace(rank=lambda: 2)) == 2


def test_group_rank_without_a_rank_is_an_error():
    with pytest.raises(ValueError):
        symmetric._group_rank(SimpleNamespace(rank=None))


def test_group_eligibility_and_test_mode():
    assert symmetric.is_symm_mem_enabled_for_group("dp") is False

    symmetric.enable_symm_mem_for_group("dp")

    assert symmetric.is_symm_mem_enabled_for_group(SimpleNamespace(group_name="dp"))
    assert symmetric.is_symm_mem_enabled_for_group("dp") is True
    assert symmetric.is_symm_mem_enabled_for_group("other") is False


def test_test_mode_scopes_the_enabled_groups():
    with symmetric._test_mode({"a"}):
        assert symmetric.is_symm_mem_enabled_for_group("a") is True
        assert symmetric.is_symm_mem_enabled_for_group("b") is False
    with symmetric._test_mode():
        assert symmetric.is_symm_mem_enabled_for_group("anything") is True
    assert symmetric.is_symm_mem_enabled_for_group("anything") is False


# --- allocation and rendezvous --------------------------------------------


def test_empty_allocates_a_registered_tensor():
    tensor = symmetric.empty(8)

    assert tuple(tensor.shape) == (8,)
    assert symmetric.is_symm_mem_tensor(tensor) is True
    assert symmetric.is_symm_mem_tensor(tp.empty(8)) is False


def test_empty_accepts_a_shape_sequence_or_positional_sizes():
    assert tuple(symmetric.empty((2, 3)).shape) == (2, 3)
    assert tuple(symmetric.empty(2, 3).shape) == (2, 3)
    assert symmetric.empty((2, 3)).dtype == tp.float32


def test_rendezvous_rejects_unregistered_tensors():
    with pytest.raises(ValueError, match="not allocated by symmetric memory"):
        symmetric.rendezvous(tp.empty(4), dist.group.WORLD)


def test_rendezvous_caches_handles_per_tensor_and_group():
    tensor = symmetric.empty(4)

    first = symmetric.rendezvous(tensor, dist.group.WORLD)
    second = symmetric.rendezvous(tensor, dist.group.WORLD)

    assert first is second
    assert first.group_name == symmetric._group_name(dist.group.WORLD)
    assert first.world_size == 1
    assert first.rank == 0
    assert first.buffer_size == 16
    assert first.get_backend() is None


def test_rendezvous_marks_the_group_enabled():
    symmetric.rendezvous(symmetric.empty(4), dist.group.WORLD)

    assert symmetric.is_symm_mem_enabled_for_group(
        symmetric._group_name(dist.group.WORLD)
    )


def test_handle_buffers_are_views_into_the_rendezvous_tensor():
    handle = symmetric.rendezvous(symmetric.empty(8), dist.group.WORLD)

    buffer = handle.get_buffer(0, (2, 4), None)

    assert tuple(buffer.shape) == (2, 4)
    assert handle.get_buffer(0, (2, 4), tp.float32).dtype == tp.float32
    assert tuple(handle.get_buffer(0, (), None).shape) == ()
    assert tuple(handle.get_remote_tensor(0, (2, 4), None).shape) == (2, 4)


def test_handle_buffer_validation():
    handle = symmetric.rendezvous(symmetric.empty(8), dist.group.WORLD)

    with pytest.raises(ValueError, match="invalid peer"):
        handle.get_buffer(-1, (2,), None)
    with pytest.raises(ValueError, match="invalid peer"):
        handle.get_buffer(1, (2,), None)
    with pytest.raises(ValueError, match="non-negative"):
        handle.get_buffer(0, (-1,), None)
    with pytest.raises(ValueError, match="dtype"):
        handle.get_buffer(0, (2,), tp.int64)
    with pytest.raises(ValueError, match="exceeds"):
        handle.get_buffer(0, (9,), None)
    with pytest.raises(ValueError, match="exceeds"):
        handle.get_buffer(0, (2,), None, storage_offset=7)


def test_handle_barrier_skips_single_rank_groups(monkeypatch):
    handle = symmetric.rendezvous(symmetric.empty(4), dist.group.WORLD)
    calls = []

    monkeypatch.setattr(symmetric.dist, "barrier", lambda **kwargs: calls.append(kwargs))

    handle.barrier()

    assert calls == []

    handle.world_size = 2
    handle.barrier(channel=1)

    assert calls == [{"group": handle.group_name}]


def test_workspace_is_cached_and_grows_on_demand():
    name = dist.group.WORLD.group_name
    first = symmetric.get_symm_mem_workspace(name, 16)

    assert int(first.tensor.numel()) == 16
    assert first.group_name == name
    assert first.tensor.dtype == tp.uint8

    reused = symmetric.get_symm_mem_workspace(name, 8)

    assert reused.tensor is first.tensor

    grown = symmetric.get_symm_mem_workspace(name, 32)

    assert int(grown.tensor.numel()) == 32
    assert grown.tensor is not first.tensor


def test_workspace_minimum_size_is_one_element():
    handle = symmetric.get_symm_mem_workspace(dist.group.WORLD.group_name, 0)

    assert int(handle.tensor.numel()) == 1


def test_backend_streams_are_created_lazily():
    assert symmetric._get_backend_stream(2) is None

    symmetric._backend_streams[2] = "stream"

    assert symmetric._get_backend_stream(2) == "stream"


# --- copies and collectives ------------------------------------------------


def test_copy_into_accepts_equal_and_reshaped_sources():
    equal = tp.zeros(4)
    symmetric._copy_into(equal, tp.ones(4))
    assert equal.tolist() == [1.0, 1.0, 1.0, 1.0]

    reshaped = tp.zeros(4)
    symmetric._copy_into(reshaped, tp.full((2, 2), 2.0))
    assert reshaped.tolist() == [2.0, 2.0, 2.0, 2.0]


def test_all_gather_clones_within_a_single_rank_group():
    tensor = tp.arange(4)

    gathered = symmetric._all_gather(tensor, 0, symmetric._group_name(dist.group.WORLD))

    assert gathered.tolist() == tensor.tolist()
    assert gathered is not tensor


def test_pipelined_all_gather_replays_every_peer():
    seen = []
    output = tp.zeros(2)

    symmetric._pipelined_all_gather_and_consume(
        tp.ones(2), lambda value, rank: seen.append(rank), output, dist.group.WORLD
    )

    assert seen == [0]
    assert output.tolist() == [1.0, 1.0]


def test_pipelined_multi_all_gather_replays_every_tensor():
    seen = []
    outputs = [tp.zeros(2), tp.zeros(2)]

    symmetric._pipelined_multi_all_gather_and_consume(
        [tp.ones(2), tp.full((2,), 2.0)],
        lambda values, rank: seen.append((len(values), rank)),
        outputs,
        dist.group.WORLD,
    )

    assert seen == [(2, 0), (2, 0)]
    assert outputs[0].tolist() == [1.0, 1.0]
    assert outputs[1].tolist() == [2.0, 2.0]


def test_pipelined_produce_walks_the_output_chunks():
    output = tp.zeros((2, 4))
    produced = []

    symmetric._pipelined_produce_and_all2all(
        lambda rank, chunk: produced.append((rank, tuple(chunk.shape))),
        output,
        Group(2),
        out_chunk_dim=1,
    )

    assert produced == [(0, (2, 2)), (1, (2, 2))]


def test_reduce_partials_supports_sum_and_average():
    partials = tp.full((3, 4), 6.0)

    summed = symmetric.reduce_partials(
        partials, dim=0, reduce_op="sum", output_dtype=tp.float32, group_size=3
    )
    averaged = symmetric.reduce_partials(
        partials, dim=0, reduce_op="avg", output_dtype=tp.float32, group_size=3
    )

    assert summed.tolist() == [18.0, 18.0, 18.0, 18.0]
    assert averaged.tolist() == [6.0, 6.0, 6.0, 6.0]


def test_reduce_partials_rejects_other_operations():
    with pytest.raises(ValueError, match="sum or avg"):
        symmetric.reduce_partials(
            tp.ones((2,)), dim=0, reduce_op="max", output_dtype=tp.float32, group_size=1
        )


def test_triton_reduce_partials_needs_the_peer_dimension():
    assert (
        symmetric.triton_reduce_partials_first_dim(
            tp.ones((2, 3)), reduce_op="sum", output_dtype=tp.float32, group_size=3
        )
        is None
    )
    assert (
        symmetric.triton_reduce_partials_first_dim(
            tp.tensor(1.0), reduce_op="sum", output_dtype=tp.float32, group_size=1
        )
        is None
    )


def test_triton_reduce_partials_reduces_a_matching_leading_dim():
    reduced = symmetric.triton_reduce_partials_first_dim(
        tp.ones((1, 3)), reduce_op="sum", output_dtype=tp.float32, group_size=1
    )

    assert reduced.tolist() == [1.0, 1.0, 1.0]


# --- fused matrix helpers --------------------------------------------------


def test_scale_mode_enumeration():
    assert symmetric._ScaleMode.UNSCALED.value == "unscaled"
    assert symmetric._ScaleMode.ROW_WISE_SHARDED.value == "row-wise-sharded"


def test_fp8_scale_modes_are_detected():
    shard = tp.ones((4, 3))

    assert (
        symmetric._check_and_verify_fp8_all_gather_scale_mode(shard, None, 0, 1)
        is symmetric._ScaleMode.UNSCALED
    )
    assert (
        symmetric._check_and_verify_fp8_all_gather_scale_mode(shard, tp.ones(1), 0, 1)
        is symmetric._ScaleMode.TENSOR_WISE
    )
    assert (
        symmetric._check_and_verify_fp8_all_gather_scale_mode(
            shard, tp.ones((4, 1)), 0, 1
        )
        is symmetric._ScaleMode.ROW_WISE_SHARDED
    )
    assert (
        symmetric._check_and_verify_fp8_all_gather_scale_mode(
            shard, tp.ones((4, 3)), 0, 1
        )
        is symmetric._ScaleMode.ROW_WISE_REPLICATED
    )


def test_fp8_scale_shapes_are_validated():
    with pytest.raises(ValueError, match="incompatible"):
        symmetric._check_and_verify_fp8_all_gather_scale_mode(
            tp.ones((4, 3)), tp.ones((2, 3)), 0, 1
        )


def test_all_gather_matmul_gathers_the_first_operand():
    shard = tp.ones((1, 2))
    weights = [tp.ones((2, 3)), tp.ones((2, 2))]

    gathered, products = symmetric._fused_all_gather_matmul_fallback(
        shard, weights, 0, dist.group.WORLD
    )

    assert tuple(gathered.shape) == (1, 2)
    assert [tuple(product.shape) for product in products] == [(1, 3), (1, 2)]
    assert products[0].tolist() == [[2.0, 2.0, 2.0]]


def test_all_gather_matmul_can_skip_the_gathered_operand():
    gathered, products = symmetric._fused_all_gather_matmul(
        tp.ones((1, 2)), [tp.ones((2, 3))], 0, dist.group.WORLD, return_A=False
    )

    assert gathered is None
    assert tuple(products[0].shape) == (1, 3)


def test_native_and_multimem_paths_are_not_selected():
    shard = tp.ones((1, 2))
    weights = [tp.ones((2, 3))]

    assert (
        symmetric._should_use_fused_all_gather_matmul_native(
            shard, weights, 0, dist.group.WORLD
        )
        is False
    )
    assert (
        symmetric._should_use_multimem_all_gather_matmul(
            shard, 0, dist.group.WORLD, True
        )
        is False
    )


def test_native_and_multimem_all_gather_matmul_compute_the_products():
    shard = tp.ones((1, 2))

    gathered, product = symmetric._fused_all_gather_matmul_native(
        shard, tp.ones((2, 3)), dist.group.WORLD
    )
    products = symmetric._multimem_all_gather_matmul(
        shard, [tp.ones((2, 3)), tp.ones((2, 2))], dist.group.WORLD
    )

    assert tuple(gathered.shape) == (1, 2)
    assert tuple(product.shape) == (1, 3)
    assert [tuple(item.shape) for item in products] == [(1, 3), (1, 2)]


def test_scaled_matmul_applies_every_scale_and_the_bias():
    result = symmetric._scaled_mm(
        tp.ones((2, 2)),
        tp.ones((2, 2)),
        tp.tensor(2.0),
        tp.tensor(3.0),
        tp.ones(2),
        tp.tensor(0.5),
        tp.float32,
    )

    assert result.tolist() == [[6.5, 6.5], [6.5, 6.5]]


def test_scaled_matmul_without_modifiers_keeps_the_dtype():
    result = symmetric._scaled_mm(
        tp.ones((2, 2)), tp.ones((2, 2)), None, None, None, None, None
    )

    assert result.tolist() == [[2.0, 2.0], [2.0, 2.0]]


def test_all_gather_scaled_matmul_gathers_sharded_scales():
    shard = tp.ones((1, 2))
    weights = [tp.ones((2, 3))]

    gathered, products = symmetric._fused_all_gather_scaled_matmul_fallback(
        shard,
        weights,
        tp.ones((1, 1)),
        [tp.ones(1)],
        0,
        dist.group.WORLD,
        [None],
        [None],
        [None],
        [False],
    )

    assert tuple(gathered.shape) == (1, 2)
    assert tuple(products[0].shape) == (1, 3)


def test_all_gather_scaled_matmul_wrapper():
    gathered, products = symmetric._fused_all_gather_scaled_matmul(
        tp.ones((1, 2)),
        [tp.ones((2, 3))],
        tp.ones(1),
        [tp.ones(1)],
        0,
        dist.group.WORLD,
        [None],
        [None],
        [None],
        [False],
    )

    assert tuple(gathered.shape) == (1, 2)
    assert tuple(products[0].shape) == (1, 3)


def test_contiguous_permutation_keeps_values():
    tensor = tp.arange(6).reshape(2, 3).permute(1, 0)

    result = symmetric.make_contiguous_for_perm(tensor, [1, 0])

    assert tuple(result.shape) == (3, 2)
    assert result.tolist() == tensor.tolist()


def test_all_gather_restride_moves_the_gather_dimension_first():
    result = symmetric.restride_A_shard_for_fused_all_gather_matmul(
        tp.ones((2, 3)), 1
    )

    assert tuple(result.shape) == (2, 3)


def test_matmul_reduce_scatter_reduces_and_keeps_the_shape():
    result = symmetric._fused_matmul_reduce_scatter(
        tp.ones((2, 3)), tp.ones((3, 4)), "sum", 0, dist.group.WORLD
    )

    assert tuple(result.shape) == (2, 4)
    assert result.tolist()[0] == [3.0, 3.0, 3.0, 3.0]


def test_matmul_reduce_scatter_impl_casts_the_result():
    result = symmetric._fused_matmul_reduce_scatter_impl(
        None,
        tp.ones((2, 3)),
        tp.ones((3, 4)),
        {},
        tp.float32,
        "sum",
        0,
        dist.group.WORLD,
    )

    assert result.dtype == tp.float32
    assert tuple(result.shape) == (2, 4)


def test_matmul_reduce_scatter_restride_keeps_the_shape():
    result = symmetric.restride_A_for_fused_matmul_reduce_scatter(
        tp.ones((2, 3)), 1
    )

    assert tuple(result.shape) == (2, 3)


def test_scaled_matmul_reduce_scatter_applies_the_scales():
    result = symmetric._fused_scaled_matmul_reduce_scatter(
        tp.ones((2, 2)),
        tp.ones((2, 2)),
        tp.tensor(2.0),
        tp.tensor(3.0),
        "sum",
        0,
        0,
        dist.group.WORLD,
        [2, 2],
    )

    assert result.tolist() == [[12.0, 12.0], [12.0, 12.0]]


def test_scaled_matmul_reduce_scatter_impl_reads_the_scale_kwargs():
    result = symmetric._fused_scaled_matmul_reduce_scatter_impl(
        None,
        tp.ones((2, 2)),
        tp.ones((2, 2)),
        tp.tensor(2.0),
        {"scale_b": tp.tensor(3.0), "scale_result": tp.tensor(0.5)},
        tp.float32,
        "sum",
        0,
        0,
        dist.group.WORLD,
        [2, 2],
    )

    assert result.dtype == tp.float32
    assert result.tolist() == [[6.0, 6.0], [6.0, 6.0]]


def test_scaled_matmul_reduce_scatter_fallback():
    result = symmetric._fused_scaled_matmul_reduce_scatter_fallback(
        tp.ones((2, 2)),
        tp.ones((2, 2)),
        tp.ones(1),
        tp.ones(1),
        "sum",
        0,
        0,
        dist.group.WORLD,
        [2, 2],
    )

    assert result.tolist() == [[2.0, 2.0], [2.0, 2.0]]


def test_scalar_type_conversion_maps_indices_to_dtypes():
    assert symmetric._maybe_convert_scalar_types_to_dtypes([0, 5, None]) == [
        tp.uint8,
        tp.float16,
        None,
    ]
    assert symmetric._maybe_convert_scalar_types_to_dtypes([17]) == [tp.float8_e4m3fn]
    assert symmetric._maybe_convert_scalar_types_to_dtypes([]) == []


def test_scalar_type_conversion_passes_non_integers_through():
    assert symmetric._maybe_convert_scalar_types_to_dtypes([tp.int64]) == [tp.int64]


def test_scalar_type_conversion_rejects_unknown_indices():
    with pytest.raises(ValueError, match="unrecognized scalar type"):
        symmetric._maybe_convert_scalar_types_to_dtypes([99])
    with pytest.raises(ValueError, match="unrecognized scalar type"):
        symmetric._maybe_convert_scalar_types_to_dtypes([-1])


def test_work_is_immediately_complete():
    work = symmetric.Work()

    assert work.wait() is True
    assert work.wait(timeout=None) is True


# --- low-contention helpers ------------------------------------------------


def test_low_contention_metadata_describes_the_gathered_tensor():
    assert symmetric._low_contention_all_gather_meta(tp.ones((2, 3)), dist.group.WORLD) == (
        1,
        2,
        3,
    )
    assert symmetric._lc_ag_out_shape(tp.ones((2, 3)), 4) == (4, 2, 3)


def test_low_contention_output_shape_is_validated():
    symmetric._check_lc_ag_out(tp.ones((2, 3)), tp.zeros((1, 2, 3)), dist.group.WORLD)

    with pytest.raises(ValueError, match="output shape must be"):
        symmetric._check_lc_ag_out(
            tp.ones((2, 3)), tp.zeros((1, 2)), dist.group.WORLD
        )


def test_low_contention_all_gather_variants():
    tensor = tp.ones((2, 3))

    plain = symmetric._low_contention_all_gather(tensor, dist.group.WORLD)
    multicast = symmetric._low_contention_all_gather_ce_multicast(
        tensor, dist.group.WORLD
    )
    implemented = symmetric._low_contention_all_gather_ce_multicast_impl(
        tensor, dist.group.WORLD
    )

    assert plain.tolist() == tensor.tolist()
    assert multicast.tolist() == tensor.tolist()
    assert implemented.tolist() == tensor.tolist()
    assert (
        symmetric._low_contention_all_gather_ce_multicast_meta(
            tensor, dist.group.WORLD
        )
        == (1, 2, 3)
    )


def test_low_contention_all_gather_writes_the_preallocated_output():
    output = tp.zeros((1, 2, 3))

    returned = symmetric._low_contention_all_gather_ce_multicast_out(
        tp.ones((2, 3)), dist.group.WORLD, output
    )

    assert returned is output
    assert output.tolist()[0] == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    assert (
        symmetric._low_contention_all_gather_ce_multicast_out_meta(
            tp.ones((2, 3)), dist.group.WORLD, output
        )
        == (1, 2, 3)
    )


def test_low_contention_reduce_scatter_variants():
    tensor = tp.ones((4, 2))

    assert symmetric._low_contention_reduce_scatter_meta(
        tensor, "sum", dist.group.WORLD
    ) == (4, 2)

    plain = symmetric._low_contention_reduce_scatter(tensor, "sum", dist.group.WORLD)
    symbolic = symmetric._low_contention_reduce_scatter_with_symm_mem_input(
        tensor, "sum", dist.group.WORLD
    )
    workspace = symmetric._low_contention_reduce_scatter_with_workspace(
        tensor, "sum", dist.group.WORLD
    )

    assert plain.tolist() == tensor.tolist()
    assert plain is not tensor
    assert symbolic.tolist() == tensor.tolist()
    assert workspace.tolist() == tensor.tolist()


def test_multicast_is_required_for_the_specialised_kernels():
    with pytest.raises(RuntimeError, match="all_gather requires multicast support"):
        symmetric._require_multicast(0, "all_gather")


def test_signal_pad_capacity_is_checked_against_the_group():
    symmetric.set_signal_pad_size(2)
    handle = symmetric.rendezvous(symmetric.empty(4), dist.group.WORLD)

    with pytest.raises(ValueError, match="signal pad is too small"):
        symmetric._check_lc_signal_pad_capacity(handle)


def test_signal_pad_capacity_accepts_a_large_enough_pad():
    symmetric.set_signal_pad_size(4)
    handle = symmetric.rendezvous(symmetric.empty(4), dist.group.WORLD)

    assert symmetric._check_lc_signal_pad_capacity(handle) is None


def test_vdev_metadata_follows_the_output_buffer():
    assert symmetric._all_to_all_vdev_2d_meta(
        tp.ones((2, 3)), tp.ones((3, 2)), 0, 1, dist.group.WORLD
    ) == (3, 2)
    assert symmetric._all_to_all_vdev_2d_offset_meta(
        tp.ones((2, 3)), tp.ones((3, 2)), 0, 1, dist.group.WORLD, 4
    ) == (3, 2)


def test_implicit_mempool_switch_reads_the_environment(monkeypatch):
    monkeypatch.delenv("TP_SYMM_MEM_IMPLICIT_POOL", raising=False)
    assert symmetric._should_use_implicit_mempool() is True

    monkeypatch.setenv("TP_SYMM_MEM_IMPLICIT_POOL", "0")
    assert symmetric._should_use_implicit_mempool() is False

    monkeypatch.setenv("TP_SYMM_MEM_IMPLICIT_POOL", "1")
    assert symmetric._should_use_implicit_mempool() is True


# --- configuration ---------------------------------------------------------


def test_backend_selection_and_validation():
    assert symmetric.get_backend(None) is None

    symmetric.set_backend("CUDA")

    assert symmetric.get_backend("cpu") == "CUDA"

    with pytest.raises(ValueError, match="unsupported"):
        symmetric.set_backend("BAD")


def test_backend_cannot_change_after_allocation():
    symmetric.set_backend("CUDA")
    symmetric.empty(2)

    symmetric.set_backend("CUDA")

    with pytest.raises(RuntimeError, match="cannot change after allocation"):
        symmetric.set_backend("NCCL")


def test_mempool_allocators_are_cached_per_device():
    pool = symmetric.get_mem_pool("cpu")

    assert pool is symmetric.get_mem_pool("cpu")
    assert pool is symmetric.get_mempool_allocator("cpu")
    assert symmetric.get_mem_pool("cuda:0") is not pool


def test_signal_pad_size_round_trip():
    assert symmetric.get_signal_pad_size() == 0

    symmetric.set_signal_pad_size(4)

    assert symmetric.get_signal_pad_size() == 4
    assert symmetric._SymmetricMemory.signal_pad_size == 4

    with pytest.raises(ValueError, match="non-negative"):
        symmetric.set_signal_pad_size(-1)


def test_signal_pad_size_is_frozen_after_allocation():
    symmetric.empty(2)

    symmetric.set_signal_pad_size(0)

    with pytest.raises(RuntimeError, match="before allocation"):
        symmetric.set_signal_pad_size(4)


def test_nvshmem_is_reported_unavailable():
    assert symmetric.is_nvshmem_available() is False


# --- peer accesses ---------------------------------------------------------


def test_get_copies_a_slice_from_the_peer_buffer():
    handle = symmetric.rendezvous(symmetric.empty(8), dist.group.WORLD)
    handle.tensor.copy_(tp.arange(8).float())

    destination = tp.zeros(3)

    symmetric.get(destination, handle, 0, offset=1)

    assert destination.tolist() == [1.0, 2.0, 3.0]


def test_get_validates_peer_and_offset():
    handle = symmetric.rendezvous(symmetric.empty(8), dist.group.WORLD)
    destination = tp.zeros(2)

    with pytest.raises(ValueError, match="invalid peer or offset"):
        symmetric.get(destination, handle, 1)
    with pytest.raises(ValueError, match="invalid peer or offset"):
        symmetric.get(destination, handle, 0, offset=-1)


def test_put_signal_copies_and_counts_signals():
    source = tp.arange(4).float()
    handle = symmetric.rendezvous(symmetric.empty(4), dist.group.WORLD)

    symmetric.put_signal(source, handle, 0)
    symmetric.put_signal(source, handle, 0)

    assert handle.tensor.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert handle._signals == {0: 2}

    with pytest.raises(ValueError, match="invalid peer"):
        symmetric.put_signal(source, handle, 5)


def test_wait_signal_returns_for_unknown_peers():
    handle = symmetric.rendezvous(symmetric.empty(4), dist.group.WORLD)

    assert symmetric.wait_signal(handle, 3) is None


# --- reduce-scatter and all-to-all ----------------------------------------


def test_reduce_scatter_offset_identity_on_a_single_rank():
    source = tp.arange(6).reshape(3, 2).float()
    out = [tp.zeros((3, 2))]

    symmetric.reduce_scatter_offset(source, out, dist.group.WORLD, dim=0)

    assert out[0].tolist() == source.tolist()


def test_reduce_scatter_offset_accepts_explicit_offsets():
    source = tp.ones((2, 3)).float()
    out = [tp.zeros((2, 3))]

    symmetric.reduce_scatter_offset(
        source, out, dist.group.WORLD, dim=1, offsets=[3], dst_ranks=[0]
    )

    assert out[0].tolist() == source.tolist()


def test_reduce_scatter_offset_validates_its_arguments():
    source = tp.ones((4, 2)).float()

    with pytest.raises(ValueError, match="dim must be 0 or 1"):
        symmetric.reduce_scatter_offset(source, [], dist.group.WORLD, dim=2)
    with pytest.raises(ValueError, match="red_op must be sum or avg"):
        symmetric.reduce_scatter_offset(
            source, [], dist.group.WORLD, dim=0, red_op="max"
        )
    with pytest.raises(ValueError, match="offsets must end"):
        symmetric.reduce_scatter_offset(
            source, [], dist.group.WORLD, dim=0, offsets=[2]
        )
    with pytest.raises(ValueError, match="offsets must end"):
        symmetric.reduce_scatter_offset(
            source, [], dist.group.WORLD, dim=0, offsets=[0, 4]
        )
    with pytest.raises(ValueError, match="dst_ranks"):
        symmetric.reduce_scatter_offset(
            source, [], dist.group.WORLD, dim=0, offsets=[4], dst_ranks=[1]
        )
    with pytest.raises(ValueError, match="owned block"):
        symmetric.reduce_scatter_offset(
            source, [], dist.group.WORLD, dim=0, offsets=[4], dst_ranks=[0]
        )


def test_reduce_scatter_offset_validates_multi_rank_offsets():
    source = tp.ones((4, 2)).float()
    group = Group(2)

    with pytest.raises(ValueError, match="strictly increasing"):
        symmetric.reduce_scatter_offset(
            source, [], group, dim=0, offsets=[4, 4], dst_ranks=[0, 1]
        )
    with pytest.raises(ValueError, match="dst_ranks"):
        symmetric.reduce_scatter_offset(
            source, [], group, dim=0, offsets=[2, 4], dst_ranks=[0, 2]
        )
    with pytest.raises(ValueError, match="owned block"):
        symmetric.reduce_scatter_offset(
            source, [], group, dim=0, offsets=[2, 4], dst_ranks=[0, 1]
        )


def test_reduce_scatter_offset_assigns_blocks(monkeypatch):
    def all_gather(outputs, inputs, group=None):
        for index, output in enumerate(outputs):
            output.copy_(inputs * (index + 1))

    monkeypatch.setattr(symmetric.dist, "all_gather", all_gather)

    source = tp.arange(4).float()
    out = [tp.zeros(2)]

    symmetric.reduce_scatter_offset(
        source, out, Group(2), dim=0, offsets=[2, 4], dst_ranks=[0, 1]
    )

    assert out[0].tolist() == [0.0, 3.0]


def test_reduce_scatter_offset_averages_the_blocks(monkeypatch):
    def all_gather(outputs, inputs, group=None):
        for index, output in enumerate(outputs):
            output.copy_(inputs * (index + 1))

    monkeypatch.setattr(symmetric.dist, "all_gather", all_gather)

    source = tp.arange(4).float()
    out = [tp.zeros(2)]

    symmetric.reduce_scatter_offset(
        source,
        out,
        Group(2),
        dim=0,
        offsets=[2, 4],
        dst_ranks=[0, 1],
        red_op="avg",
    )

    assert out[0].tolist() == [0.0, 1.5]


def test_reduce_scatter_offset_delivers_several_blocks_to_one_rank(monkeypatch):
    def all_gather(outputs, inputs, group=None):
        for output in outputs:
            output.copy_(inputs)

    monkeypatch.setattr(symmetric.dist, "all_gather", all_gather)

    source = tp.arange(4).float()
    out = [tp.zeros(2), tp.zeros(2)]

    symmetric.reduce_scatter_offset(
        source, out, Group(2), dim=0, offsets=[2, 4], dst_ranks=[0, 0]
    )

    assert out[0].tolist() == [0.0, 2.0]
    assert out[1].tolist() == [4.0, 6.0]


def test_all_to_all_nd_identity_on_a_single_rank():
    source = tp.arange(6).float().reshape(3, 2)
    out = tp.zeros((3, 2))

    symmetric.all_to_all_nd(source, out, 0, 1, group=dist.group.WORLD)

    assert out.tolist() == source.tolist()


def test_all_to_all_nd_rejects_unsupported_dimension_pairs():
    source = symmetric.empty(6).view(3, 2)
    out = tp.zeros((3, 2))

    with pytest.raises(ValueError, match="dimension exchanges"):
        symmetric.all_to_all_nd(source, out, 0, 0, group=dist.group.WORLD)


def test_all_to_all_nd_exchanges_blocks(monkeypatch):
    def all_to_all(outputs, inputs, group=None):
        for output, chunk in zip(outputs, inputs):
            output.copy_(chunk)

    monkeypatch.setattr(symmetric.dist, "all_to_all", all_to_all)

    source = tp.arange(4).reshape(4, 1).float()
    out = tp.zeros((2, 2))

    symmetric.all_to_all_nd(source, out, 0, 1, group=Group(2))

    assert out.tolist() == [[0.0, 2.0], [1.0, 3.0]]


def test_all_to_all_nd_validates_the_scatter_extent():
    source = tp.ones((3, 2))
    out = tp.zeros((3, 2))

    with pytest.raises(ValueError, match="divisible by group size"):
        symmetric.all_to_all_nd(source, out, 0, 1, group=Group(2))


def test_all_to_all_nd_validates_the_output_shape(monkeypatch):
    def all_to_all(outputs, inputs, group=None):
        for output, chunk in zip(outputs, inputs):
            output.copy_(chunk)

    monkeypatch.setattr(symmetric.dist, "all_to_all", all_to_all)

    with pytest.raises(ValueError, match="out shape must be"):
        symmetric.all_to_all_nd(tp.ones((4, 2)), tp.zeros((4, 2)), 0, 1, group=Group(2))


def test_remote_tensor_helpers_report_one_entry_per_rank():
    local = symmetric.empty(4)

    default = symmetric._get_remote_tensors_default(
        local, symmetric._group_name(dist.group.WORLD)
    )
    meta = symmetric._get_remote_tensors_meta(local, dist.group.WORLD)

    assert len(default) == 1
    assert len(meta) == 1
    assert meta[0].tolist() == local.tolist()


# --- command registration --------------------------------------------------


def test_external_nccl_registration_lifetime(monkeypatch):
    monkeypatch.setattr(_nccl, "_registrations", {})

    handle = _nccl.register_external_nccl_comm("dp", 123, "cpu")

    assert _nccl._registrations[("dp", "cpu")] == (123, handle)
    assert handle._active is True

    with handle as entered:
        assert entered is handle

    assert handle._active is False
    assert ("dp", "cpu") not in _nccl._registrations

    handle.unregister()


def test_external_nccl_registration_validates_the_pointer(monkeypatch):
    monkeypatch.setattr(_nccl, "_registrations", {})

    for pointer in (0, -1, "123"):
        with pytest.raises(ValueError, match="positive opaque pointer"):
            _nccl.register_external_nccl_comm("dp", pointer, "cpu")


def test_external_nccl_registration_destructor_is_safe(monkeypatch):
    monkeypatch.setattr(_nccl, "_registrations", {})

    handle = _nccl.register_external_nccl_comm("dp", 7, "cpu")
    handle.__del__()

    assert ("dp", "cpu") not in _nccl._registrations


def test_shmem_kernel_registry_tracks_names(monkeypatch):
    monkeypatch.setattr(_shmem_triton_utils.ShmemKernelRegistry, "_to_init", {})

    _shmem_triton_utils.ShmemKernelRegistry.register("kernel")
    _shmem_triton_utils.ShmemKernelRegistry.register("kernel")

    assert _shmem_triton_utils.ShmemKernelRegistry.has("kernel") is True

    _shmem_triton_utils.ShmemKernelRegistry.deregister("kernel")

    assert _shmem_triton_utils.ShmemKernelRegistry.has("kernel") is False


def test_init_hook_ignores_unknown_kernels(monkeypatch):
    monkeypatch.setattr(_shmem_triton_utils.ShmemKernelRegistry, "_to_init", {})
    initialized = []

    class Logger:
        def warning(self, message, *args):
            raise AssertionError("unexpected warning")

    class Kernel:
        __name__ = "unknown"

    _shmem_triton_utils.run_shmem_init_hook(
        kwargs={"fn": Kernel()},
        registry=_shmem_triton_utils.ShmemKernelRegistry,
        module_init=initialized.append,
        logger=Logger(),
    )

    assert initialized == []


def test_init_hook_warns_when_the_module_is_missing(monkeypatch):
    monkeypatch.setattr(
        _shmem_triton_utils.ShmemKernelRegistry, "_to_init", {"kernel": None}
    )
    warnings = []

    class Logger:
        def warning(self, message, *args):
            warnings.append(message % args)

    class Kernel:
        __name__ = "kernel"

    _shmem_triton_utils.run_shmem_init_hook(
        kwargs={"fn": Kernel()},
        registry=_shmem_triton_utils.ShmemKernelRegistry,
        module_init=lambda module: None,
        logger=Logger(),
    )

    assert warnings == ["compiled kernel kernel has no loadable module"]


def test_init_hook_initialises_registered_modules(monkeypatch):
    monkeypatch.setattr(
        _shmem_triton_utils.ShmemKernelRegistry, "_to_init", {"kernel": None}
    )
    initialized = []

    class Logger:
        def warning(self, message, *args):
            raise AssertionError("unexpected warning")

    class Kernel:
        __name__ = "kernel"

    class Compiled:
        module = "loaded-module"

    _shmem_triton_utils.run_shmem_init_hook(
        kwargs={"fn": Kernel(), "kernel": Compiled()},
        registry=_shmem_triton_utils.ShmemKernelRegistry,
        module_init=initialized.append,
        logger=Logger(),
    )

    assert initialized == ["loaded-module"]


def test_init_hook_unwraps_the_jit_function(monkeypatch):
    monkeypatch.setattr(
        _shmem_triton_utils.ShmemKernelRegistry, "_to_init", {"kernel": None}
    )
    initialized = []

    class Logger:
        def warning(self, message, *args):
            raise AssertionError("unexpected warning")

    class Function:
        __name__ = "kernel"

    class Wrapper:
        jit_function = Function()

    class Compiled:
        module = "loaded-module"

    _shmem_triton_utils.run_shmem_init_hook(
        kwargs={"fn": Wrapper(), "kernel": Compiled()},
        registry=_shmem_triton_utils.ShmemKernelRegistry,
        module_init=initialized.append,
        logger=Logger(),
    )

    assert initialized == ["loaded-module"]


# --- backend finders -------------------------------------------------------


def test_nvshmem_finder_requires_a_library(monkeypatch, tmp_path):
    monkeypatch.delenv("TP_NVSHMEM_DEVICE_LIBRARY", raising=False)
    monkeypatch.setattr(_nvshmem_triton.NvshmemLibFinder, "found_device_lib_path", None)

    with pytest.raises(RuntimeError, match="unavailable"):
        _nvshmem_triton.NvshmemLibFinder.find_device_library()

    missing = tmp_path / "missing.so"
    monkeypatch.setenv("TP_NVSHMEM_DEVICE_LIBRARY", str(missing))

    with pytest.raises(RuntimeError, match="unavailable"):
        _nvshmem_triton.NvshmemLibFinder.find_device_library()


def test_nvshmem_finder_caches_the_library_path(monkeypatch, tmp_path):
    library = tmp_path / "lib.so"
    library.write_bytes(b"")
    monkeypatch.setenv("TP_NVSHMEM_DEVICE_LIBRARY", str(library))
    monkeypatch.setattr(_nvshmem_triton.NvshmemLibFinder, "found_device_lib_path", None)

    assert _nvshmem_triton.NvshmemLibFinder.find_device_library() == str(library)
    assert _nvshmem_triton.NvshmemLibFinder.found_device_lib_path == str(library)


def test_nvshmem_triton_enable_is_not_available():
    with pytest.raises(NotImplementedError, match="requires_nvshmem"):
        _nvshmem_triton.enable_triton()


def test_nvshmem_requires_a_callable_kernel():
    with pytest.raises(TypeError, match="callable kernel"):
        _nvshmem_triton.requires_nvshmem(5)


def test_nvshmem_registration_requires_the_library(monkeypatch):
    monkeypatch.delenv("TP_NVSHMEM_DEVICE_LIBRARY", raising=False)
    monkeypatch.setattr(_nvshmem_triton.NvshmemLibFinder, "found_device_lib_path", None)

    with pytest.raises(RuntimeError, match="unavailable"):
        _nvshmem_triton.requires_nvshmem(lambda: None)


def test_nvshmem_registration_tracks_the_kernel(monkeypatch, tmp_path):
    library = tmp_path / "lib.so"
    library.write_bytes(b"")
    monkeypatch.setenv("TP_NVSHMEM_DEVICE_LIBRARY", str(library))
    monkeypatch.setattr(_nvshmem_triton.NvshmemLibFinder, "found_device_lib_path", None)
    monkeypatch.setattr(_nvshmem_triton.NvshmemKernelRegistry, "_to_init", {})

    def kernel():
        pass

    assert _nvshmem_triton.requires_nvshmem(kernel) is kernel
    assert _nvshmem_triton.NvshmemKernelRegistry.has("kernel") is True
    assert _nvshmem_triton._nvshmem_init_hook() is None


def test_rocshmem_finder_requires_a_library(monkeypatch, tmp_path):
    monkeypatch.delenv("TP_ROCSHMEM_DEVICE_LIBRARY", raising=False)
    monkeypatch.setattr(
        _rocshmem_triton.RocshmemLibFinder, "found_device_lib_path", None
    )

    with pytest.raises(RuntimeError, match="unavailable"):
        _rocshmem_triton.RocshmemLibFinder.find_device_library()


def test_rocshmem_registration_requires_a_callable_and_the_library(monkeypatch, tmp_path):
    with pytest.raises(TypeError, match="callable kernel"):
        _rocshmem_triton.requires_rocshmem(5)

    library = tmp_path / "lib.so"
    library.write_bytes(b"")
    monkeypatch.setenv("TP_ROCSHMEM_DEVICE_LIBRARY", str(library))
    monkeypatch.setattr(
        _rocshmem_triton.RocshmemLibFinder, "found_device_lib_path", None
    )
    monkeypatch.setattr(_rocshmem_triton.RocshmemKernelRegistry, "_to_init", {})

    def kernel():
        pass

    assert _rocshmem_triton.requires_rocshmem(kernel) is kernel
    assert _rocshmem_triton.RocshmemKernelRegistry.has("kernel") is True
    assert _rocshmem_triton._rocshmem_init_hook() is None


def test_shmem_backend_routes_to_the_nvshmem_finder(monkeypatch, tmp_path):
    assert _shmem_triton.get_shmem_backend_module() is _nvshmem_triton

    library = tmp_path / "lib.so"
    library.write_bytes(b"")
    monkeypatch.setenv("TP_NVSHMEM_DEVICE_LIBRARY", str(library))
    monkeypatch.setattr(_nvshmem_triton.NvshmemLibFinder, "found_device_lib_path", None)
    monkeypatch.setattr(_nvshmem_triton.NvshmemKernelRegistry, "_to_init", {})

    def kernel():
        pass

    assert _shmem_triton.requires_shmem(kernel) is kernel


def test_reduce_partials_first_dim_kernel_writes_the_output():
    output = tp.zeros(2)

    returned = _triton_kernels.reduce_partials_first_dim_kernel(
        tp.ones((3, 2)), output, 3
    )

    assert returned is output
    assert output.tolist() == [3.0, 3.0]


def test_reduce_partials_first_dim_kernel_can_average():
    output = tp.zeros(2)

    _triton_kernels.reduce_partials_first_dim_kernel(
        tp.full((3, 2), 6.0), output, 3, average=True
    )

    assert output.tolist() == [6.0, 6.0]
