"""Mesh descriptions and tensor helpers used by composable fully sharded modules."""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed._composable import contract as contract_module
from tensorplay.distributed.fsdp._fully_shard import _fsdp_common as common


class _Mesh:
    """Minimal mesh exposing the attributes the helpers consume."""

    def __init__(self, shape, names=None, group=None, local_rank=0):
        self.shape = shape
        self.mesh_dim_names = names
        self._group = group
        self._local_rank = local_rank

    def ndim(self):
        return len(self.shape)

    def size(self, dim):
        return self.shape[dim]

    def get_group(self, dim):
        if self._group is None:
            raise RuntimeError("no group")
        return self._group

    def get_local_rank(self, dim):
        if isinstance(self._local_rank, Exception):
            raise self._local_rank
        return self._local_rank


class _ShapeMesh:
    """Mesh without a callable ``ndim``, so the shape fallback is used."""

    def __init__(self, shape):
        self.shape = shape

    def size(self, dim):
        return self.shape[dim]


class _BareMesh:
    """Mesh exposing neither ``ndim`` nor ``shape``."""


class _RankGroup:
    def __init__(self, rank):
        self._rank = rank

    def rank(self):
        return self._rank


# --- capture disabling -----------------------------------------------------


def test_capture_disabling_calls_the_wrapped_function():
    @common._disable_capture
    def add(value):
        return value + 1

    assert add(2) == 3
    assert add.__name__ == "add"


def test_functorch_disabling_passes_through_when_inactive(monkeypatch):
    monkeypatch.setattr(
        common.tp,
        "_C",
        SimpleNamespace(
            _are_functorch_transforms_active=lambda: False,
            _DisableFuncTorch=None,
        ),
    )

    @common._disable_functorch_if_active
    def add(value):
        return value + 1

    assert add(2) == 3


def test_functorch_disabling_uses_the_context_when_active(monkeypatch):
    entered = []

    class _Context:
        def __enter__(self):
            entered.append(True)

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        common.tp,
        "_C",
        SimpleNamespace(
            _are_functorch_transforms_active=lambda: True,
            _DisableFuncTorch=_Context,
        ),
    )

    @common._disable_functorch_if_active
    def value():
        return 5

    assert value() == 5
    assert entered == [True]


def test_functorch_disabling_ignores_failing_active_checks(monkeypatch):
    def fail():
        raise RuntimeError("no transforms")

    monkeypatch.setattr(
        common.tp,
        "_C",
        SimpleNamespace(_are_functorch_transforms_active=fail, _DisableFuncTorch=None),
    )

    @common._disable_functorch_if_active
    def value():
        return 5

    assert value() == 5


# --- mesh geometry ---------------------------------------------------------


def test_mesh_ndim_prefers_the_method():
    assert common._mesh_ndim(_Mesh((2, 3))) == 2


def test_mesh_ndim_falls_back_to_the_shape():
    assert common._mesh_ndim(_ShapeMesh((2, 3, 4))) == 3


def test_mesh_ndim_accepts_an_integer_attribute():
    assert common._mesh_ndim(SimpleNamespace(ndim=2)) == 2


def test_meshes_without_geometry_are_rejected():
    with pytest.raises(TypeError, match="ndim or shape"):
        common._mesh_ndim(_BareMesh())


def test_meshes_must_have_a_positive_rank():
    with pytest.raises(ValueError, match="at least one dimension"):
        common._mesh_ndim(SimpleNamespace(ndim=0))


def test_a_missing_dimension_is_none():
    assert common._mesh_dim_index(_Mesh((2, 3)), None) is None


def test_boolean_dimensions_are_rejected():
    with pytest.raises(TypeError, match="integer or string"):
        common._mesh_dim_index(_Mesh((2, 3)), True)


def test_named_dimensions_are_resolved():
    mesh = _Mesh((2, 3), names=("replicate", "shard"))

    assert common._mesh_dim_index(mesh, "shard") == 1


def test_unknown_named_dimensions_raise_key_errors():
    with pytest.raises(KeyError):
        common._mesh_dim_index(_Mesh((2, 3), names=("data",)), "shard")


def test_meshes_without_dimension_names_raise_key_errors():
    with pytest.raises(KeyError):
        common._mesh_dim_index(_Mesh((2, 3)), "shard")


def test_negative_dimensions_count_from_the_end():
    assert common._mesh_dim_index(_Mesh((2, 3)), -1) == 1


def test_dimensions_outside_the_mesh_are_rejected():
    with pytest.raises(ValueError, match="outside the mesh"):
        common._mesh_dim_index(_Mesh((2, 3)), 2)


def test_a_group_is_only_returned_for_a_real_shard_dimension(monkeypatch):
    monkeypatch.setattr(common.dist, "is_initialized", lambda: True)

    assert common._mesh_group(_Mesh((2, 3)), None) is None


def test_singleton_dimensions_have_no_group(monkeypatch):
    monkeypatch.setattr(common.dist, "is_initialized", lambda: True)

    assert common._mesh_group(_Mesh((1, 3)), 0) is None


def test_groups_are_skipped_without_distribution(monkeypatch):
    monkeypatch.setattr(common.dist, "is_initialized", lambda: False)

    assert common._mesh_group(_Mesh((2, 3)), 0) is None


def test_meshes_without_groups_are_rejected(monkeypatch):
    monkeypatch.setattr(common.dist, "is_initialized", lambda: True)

    with pytest.raises(TypeError, match="get_group"):
        common._mesh_group(_ShapeMesh((2, 3)), 0)


def test_the_group_is_returned_for_sharded_dimensions(monkeypatch):
    monkeypatch.setattr(common.dist, "is_initialized", lambda: True)
    mesh = _Mesh((2, 3), group="process-group")

    assert common._mesh_group(mesh, 0) == "process-group"


def test_ranks_come_from_the_process_group(monkeypatch):
    monkeypatch.setattr(common.dist, "get_rank", lambda group: 3)

    assert common._mesh_rank(_Mesh((2,)), 0, "group") == 3


def test_ranks_fall_back_to_the_group_attribute(monkeypatch):
    def failing(group):
        raise RuntimeError("not a process group")

    monkeypatch.setattr(common.dist, "get_rank", failing)

    assert common._mesh_rank(_Mesh((2,)), 0, _RankGroup(4)) == 4


def test_ranks_fall_back_to_the_mesh_local_rank(monkeypatch):
    def failing(group):
        raise RuntimeError("not a process group")

    monkeypatch.setattr(common.dist, "get_rank", failing)

    assert common._mesh_rank(_Mesh((2,), local_rank=5), 0, "group") == 5


def test_ranks_default_to_zero_when_nothing_answers(monkeypatch):
    def failing(group):
        raise RuntimeError("not a process group")

    monkeypatch.setattr(common.dist, "get_rank", failing)
    mesh = _Mesh((2,), local_rank=RuntimeError("no local rank"))

    assert common._mesh_rank(mesh, 0, "group") == 0


# --- mesh information dataclasses -----------------------------------------


def test_data_parallel_mesh_info_normalises_named_dimensions():
    mesh = _Mesh((2, 3), names=("replicate", "shard"))

    info = common.DataParallelMeshInfo(
        mesh, shard_mesh_dim="shard", replicate_mesh_dim="replicate"
    )

    assert info.shard_mesh_dim == 1
    assert info.replicate_mesh_dim == 0
    assert info.shard_mesh is mesh
    assert info.is_spmd_mesh is False


def test_data_parallel_mesh_info_requires_a_mesh():
    with pytest.raises(ValueError, match="mesh cannot be None"):
        common.DataParallelMeshInfo(None)


def test_data_parallel_mesh_info_requires_a_dimension():
    with pytest.raises(ValueError, match="at least one data-parallel"):
        common.DataParallelMeshInfo(_Mesh((2, 3)), shard_mesh_dim=None)


def test_shard_and_replicate_dimensions_must_differ():
    with pytest.raises(ValueError, match="must be different"):
        common.DataParallelMeshInfo(_Mesh((2, 3)), shard_mesh_dim=0, replicate_mesh_dim=0)


def test_data_parallel_mesh_info_reports_world_sizes():
    mesh = _Mesh((2, 3))

    info = common.DataParallelMeshInfo(mesh, shard_mesh_dim=1, replicate_mesh_dim=0)

    assert info.shard_world_size == 3
    assert info.replicate_world_size == 2


def test_a_missing_shard_dimension_has_world_size_one():
    mesh = _Mesh((2, 3))

    info = common.DataParallelMeshInfo(mesh, shard_mesh_dim=None, replicate_mesh_dim=0)

    assert info.shard_world_size == 1


def test_a_missing_replicate_dimension_has_world_size_one():
    mesh = _Mesh((2, 3))

    info = common.DataParallelMeshInfo(mesh, shard_mesh_dim=0)

    assert info.replicate_world_size == 1


def test_spmd_meshes_are_flagged():
    info = common.DataParallelMeshInfo(_Mesh((2,)), dp_mesh_dims=[0])

    assert info.is_spmd_mesh is True


def test_fsdp_mesh_info_records_the_shard_group(monkeypatch):
    monkeypatch.setattr(common.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(common.dist, "get_rank", lambda group: 1)
    mesh = _Mesh((2, 3), group="shard-group")

    info = common.FSDPMeshInfo(mesh, shard_mesh_dim=1)

    assert info.shard_mesh_size == 3
    assert info.shard_process_group == "shard-group"
    assert info.shard_mesh_rank == 1
    assert info.reduce_scatter_process_group is None


def test_fsdp_mesh_info_requires_a_shard_dimension():
    with pytest.raises(ValueError, match="FSDP requires a shard mesh dimension"):
        common.FSDPMeshInfo(_Mesh((2, 3)), shard_mesh_dim=None, replicate_mesh_dim=0)


def test_ddp_mesh_info_records_the_replicate_group(monkeypatch):
    monkeypatch.setattr(common.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(common.dist, "get_rank", lambda group: 2)
    mesh = _Mesh((2, 3), group="replicate-group")

    info = common.DDPMeshInfo(mesh, replicate_mesh_dim=0)

    assert info.shard_mesh_dim is None
    assert info.replicate_mesh_size == 2
    assert info.replicate_process_group == "replicate-group"
    assert info.replicate_mesh_rank == 2


def test_ddp_mesh_info_requires_a_replicate_dimension():
    with pytest.raises(ValueError, match="DDP requires a replicate mesh dimension"):
        common.DDPMeshInfo(_Mesh((2, 3)), shard_mesh_dim=0)


def test_hybrid_mesh_info_combines_both_groups(monkeypatch):
    monkeypatch.setattr(common.dist, "is_initialized", lambda: True)
    mesh = _Mesh((2, 3), group="group")

    info = common.HSDPMeshInfo(mesh, shard_mesh_dim=1, replicate_mesh_dim=0)

    assert info.shard_mesh_dim == 1
    assert info.replicate_mesh_dim == 0
    assert info.shard_mesh_size == 3
    assert info.replicate_mesh_size == 2


# --- composability --------------------------------------------------------


def test_modules_with_a_sharding_state_are_not_composable():
    module = SimpleNamespace(_fsdp_state=object())

    assert common._is_composable_with_fsdp(module) is False


def test_unregistered_modules_are_composable(monkeypatch):
    monkeypatch.setattr(contract_module, "_get_registry", lambda module: None)

    assert common._is_composable_with_fsdp(object()) is True


def test_replicate_registrations_block_fsdp(monkeypatch):
    monkeypatch.setattr(
        contract_module, "_get_registry", lambda module: {"replicate": object()}
    )

    assert common._is_composable_with_fsdp(object()) is False


def test_non_replicate_registrations_allow_fsdp(monkeypatch):
    monkeypatch.setattr(
        contract_module, "_get_registry", lambda module: {"compile": object()}
    )

    assert common._is_composable_with_fsdp(object()) is True


def test_the_composability_assertion_raises():
    with pytest.raises(AssertionError, match="not composable"):
        common._raise_assert_with_print("not composable")


# --- tensor geometry ------------------------------------------------------


@pytest.mark.parametrize(
    ("size", "factor", "expected"),
    [(5, 4, 8), (4, 4, 4), (1, 1, 1), (0, 3, 0)],
)
def test_padding_rounds_up_to_the_factor(size, factor, expected):
    assert common._get_dim0_padded_size(size, factor) == expected


def test_chunking_adds_empty_padding_chunks():
    tensor = tp.arange(6).reshape(2, 3)

    chunks = common._chunk_with_empty(tensor, 4, 0)

    assert [chunk.shape[0] for chunk in chunks] == [1, 1, 0, 0]
    assert chunks[0].tolist() == [[0, 1, 2]]
    assert chunks[1].tolist() == [[3, 4, 5]]


@pytest.mark.parametrize("count", [0, -1, True])
def test_chunk_counts_must_be_positive_integers(count):
    with pytest.raises(ValueError, match="num_chunks must be positive"):
        common._chunk_with_empty(tp.arange(4), count, 0)


def test_chunked_sizes_use_the_chunk_shape():
    chunk = tp.arange(4).reshape(2, 2)

    assert common._get_dim_chunked_size(chunk, 10, 1) == 2


def test_empty_integer_sizes_collapse_to_zero():
    chunk = tp.empty((0, 3))

    assert common._get_dim_chunked_size(chunk, 10, 0) == 0


def test_empty_sequence_sizes_keep_their_type():
    chunk = tp.empty((3, 0))

    result = common._get_dim_chunked_size(chunk, (3, 5), 1)

    assert result == (3, 0)


def test_empty_incompatible_sizes_become_tuples():
    class _Size:
        def __iter__(self):
            return iter((3, 5))

        def __getitem__(self, index):
            return (3, 5)[index]

        def __len__(self):
            return 2

    chunk = tp.empty((3, 0))

    result = common._get_dim_chunked_size(chunk, _Size(), 1)

    assert result == (3, 0)


# --- local tensor wrapping ------------------------------------------------


def test_callable_sharding_specs_wrap_the_local_tensor():
    tensor = tp.arange(2)

    assert common._from_local_no_grad(tensor, lambda value: ("wrapped", value)) == (
        "wrapped",
        tensor,
    )


def test_sharding_specs_without_geometry_return_the_local_tensor():
    tensor = tp.arange(2)

    assert common._from_local_no_grad(tensor, SimpleNamespace()) is tensor


def test_sharding_specs_build_distributed_tensors(monkeypatch):
    recorded = {}

    class _RecordedDTensor:
        def __init__(self, local_tensor, mesh, placements, shape=None, stride=None):
            recorded.update(
                local=local_tensor,
                mesh=mesh,
                placements=placements,
                shape=shape,
                stride=stride,
            )

    monkeypatch.setattr(common, "DTensor", _RecordedDTensor)
    mesh = SimpleNamespace(ndim=1, shape=(1,), size=lambda dim: 1)
    spec = SimpleNamespace(
        mesh=mesh, placements=(common.Shard(0),), shape=(2,), stride=(1,)
    )
    tensor = tp.arange(2)

    common._from_local_no_grad(tensor, spec)

    assert recorded["local"] is tensor
    assert recorded["mesh"] is mesh
    assert recorded["placements"] == (common.Shard(0),)
    assert recorded["shape"] == (2,)
    assert recorded["stride"] == (1,)


# --- dtype casting --------------------------------------------------------


def test_matching_dtypes_are_left_alone():
    tensor = tp.arange(2, dtype=tp.float32)

    assert common._to_dtype_if_needed(tensor, tp.float32) is tensor


def test_missing_dtypes_are_left_alone():
    tensor = tp.arange(2, dtype=tp.float32)

    assert common._to_dtype_if_needed(tensor, None) is tensor


def test_mismatched_dtypes_are_converted():
    tensor = tp.arange(2, dtype=tp.float32)

    assert common._to_dtype_if_needed(tensor, tp.float64).dtype == tp.float64


def test_floating_tensors_are_cast():
    tensor = tp.arange(2, dtype=tp.float32)

    assert common._cast_fp_tensor(tp.float64, tensor).dtype == tp.float64


def test_integer_tensors_are_not_cast():
    tensor = tp.arange(2, dtype=tp.int64)

    assert common._cast_fp_tensor(tp.float32, tensor) is tensor


def test_missing_cast_dtypes_skip_casting():
    tensor = tp.arange(2, dtype=tp.float32)

    assert common._cast_fp_tensor(None, tensor) is tensor


# --- backward detection ---------------------------------------------------


def test_backward_detection_without_a_hook_returns_false(monkeypatch):
    monkeypatch.setattr(common.tp, "_C", SimpleNamespace())

    assert common.is_bw() is False


def test_the_idle_task_means_no_backward(monkeypatch):
    monkeypatch.setattr(
        common.tp, "_C", SimpleNamespace(_current_graph_task_id=lambda: -1)
    )

    assert common.is_bw() is False


def test_an_active_task_means_backward(monkeypatch):
    monkeypatch.setattr(
        common.tp, "_C", SimpleNamespace(_current_graph_task_id=lambda: 7)
    )

    assert common.is_bw() is True


def test_backward_detection_handles_failing_hooks(monkeypatch):
    def fail():
        raise RuntimeError("no graph")

    monkeypatch.setattr(
        common.tp, "_C", SimpleNamespace(_current_graph_task_id=fail)
    )

    assert common.is_bw() is False


# --- shard placement ------------------------------------------------------


def test_missing_placements_default_to_the_first_dimension():
    info = common.DataParallelMeshInfo(_Mesh((2,)))

    placement, mesh = common.resolve_shard_placement(None, info)

    assert placement == common.Shard(0)
    assert mesh is info.mesh


def test_placements_pass_through():
    info = common.DataParallelMeshInfo(_Mesh((2,)))
    replicate = common.Replicate()

    placement, mesh = common.resolve_shard_placement(replicate, info)

    assert placement is replicate
    assert mesh is info.mesh


def test_placement_results_choose_their_mesh_info():
    default = common.DataParallelMeshInfo(_Mesh((2,)))
    other = common.DataParallelMeshInfo(_Mesh((3,)))
    result = common.ShardPlacementResult(placement=common.Shard(1), mesh_info=other)

    placement, mesh = common.resolve_shard_placement(result, default)

    assert placement == common.Shard(1)
    assert mesh is other.mesh


def test_placement_results_accept_mesh_information_as_the_mesh():
    default = common.DataParallelMeshInfo(_Mesh((2,)))
    other = common.DataParallelMeshInfo(_Mesh((3,)))
    result = common.ShardPlacementResult(mesh=other)

    placement, mesh = common.resolve_shard_placement(result, default)

    assert placement == common.Shard(0)
    assert mesh is other.mesh


def test_placement_results_prefer_an_explicit_mesh():
    default = common.DataParallelMeshInfo(_Mesh((2,)))
    result = common.ShardPlacementResult(mesh="explicit")

    placement, mesh = common.resolve_shard_placement(result, default)

    assert placement == common.Shard(0)
    assert mesh == "explicit"


def test_placement_results_without_a_mesh_use_the_default():
    default = common.DataParallelMeshInfo(_Mesh((2,)))
    result = common.ShardPlacementResult()

    placement, mesh = common.resolve_shard_placement(result, default)

    assert placement == common.Shard(0)
    assert mesh is default.mesh


def test_invalid_placements_are_rejected():
    info = common.DataParallelMeshInfo(_Mesh((2,)))

    with pytest.raises(TypeError, match="Shard or ShardPlacementResult"):
        common.resolve_shard_placement("invalid", info)
