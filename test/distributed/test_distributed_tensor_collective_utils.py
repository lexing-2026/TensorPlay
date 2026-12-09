"""Padding, mesh scatters and the communication cost model.

The helpers here operate on local tensors and explicit specs; a one-rank mesh
keeps every collective local while still exercising the mesh-relative rank
resolution and the cost formulas.
"""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.device_mesh import init_device_mesh
from tensorplay.distributed.tensor import Partial, Replicate, Shard
from tensorplay.distributed.tensor import _collective_utils as utils
from tensorplay.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta


@pytest.fixture(autouse=True)
def _process_group(single_rank_group):
    return single_rank_group


def tp_mesh():
    return init_device_mesh("cpu", (1,), mesh_dim_names=("tp",))


def spec_for(shape=(2, 3), dtype=tp.float32, placements=None, mesh=None):
    meta = TensorMeta(shape=shape, stride=tuple(reversed(range(1, len(shape) + 1))), dtype=dtype)
    return DTensorSpec(mesh or tp_mesh(), placements or (Shard(0),), tensor_meta=meta)


# --- padding ---------------------------------------------------------------


def test_padding_appends_zero_rows():
    value = tp.arange(6, dtype=tp.float32).reshape(2, 3)

    padded = utils.pad_tensor(value, 0, 2)

    assert padded.shape == (4, 3)
    assert padded.tolist()[2:] == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]


def test_unpadding_removes_the_padding():
    value = tp.arange(6, dtype=tp.float32).reshape(2, 3)

    restored = utils.unpad_tensor(utils.pad_tensor(value, 0, 2), 0, 2)

    assert restored.tolist() == value.tolist()


def test_zero_padding_returns_the_same_tensor():
    value = tp.ones(3)

    assert utils.pad_tensor(value, 0, 0) is value


def test_negative_padding_is_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        utils.pad_tensor(tp.ones(3), 0, -1)


def test_padding_beyond_the_dimension_is_rejected():
    with pytest.raises(ValueError, match="padding exceeds"):
        utils.unpad_tensor(tp.ones(3), 0, 4)


def test_an_out_of_range_dimension_is_rejected():
    with pytest.raises(ValueError, match="outside tensor rank"):
        utils.pad_tensor(tp.ones(3), 3, 1)


def test_empty_shards_are_appended_for_missing_ranks():
    shards = [tp.ones(2, 2)]

    result = utils.fill_empty_tensor_to_shards(shards, 0, 2)

    assert result is shards
    assert [tuple(shard.shape) for shard in result] == [(2, 2), (0, 2), (0, 2)]


def test_adding_no_empty_shards_is_a_no_op():
    shards = [tp.ones(2, 2)]

    assert utils.fill_empty_tensor_to_shards(shards, 0, 0) is shards


@pytest.mark.parametrize(
    ("count", "message"),
    [(-1, "non-negative"), (1, "at least one tensor")],
)
def test_invalid_empty_shard_counts_are_rejected(count, message):
    shards = [tp.ones(2, 2)] if count < 0 else []

    with pytest.raises(ValueError, match=message):
        utils.fill_empty_tensor_to_shards(shards, 0, count)


# --- byte estimates --------------------------------------------------------


def test_the_byte_estimate_uses_the_element_size():
    assert utils.spec_to_bytes(spec_for(dtype=tp.float32)) == 24
    assert utils.spec_to_bytes(spec_for(dtype=tp.bool)) == 6


def test_the_byte_estimate_requires_metadata():
    with pytest.raises(AssertionError, match="tensor metadata"):
        utils.spec_to_bytes(DTensorSpec(tp_mesh(), (Shard(0),)))


# --- mesh topology and costs -----------------------------------------------


def test_the_topology_describes_the_mesh_dimensions():
    topology = utils.MeshTopoInfo.build_from_mesh(tp_mesh())

    assert topology.mesh_dim_devices == [1]
    assert topology.mesh_dim_bandwidth == [87.7]
    assert topology.mesh_dim_latency == [0.6]
    assert utils.MeshTopoInfo.build_from_mesh(tp_mesh()) is topology


def test_collective_costs_grow_with_the_hop_count():
    mesh = tp_mesh()
    topology = utils.MeshTopoInfo(mesh, [4], [87.7], [0.6])

    allgather = utils.allgather_cost(0.001, topology, 0)
    allreduce = utils.allreduce_cost(0.001, topology, 0)

    assert allgather == pytest.approx(16.95188141391106)
    assert allreduce == pytest.approx(27.30376282782212)
    assert utils.reduce_scatter_cost(0.001, topology, 0) == pytest.approx(allgather)


def test_a_named_mesh_dimension_can_be_selected():
    topology = utils.MeshTopoInfo(tp_mesh(), [4], [87.7], [0.6])

    assert utils.allgather_cost(0.0, topology, "tp") == pytest.approx(8.4)


def test_an_invalid_mesh_dimension_is_rejected():
    topology = utils.MeshTopoInfo(tp_mesh(), [1], [87.7], [0.6])

    with pytest.raises(ValueError, match="outside the mesh"):
        utils.allgather_cost(0.0, topology, 1)


def test_a_matching_layout_needs_no_redistribution():
    spec = spec_for()

    assert utils.redistribute_cost(spec, spec) == 0.0
    assert utils.one_step_redistribute_cost(spec, spec) == 0.0


def test_a_replicated_source_needs_no_redistribution():
    replicated = spec_for(placements=(Replicate(),))

    assert utils.redistribute_cost(replicated, spec_for()) == 0.0


def test_gathering_a_shard_costs_one_latency():
    rewritten = spec_for(placements=(Replicate(),))

    assert utils.redistribute_cost(spec_for(), rewritten) == pytest.approx(6.6)
    assert utils.one_step_redistribute_cost(spec_for(), rewritten) == pytest.approx(
        6.6
    )


def test_reducing_a_partial_value_costs_one_latency():
    partial = spec_for(placements=(Partial(),))
    replicated = spec_for(placements=(Replicate(),))

    assert utils.redistribute_cost(partial, replicated) == pytest.approx(6.6)


def test_sharding_a_partial_value_is_not_directly_expressible():
    partial = spec_for(placements=(Partial(),))

    assert utils.redistribute_cost(spec_for(), partial) == float("inf")


def test_specs_on_different_meshes_are_infinitely_far_apart():
    other = spec_for(mesh=init_device_mesh("cpu", (1,), mesh_dim_names=("other",)))

    assert utils.redistribute_cost(spec_for(), other) == float("inf")
    assert utils.one_step_redistribute_cost(spec_for(), other) == float("inf")


def test_one_step_costs_reject_multiple_differences():
    current = spec_for(placements=(Replicate(), Replicate()))
    target = spec_for(placements=(Shard(0), Shard(1)))

    with pytest.raises(ValueError, match="one placement to differ"):
        utils.one_step_redistribute_cost(current, target)


# --- mesh collectives ------------------------------------------------------


def test_a_one_rank_gather_returns_the_local_value():
    value = tp.ones(2, 3)

    assert utils.all_gather_tensor(value, tp_mesh(), 0) is value


def test_a_one_rank_broadcast_returns_none():
    assert utils.mesh_broadcast(tp.ones(2), tp_mesh(), 0) is None


def test_a_missing_source_skips_the_broadcast():
    assert utils.mesh_broadcast(tp.ones(2), tp_mesh(), 0, group_src=None) is None


def test_meta_values_skip_mesh_communication():
    value = tp.empty(2, device="meta")

    assert utils.mesh_broadcast(value, tp_mesh(), 0) is None


def test_an_out_of_range_source_is_rejected():
    with pytest.raises(ValueError, match="group_src"):
        utils.mesh_broadcast(tp.ones(2), tp_mesh(), 0, group_src=2)


def test_scattering_one_tensor_fills_the_output():
    output = tp.zeros(2, 3)

    result = utils.mesh_scatter(
        output, [tp.arange(6, dtype=tp.float32).reshape(2, 3)], tp_mesh()
    )

    assert result is None
    assert output.tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]


def test_scattering_requires_one_tensor_per_rank():
    with pytest.raises(ValueError, match="one tensor per mesh rank"):
        utils.mesh_scatter(tp.zeros(2), [], tp_mesh())


def test_moving_a_shard_between_dimensions_is_a_no_op_on_one_rank():
    value = tp.ones(2, 3)

    assert utils.shard_dim_alltoall(value, 0, 0, tp_mesh(), 0) is value
    assert utils.shard_dim_alltoall(value, 0, 1, tp_mesh(), 0) is value


def test_tensor_metadata_is_checked_locally():
    assert utils.check_tensor_meta(tp.ones(2, 3)) is None
    assert utils.check_tensor_meta(tp.ones(2, 3), check_shape_stride=True) is None


# --- mesh and tensor dimension resolution ---------------------------------

class FakeMesh:
    ndim = 2
    mesh_dim_names = ("dp", "tp")

    def size(self, dim):
        return 4

    def get_group(self, dim):
        return ("group", dim)


def test_mesh_dim_is_resolved_from_names_and_positions():
    mesh = FakeMesh()

    assert utils._mesh_dim(mesh, 0) == 0
    assert utils._mesh_dim(mesh, "tp") == 1
    assert utils._mesh_dim(mesh, -1) == 1


def test_mesh_dim_rejects_unknown_names():
    with pytest.raises(KeyError):
        utils._mesh_dim(FakeMesh(), "missing")


def test_mesh_dim_rejects_out_of_range_positions():
    with pytest.raises(ValueError, match="outside the mesh"):
        utils._mesh_dim(FakeMesh(), 2)


def test_tensor_dim_is_resolved_from_positions():
    value = tp.ones(2, 3)

    assert utils._tensor_dim(value, 0) == 0
    assert utils._tensor_dim(value, -1) == 1


def test_tensor_dim_rejects_out_of_range_positions():
    with pytest.raises(ValueError, match="outside tensor rank"):
        utils._tensor_dim(tp.ones(2), 2)


def test_meta_flags_are_read_from_the_value():
    assert utils._is_meta(tp.ones(2)) is False


def test_group_source_validation():
    utils._validate_group_src(None, 4)
    utils._validate_group_src(3, 4)

    for invalid in (4, -1, True, "1"):
        with pytest.raises(ValueError, match="group_src must be a valid rank"):
            utils._validate_group_src(invalid, 4)


# --- specification helpers -------------------------------------------------

def test_spec_num_shards_reads_the_recorded_value():
    assert utils._spec_num_shards(SimpleNamespace(num_shards=3)) == 3
    assert utils._spec_num_shards(SimpleNamespace(num_shards=lambda: 2)) == 2


def test_spec_num_shards_multiplies_sharded_dimensions():
    spec = SimpleNamespace(
        placements=(Shard(0), Shard(1)),
        mesh=SimpleNamespace(size=lambda dim: 4),
    )

    assert utils._spec_num_shards(spec) == 16


def test_spec_is_replicated_reads_the_recorded_flag():
    assert utils._is_spec_replicated(SimpleNamespace(is_replicated=True)) is True
    assert (
        utils._is_spec_replicated(SimpleNamespace(is_replicated=lambda: True))
        is True
    )
    assert utils._is_spec_replicated(SimpleNamespace()) is False


# --- process-group lookup --------------------------------------------------

def test_mesh_process_groups_are_looked_up_from_the_mesh():
    mesh = FakeMesh()

    assert utils._mesh_get_process_group_impl(mesh, 1) == ("group", 1)
    assert utils._mesh_get_process_group_fake(mesh, 0) == ("group", 0)


# --- all-to-all setup ------------------------------------------------------

def test_shard_dim_alltoall_setup_context_records_the_arguments():
    context = SimpleNamespace()
    inputs = (tp.ones(2, 3), 0, 1, "group")

    utils._shard_dim_alltoall_setup_context(context, inputs, None)

    assert context.gather_dim == 0
    assert context.shard_dim == 1
    assert context.group_name == "group"
