"""Layout reconstruction for sharded optimizer state.

Optimizer state follows the layout of the model parameters, so these helpers
derive sharding specs, translate local offsets and allocate empty destinations
that match the model tensors.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed._shard.sharded_tensor import ones as sharded_ones
from tensorplay.distributed._shard.sharding_spec import ChunkShardingSpec
from tensorplay.distributed.checkpoint.metadata import (
    BytesStorageMetadata,
    ChunkStorageMetadata,
    Metadata,
    TensorProperties,
    TensorStorageMetadata,
)
from tensorplay.distributed.checkpoint.optimizer import (
    _ReaderWithOffset,
    _create_colwise_spec,
    _empty_like_layout,
    _find_model_name,
    _gen_rank_device,
    _get_state_dict_2d_layout,
    _group_device_type,
    _group_global_ranks,
    _is_nested_tensor,
    _layout_for_value,
    _make_flat_destination,
    _metadata_path,
    _optimizer_result,
    _template_for_optimizer_key,
    load_sharded_optimizer_state_dict,
)
from tensorplay.distributed.device_mesh import init_device_mesh
from tensorplay.distributed.tensor import Shard, distribute_tensor


@pytest.fixture(autouse=True)
def _process_group(single_rank_group):
    return single_rank_group


def properties():
    return TensorProperties(dtype=tp.float32)


def tensor_metadata(size=(2, 3), chunks=None):
    return TensorStorageMetadata(
        properties(), size, chunks or [ChunkStorageMetadata((0, 0), size)]
    )


# --- rank and group helpers ------------------------------------------------


def test_a_cpu_rank_always_lands_on_the_device():
    assert _gen_rank_device(0, "cpu") == "cpu"
    assert _gen_rank_device(7, "cpu") == "cpu"


def test_a_cuda_rank_is_spread_over_the_visible_devices():
    if not tp.cuda.is_available():
        pytest.skip("requires an accelerator")

    assert _gen_rank_device(1, "cuda").startswith("cuda:")


def test_the_group_device_type_follows_the_backend():
    class Group:
        backend = "nccl"

    assert _group_device_type(None) == "cpu"
    assert _group_device_type(Group()) == "cuda"


def test_the_global_ranks_cover_the_group():
    assert _group_global_ranks(None) == [0]


def test_a_colwise_spec_uses_one_placement_per_rank():
    spec = _create_colwise_spec(None)

    assert spec.dim == 0
    assert [str(placement) for placement in spec.placements] == ["rank:0/cpu"]


# --- value layouts ---------------------------------------------------------


def test_a_plain_tensor_has_no_distributed_offset():
    assert _layout_for_value(tp.ones(2, 3)) == (None, (2, 3), None)
    assert _layout_for_value(5) == (None, (), None)


def test_a_sharded_tensor_reports_its_local_slice():
    value = sharded_ones(ChunkShardingSpec(0, ["rank:0/cpu"]), 4, 3)

    offset, size, _ = _layout_for_value(value)

    assert offset == (0, 0)
    assert size == (4, 3)


def test_a_distributed_tensor_reports_its_first_chunk():
    mesh = init_device_mesh("cpu", (1,))
    value = distribute_tensor(tp.ones(2, 3), mesh, (Shard(0),))

    offset, size, group = _layout_for_value(value)

    assert offset == (0, 0)
    assert size == (2, 3)
    assert group is not None


def test_none_of_these_values_is_nested():
    mesh = init_device_mesh("cpu", (1,))

    assert _is_nested_tensor(tp.ones(2)) is False
    assert _is_nested_tensor(distribute_tensor(tp.ones(2), mesh, (Shard(0),))) is False
    assert (
        _is_nested_tensor(sharded_ones(ChunkShardingSpec(0, ["rank:0/cpu"]), 2)) is False
    )


def test_the_layout_collection_skips_scalars():
    mesh = init_device_mesh("cpu", (1,))
    state = {
        "weight": distribute_tensor(tp.ones(2, 3), mesh, (Shard(0),)),
        "step": 4,
    }

    specs, group = _get_state_dict_2d_layout(state)

    assert specs == {"weight": ((0, 0), (2, 3))}
    assert group is not None


# --- metadata paths --------------------------------------------------------


def test_a_dotted_key_is_split_when_no_mapping_exists():
    metadata = Metadata(state_dict_metadata={})

    assert _metadata_path(metadata, "a.b.c") == ("a", "b", "c")


def test_a_mapped_path_is_preferred():
    metadata = Metadata(
        state_dict_metadata={}, planner_data={"optim.state.0": ("optim", "state", "0")}
    )

    assert _metadata_path(metadata, "optim.state.0") == ("optim", "state", "0")


def test_a_model_name_is_recovered_from_the_optimizer_key():
    model_values = {"weight": 1, "bias": 2}

    assert (
        _find_model_name(("optim", "state", "weight"), "optim", model_values, "optim.state.weight")
        == "weight"
    )
    assert _find_model_name(("weight",), "optim", model_values, "optim.weight") is None
    assert (
        _find_model_name(("optim", "state", "missing"), "optim", model_values, "optim.state.missing")
        is None
    )


def test_the_template_follows_the_metadata_path():
    metadata = Metadata(
        state_dict_metadata={},
        planner_data={"optim.state.weight": ("optim", "state", "weight")},
    )
    weight = tp.ones(2, 3)

    template = _template_for_optimizer_key(
        "optim.state.weight", metadata, "optim", {"weight": weight}
    )

    assert template is weight


# --- destination allocation ------------------------------------------------


def test_a_plain_destination_uses_the_requested_shape():
    destination = _empty_like_layout(None, properties(), (2, 3))

    assert tuple(destination.shape) == (2, 3)
    assert destination.dtype == tp.float32


def test_a_matching_template_is_reused_for_the_shape():
    template = tp.ones(2, 3)

    destination = _empty_like_layout(template, properties(), (2, 3))

    assert tuple(destination.shape) == (2, 3)
    assert destination.dtype == tp.float32


def test_a_mismatched_template_falls_back_to_a_plain_allocation():
    template = tp.ones(2, 3)

    assert tuple(_empty_like_layout(template, properties(), (4, 3)).shape) == (4, 3)


def test_a_distributed_template_keeps_its_mesh_and_placement():
    mesh = init_device_mesh("cpu", (1,))
    template = distribute_tensor(tp.ones(2, 3), mesh, (Shard(0),))

    destination = _empty_like_layout(template, properties(), (2, 3))

    assert isinstance(destination, type(template))
    assert destination.placements == (Shard(0),)
    assert tuple(destination.to_local().shape) == (2, 3)


def test_a_sharded_template_keeps_its_local_shard():
    template = sharded_ones(ChunkShardingSpec(0, ["rank:0/cpu"]), 2, 3)

    destination = _empty_like_layout(template, properties(), (2, 3))

    assert isinstance(destination, type(template))
    assert tuple(destination.shape) == (2, 3)
    assert tuple(destination.to_local().shape) == (2, 3)


# --- flat destinations and results -----------------------------------------


def test_only_the_optimizer_entries_are_selected():
    metadata = Metadata(
        state_dict_metadata={
            "optim.state.weight": tensor_metadata(),
            "blob": BytesStorageMetadata(),
            "other.value": tensor_metadata(),
        },
        planner_data={"optim.state.weight": ("optim", "state", "weight")},
    )

    destination = _make_flat_destination(metadata, "optim", {"weight": tp.ones(2, 3)})

    assert list(destination) == ["optim.state.weight"]
    assert isinstance(destination["optim.state.weight"], tp.Tensor)


def test_without_a_key_bytes_are_kept_and_other_tensors_are_allocated():
    metadata = Metadata(
        state_dict_metadata={
            "optim.state.weight": tensor_metadata(),
            "blob": BytesStorageMetadata(),
        }
    )

    destination = _make_flat_destination(metadata, None, {"weight": tp.ones(2, 3)})

    assert destination["blob"] is None
    assert tuple(destination["optim.state.weight"].shape) == (2, 3)


def test_an_unsupported_metadata_entry_is_rejected():
    metadata = Metadata(state_dict_metadata={"bad": 5})

    with pytest.raises(TypeError, match="unsupported metadata"):
        _make_flat_destination(metadata, None, {})


def test_the_flat_values_are_rebuilt_into_a_nested_result():
    metadata = Metadata(
        state_dict_metadata={},
        planner_data={"optim.state.weight": ("optim", "state", "weight")},
    )

    result = _optimizer_result({"optim.state.weight": 5}, metadata, "optim")

    assert result == {"optim": {"state": {"weight": 5}}}


# --- reader offsets --------------------------------------------------------


def test_a_plain_read_item_needs_no_translation():
    metadata = Metadata(state_dict_metadata={"weight": tensor_metadata()})
    planner = _ReaderWithOffset({})
    planner.set_up_planner({"weight": tp.ones(2, 3)}, metadata, True)

    plan = planner.create_local_plan()

    assert planner.translation == {}
    assert [(item.dest_index.offset, item.lengths) for item in plan.items] == [
        ((0, 0), (2, 3))
    ]
    assert tuple(planner.lookup_tensor(plan.items[0].dest_index).shape) == (2, 3)


def test_a_local_optimizer_shard_is_offset_into_the_global_tensor():
    value = sharded_ones(ChunkShardingSpec(0, ["rank:0/cpu"]), 2, 3)
    metadata = Metadata(
        state_dict_metadata={
            "weight": tensor_metadata(
                (4, 3),
                [
                    ChunkStorageMetadata((0, 0), (2, 3)),
                    ChunkStorageMetadata((2, 0), (2, 3)),
                ],
            )
        }
    )
    planner = _ReaderWithOffset({"weight": (2, 0)})
    planner.set_up_planner({"weight": value}, metadata, True)

    plan = planner.create_local_plan()

    assert [(item.dest_index.offset, item.lengths) for item in plan.items] == [
        ((2, 0), (2, 3))
    ]
    assert list(planner.translation) == [plan.items[0].dest_index]
    assert tuple(planner.lookup_tensor(plan.items[0].dest_index).shape) == (2, 3)


# --- public entry point ----------------------------------------------------


def test_the_optimizer_loader_validates_the_model_state():
    with pytest.raises(TypeError, match="must be a mapping"):
        load_sharded_optimizer_state_dict(5, "optim", object())


def test_the_optimizer_loader_needs_a_reader_with_metadata():
    with pytest.raises(AttributeError, match="read_metadata"):
        load_sharded_optimizer_state_dict({}, "optim", object())
