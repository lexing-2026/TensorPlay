"""State-dict traversal and offloading over distributed values.

The traversal helpers flatten nested containers into dotted paths, while the
collection helpers move values to the CPU and into companions.  A one-rank
group keeps gathering local.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed import _state_dict_utils as utils
from tensorplay.distributed._shard.sharded_tensor import ones as sharded_ones
from tensorplay.distributed._shard.sharding_spec import ChunkShardingSpec
from tensorplay.distributed.device_mesh import init_device_mesh
from tensorplay.distributed.tensor import DTensor, Shard, distribute_tensor


@pytest.fixture(autouse=True)
def _process_group(single_rank_group):
    return single_rank_group


def sample_state():
    return {
        "a": {"b": tp.ones(2), "c": [1, tp.zeros(1)]},
        "d": (tp.ones(1), 2),
        "e": 5,
    }


# --- traversal -------------------------------------------------------------


def test_every_leaf_becomes_a_dotted_key():
    flat, mapping = utils._flatten_state_dict(sample_state())

    assert sorted(flat) == ["a.b", "a.c.0", "a.c.1", "d.0", "d.1", "e"]
    assert mapping["a.c.1"] == ("a", "c", 1)
    assert mapping["e"] == ("e",)


def test_flattened_state_round_trips_but_sequences_are_lists():
    flat, mapping = utils._flatten_state_dict(sample_state())

    restored = utils._unflatten_state_dict(flat, mapping)

    assert sorted(restored) == ["a", "d", "e"]
    assert sorted(restored["a"]) == ["b", "c"]
    assert restored["a"]["c"][0] == 1
    assert isinstance(restored["d"], list)
    assert restored["d"][1] == 2


def test_traversal_reports_each_leaf_path():
    visited = []

    utils._traverse_state_dict(sample_state(), lambda path, value: visited.append(path))

    assert visited == [
        ("a", "b"),
        ("a", "c", 0),
        ("a", "c", 1),
        ("d", 0),
        ("d", 1),
        ("e",),
    ]


def test_integer_path_components_build_lists():
    root = {}

    utils._set_element(root, ("a", "b", 0), 9)

    assert root == {"a": {"b": [9]}}


# --- type predicates -------------------------------------------------------


def test_tensor_predicates_distinguish_local_and_distributed_values():
    mesh = init_device_mesh("cpu", (1,))
    local = tp.ones(2)
    distributed = distribute_tensor(tp.ones(2), mesh, (Shard(0),))
    sharded = sharded_ones(ChunkShardingSpec(0, ["rank:0/cpu"]), 2)

    assert utils._is_tensor(local) is True
    assert utils._is_dtensor(local) is False
    assert utils._is_sharded_tensor(local) is False

    assert utils._is_dtensor(distributed) is True
    assert utils._is_sharded_tensor(sharded) is True


def test_the_identity_function_returns_its_argument():
    value = tp.ones(2)

    assert utils._identity_func(value) is value


# --- collection ------------------------------------------------------------


def test_gathering_keeps_local_tensors():
    gathered = utils._gather_state_dict(sample_state())

    assert sorted(gathered) == ["a", "d", "e"]
    assert gathered["a"]["b"].device == tp.device("cpu")


def test_gathering_a_sharded_tensor_materialises_it():
    value = sharded_ones(ChunkShardingSpec(0, ["rank:0/cpu"]), 2, 3)

    gathered = utils._gather_state_dict({"w": value})

    assert isinstance(gathered["w"], tp.Tensor)
    assert gathered["w"].tolist() == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]


def test_cpu_offloading_moves_every_value():
    gathered = utils._gather_state_dict(sample_state(), cpu_offload=True)

    assert gathered["a"]["b"].device == tp.device("cpu")
    assert gathered["a"]["c"][1].device == tp.device("cpu")


def test_offloading_returns_a_cpu_copy():
    offloaded = utils._offload_state_dict_to_cpu(sample_state())

    assert offloaded["a"]["b"].device == tp.device("cpu")
    assert offloaded["a"]["b"].tolist() == [1.0, 1.0]


def test_a_companion_receives_the_values():
    source = {"w": tp.ones(2), "n": 3}
    companion = {"w": tp.zeros(2), "n": 0}

    result = utils._copy_state_dict(source, companion)

    assert result["w"].tolist() == [1.0, 1.0]
    assert companion["w"].tolist() == [1.0, 1.0]
    # Only tensors are copied into the companion; scalars keep their value.
    assert companion["n"] == 0
    assert result["n"] == 3


def test_a_tensor_cannot_be_copied_into_a_non_tensor_companion():
    with pytest.raises(utils.CompanionMismatch, match="different type"):
        utils._copy_state_dict({"w": tp.ones(2)}, {"w": 0})


def test_a_cpu_state_dict_optionally_shares_its_memory():
    shared = utils._create_cpu_state_dict({"w": tp.ones(2)}, share_memory=True)
    private = utils._create_cpu_state_dict({"w": tp.ones(2)}, share_memory=False)

    assert shared["w"].is_shared() is True
    assert private["w"].is_shared() is False


def test_similarity_compares_layout_rather_than_values():
    first = {"a": tp.ones(2, dtype=tp.float32), "n": 1}
    second = {"a": tp.zeros(2, dtype=tp.float32), "n": 2}

    assert utils._check_state_dict_similarity(first, second) is True
    assert utils._check_state_dict_similarity(first, {"a": tp.ones(3)}) is False
    assert (
        utils._check_state_dict_similarity(
            first, {"a": tp.ones(2, dtype=tp.float64), "n": 1}
        )
        is False
    )


# --- distribution ----------------------------------------------------------


def test_distributing_a_local_tensor_repairs_a_distributed_one():
    mesh = init_device_mesh("cpu", (1,))
    distributed = distribute_tensor(tp.ones(2), mesh, (Shard(0),))
    local_state_dict = {"w": (distributed, tp.ones(2) * 2)}

    with mesh:
        utils._distribute_tensors(local_state_dict, ["w"], "cpu")

    assert utils._is_dtensor(local_state_dict["w"]) is True
    assert local_state_dict["w"].full_tensor().tolist() == [2.0, 2.0]


def test_distributing_without_a_mesh_is_rejected():
    mesh = init_device_mesh("cpu", (1,))
    distributed = distribute_tensor(tp.ones(2), mesh, (Shard(0),))
    local_state_dict = {"w": (distributed, tp.ones(2))}

    with pytest.raises(RuntimeError, match="DeviceMesh is required"):
        utils._distribute_tensors(local_state_dict, ["w"], "cpu")


def test_distribution_accepts_tuple_pairs_only():
    fallback = {"w": (tp.zeros(2), tp.ones(2) * 5)}
    untouched = {"w": [tp.zeros(2), tp.ones(2) * 5]}

    utils._distribute_tensors(fallback, ["w"], "cpu")
    utils._distribute_tensors(untouched, ["w"], "cpu")

    assert fallback["w"].tolist() == [5.0, 5.0]
    assert isinstance(untouched["w"], list) and len(untouched["w"]) == 2


def test_distributing_a_state_dict_moves_local_tensors_to_the_device():
    local_state_dict = {}

    utils._distribute_state_dict({"w": tp.ones(2), "n": 3}, local_state_dict, "cpu")

    assert local_state_dict["w"].device == tp.device("cpu")
    assert local_state_dict["w"].tolist() == [1.0, 1.0]
    assert local_state_dict["n"] == 3


def test_distributing_a_state_dict_injects_into_a_local_dtensor():
    mesh = init_device_mesh("cpu", (1,))
    distributed = distribute_tensor(tp.ones(2), mesh, (Shard(0),))
    local_state_dict = {"w": distributed}

    with mesh:
        utils._distribute_state_dict({"w": tp.ones(2) * 2}, local_state_dict, "cpu")

    assert utils._is_dtensor(local_state_dict["w"]) is True
    assert local_state_dict["w"].full_tensor().tolist() == [2.0, 2.0]


# --- rank filtering and iteration -----------------------------------------


def test_ranks_only_filters_the_state_dict():
    distributed = sharded_ones(ChunkShardingSpec(0, ["rank:0/cpu"]), 2)

    kept = utils._gather_state_dict({"w": distributed}, ranks_only=(0,))
    dropped = utils._gather_state_dict({"w": distributed}, ranks_only=(1,))

    assert kept["w"].tolist() == [1.0, 1.0]
    assert dropped == {}


def test_offloading_without_a_selected_rank_returns_empty():
    assert utils._offload_state_dict_to_cpu({"w": tp.ones(2)}, ranks_only=(1,)) == {}


def test_iterating_passes_scalars_through():
    result = utils._iterate_state_dict(
        {"a": 1, "b": "text", "c": None},
        utils._identity_func,
        utils._identity_func,
        utils._identity_func,
    )

    assert result == {"a": 1, "b": "text", "c": None}


def test_unsupported_state_dict_values_are_rejected():
    with pytest.raises(ValueError, match="unsupported state-dict value type"):
        utils._iterate_state_dict(
            object(),
            utils._identity_func,
            utils._identity_func,
            utils._identity_func,
        )


def test_broadcasting_a_state_dict_copies_it_when_distribution_is_off(monkeypatch):
    monkeypatch.setattr(utils.dist, "is_initialized", lambda: False)
    full_state_dict = {"w": tp.ones(2), "n": 1}
    local_state_dict = {}

    utils._broadcast_state_dict(full_state_dict, local_state_dict, "cpu")
    local_state_dict["w"].copy_(tp.zeros(2))

    assert local_state_dict["n"] == 1
    assert full_state_dict["w"].tolist() == [1.0, 1.0]
    assert local_state_dict["w"].tolist() == [0.0, 0.0]


def test_broadcasting_tensors_copies_when_distribution_is_off(monkeypatch):
    monkeypatch.setattr(utils.dist, "is_initialized", lambda: False)
    full_state_dict = {"w": tp.ones(2) * 3}
    local_state_dict = {"w": tp.zeros(2)}

    utils._broadcast_tensors(full_state_dict, local_state_dict, ["w"], "cpu")

    assert local_state_dict["w"].tolist() == [3.0, 3.0]


def test_broadcasting_a_state_dict_fills_a_single_rank_group():
    local_state_dict = {}

    utils._broadcast_state_dict({"w": tp.ones(2), "n": 5}, local_state_dict, "cpu")

    assert local_state_dict["n"] == 5
    assert local_state_dict["w"].tolist() == [1.0, 1.0]


def test_broadcasting_with_strict_filtering_removes_extra_keys():
    local_state_dict = {"extra": 1}

    utils._broadcast_state_dict({"n": 7}, local_state_dict, "cpu", strict=True)

    assert local_state_dict == {"n": 7}


# --- metadata and gathering -----------------------------------------------


def test_tensor_information_records_size_and_dtype():
    info = utils._TensorInfo((2, 3), tp.float32)

    assert info.size == (2, 3)
    assert info.dtype == tp.float32
    assert tuple(info) == ((2, 3), tp.float32)


def test_all_gathering_requires_a_gather_method():
    with pytest.raises(TypeError, match="object does not provide gather"):
        utils._all_gather_sharded_tensor(object())
