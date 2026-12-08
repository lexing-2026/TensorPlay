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
