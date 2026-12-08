"""Shard and tensor-mesh helpers used by the FSDP entrypoints."""

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.distributed.device_mesh import init_device_mesh
from tensorplay.distributed.fsdp import _shard_utils
from tensorplay.distributed.tensor import Replicate, distribute_tensor


@pytest.fixture(autouse=True)
def _process_group(single_rank_group):
    return single_rank_group


def matrix():
    return tp.arange(20).reshape(5, 4)


# --- remote placement strings ---------------------------------------------


def test_cpu_placements_ignore_the_device_index():
    assert _shard_utils._get_remote_device_str(3, "cpu", 8) == "rank:3/cpu"
    assert _shard_utils._get_remote_device_str(3, "CPU", 8) == "rank:3/CPU"


def test_accelerator_placements_wrap_around_the_devices_per_node():
    assert _shard_utils._get_remote_device_str(3, "cuda", 8) == "rank:3/cuda:3"
    assert _shard_utils._get_remote_device_str(9, "cuda", 8) == "rank:9/cuda:1"


def test_a_zero_device_count_still_produces_an_index():
    assert _shard_utils._get_remote_device_str(9, "cuda", 0) == "rank:9/cuda:0"


# --- chunked sharded tensors ----------------------------------------------


def test_the_first_rank_keeps_the_first_chunk():
    sharded = _shard_utils._create_chunk_sharded_tensor(
        matrix(), 0, 2, 8, dist.group.WORLD, device=tp.device("cpu")
    )

    (local,) = sharded.local_shards()
    assert local.tensor.tolist() == [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [8, 9, 10, 11],
    ]
    assert local.metadata.shard_offsets == [0, 0]
    assert local.metadata.shard_sizes == [3, 4]
    assert str(local.metadata.placement) == "rank:0/cpu"


def test_the_second_rank_keeps_the_remainder():
    sharded = _shard_utils._create_chunk_sharded_tensor(
        matrix(), 1, 2, 8, dist.group.WORLD, device=tp.device("cpu")
    )

    (local,) = sharded.local_shards()
    assert local.tensor.tolist() == [[12, 13, 14, 15], [16, 17, 18, 19]]
    assert local.metadata.shard_offsets == [3, 0]
    assert local.metadata.shard_sizes == [2, 4]


def test_a_rank_beyond_the_split_holds_no_local_shard():
    sharded = _shard_utils._create_chunk_sharded_tensor(
        matrix(), 5, 2, 8, dist.group.WORLD, device=tp.device("cpu")
    )

    assert sharded.local_shards() == []


def test_the_global_metadata_lists_every_chunk():
    sharded = _shard_utils._create_chunk_sharded_tensor(
        matrix(), 0, 2, 8, dist.group.WORLD, device=tp.device("cpu")
    )

    metadata = sharded.metadata()
    assert metadata.size == (5, 4)
    assert [
        (shard.shard_offsets, shard.shard_sizes)
        for shard in metadata.shards_metadata
    ] == [([0, 0], [3, 4]), ([3, 0], [2, 4])]


def test_the_device_defaults_to_cpu():
    sharded = _shard_utils._create_chunk_sharded_tensor(
        matrix(), 0, 1, 8, dist.group.WORLD
    )

    assert str(sharded.metadata().shards_metadata[0].placement) == "rank:0/cpu"


# --- mesh helpers ----------------------------------------------------------


def test_the_mesh_rank_is_read_from_the_attribute_or_shape():
    mesh = init_device_mesh("cpu", (1, 1), mesh_dim_names=("dp", "tp"))

    assert _shard_utils._mesh_ndim(mesh) == 2

    class _ShapeOnly:
        shape = (1, 1, 1)

    assert _shard_utils._mesh_ndim(_ShapeOnly()) == 3


def test_a_plain_tensor_is_sharded_over_the_first_mesh_dimension():
    mesh = init_device_mesh("cpu", (1, 1), mesh_dim_names=("dp", "tp"))

    sharded = _shard_utils._create_chunk_dtensor(matrix(), 0, mesh)

    assert isinstance(sharded, tp.distributed.tensor.DTensor)
    assert tuple(sharded.shape) == (5, 4)
    assert len(sharded.placements) == 2


def test_a_sharded_tensor_is_resharded_for_the_parent_mesh():
    mesh = init_device_mesh("cpu", (1, 1), mesh_dim_names=("dp", "tp"))
    once = _shard_utils._create_chunk_dtensor(matrix(), 0, mesh)

    twice = _shard_utils._create_chunk_dtensor(once, 0, mesh)

    assert tuple(twice.shape) == (5, 4)
    assert twice.to_local().tolist() == matrix().tolist()


def test_a_one_dimensional_mesh_is_rejected():
    mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))

    with pytest.raises(RuntimeError, match="at least 2 dimensions"):
        _shard_utils._create_chunk_dtensor(matrix(), 0, mesh)


def test_gathering_returns_the_local_tensor():
    mesh = init_device_mesh("cpu", (1, 1), mesh_dim_names=("dp", "tp"))
    sharded = _shard_utils._create_chunk_dtensor(matrix(), 0, mesh)

    gathered = _shard_utils._all_gather_dtensor(sharded, mesh)

    assert gathered.tolist() == matrix().tolist()


def test_gathering_a_replicated_tensor_keeps_its_value():
    mesh = init_device_mesh("cpu", (1, 1), mesh_dim_names=("dp", "tp"))
    replicated = distribute_tensor(matrix(), mesh, [Replicate(), Replicate()])

    gathered = _shard_utils._all_gather_dtensor(replicated, mesh)

    assert gathered.tolist() == matrix().tolist()


def test_gathering_requires_the_root_mesh():
    mesh = init_device_mesh("cpu", (1, 1), mesh_dim_names=("dp", "tp"))
    sharded = _shard_utils._create_chunk_dtensor(matrix(), 0, mesh)

    with pytest.raises(ValueError, match="does not match root mesh"):
        _shard_utils._all_gather_dtensor(sharded)
