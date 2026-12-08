"""Checkpoint transfer between ranks over a process group."""

import logging
import pickle
from datetime import timedelta

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.distributed._shard.sharded_tensor import ShardedTensor
from tensorplay.distributed._shard.sharding_spec import ChunkShardingSpec
from tensorplay.distributed.checkpoint import _pg_transport
from tensorplay.distributed.device_mesh import init_device_mesh
from tensorplay.distributed.tensor import DTensor, distribute_tensor
from tensorplay.distributed.tensor.placement_types import Shard


@pytest.fixture(autouse=True)
def _group(single_rank_group):
    return single_rank_group


@pytest.fixture
def channel(monkeypatch):
    """Replace real sends and receives with an in-process mailbox."""

    mailbox = {}

    def send(tensor, destination, tag, group=None):
        mailbox.setdefault((destination, tag), []).append(tensor.clone())

    def recv(tensor, source, tag, group=None):
        item = mailbox[(source, tag)].pop(0)
        tensor.copy_(item.view(tensor.dtype)[: tensor.numel()])

    monkeypatch.setattr(_pg_transport, "_send_tensor", send)
    monkeypatch.setattr(_pg_transport, "_recv_tensor", recv)
    return mailbox


def mesh():
    return init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))


# --- path enumeration ------------------------------------------------------


def test_paths_are_enumerated_for_nested_containers():
    assert _pg_transport._paths(
        {"a": 1, "b": [2, {"c": 3}], "d": (4,)}
    ) == [("a",), ("b", 0), ("b", 1, "c"), ("d", 0)]


def test_a_bare_value_has_the_empty_path():
    assert _pg_transport._paths(tp.ones(2)) == [()]


# --- type lookups ----------------------------------------------------------


def test_the_distributed_tensor_type_is_resolved():
    assert _pg_transport._dtensor_type() is DTensor


def test_the_sharded_types_are_resolved():
    sharded, shard, metadata = _pg_transport._sharded_types()

    assert sharded is ShardedTensor
    assert shard.__name__ == "Shard"
    assert metadata.__name__ == "ShardMetadata"


# --- tensor preparation ----------------------------------------------------


def test_a_tensor_is_packed_as_its_raw_storage():
    tensor = tp.arange(12).reshape(3, 4)

    raw, meta = _pg_transport._prepare_tensor(tensor)

    assert raw.dtype == tp.uint8
    assert raw.numel() == meta.nbytes
    assert meta.shape == (3, 4)
    assert meta.stride == (4, 1)
    assert meta.storage_offset == 0
    assert meta.dtype == tensor.dtype


def test_a_view_keeps_the_layout_of_the_whole_storage():
    base = tp.arange(12).reshape(3, 4)

    _, meta = _pg_transport._prepare_tensor(base[1:3, 2:4])

    assert meta.shape == (2, 2)
    assert meta.stride == (4, 1)
    assert meta.storage_offset == 6
    assert meta.nbytes == base.untyped_storage().nbytes()


def test_an_object_without_storage_is_rejected():
    class _Plain:
        dtype = tp.float32

    with pytest.raises(TypeError, match="storage is unavailable"):
        _pg_transport._cast_tensor(_Plain(), tp.uint8)


# --- state-dict preparation ------------------------------------------------


def test_a_state_dict_is_split_into_metadata_and_byte_tensors():
    state = {"weight": tp.arange(6).reshape(2, 3), "epoch": 4, "extra": [None]}

    meta, tensors = _pg_transport._prepare_state_dict(state)

    assert meta.paths == [("weight",), ("epoch",), ("extra", 0)]
    assert len(tensors) == 1
    assert isinstance(meta.non_tensor_leaves[0], _pg_transport._TensorMeta)
    assert meta.non_tensor_leaves[1] == 4
    assert meta.non_tensor_leaves[2] is None
    assert pickle.loads(pickle.dumps(meta)).paths == meta.paths


def test_a_distributed_tensor_is_prepared_from_its_local_shard():
    sharded = distribute_tensor(tp.arange(4.0), mesh(), [Shard(0)])

    meta, tensors = _pg_transport._prepare_state_dict({"weight": sharded})

    value = meta.non_tensor_leaves[0]
    assert isinstance(value, _pg_transport._DTensorMeta)
    assert value.placements == (Shard(0),)
    assert value.shape == (4,)
    assert value.local.shape == (4,)
    assert len(tensors) == 1


def test_a_sharded_tensor_is_prepared_shard_by_shard():
    spec = ChunkShardingSpec(dim=0, placements=["rank:0/cpu"])
    sharded = ShardedTensor._init_from_global_tensor(spec, tp.arange(6.0))

    meta, tensors = _pg_transport._prepare_state_dict({"weight": sharded})

    value = meta.non_tensor_leaves[0]
    assert isinstance(value, _pg_transport._ShardedTensorMeta)
    assert len(value.local_shards_meta) == 1
    assert value.sharded_tensor_metadata.size == (6,)
    assert len(tensors) == 1


# --- transport configuration -----------------------------------------------


def test_defaults_match_a_cpu_transfer():
    transport = _pg_transport.PGTransport(dist.group.WORLD)

    assert transport._pg is dist.group.WORLD
    assert transport._timeout == timedelta(minutes=30)
    assert transport._device == "cpu"
    assert transport.use_single_device is False


def test_a_positional_second_argument_is_a_device():
    transport = _pg_transport.PGTransport(None, "cuda")

    assert transport._device == "cuda"
    assert transport._timeout == timedelta(minutes=30)


def test_the_device_and_timeout_can_be_named():
    timeout = timedelta(seconds=5)

    transport = _pg_transport.PGTransport(
        None, timeout=timeout, device="cuda", use_single_device=True
    )

    assert transport._device == "cuda"
    assert transport._timeout == timeout
    assert transport.use_single_device is True


# --- round trips -----------------------------------------------------------


def test_sending_to_no_rank_does_nothing(channel):
    transport = _pg_transport.PGTransport(dist.group.WORLD)

    transport.send_checkpoint([], {"weight": tp.ones(2)})

    assert channel == {}


def test_a_state_dict_round_trips_through_the_group(channel):
    state = {
        "weight": tp.arange(6.0).reshape(2, 3),
        "epoch": 7,
        "extra": [tp.ones(2), None],
    }
    transport = _pg_transport.PGTransport(dist.group.WORLD)

    transport.send_checkpoint([0], state)
    restored = transport.recv_checkpoint(0)

    assert restored["weight"].tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    assert restored["epoch"] == 7
    assert restored["extra"][1] is None
    assert restored["extra"][0].tolist() == [1.0, 1.0]


def test_receiving_into_existing_tensors_reuses_their_storage(channel):
    existing = {"weight": tp.zeros(2, 3)}
    state = {"weight": tp.arange(6.0).reshape(2, 3)}
    transport = _pg_transport.PGTransport(
        dist.group.WORLD, state_dict=lambda: existing
    )

    transport.send_checkpoint([0], state)
    restored = transport.recv_checkpoint(0)

    assert (
        restored["weight"].untyped_storage().data_ptr()
        == existing["weight"].untyped_storage().data_ptr()
    )
    assert existing["weight"].tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]


def test_a_fresh_tensor_is_allocated_when_none_exists(channel):
    transport = _pg_transport.PGTransport(dist.group.WORLD)

    transport.send_checkpoint([0], {"weight": tp.arange(3.0)})
    restored = transport.recv_checkpoint(0)

    assert restored["weight"].dtype == tp.float32
    assert restored["weight"].device.type == "cpu"
    assert restored["weight"].tolist() == [0.0, 1.0, 2.0]


def test_a_distributed_tensor_round_trips_with_its_layout(channel):
    sharded = distribute_tensor(tp.arange(4.0), mesh(), [Shard(0)])
    transport = _pg_transport.PGTransport(dist.group.WORLD)

    transport.send_checkpoint([0], {"weight": sharded})
    restored = transport.recv_checkpoint(0)

    assert isinstance(restored["weight"], DTensor)
    assert restored["weight"].placements == (Shard(0),)
    assert restored["weight"].to_local().tolist() == [0.0, 1.0, 2.0, 3.0]
    assert tuple(restored["weight"].shape) == (4,)


def test_a_sharded_tensor_round_trips(channel):
    spec = ChunkShardingSpec(dim=0, placements=["rank:0/cpu"])
    sharded = ShardedTensor._init_from_global_tensor(spec, tp.arange(6.0))
    transport = _pg_transport.PGTransport(dist.group.WORLD)

    transport.send_checkpoint([0], {"weight": sharded})
    restored = transport.recv_checkpoint(0)

    assert isinstance(restored["weight"], ShardedTensor)
    assert restored["weight"].to_local().tolist() == [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
    ]
    assert restored["weight"].metadata().size == (6,)


def test_a_destination_with_the_wrong_size_is_rejected(channel):
    existing = {"weight": tp.zeros(5)}
    transport = _pg_transport.PGTransport(
        dist.group.WORLD, state_dict=lambda: existing
    )

    transport.send_checkpoint([0], {"weight": tp.arange(6.0)})

    with pytest.raises(ValueError, match="storage size differs"):
        transport.recv_checkpoint(0)


# --- timing ----------------------------------------------------------------


def test_the_timed_block_reports_its_duration(caplog):
    with caplog.at_level(
        logging.INFO, logger="tensorplay.distributed.checkpoint._pg_transport"
    ):
        with _pg_transport._timeit("work"):
            pass

    assert any(message.startswith("work took") for message in caplog.messages)
