"""Extension points that FSDP uses to transform storages.

The default implementation is a pass-through, and an explicitly supplied
extension is always preferred, so both paths are checked with the same values.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed.fsdp import _fsdp_extensions


class _Extension(_fsdp_extensions.FSDPExtensions):
    def __init__(self):
        self.calls = []

    def pre_flatten_transform(self, tensor):
        self.calls.append("pre_flatten")
        return tensor, "param-extension"

    def post_unflatten_transform(self, tensor, param_extension):
        self.calls.append(("post_unflatten", param_extension))
        return tensor + 1

    def chunk_tensor(self, tensor, rank, world_size, num_devices_per_node, pg, device=None):
        self.calls.append(("chunk", rank, world_size))
        return "chunked"

    def chunk_dtensor(self, tensor, rank, device_mesh):
        self.calls.append(("chunk_dtensor", rank))
        return "mesh-chunked"

    def pre_load_state_dict_transform(self, tensor):
        self.calls.append("pre_load")
        return tensor, ["shard"]

    def all_gather_dtensor(self, tensor, parent_mesh=None):
        self.calls.append(("all_gather", parent_mesh))
        return "gathered"


@pytest.fixture(autouse=True)
def _reset_extensions():
    original = _fsdp_extensions._get_extensions()
    try:
        yield
    finally:
        _fsdp_extensions._set_fsdp_extensions(original)


# --- default extension -----------------------------------------------------


def test_the_default_identity_transforms_return_the_input():
    tensor = tp.tensor([1.0, 2.0])
    extension = _fsdp_extensions.FSDPExtensions()

    assert extension.pre_flatten_transform(tensor) == (tensor, None)
    assert extension.post_unflatten_transform(tensor, None) is tensor
    assert extension.pre_load_state_dict_transform(tensor) == (tensor, [])


def test_the_default_chunk_selects_one_slice():
    tensor = tp.arange(4)
    extension = _fsdp_extensions.FSDPExtensions()

    assert extension.chunk_tensor(tensor, 1, 2, 8, None).tolist() == [2, 3]


def test_the_default_all_gather_uses_the_full_tensor():
    class _Sharded:
        def full_tensor(self):
            return "full"

    assert _fsdp_extensions.FSDPExtensions().all_gather_dtensor(_Sharded()) == "full"


def test_the_default_chunk_dtensor_moves_to_local():
    class _Sharded:
        def redistribute(self, device_mesh=None):
            assert device_mesh == "mesh"
            return self

        def to_local(self):
            return "local"

    assert (
        _fsdp_extensions.FSDPExtensions().chunk_dtensor(_Sharded(), 0, "mesh")
        == "local"
    )


# --- registry --------------------------------------------------------------


def test_installing_an_extension_replaces_the_default():
    extension = _Extension()

    _fsdp_extensions._set_fsdp_extensions(extension)

    assert _fsdp_extensions._get_extensions() is extension


def test_clearing_the_extension_restores_the_default():
    _fsdp_extensions._set_fsdp_extensions(_Extension())

    _fsdp_extensions._set_fsdp_extensions(None)

    assert isinstance(
        _fsdp_extensions._get_extensions(), _fsdp_extensions.FSDPExtensions
    )


# --- wrapper dispatch ------------------------------------------------------


def test_explicit_extensions_receive_the_transform_calls():
    tensor = tp.tensor([1.0, 2.0])
    extension = _Extension()

    assert _fsdp_extensions._ext_pre_flatten_transform(
        tensor, extension
    ) == (tensor, "param-extension")
    assert _fsdp_extensions._ext_post_unflatten_transform(
        tensor, "param-extension", extension
    ).tolist() == [2.0, 3.0]
    assert (
        _fsdp_extensions._ext_chunk_tensor(tensor, 0, 2, 8, None, extension)
        == "chunked"
    )
    assert _fsdp_extensions._ext_chunk_dtensor(tensor, 0, "mesh", extension) == (
        "mesh-chunked"
    )
    assert _fsdp_extensions._ext_pre_load_state_dict_transform(
        tensor, extension
    ) == (tensor, ["shard"])
    assert (
        _fsdp_extensions._ext_all_gather_dtensor(tensor, "mesh", extension)
        == "gathered"
    )

    assert extension.calls == [
        "pre_flatten",
        ("post_unflatten", "param-extension"),
        ("chunk", 0, 2),
        ("chunk_dtensor", 0),
        "pre_load",
        ("all_gather", "mesh"),
    ]


def test_a_param_extension_is_required_for_the_post_transform():
    tensor = tp.tensor([1.0])
    extension = _Extension()

    assert (
        _fsdp_extensions._ext_post_unflatten_transform(tensor, None, extension)
        is tensor
    )
    assert extension.calls == []


def test_sharded_tensors_expose_their_local_shards():
    class _Sharded:
        def local_shards(self):
            return [1, 2]

    sharded = _Sharded()
    tensor, shards = _fsdp_extensions._ext_pre_load_state_dict_transform(sharded)

    assert tensor is sharded
    assert shards == [1, 2]


def test_a_plain_tensor_has_no_local_shards():
    tensor = tp.ones(2)

    assert _fsdp_extensions._ext_pre_load_state_dict_transform(tensor) == (tensor, [])
