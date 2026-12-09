"""Parameter state transitions for composable sharding.

The checks exercise the configuration-independent parameter metadata, placement
construction and storage helpers with light-weight stand-ins.
"""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.fsdp._fully_shard import _fsdp_param as fsdp_param


# --- enumerations ----------------------------------------------------------

def test_sharded_states_are_distinct():
    assert [state.name for state in fsdp_param.ShardedState] == [
        "SHARDED",
        "SHARDED_POST_FORWARD",
        "UNSHARDED",
    ]


# --- parameter metadata ----------------------------------------------------

def test_param_module_info_records_fqn_and_name():
    info = fsdp_param.ParamModuleInfo(object(), "a.b.weight")

    assert info.fqn == "a.b.weight"
    assert info.name == "weight"
    assert info.param_name == "weight"
    assert info.shared_modules == []
    assert info.shared_param_names == []


def test_param_module_info_accepts_explicit_name_and_sharing():
    module = object()
    info = fsdp_param.ParamModuleInfo(
        module, "a.b.weight", "custom", ["shared"], ["shared.weight"]
    )

    assert info.module is module
    assert info.name == "custom"
    assert info.shared_modules == ["shared"]
    assert info.shared_param_names == ["shared.weight"]


def test_extensions_data_records_all_gather_metadata():
    data = fsdp_param.ExtensionsData()

    data.all_gather_metadata = "metadata"

    assert data.metadata == "metadata"
    assert data.all_gather_metadata == "metadata"


def test_extensions_data_is_cleared():
    data = fsdp_param.ExtensionsData(
        value=1, metadata=2, all_gather_input_sizes=(3,)
    )

    data.clear()

    assert data.value is None
    assert data.metadata is None
    assert data.all_gather_input_sizes == ()


# --- original parameter identity -------------------------------------------

def test_original_parameter_uids_are_unique_and_stable():
    first = SimpleNamespace()
    second = SimpleNamespace()

    uid = fsdp_param._get_orig_param_uid(first)

    assert isinstance(uid, int)
    assert fsdp_param._get_orig_param_uid(first) == uid
    assert fsdp_param._get_orig_param_uid(second) != uid


# --- mesh axes -------------------------------------------------------------

def test_spans_same_mesh_without_an_spmd_backend():
    assert fsdp_param._spans_same_mesh([1, 2], [1, 2]) is True
    assert fsdp_param._spans_same_mesh([1, 2], [2, 1]) is False


def test_mesh_placements_place_the_shard_at_the_requested_dimension():
    mesh = SimpleNamespace(ndim=2)

    placements = fsdp_param._mesh_placements(mesh, "shard", 0)

    assert placements[0] == "shard"
    assert placements[1] == fsdp_param.Replicate()


def test_mesh_placements_resolve_dimension_names():
    mesh = SimpleNamespace(ndim=2, mesh_dim_names=("dp", "tp"))

    placements = fsdp_param._mesh_placements(mesh, "shard", "tp")

    assert placements[1] == "shard"


def test_mesh_placements_resolve_negative_dimensions():
    mesh = SimpleNamespace(ndim=2)

    placements = fsdp_param._mesh_placements(mesh, "shard", -1)

    assert placements[1] == "shard"


def test_mesh_placements_reject_unknown_dimension_names():
    mesh = SimpleNamespace(ndim=2, mesh_dim_names=("dp", "tp"))

    with pytest.raises(KeyError):
        fsdp_param._mesh_placements(mesh, "shard", "missing")


def test_mesh_placements_reject_out_of_range_dimensions():
    mesh = SimpleNamespace(ndim=2)

    with pytest.raises(ValueError, match="outside the mesh"):
        fsdp_param._mesh_placements(mesh, "shard", 2)

    with pytest.raises(ValueError, match="outside the mesh"):
        fsdp_param._mesh_placements(mesh, "shard", -3)


# --- tensor copying --------------------------------------------------------

def test_copy_overwrites_the_destination_and_returns_it():
    tensor = tp.zeros(4)

    result = fsdp_param.copy_(tensor, tp.ones(4))

    assert result is tensor
    assert tensor.tolist() == [1.0, 1.0, 1.0, 1.0]


def test_functional_copy_delegates_to_the_inplace_copy():
    tensor = tp.zeros(2)

    result = fsdp_param.copy__functionalize(tensor, tp.ones(2))

    assert result is tensor
    assert result.tolist() == [1.0, 1.0]


# --- storage ---------------------------------------------------------------

def test_alloc_storage_resizes_the_underlying_storage():
    tensor = tp.zeros(4)
    storage = tensor.untyped_storage()
    fsdp_param.free_storage(tensor)

    fsdp_param.alloc_storage(tensor)

    assert int(storage.size()) == tensor.numel() * tensor.element_size()


def test_free_storage_drops_the_underlying_storage():
    tensor = tp.zeros(4)
    storage = tensor.untyped_storage()

    fsdp_param.free_storage(tensor)

    assert int(storage.size()) == 0


# --- attribute helpers -----------------------------------------------------

def test_unsafe_setattr_replaces_a_parameter():
    class Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = tp.nn.Parameter(tp.ones(2))

    module = Module()
    replacement = tp.nn.Parameter(tp.zeros(2))

    fsdp_param.unsafe_setattr_param(module, "weight", replacement)

    assert module._parameters["weight"] is replacement


def test_unsafe_setattr_falls_back_to_plain_setattr():
    class Module(tp.nn.Module):
        def __setattr__(self, name, value):
            self.__dict__[name] = value

    module = Module()
    value = tp.nn.Parameter(tp.zeros(2))

    fsdp_param.unsafe_setattr_param(module, "custom", value)

    assert module.__dict__["custom"] is value


def test_requires_grad_is_copied_from_the_source():
    source = tp.ones(2, requires_grad=True)
    destination = tp.zeros(2)

    fsdp_param.set_requires_grad_if_needed(source, destination)

    assert destination.requires_grad is True


def test_requires_grad_is_dropped_from_the_destination():
    source = tp.ones(2, requires_grad=False)
    destination = tp.zeros(2, requires_grad=True)

    fsdp_param.set_requires_grad_if_needed(source, destination)

    assert destination.requires_grad is False