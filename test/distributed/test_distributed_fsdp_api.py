"""Composable sharding policies and collective interfaces."""

import dataclasses

import pytest

import tensorplay as tp
from tensorplay.distributed.fsdp._fully_shard import _fsdp_api as api


# --- mixed precision -------------------------------------------------------

def test_the_mixed_precision_defaults_are_inherited():
    policy = api.MixedPrecisionPolicy()

    assert policy.param_dtype is None
    assert policy.reduce_dtype is None
    assert policy.output_dtype is None
    assert policy.cast_forward_inputs is True


def test_a_mixed_precision_policy_is_immutable():
    policy = api.MixedPrecisionPolicy(param_dtype=tp.bfloat16)

    with pytest.raises(dataclasses.FrozenInstanceError):
        policy.param_dtype = tp.float16


def test_policies_compare_by_value():
    assert api.MixedPrecisionPolicy(tp.float16) == api.MixedPrecisionPolicy(tp.float16)
    assert api.MixedPrecisionPolicy(tp.float16) != api.MixedPrecisionPolicy(tp.float32)


# --- communication ---------------------------------------------------------

def test_the_communication_base_is_abstract():
    with pytest.raises(TypeError, match="abstract"):
        api.Comm()


def test_the_default_allocation_uses_the_requested_options():
    class Comm(api.Comm):
        def allocate(self, size, *, dtype, device):
            return super().allocate(size, dtype=dtype, device=device)

    value = Comm().allocate((2, 3), dtype=tp.float16, device="cpu")

    assert tuple(value.shape) == (2, 3)
    assert value.dtype == tp.float16


def test_all_gather_requires_a_call_implementation():
    with pytest.raises(TypeError, match="abstract"):
        api.AllGather()


def test_reduce_scatter_requires_a_call_implementation():
    with pytest.raises(TypeError, match="abstract"):
        api.ReduceScatter()


def test_a_collective_must_also_implement_allocation():
    class Gather(api.AllGather):
        def __call__(self, output_tensor, input_tensor, group, async_op=False):
            return "work"

    with pytest.raises(TypeError, match="allocate"):
        Gather()


def test_a_concrete_collective_can_be_used():
    class Gather(api.AllGather):
        def __init__(self):
            self.calls = []

        def allocate(self, size, *, dtype, device):
            return super().allocate(size, dtype=dtype, device=device)

        def __call__(self, output_tensor, input_tensor, group, async_op=False):
            self.calls.append((output_tensor, input_tensor, group, async_op))
            return "work"

    gather = Gather()

    assert gather("out", "in", "group", async_op=True) == "work"
    assert gather.calls == [("out", "in", "group", True)]


def test_a_concrete_reduce_scatter_can_be_used():
    class Scatter(api.ReduceScatter):
        def allocate(self, size, *, dtype, device):
            return super().allocate(size, dtype=dtype, device=device)

        def __call__(self, output_tensor, input_tensor, group, op, async_op=False):
            return (output_tensor, input_tensor, group, op, async_op)

    assert Scatter()("out", "in", "group", "sum") == ("out", "in", "group", "sum", False)


# --- mesh dimensions -------------------------------------------------------

def test_at_least_one_mesh_dimension_is_required():
    with pytest.raises(ValueError, match="at least one"):
        api.DataParallelMeshDims()


def test_mesh_names_are_normalised_to_tuples():
    dims = api.DataParallelMeshDims(shard="dp_shard", replicate="dp_replicate")

    assert dims.shard_names == ("dp_shard",)
    assert dims.replicate_names == ("dp_replicate",)


def test_missing_mesh_names_are_empty():
    dims = api.DataParallelMeshDims(shard=("a", "b"))

    assert dims.shard_names == ("a", "b")
    assert dims.replicate_names == ()


def test_mesh_dimension_groups_are_kept_in_order():
    dims = api.DataParallelMeshDims(replicate=("first", "second"))

    assert dims.replicate_names == ("first", "second")
    assert dims.shard_names == ()


# --- offloading ------------------------------------------------------------

def test_the_offload_base_has_no_fields():
    assert tuple(dataclasses.fields(api.OffloadPolicy)) == ()
    assert api.OffloadPolicy() == api.OffloadPolicy()


def test_cpu_offloading_pins_memory_by_default():
    policy = api.CPUOffloadPolicy()

    assert isinstance(policy, api.OffloadPolicy)
    assert policy.pin_memory is True
    assert api.CPUOffloadPolicy(pin_memory=False).pin_memory is False
