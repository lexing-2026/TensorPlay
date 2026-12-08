"""Wrapping local tensor functions for distributed inputs and outputs.

A one-rank mesh keeps the local call identical to the plain function while the
wrapper still records the requested placements.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed.device_mesh import init_device_mesh
from tensorplay.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from tensorplay.distributed.tensor.experimental import implicit_replication, local_map


@pytest.fixture(autouse=True)
def _process_group(single_rank_group):
    return single_rank_group


@pytest.fixture
def mesh():
    return init_device_mesh("cpu", (1,), mesh_dim_names=("tp",))


@pytest.fixture
def sharded(mesh):
    return distribute_tensor(
        tp.arange(6, dtype=tp.float32).reshape(2, 3), mesh, (Shard(0),)
    )


# --- single outputs --------------------------------------------------------


def test_a_local_function_runs_on_the_local_shard(mesh, sharded):
    doubled = local_map(
        lambda value: value * 2,
        out_placements=((Shard(0),),),
        in_placements=((Shard(0),),),
        device_mesh=mesh,
    )(sharded)

    assert doubled.to_local().tolist() == [[0.0, 2.0, 4.0], [6.0, 8.0, 10.0]]
    assert doubled.placements == (Shard(0),)


def test_the_decorator_form_returns_a_callable(mesh, sharded):
    wrapped = local_map(
        out_placements=((Shard(0),),),
        in_placements=((Shard(0),),),
        device_mesh=mesh,
    )(lambda value: value + 1)

    assert wrapped(sharded).to_local().tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]


def test_inputs_can_be_redistributed_to_the_requested_layout(mesh, sharded):
    replicated = local_map(
        lambda value: value * 2,
        out_placements=((Replicate(),),),
        in_placements=((Replicate(),),),
        device_mesh=mesh,
        redistribute_inputs=True,
    )(sharded)

    assert replicated.placements == (Replicate(),)
    assert replicated.to_local().tolist() == [[0.0, 2.0, 4.0], [6.0, 8.0, 10.0]]


def test_a_tensor_output_defaults_to_replication(mesh, sharded):
    result = local_map(
        lambda value: value,
        out_placements=None,
        in_placements=((Shard(0),),),
        device_mesh=mesh,
    )(sharded)

    assert isinstance(result, DTensor)
    assert result.placements == (Replicate(),)


def test_a_non_tensor_output_is_returned_unchanged(mesh, sharded):
    result = local_map(
        lambda value: 5,
        out_placements=None,
        in_placements=((Shard(0),),),
        device_mesh=mesh,
    )(sharded)

    assert result == 5


def test_the_mesh_can_be_omitted_when_the_inputs_carry_it(sharded):
    result = local_map(
        lambda value: value * 2,
        out_placements=((Shard(0),),),
        in_placements=((Shard(0),),),
    )(sharded)

    assert result.to_local().tolist() == [[0.0, 2.0, 4.0], [6.0, 8.0, 10.0]]


# --- multiple and invalid outputs ------------------------------------------


def test_one_placement_is_required_for_each_output(mesh, sharded):
    result = local_map(
        lambda value: [value, value],
        out_placements=((Shard(0),), (Shard(0),)),
        in_placements=((Shard(0),),),
        device_mesh=mesh,
    )(sharded)

    assert isinstance(result, list)
    assert [item.placements for item in result] == [(Shard(0),), (Shard(0),)]


def test_a_missing_output_placement_is_rejected(mesh, sharded):
    with pytest.raises(AssertionError, match="one output placement"):
        local_map(
            lambda value: [value, value],
            out_placements=((Shard(0),),),
            in_placements=((Shard(0),),),
            device_mesh=mesh,
        )(sharded)


def test_an_input_placement_is_required_for_a_distributed_argument(mesh, sharded):
    with pytest.raises(AssertionError, match="expects an input placement"):
        local_map(
            lambda value: value,
            out_placements=((Shard(0),),),
            in_placements=(None,),
            device_mesh=mesh,
        )(sharded)


def test_an_unknown_placement_is_rejected(mesh, sharded):
    with pytest.raises(TypeError, match="invalid placement"):
        local_map(
            lambda value: value,
            out_placements=(("invalid",),),
            in_placements=((Shard(0),),),
            device_mesh=mesh,
        )(sharded)


def test_spmd_annotations_need_the_optional_package(mesh, sharded):
    with pytest.raises(RuntimeError, match="spmd_types package"):
        local_map(
            lambda value: value,
            out_placements=((Shard(0),),),
            in_placements=((Shard(0),),),
            device_mesh=mesh,
            spmd_types=True,
        )(sharded)


# --- implicit replication --------------------------------------------------


def test_implicit_replication_is_scoped_to_the_context():
    dispatcher = DTensor._op_dispatcher
    before = dispatcher._allow_implicit_replication

    with implicit_replication():
        assert dispatcher._allow_implicit_replication is True

    assert dispatcher._allow_implicit_replication is before
