"""Distributed cross-entropy helpers that run without a multi-rank setup.

Reduction names, mesh-dimension lookup, operand casting and output metadata
are pure functions.  The shifted-log-softmax check runs on a one-rank mesh, so
each collective reduces to the identity.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed.device_mesh import init_device_mesh
from tensorplay.distributed.tensor import DTensor
from tensorplay.distributed.tensor._dtensor_spec import TensorMeta
from tensorplay.distributed.tensor._ops._math_ops import Reduction
from tensorplay.distributed.tensor.parallel import loss
from tensorplay.distributed.tensor.placement_types import Partial, Replicate, Shard


def make_mesh():
    return init_device_mesh("cpu", (1,))


# --- reduction names -------------------------------------------------------

def test_reduction_enum_values_map_to_their_names():
    assert loss._reduction_name(Reduction.NONE) == "none"
    assert loss._reduction_name(Reduction.MEAN) == "mean"
    assert loss._reduction_name(Reduction.SUM) == "sum"


def test_reduction_names_are_accepted_as_strings():
    assert loss._reduction_name("none") == "none"
    assert loss._reduction_name("mean") == "mean"
    assert loss._reduction_name("sum") == "sum"


def test_integer_reductions_follow_the_numeric_enumeration():
    assert loss._reduction_name(0) == "none"
    assert loss._reduction_name(1) == "mean"
    assert loss._reduction_name(2) == "sum"


@pytest.mark.parametrize("value", [3, None, object(), "average", True])
def test_unsupported_reductions_are_rejected(value):
    with pytest.raises(ValueError, match="unsupported loss reduction"):
        loss._reduction_name(value)


# --- mesh shape and sharding dimension ------------------------------------

def test_mesh_ndim_accepts_plain_and_callable_attributes():
    assert loss._mesh_ndim(type("Mesh", (), {"ndim": 2})()) == 2
    assert (
        loss._mesh_ndim(type("Mesh", (), {"ndim": lambda self: 3})()) == 3
    )


def test_the_class_dimension_is_found_on_a_one_dimensional_mesh():
    assert loss._find_all_reduce_mesh_dim((Shard(1),), 1) == 0


def test_the_class_dimension_is_located_in_a_multi_dimension_mesh():
    assert loss._find_all_reduce_mesh_dim((Replicate(), Shard(1)), 1) == 1
    assert loss._find_all_reduce_mesh_dim((Shard(2), Replicate()), 2) == 0


def test_a_missing_class_shard_is_rejected():
    with pytest.raises(ValueError, match="exactly one mesh dimension"):
        loss._find_all_reduce_mesh_dim((Replicate(),), 1)


def test_two_shards_of_the_class_dimension_are_rejected():
    with pytest.raises(ValueError, match="exactly one mesh dimension"):
        loss._find_all_reduce_mesh_dim((Shard(1), Shard(1)), 1)


def test_non_shard_non_replicate_dimensions_are_rejected():
    with pytest.raises(ValueError, match="Shard or Replicate"):
        loss._find_all_reduce_mesh_dim((Shard(1), Partial()), 1)


# --- operand casting -------------------------------------------------------

def test_a_distributed_operand_with_matching_placements_is_reused(single_rank_group):
    mesh = make_mesh()
    tensor = DTensor.from_local(tp.ones(2, 3), mesh, [Replicate()])

    assert loss._cast_to_dtensor(tensor, (Replicate(),), mesh) is tensor


def test_a_distributed_operand_with_other_placements_is_rejected(single_rank_group):
    mesh = make_mesh()
    tensor = DTensor.from_local(tp.ones(2, 3), mesh, [Replicate()])

    with pytest.raises(RuntimeError, match="expected placements"):
        loss._cast_to_dtensor(tensor, (Shard(1),), mesh)


def test_a_replicated_plain_tensor_is_wrapped(single_rank_group):
    mesh = make_mesh()

    wrapped = loss._cast_to_dtensor(tp.ones(2, 3), (Replicate(),), mesh)

    assert isinstance(wrapped, DTensor)
    assert wrapped.placements == (Replicate(),)
    assert wrapped.shape == (2, 3)


def test_a_plain_tensor_cannot_be_sharded(single_rank_group):
    mesh = make_mesh()

    with pytest.raises(ValueError, match="plain tensor cannot represent"):
        loss._cast_to_dtensor(tp.ones(2, 3), (Shard(0),), mesh)


def test_other_operand_types_are_rejected(single_rank_group):
    with pytest.raises(TypeError, match="unsupported loss operand"):
        loss._cast_to_dtensor(3, (Replicate(),), make_mesh())


# --- output metadata -------------------------------------------------------

def test_explicit_metadata_keeps_its_shape_and_uses_the_result_dtype():
    meta = TensorMeta((2, 3), (3, 1), tp.float32)

    result = loss._output_meta(
        meta, tp.ones(2, dtype=tp.float64), object(), "sum", 2
    )

    assert result.shape == (2, 3)
    assert result.stride == (3, 1)
    assert result.dtype == tp.float64


def test_elementwise_output_uses_the_target_metadata(single_rank_group):
    mesh = make_mesh()
    target = DTensor(tp.ones(2), mesh, (Replicate(),), shape=(2,), stride=(1,))

    result = loss._output_meta(None, tp.ones(2), target, "none", 2)

    assert result.shape == (2,)
    assert result.stride == (1,)


def test_a_reduced_output_is_a_scalar_metadata():
    result = loss._output_meta(None, tp.ones(()), object(), "mean", 2)

    assert result.shape == ()
    assert result.stride == ()


def test_a_one_dimensional_unreduced_output_stays_scalar():
    result = loss._output_meta(None, tp.ones(2), object(), "none", 1)

    assert result.shape == ()


# --- shifted log softmax ---------------------------------------------------

def test_log_softmax_matches_a_direct_computation(single_rank_group):
    mesh = make_mesh()
    value = tp.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    result = loss._log_softmax(value, 1, False, None, mesh, 0)

    expected = tp.log_softmax(value, 1)
    assert tp.allclose(result, expected)


def test_log_softmax_honours_a_requested_dtype(single_rank_group):
    mesh = make_mesh()

    result = loss._log_softmax(
        tp.ones(2, 3), 1, False, tp.float64, mesh, 0
    )

    assert result.dtype == tp.float64


def test_empty_log_softmax_keeps_the_shape(single_rank_group):
    result = loss._log_softmax(tp.zeros(0, 3), 1, False, None, make_mesh(), 0)

    assert tuple(result.shape) == (0, 3)


def test_half_outputs_are_promoted_when_half_to_float_is_requested(
    single_rank_group,
):
    value = tp.ones(2, 3, dtype=tp.float16)

    result = loss._log_softmax(value, 1, True, None, make_mesh(), 0)

    assert result.dtype == tp.float32


def test_log_softmax_backward_casts_the_gradient(single_rank_group):
    gradient = tp.ones(2, 3, dtype=tp.float16)

    result = loss._log_softmax_backward_handler(
        None, (gradient, None, None, tp.float32), {}
    )

    assert result.dtype == tp.float32
