"""Reduction helpers that reconcile values with their indices."""

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.distributed.device_mesh import init_device_mesh
from tensorplay.distributed.tensor import _nonlinear_redux
from tensorplay.distributed.tensor import distribute_tensor
from tensorplay.distributed.tensor.placement_types import (
    Partial,
    Replicate,
    Shard,
    _StridedShard,
)


@pytest.fixture(autouse=True)
def _mesh(single_rank_group):
    return init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))


def mesh():
    return init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))


def matrix():
    return tp.tensor([[1.0, 5.0, 2.0], [9.0, 3.0, 4.0]])


def cube():
    return tp.arange(24.0).reshape(2, 3, 4)


def named(name):
    def operation(*args, **kwargs):
        return None

    operation.__name__ = name
    return operation


# --- operation names -------------------------------------------------------


def test_trailing_variant_suffixes_are_removed():
    assert _nonlinear_redux._operation_name(named("max_default")) == "max"
    assert _nonlinear_redux._operation_name(named("max_out")) == "max"
    assert _nonlinear_redux._operation_name(named("max_functional")) == "max"


def test_a_qualified_name_keeps_its_last_component():
    assert _nonlinear_redux._operation_name("namespace.max") == "max"
    assert _nonlinear_redux._operation_name(named("argmax")) == "argmax"


def test_a_dotted_default_variant_is_not_normalized():
    # Only an underscore suffix is stripped, so a dotted ``default`` variant
    # keeps that trailing component as the operation name.
    assert _nonlinear_redux._operation_name("namespace.max.default") == "default"


def test_a_non_callable_uses_its_text_form():
    assert _nonlinear_redux._operation_name(3) == "3"


# --- dimension parsing -----------------------------------------------------


def test_the_dimension_is_read_from_arguments_or_keywords():
    assert _nonlinear_redux._reduction_dim((1, 2), {}) == 2
    assert _nonlinear_redux._reduction_dim((1,), {"dim": -1}) == -1


def test_a_missing_or_none_dimension_is_no_reduction():
    assert _nonlinear_redux._reduction_dim((1,), {"dim": None}) is None
    assert _nonlinear_redux._reduction_dim((1,), {}) is None


def test_boolean_and_text_dimensions_are_ignored_in_arguments():
    assert _nonlinear_redux._reduction_dim((1, True), {}) is None
    assert _nonlinear_redux._reduction_dim((1, "x"), {}) is None


def test_a_non_integer_keyword_dimension_is_rejected():
    with pytest.raises(TypeError, match="integer or None"):
        _nonlinear_redux._reduction_dim((1,), {"dim": "x"})


def test_only_an_actual_dimension_counts_as_a_dimension_reduction():
    assert _nonlinear_redux.is_dim_reduction_call((1, 2), {}) is True
    assert _nonlinear_redux.is_dim_reduction_call((1,), {"dim": None}) is False


def test_linear_reductions_are_the_ones_that_commute_with_sums():
    for operation in ("sum", "avg"):
        assert _nonlinear_redux.is_linear_reduction(operation) is True
    for operation in ("max", "min", "product"):
        assert _nonlinear_redux.is_linear_reduction(operation) is False


# --- expected shapes -------------------------------------------------------


def test_a_full_reduction_removes_or_keeps_every_dimension():
    value = tp.zeros(2, 3, 4)

    assert _nonlinear_redux._get_expected_shape(value, None, False) == ()
    assert _nonlinear_redux._get_expected_shape(value, None, True) == (1, 1, 1)


def test_a_dimension_is_replaced_or_dropped():
    value = tp.zeros(2, 3, 4)

    assert _nonlinear_redux._get_expected_shape(value, 1, True) == (2, 1, 4)
    assert _nonlinear_redux._get_expected_shape(value, -1, False) == (2, 3)


def test_a_dimension_beyond_the_rank_is_rejected():
    with pytest.raises(IndexError, match="outside tensor rank"):
        _nonlinear_redux._get_expected_shape(tp.zeros(2, 3), 3, False)


# --- shard collection ------------------------------------------------------


def test_no_shard_matches_a_full_reduction():
    value = tp.zeros(2, 3)

    assert _nonlinear_redux._collect_shard_mesh_dims(
        "op", value, (Shard(0), Shard(1)), None
    ) == [0, 1]


def test_only_shards_on_the_reduced_dimension_are_collected():
    value = tp.zeros(2, 3)

    assert _nonlinear_redux._collect_shard_mesh_dims(
        "op", value, (Replicate(), Shard(1)), 1
    ) == [1]
    assert _nonlinear_redux._collect_shard_mesh_dims(
        "op", value, (Shard(1),), -1
    ) == [0]
    assert _nonlinear_redux._collect_shard_mesh_dims(
        "op", value, (Replicate(),), 1
    ) == []


def test_a_strided_shard_is_rejected():
    with pytest.raises(NotImplementedError, match="strided shards"):
        _nonlinear_redux._collect_shard_mesh_dims(
            "op", tp.zeros(4), (_StridedShard(0, 2),), 0
        )


# --- index conversion ------------------------------------------------------


def test_a_dimension_index_is_offset_in_place():
    index = tp.arange(6).reshape(2, 3)

    dim, converted = _nonlinear_redux._convert_to_global_idxs(
        index, (2, 3), mesh(), (Replicate(),), 0
    )

    assert dim == 0
    assert converted.tolist() == index.tolist()


def test_a_negative_dimension_is_normalized():
    index = tp.zeros(2, 3, dtype=tp.int64)

    dim, _ = _nonlinear_redux._convert_to_global_idxs(
        index, (2, 3), mesh(), (Replicate(),), -1
    )

    assert dim == 1


def test_a_flat_index_is_converted_once():
    index = tp.arange(6).reshape(2, 3)

    dim, converted = _nonlinear_redux._convert_to_global_idxs(
        index, (2, 3), mesh(), (Replicate(),), None
    )

    assert dim == 0
    assert converted.tolist() == index.tolist()


# --- small helpers ---------------------------------------------------------


class _Result:
    values = 3
    indices = 4


def test_a_named_result_prefers_its_fields():
    assert _nonlinear_redux._value_index(_Result()) == (3, 4)


def test_a_plain_pair_is_unpacked():
    assert _nonlinear_redux._value_index((1, 2)) == (1, 2)


def test_waiting_returns_the_tensor():
    value = tp.tensor([1.0, 2.0])

    assert _nonlinear_redux._wait(value).tolist() == [1.0, 2.0]


@pytest.mark.parametrize("operation", ["sum", "avg", "min", "max", "product"])
def test_every_partial_reduction_runs(operation):
    value = tp.ones(3)

    result = _nonlinear_redux.reduce_partial(
        value, Partial(operation), dist.group.WORLD
    )

    assert result.tolist() == [1.0, 1.0, 1.0]


def test_an_unknown_partial_reduction_is_rejected():
    with pytest.raises(ValueError, match="unsupported reduction"):
        Partial("median")


def test_an_unknown_reduction_cannot_be_reduced():
    class _CustomPartial:
        reduce_op = "median"

    with pytest.raises(KeyError):
        _nonlinear_redux.reduce_partial(
            tp.ones(2), _CustomPartial(), dist.group.WORLD
        )


# --- output specifications -------------------------------------------------


def test_a_partial_input_becomes_replicated():
    value = distribute_tensor(cube(), mesh(), [Partial("sum")])

    sharding = _nonlinear_redux._output_spec_for_nonlinear_reduction(
        tp.max, (value, 1), {}, False
    )

    assert sharding.output_spec.placements == (Replicate(),)
    assert sharding.output_spec.tensor_meta.shape == (2, 4)


def test_a_shard_away_from_the_reduced_dimension_keeps_its_position():
    value = distribute_tensor(cube(), mesh(), [Shard(2)])

    sharding = _nonlinear_redux._output_spec_for_nonlinear_reduction(
        tp.max, (value, 1), {}, False
    )

    assert sharding.output_spec.placements == (Shard(1),)


def test_dropping_an_earlier_dimension_shifts_the_shard():
    value = distribute_tensor(cube(), mesh(), [Shard(2)])

    sharding = _nonlinear_redux._output_spec_for_nonlinear_reduction(
        tp.max, (value, 0), {}, False
    )

    assert sharding.output_spec.placements == (Shard(1),)


def test_keeping_the_dimension_leaves_the_shard_unshifted():
    value = distribute_tensor(cube(), mesh(), [Shard(2)])

    sharding = _nonlinear_redux._output_spec_for_nonlinear_reduction(
        tp.max, (value, 1), {"keepdim": True}, False
    )

    assert sharding.output_spec.placements == (Shard(2),)


def test_a_shard_on_the_reduced_dimension_becomes_replicated():
    value = distribute_tensor(cube(), mesh(), [Shard(1)])

    sharding = _nonlinear_redux._output_spec_for_nonlinear_reduction(
        tp.max, (value, 1), {}, False
    )

    assert sharding.output_spec.placements == (Replicate(),)


def test_a_tuple_output_duplicates_the_specification():
    value = distribute_tensor(cube(), mesh(), [Shard(0)])

    sharding = _nonlinear_redux._output_spec_for_nonlinear_reduction(
        tp.max, (value, 1), {}, True
    )

    assert len(sharding.output_spec) == 2
    assert sharding.output_spec[0] is sharding.output_spec[1]


def test_without_a_distributed_input_there_is_no_specification():
    assert (
        _nonlinear_redux._output_spec_for_nonlinear_reduction(tp.max, (1,), {}, False)
        is None
    )


def test_a_reduction_dimension_beyond_the_rank_is_rejected():
    value = distribute_tensor(cube(), mesh(), [Shard(0)])

    with pytest.raises(IndexError, match="outside tensor rank"):
        _nonlinear_redux._output_spec_for_nonlinear_reduction(
            tp.max, (value, 5), {}, False
        )


# --- handlers --------------------------------------------------------------


def test_argmax_of_a_replicated_tensor_returns_a_replicated_index():
    value = distribute_tensor(matrix(), mesh(), [Replicate()])

    result = _nonlinear_redux.argminmax_handler(tp.argmax, (value,), {})

    assert result.placements == (Replicate(),)
    assert result.to_local().tolist() == 3


def test_argmax_along_a_dimension_matches_the_dense_result():
    value = distribute_tensor(matrix(), mesh(), [Replicate()])

    result = _nonlinear_redux.argminmax_handler(tp.argmax, (value, 1), {})

    assert result.to_local().tolist() == [1, 0]
    assert tuple(result.shape) == (2,)


def test_argmin_keeps_a_reduced_dimension():
    value = distribute_tensor(matrix(), mesh(), [Replicate()])

    result = _nonlinear_redux.argminmax_handler(
        tp.argmin, (value,), {"dim": 0, "keepdim": True}
    )

    assert result.to_local().tolist() == [[0, 1, 0]]
    assert tuple(result.shape) == (1, 3)


def test_unsupported_index_reductions_are_rejected():
    with pytest.raises(NotImplementedError, match="unsupported index reduction"):
        _nonlinear_redux.argminmax_handler(tp.sum, (), {})


def test_the_value_and_index_handler_returns_both_parts():
    value = distribute_tensor(matrix(), mesh(), [Replicate()])

    result = _nonlinear_redux.minmax_dim_handler(tp.max, (value, 1), {})

    assert isinstance(result, tuple)
    assert [part.to_local().tolist() for part in result] == [[5.0, 9.0], [1, 0]]


def test_the_value_and_index_handler_keeps_a_dimension():
    value = distribute_tensor(matrix(), mesh(), [Replicate()])

    result = _nonlinear_redux.minmax_dim_handler(
        tp.min, (value,), {"dim": 0, "keepdim": True}
    )

    assert [tuple(part.shape) for part in result] == [(1, 3), (1, 3)]
    assert result[0].to_local().tolist() == [[1.0, 3.0, 2.0]]


def test_the_value_and_index_handler_rejects_other_operations():
    with pytest.raises(NotImplementedError, match="unsupported value/index"):
        _nonlinear_redux.minmax_dim_handler(tp.argmax, (object(), 1), {})


def test_the_value_and_index_handler_needs_a_dimension():
    with pytest.raises(NotImplementedError, match="unsupported value/index"):
        _nonlinear_redux.minmax_dim_handler(tp.max, (object(),), {})


def test_preparation_rejects_a_non_distributed_first_argument():
    with pytest.raises(NotImplementedError):
        _nonlinear_redux._prep_arguments("op", (3,), {})
