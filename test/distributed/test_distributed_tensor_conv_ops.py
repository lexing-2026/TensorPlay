"""Placement rules for convolution-shaped operations.

The helpers are driven by metadata-only specifications, so the checks run
without a real device mesh or kernel.
"""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from tensorplay.distributed.tensor._op_schema import OpSchema
from tensorplay.distributed.tensor._ops._conv_ops import (
    _convolution_full_mesh_strategy_filter,
    _known_bool,
    _operation_key,
    _supports_last_dim_sharding,
    convolution_backward_rules,
    convolution_backward_single_dim_strategy,
    convolution_rules,
    convolution_single_dim_strategy,
)
from tensorplay.distributed.tensor._ops.single_dim_strategy import (
    _ShardingPlaceholder,
)
from tensorplay.distributed.tensor.placement_types import (
    Partial,
    Replicate,
    Shard,
    _StridedShard,
)

# --- fixtures -------------------------------------------------------------


class Mesh:
    def __init__(self, sizes=(2,)):
        self._sizes = tuple(sizes)

    def ndim(self):
        return len(self._sizes)

    def size(self, dimension):
        return self._sizes[dimension]

    @property
    def shape(self):
        return self._sizes


class BadBool:
    def __bool__(self):
        raise TypeError("truth value is unavailable")


def meta(shape):
    stride = []
    running = 1
    for size in reversed(tuple(shape)):
        stride.append(running)
        running *= int(size)
    return TensorMeta(tuple(shape), tuple(reversed(stride)), tp.float32)


def spec(shape, placements, mesh):
    return DTensorSpec(mesh, tuple(placements), meta(shape))


def from_dim_map(mesh, shape, dim_map, sums=()):
    return DTensorSpec.from_dim_map(
        mesh, list(dim_map), list(sums), tensor_meta=meta(shape)
    )


# --- small helpers --------------------------------------------------------


def test_known_bool_accepts_truthy_values():
    assert _known_bool(True) is True
    assert _known_bool(0) is False
    assert _known_bool([]) is False
    assert _known_bool([1]) is True


def test_known_bool_rejects_unconvertible_values():
    assert _known_bool(BadBool()) is False


def test_operation_key_prefers_function_names():
    assert _operation_key(SimpleNamespace(__name__="pkg.mod::convolution")) == "convolution"
    assert _operation_key(SimpleNamespace(__name__="convolution.default")) == "convolution"


def test_operation_key_reads_callable_names():
    assert _operation_key(SimpleNamespace(name=lambda: "ns::op")) == "op"


def test_operation_key_reads_plain_strings():
    assert _operation_key("pkg.mod::op.default") == "op"
    assert _operation_key("pkg.mod::op") == "op"


def test_operation_key_falls_back_to_text():
    class Named:
        def __str__(self):
            return "pkg::fallback.default"

    assert _operation_key(Named()) == "fallback"


# --- last-dimension support ----------------------------------------------


def _support_args(last_weight=1, last_stride=1, last_padding=0, last_dilation=1):
    return (
        meta((2, 3, 8, 8)),
        meta((4, 3, 3, last_weight)),
        [1, 1, 1, last_stride],
        [0, 0, 0, last_padding],
        [1, 1, 1, last_dilation],
    )


def test_last_dimension_sharding_supports_aligned_strides():
    assert _supports_last_dim_sharding(*_support_args(), False) is True
    assert _supports_last_dim_sharding(*_support_args(2, 2), False) is True


def test_last_dimension_sharding_rejects_transposed_operations():
    assert _supports_last_dim_sharding(*_support_args(), True) is False


def test_last_dimension_sharding_rejects_rank_mismatches():
    input_meta = meta((2, 3, 8, 8))
    weight_meta = meta((4, 3, 3))

    assert (
        _supports_last_dim_sharding(
            input_meta,
            weight_meta,
            [1, 1, 1, 1],
            [0, 0, 0, 0],
            [1, 1, 1, 1],
            False,
        )
        is False
    )


def test_last_dimension_sharding_requires_supported_ranks():
    input_meta = meta((2, 8))
    weight_meta = meta((4, 2))

    assert (
        _supports_last_dim_sharding(
            input_meta,
            weight_meta,
            [1, 1],
            [0, 0],
            [1, 1],
            False,
        )
        is False
    )


def test_last_dimension_sharding_requires_padding_and_dilation_identity():
    assert _supports_last_dim_sharding(*_support_args(last_padding=1), False) is False
    assert _supports_last_dim_sharding(*_support_args(last_dilation=2), False) is False


def test_last_dimension_sharding_requires_matching_stride():
    assert _supports_last_dim_sharding(*_support_args(2, 1), False) is False


def test_last_dimension_sharding_treats_unknown_comparisons_as_false():
    class Unknown:
        def __eq__(self, other):
            return BadBool()

    args = list(_support_args())
    args[3] = [1, 1, 1, Unknown()]

    assert _supports_last_dim_sharding(*args, False) is False


# --- convolution forward rules -------------------------------------------


def test_convolution_rules_derive_output_shape_and_strides():
    mesh = Mesh((2, 2))
    input_spec = from_dim_map(mesh, (2, 3, 8, 8), [0, -1, -1, -1])
    weight_spec = from_dim_map(mesh, (4, 3, 3, 3), [-1, -1, -1, -1])

    result = convolution_rules(
        OpSchema(
            "convolution",
            [
                input_spec,
                weight_spec,
                None,
                [1, 1],
                [1, 1],
                [1, 1],
                False,
                (0, 0),
                1,
            ],
        )
    )

    assert result.output_spec.shape == (2, 4, 8, 8)
    assert result.output_spec.stride == (256, 64, 8, 1)
    assert result.output_spec.placements == (Shard(0), Replicate())


def test_convolution_rules_map_spatial_shards():
    mesh = Mesh((2, 2))
    input_spec = from_dim_map(mesh, (2, 3, 8, 8), [-1, -1, 0, -1])
    weight_spec = from_dim_map(mesh, (4, 3, 3, 3), [-1, -1, -1, -1])

    result = convolution_rules(
        OpSchema(
            "convolution",
            [
                input_spec,
                weight_spec,
                None,
                [1, 1],
                [1, 1],
                [1, 1],
                False,
                (0, 0),
                1,
            ],
        )
    )

    assert result.output_spec.placements == (Shard(2), Replicate())


def test_convolution_rules_keep_reductions():
    mesh = Mesh((2, 2))
    input_spec = from_dim_map(mesh, (2, 3, 8, 8), [-1, -1, -1, -1], sums=[1])
    weight_spec = from_dim_map(mesh, (4, 3, 3, 3), [-1, -1, -1, -1])

    result = convolution_rules(
        OpSchema(
            "convolution",
            [
                input_spec,
                weight_spec,
                None,
                [1, 1],
                [1, 1],
                [1, 1],
                False,
                (0, 0),
                1,
            ],
        )
    )

    assert result.output_spec.placements == (Replicate(), Partial("sum"))


def test_convolution_rules_require_distributed_specs():
    mesh = Mesh()
    weight_spec = from_dim_map(mesh, (4, 3, 3, 3), [-1, -1, -1, -1])
    args = [
        meta((2, 3, 8, 8)),
        weight_spec,
        None,
        [1, 1],
        [1, 1],
        [1, 1],
        False,
        (0, 0),
        1,
    ]

    with pytest.raises(AssertionError):
        convolution_rules(OpSchema("convolution", args))


def test_convolution_rules_require_weight_specs():
    mesh = Mesh()
    input_spec = from_dim_map(mesh, (2, 3, 8, 8), [0, -1, -1, -1])
    args = [
        input_spec,
        meta((4, 3, 3, 3)),
        None,
        [1, 1],
        [1, 1],
        [1, 1],
        False,
        (0, 0),
        1,
    ]

    with pytest.raises(AssertionError):
        convolution_rules(OpSchema("convolution", args))


def test_convolution_rules_require_bias_specs():
    mesh = Mesh()
    input_spec = from_dim_map(mesh, (2, 3, 8, 8), [0, -1, -1, -1])
    weight_spec = from_dim_map(mesh, (4, 3, 3, 3), [-1, -1, -1, -1])
    args = [
        input_spec,
        weight_spec,
        meta((4,)),
        [1, 1],
        [1, 1],
        [1, 1],
        False,
        (0, 0),
        1,
    ]

    with pytest.raises(AssertionError):
        convolution_rules(OpSchema("convolution", args))


def test_convolution_rules_require_tensor_metadata():
    mesh = Mesh()
    input_spec = DTensorSpec(mesh, (Replicate(),), None)
    weight_spec = from_dim_map(mesh, (4, 3, 3, 3), [-1, -1, -1, -1])
    args = [
        input_spec,
        weight_spec,
        None,
        [1, 1],
        [1, 1],
        [1, 1],
        False,
        (0, 0),
        1,
    ]

    with pytest.raises(AssertionError):
        convolution_rules(OpSchema("convolution", args))


def test_convolution_rules_require_list_valued_arguments():
    mesh = Mesh()
    input_spec = from_dim_map(mesh, (2, 3, 8, 8), [0, -1, -1, -1])
    weight_spec = from_dim_map(mesh, (4, 3, 3, 3), [-1, -1, -1, -1])
    args = [
        input_spec,
        weight_spec,
        None,
        (1, 1),
        [1, 1],
        [1, 1],
        False,
        (0, 0),
        1,
    ]

    with pytest.raises(AssertionError):
        convolution_rules(OpSchema("convolution", args))


# --- convolution backward rules ------------------------------------------


def _backward_args(mesh, bias_sizes=None, weight_shape=(4, 3, 3, 3)):
    return [
        from_dim_map(mesh, (2, 4, 8, 8), [0, -1, -1, -1]),
        from_dim_map(mesh, (2, 3, 8, 8), [-1, -1, -1, -1]),
        from_dim_map(mesh, weight_shape, [-1, -1, -1, -1]),
        bias_sizes,
        [1, 1],
        [1, 1],
        [1, 1],
        False,
        (0, 0),
        1,
        [True, True, True],
    ]


def test_convolution_backward_rules_return_three_gradients():
    mesh = Mesh((2, 2))

    result = convolution_backward_rules(
        OpSchema("convolution_backward", _backward_args(mesh))
    )

    assert len(result.output_spec) == 3
    grad_input, grad_weight, grad_bias = result.output_spec
    assert grad_input.shape == (2, 3, 8, 8)
    assert grad_input.placements == (Replicate(), Replicate())
    assert grad_weight.shape == (4, 3, 3, 3)
    assert grad_weight.stride == (27, 9, 3, 1)
    assert grad_weight.placements == (Partial("sum"), Replicate())
    assert grad_bias is None


def test_convolution_backward_rules_create_bias_metadata():
    mesh = Mesh((2, 2))

    result = convolution_backward_rules(
        OpSchema("convolution_backward", _backward_args(mesh, bias_sizes=[4]))
    )

    grad_bias = result.output_spec[2]
    assert grad_bias.shape == (4,)
    assert grad_bias.stride == (1,)
    assert grad_bias.placements == (Partial("sum"), Replicate())


def test_convolution_backward_rules_use_the_first_mesh_dimension():
    mesh = Mesh((2, 2))

    result = convolution_backward_rules(
        OpSchema("convolution_backward", _backward_args(mesh))
    )

    assert result.output_spec[1].placements == (Partial("sum"), Replicate())


def test_convolution_backward_rules_tolerate_missing_weight_metadata():
    mesh = Mesh((2, 2))
    args = _backward_args(mesh)
    args[2] = DTensorSpec(mesh, (Replicate(),), None)

    result = convolution_backward_rules(OpSchema("convolution_backward", args))

    grad_weight = result.output_spec[1]
    assert grad_weight.tensor_meta is None
    assert grad_weight.placements == (Partial("sum"), Replicate())


def test_convolution_backward_rules_require_specs():
    mesh = Mesh()
    args = _backward_args(mesh)
    args[0] = meta((2, 4, 8, 8))

    with pytest.raises(AssertionError):
        convolution_backward_rules(OpSchema("convolution_backward", args))


def test_convolution_backward_rules_require_bias_shape_lists():
    mesh = Mesh()
    args = _backward_args(mesh)
    args[3] = (4,)

    with pytest.raises(AssertionError):
        convolution_backward_rules(OpSchema("convolution_backward", args))


def test_convolution_backward_rules_require_input_metadata():
    mesh = Mesh()
    args = _backward_args(mesh)
    args[1] = DTensorSpec(mesh, (Replicate(),), None)

    with pytest.raises(AssertionError):
        convolution_backward_rules(OpSchema("convolution_backward", args))


# --- forward single-dimension strategies ---------------------------------


def _forward_args(input_shape=(2, 3, 8, 8), weight_shape=(4, 3, 3, 1), bias=None):
    return [
        meta(input_shape),
        meta(weight_shape),
        bias,
        [1, 1, 1, 1],
        [0, 0, 0, 0],
        [1, 1, 1, 1],
        False,
        (0, 0),
        1,
    ]


def test_convolution_strategy_batches_both_operands():
    strategies = convolution_single_dim_strategy("op", _forward_args(), {})

    assert strategies[0] == [
        _ShardingPlaceholder(0),
        _ShardingPlaceholder(0),
        Replicate(),
    ]


def test_convolution_strategy_adds_last_dimension_sharding():
    strategies = convolution_single_dim_strategy("op", _forward_args(), {})

    assert len(strategies) == 2
    assert strategies[1] == [Shard(3), Shard(3), Replicate()]


def test_convolution_strategy_adds_bias_placement():
    strategies = convolution_single_dim_strategy(
        "op", _forward_args(bias=meta((4,))), {}
    )

    assert len(strategies[0]) == 4
    assert strategies[0][-1] == Replicate()
    assert strategies[1][-1] == Replicate()


def test_convolution_strategy_skips_unsupported_last_dimension_sharding():
    strategies = convolution_single_dim_strategy(
        "op", _forward_args(weight_shape=(4, 3, 3)), {}
    )

    assert len(strategies) == 1


def test_convolution_strategy_requires_input_metadata():
    args = _forward_args()
    args[0] = None

    with pytest.raises(AssertionError, match="expected TensorMeta"):
        convolution_single_dim_strategy("op", args, {})


def test_convolution_strategy_requires_weight_metadata():
    args = _forward_args()
    args[1] = None

    with pytest.raises(AssertionError, match="expected TensorMeta"):
        convolution_single_dim_strategy("op", args, {})


# --- backward single-dimension strategies --------------------------------


def _backward_single_dim_args(
    input_shape=(2, 3, 8, 8),
    weight_shape=(4, 3, 3, 1),
    bias_sizes=None,
):
    return [
        None,
        meta(input_shape),
        meta(weight_shape),
        bias_sizes,
        [1, 1, 1, 1],
        [0, 0, 0, 0],
        [1, 1, 1, 1],
        False,
        (0, 0),
        1,
        [True, True, True],
    ]


def test_convolution_backward_strategy_reduces_weight_and_bias():
    strategies = convolution_backward_single_dim_strategy(
        "op", _backward_single_dim_args(), {}
    )

    assert strategies[0] == [
        _ShardingPlaceholder(0),
        Partial("sum"),
        None,
        _ShardingPlaceholder(0),
        _ShardingPlaceholder(0),
        Replicate(),
    ]


def test_convolution_backward_strategy_marks_bias_reduction():
    strategies = convolution_backward_single_dim_strategy(
        "op", _backward_single_dim_args(bias_sizes=[4]), {}
    )

    assert strategies[0][2] == Partial("sum")
    assert strategies[1][2] == Partial("sum")


def test_convolution_backward_strategy_adds_last_dimension_sharding():
    strategies = convolution_backward_single_dim_strategy(
        "op", _backward_single_dim_args(), {}
    )

    assert len(strategies) == 2
    assert strategies[1] == [
        Shard(3),
        Partial("sum"),
        None,
        Shard(3),
        Shard(3),
        Replicate(),
    ]


def test_convolution_backward_strategy_skips_unsupported_last_dimension_sharding():
    strategies = convolution_backward_single_dim_strategy(
        "op", _backward_single_dim_args(input_shape=(2, 8)), {}
    )

    assert len(strategies) == 1


def test_convolution_backward_strategy_requires_input_metadata():
    args = _backward_single_dim_args()
    args[1] = None

    with pytest.raises(AssertionError, match="expected TensorMeta"):
        convolution_backward_single_dim_strategy("op", args, {})


def test_convolution_backward_strategy_requires_weight_metadata():
    args = _backward_single_dim_args()
    args[2] = None

    with pytest.raises(AssertionError, match="expected TensorMeta"):
        convolution_backward_single_dim_strategy("op", args, {})


# --- full-mesh strategy filter -------------------------------------------


def _filter_schema(operation, input_spec, stride):
    args = (
        [input_spec, None, None, stride, None, None, None, None, None]
        if operation == "convolution"
        else [None, input_spec, None, None, stride, None, None, None, None]
    )
    return OpSchema(operation, args)


def test_filter_accepts_unsharded_inputs():
    mesh = Mesh()
    input_spec = spec((2, 3, 8, 8), (Replicate(),), mesh)
    schema = _filter_schema("convolution", input_spec, [1, 1, 1, 2])

    assert (
        _convolution_full_mesh_strategy_filter(mesh, schema, [input_spec], None)
        is True
    )


def test_filter_accepts_aligned_last_dimension_shards():
    mesh = Mesh()
    input_spec = spec((2, 3, 8, 8), (Shard(3),), mesh)
    schema = _filter_schema("convolution", input_spec, [1, 1, 1, 2])

    assert (
        _convolution_full_mesh_strategy_filter(mesh, schema, [input_spec], None)
        is True
    )


def test_filter_rejects_uneven_last_dimension_shards():
    mesh = Mesh()
    input_spec = spec((2, 3, 8, 9), (Shard(3),), mesh)
    schema = _filter_schema("convolution", input_spec, [1, 1, 1, 2])

    assert (
        _convolution_full_mesh_strategy_filter(mesh, schema, [input_spec], None)
        is False
    )


def test_filter_rejects_multiple_last_dimension_shards():
    mesh = Mesh((2, 2))
    input_spec = spec((2, 3, 8, 8), (Shard(3), Shard(3)), mesh)
    schema = _filter_schema("convolution", input_spec, [1, 1, 1, 2])

    assert (
        _convolution_full_mesh_strategy_filter(mesh, schema, [input_spec], None)
        is False
    )


def test_filter_rejects_strided_last_dimension_shards():
    mesh = Mesh()
    input_spec = spec((2, 3, 8, 8), (_StridedShard(3, split_factor=2),), mesh)
    schema = _filter_schema("convolution", input_spec, [1, 1, 1, 2])

    assert (
        _convolution_full_mesh_strategy_filter(mesh, schema, [input_spec], None)
        is False
    )


def test_filter_reads_backward_input_and_stride_positions():
    mesh = Mesh()
    input_spec = spec((2, 3, 8, 8), (Replicate(),), mesh)
    schema = _filter_schema("convolution_backward", input_spec, [1, 1, 1, 2])

    assert (
        _convolution_full_mesh_strategy_filter(mesh, schema, [None, input_spec], None)
        is True
    )


def test_filter_rejects_unknown_operations():
    mesh = Mesh()
    input_spec = spec((2, 3, 8, 8), (Replicate(),), mesh)

    with pytest.raises(AssertionError, match="unexpected convolution operation"):
        _convolution_full_mesh_strategy_filter(
            mesh, OpSchema("other", []), [input_spec], None
        )


def test_filter_requires_a_stride_list():
    mesh = Mesh()
    input_spec = spec((2, 3, 8, 8), (Shard(3),), mesh)
    schema = _filter_schema("convolution", input_spec, (1, 1, 1, 2))

    with pytest.raises(AssertionError, match="expected stride list"):
        _convolution_full_mesh_strategy_filter(mesh, schema, [input_spec], None)
