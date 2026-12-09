"""Helpers used by the distributed tensor dispatcher.

The dispatcher turns global descriptions into local calls. Most of the work is
done by small conversion helpers, so the tests exercise those directly with
stand-ins, and use a one-rank mesh for the few paths that build real
distributed tensors.
"""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.device_mesh import init_device_mesh
from tensorplay.distributed.tensor import DTensor, distribute_tensor
from tensorplay.distributed.tensor import _dispatch as dispatch
from tensorplay.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from tensorplay.distributed.tensor._op_schema import OpSchema, OutputSharding
from tensorplay.distributed.tensor.placement_types import (
    Partial,
    Replicate,
    Shard,
)


@pytest.fixture(autouse=True)
def _group(single_rank_group):
    return single_rank_group


@pytest.fixture
def mesh():
    return init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))


@pytest.fixture
def sharded(mesh):
    return distribute_tensor(tp.arange(6).reshape(2, 3), mesh, [Shard(0)])


class FakeTensor:
    """Plain tensor stand-in with the attributes the helpers inspect."""

    def __init__(
        self,
        shape=(2, 3),
        stride=(3, 1),
        dtype=tp.float32,
        placements=(),
        dim=None,
        numel=None,
    ):
        self.shape = tuple(shape)
        self._stride = tuple(stride)
        self.dtype = dtype
        self.placements = tuple(placements)
        self._dim = len(shape) if dim is None else dim
        self._numel = (
            _product(shape) if numel is None else numel
        )

    @property
    def ndim(self):
        return len(self.shape)

    def stride(self):
        return self._stride

    def dim(self):
        return self._dim

    def numel(self):
        return self._numel


def _product(shape):
    result = 1
    for value in shape:
        result *= value
    return result


class FakeMesh:
    def __init__(self, ndim=2):
        self.ndim = ndim

    def size(self, dim):
        return 1


def spec(placements=(Replicate(),), shape=(2, 3), mesh=None):
    stride = dispatch._contiguous_strides(shape)
    return DTensorSpec(
        mesh or FakeMesh(), placements, TensorMeta(shape, stride, tp.float32)
    )


# --- walking and unwrapping ------------------------------------------------


def test_walk_visits_nested_containers():
    value = {"a": [1, (2, 3)], "b": 4}

    assert list(dispatch._walk(value)) == [1, 2, 3, 4]


def test_walk_yields_a_bare_value():
    assert list(dispatch._walk(5)) == [5]


def test_dtensors_filters_nested_values(sharded):
    assert dispatch._dtensors({"a": [sharded, 5], "b": sharded}) == [
        sharded,
        sharded,
    ]


def test_unwrap_dtensor_replaces_nested_tensors(sharded):
    unwrapped = dispatch.unwrap_dtensor(
        {"a": (sharded, 5), "b": [sharded]}
    )

    assert isinstance(unwrapped["a"][0], tp.Tensor)
    assert not isinstance(unwrapped["a"][0], DTensor)
    assert unwrapped["a"][1] == 5
    assert isinstance(unwrapped["b"][0], tp.Tensor)


def test_unwrap_dtensor_leaves_plain_values_alone():
    assert dispatch.unwrap_dtensor(5) == 5


# --- shape and stride helpers ---------------------------------------------


def test_shape_returns_a_tuple():
    assert dispatch._shape(FakeTensor((2, 3))) == (2, 3)


def test_shape_returns_none_for_a_missing_attribute():
    assert dispatch._shape(5) is None


def test_shape_returns_none_for_non_integer_extents():
    value = SimpleNamespace(shape=("a",))

    assert dispatch._shape(value) is None


def test_stride_calls_a_stride_method():
    assert dispatch._stride(FakeTensor((2, 3), (3, 1))) == (3, 1)


def test_stride_reads_a_plain_attribute():
    value = SimpleNamespace(stride=(3, 1))

    assert dispatch._stride(value) == (3, 1)


def test_stride_returns_none_without_the_attribute():
    assert dispatch._stride(5) is None


def test_is_tensor_requires_a_shape_and_a_dim_method():
    assert dispatch._is_tensor(FakeTensor()) is True
    assert dispatch._is_tensor(5) is False


def test_normalize_dim_accepts_negative_indices():
    assert dispatch._normalize_dim(0, 3) == 0
    assert dispatch._normalize_dim(-1, 3) == 2
    assert dispatch._normalize_dim(-3, 3) == 0


def test_normalize_dim_rejects_out_of_range_values():
    with pytest.raises(IndexError, match="outside tensor rank"):
        dispatch._normalize_dim(3, 3)
    with pytest.raises(IndexError, match="outside tensor rank"):
        dispatch._normalize_dim(-4, 3)


def test_broadcast_shape_aligns_trailing_dimensions():
    assert dispatch._broadcast_shape([(2, 1), (1, 3)]) == (2, 3)
    assert dispatch._broadcast_shape([(2, 3), (3,)]) == (2, 3)


def test_broadcast_shape_without_inputs_is_empty():
    assert dispatch._broadcast_shape([]) == ()


def test_broadcast_shape_rejects_incompatible_extents():
    with pytest.raises(ValueError, match="not broadcastable"):
        dispatch._broadcast_shape([(2, 3), (4, 3)])


# --- placement merging -----------------------------------------------------


def test_merge_placement_keeps_equal_placements():
    assert dispatch._merge_placement(Shard(0), Shard(0)) == Shard(0)


def test_merge_placement_prefers_the_non_replicated_side():
    assert dispatch._merge_placement(Replicate(), Shard(0)) == Shard(0)
    assert dispatch._merge_placement(Shard(0), Replicate()) == Shard(0)


def test_merge_placement_combines_partials():
    assert isinstance(
        dispatch._merge_placement(Partial("sum"), Partial("sum")), Partial
    )
    assert dispatch._merge_placement(Partial("sum"), Partial("max")) == Replicate()


def test_merge_placement_falls_back_to_replication_for_shards():
    assert dispatch._merge_placement(Shard(0), Shard(1)) == Replicate()


def test_broadcast_placements_aligns_sharded_dimensions():
    left = FakeTensor((2, 3), placements=(Shard(0),))
    right = FakeTensor((1, 3), placements=(Shard(0),))

    assert dispatch._broadcast_placements([left, right], (2, 3)) == (Shard(0),)


def test_broadcast_placements_replicates_an_extent_of_one():
    left = FakeTensor((2, 3), placements=(Shard(0),))
    right = FakeTensor((1, 3), placements=(Shard(0),))

    assert dispatch._broadcast_placements([left, right], (2, 3)) == (Shard(0),)


def test_broadcast_placements_keeps_non_shard_placements():
    first = FakeTensor((2, 3), placements=(Replicate(),))
    second = FakeTensor((2, 3), placements=(Replicate(),))

    assert dispatch._broadcast_placements([first, second], (2, 3)) == (
        Replicate(),
    )


def test_map_permutation_moves_sharded_dimensions():
    assert dispatch._map_permutation(
        (Shard(0), Replicate(), Shard(1)), (1, 0, 2)
    ) == (Shard(1), Replicate(), Shard(0))


def test_map_permutation_replicates_a_missing_dimension():
    assert dispatch._map_permutation((Shard(2),), (0, 1)) == (Replicate(),)


def test_map_permutation_keeps_other_placements():
    assert dispatch._map_permutation((Partial("sum"),), (0,)) == (Partial("sum"),)


def test_first_tensor_sequence_finds_nested_tensors(sharded):
    assert dispatch._first_tensor_sequence((5, [sharded])) == [sharded]


def test_first_tensor_sequence_ignores_other_values():
    assert dispatch._first_tensor_sequence(5) == []


def test_value_at_prefers_keywords():
    assert dispatch._value_at((1, 2), {"b": 9}, 1, "b") == 9


def test_value_at_falls_back_to_positional_arguments():
    assert dispatch._value_at((1, 2), {}, 0, "a") == 1


def test_value_at_returns_the_default():
    assert dispatch._value_at((), {}, 5, "x", "default") == "default"


# --- shape argument normalization -----------------------------------------


def test_normalize_shape_arg_accepts_an_integer():
    assert dispatch._normalize_shape_arg(5) == (5,)


def test_normalize_shape_arg_keeps_a_full_shape():
    assert dispatch._normalize_shape_arg((2, 3)) == (2, 3)


def test_normalize_shape_arg_infers_one_dimension():
    assert dispatch._normalize_shape_arg((2, -1), 6) == (2, 3)
    assert dispatch._normalize_shape_arg((-1, 3), 6) == (2, 3)


def test_normalize_shape_arg_rejects_two_inferred_dimensions():
    with pytest.raises(ValueError, match="only one dimension"):
        dispatch._normalize_shape_arg((2, -1, -1), 6)


def test_normalize_shape_arg_rejects_a_non_integral_inference():
    with pytest.raises(ValueError, match="not integral"):
        dispatch._normalize_shape_arg((2, -1), 5)


def test_normalize_shape_arg_rejects_a_size_mismatch():
    with pytest.raises(ValueError, match="do not match"):
        dispatch._normalize_shape_arg((2, 3), 5)


def test_view_shape_arg_reads_keywords():
    assert dispatch._view_shape_arg((1,), {"size": (4,)}, "view") == (4,)
    assert dispatch._view_shape_arg((1,), {"shape": (4,)}, "reshape") == (4,)


def test_view_shape_arg_collapses_the_arguments_of_a_view():
    assert dispatch._view_shape_arg((1, 2, 3), {}, "view") == (1, 2, 3)


def test_view_shape_arg_uses_a_single_argument():
    assert dispatch._view_shape_arg(((2, 3),), {}, "reshape") == (2, 3)


def test_view_shape_arg_defaults_to_empty():
    assert dispatch._view_shape_arg((), {}, "other") == ()


def test_size_shape_arg_reads_the_named_keyword():
    assert dispatch._size_shape_arg(((2, 3),), {}, "size") == (2, 3)
    assert dispatch._size_shape_arg((1, 2), {"dim": 1}, "dim") == 1


def test_local_view_call_passes_other_operations_through(sharded):
    args = (1,)
    kwargs = {}

    assert dispatch._local_view_call(
        "add", args, kwargs, sharded, spec()
    ) == (args, kwargs)


def test_local_view_call_passes_through_without_placements(sharded):
    args = ((6,),)

    assert dispatch._local_view_call(
        "view", args, {}, sharded, object()
    ) == (args, {})


def test_local_view_call_uses_the_local_shape(sharded):
    output = DTensorSpec(
        sharded.device_mesh,
        (Shard(0),),
        TensorMeta((3, 2), (2, 1), tp.int64),
    )

    args, kwargs = dispatch._local_view_call(
        "reshape", ((6,),), {}, sharded, output
    )

    assert args == ((6,),)
    assert kwargs == {}


def test_local_view_call_drops_the_global_size_keyword(sharded):
    output = DTensorSpec(
        sharded.device_mesh,
        (Shard(0),),
        TensorMeta((3, 2), (2, 1), tp.int64),
    )

    args, kwargs = dispatch._local_view_call(
        "view", (1,), {"size": (3, 2)}, sharded, output
    )

    assert args == ((3, 2),)
    assert kwargs == {}


def test_contiguous_strides_walks_from_the_last_dimension():
    assert dispatch._contiguous_strides((2, 3, 4)) == (12, 4, 1)
    assert dispatch._contiguous_strides(()) == ()


# --- spec trees ------------------------------------------------------------


def test_spec_tree_wraps_a_distributed_tensor(sharded):
    result = dispatch._spec_tree(sharded)

    assert isinstance(result, DTensorSpec)
    assert result.shape == (2, 3)
    assert result.placements == (Shard(0),)


def test_spec_tree_wraps_a_plain_tensor():
    result = dispatch._spec_tree(tp.ones((2, 3)))

    assert result == TensorMeta((2, 3), (3, 1), tp.float32)


def test_spec_tree_maps_containers(sharded):
    result = dispatch._spec_tree({"a": [sharded, 5]})

    assert isinstance(result["a"][0], DTensorSpec)
    assert result["a"][1] == 5


def test_output_spec_reads_the_attribute():
    value = SimpleNamespace(output_spec=(1, 2, 3))

    assert dispatch._output_spec(value, 1) == 2
    assert dispatch._output_spec(value, 5) is None


def test_output_spec_passes_plain_values_through():
    assert dispatch._output_spec("value") == "value"


def test_operation_name_strips_a_trailing_underscore():
    def sample_():
        pass

    assert dispatch._operation_name(sample_) == "sample"


def test_operation_name_uses_the_class_name():
    class Sample:
        pass

    assert dispatch._operation_name(Sample) == "Sample"


def test_operation_name_reads_dotted_strings():
    assert dispatch._operation_name("ns.module.sample_") == "sample"


# --- argument canonicalization --------------------------------------------


def test_canonicalize_wraps_a_positional_index():
    def index(*args):
        pass

    args, kwargs = dispatch._canonicalize_operation_arguments(
        index, ("value", 3), {"k": 1}
    )

    assert args == ("value", (3,))
    assert kwargs == {"k": 1}


def test_canonicalize_keeps_positional_arguments_for_other_operations():
    def other(*args):
        pass

    assert dispatch._canonicalize_operation_arguments(
        other, (1, 2), {}
    ) == ((1, 2), {})


def test_canonicalize_reads_keywords_for_cat():
    def cat(*args):
        pass

    assert dispatch._canonicalize_operation_arguments(
        cat, (), {"tensors": [1], "dim": 1}
    ) == (([1], 1), {})


def test_canonicalize_supplies_the_default_cat_dimension():
    def cat(*args):
        pass

    assert dispatch._canonicalize_operation_arguments(
        cat, (), {"tensors": [1]}
    ) == (([1], 0), {})


def test_canonicalize_reads_keywords_for_gather():
    def gather(*args):
        pass

    assert dispatch._canonicalize_operation_arguments(
        gather, (), {"input": 1, "dim": 0, "index": 2}
    ) == ((1, 0, 2), {})


def test_canonicalize_wraps_a_keyword_index():
    def index(*args):
        pass

    assert dispatch._canonicalize_operation_arguments(
        index, (), {"input": 1, "indices": 2}
    ) == ((1, (2,)), {})


def test_canonicalize_returns_other_operations_unchanged():
    def other(*args):
        pass

    assert dispatch._canonicalize_operation_arguments(
        other, (), {"a": 1}
    ) == ((), {"a": 1})


def test_has_basic_index_detects_non_tensor_values():
    assert dispatch._has_basic_index((None, 5)) is True
    assert dispatch._has_basic_index((FakeTensor(),)) is False
    assert dispatch._has_basic_index(5) is True


# --- as_strided and predicates --------------------------------------------


def test_as_strided_permutation_maps_transposed_extents(sharded):
    assert dispatch._as_strided_permutation(
        sharded, (3, 2), (1, 3)
    ) == [1, 0]


def test_as_strided_permutation_requires_the_same_rank(sharded):
    assert dispatch._as_strided_permutation(sharded, (6,), (1,)) is None


def test_as_strided_permutation_rejects_duplicate_extents(sharded):
    assert dispatch._as_strided_permutation(
        sharded, (2, 2), (3, 3)
    ) is None


def test_as_strided_returns_the_input_when_nothing_changes(sharded):
    assert (
        dispatch.as_strided_handler(
            "as_strided", (sharded, (2, 3), (3, 1)), {}
        )
        is sharded
    )


def test_as_strided_permutes_a_reshaped_view(sharded):
    result = dispatch.as_strided_handler(
        "as_strided", (sharded, (3, 2), (1, 3)), {}
    )

    assert result.shape == (3, 2)


def test_as_strided_from_keywords(sharded):
    result = dispatch.as_strided_handler(
        "as_strided",
        (sharded,),
        {"size": (3, 2), "stride": (1, 3)},
    )

    assert result.shape == (3, 2)


def test_as_strided_requires_an_input():
    with pytest.raises(TypeError, match="requires an input tensor"):
        dispatch.as_strided_handler("as_strided", (), {})


def test_as_strided_rejects_nonsupported_layouts(sharded):
    with pytest.raises(RuntimeError, match="not supported"):
        dispatch.as_strided_handler(
            "as_strided", (sharded, (6,), (1,)), {}
        )


def test_is_same_size_compares_shapes(sharded):
    other = distribute_tensor(
        tp.ones((2, 3)), sharded.device_mesh, [Shard(0)]
    )

    assert dispatch.is_same_size_handler("is_same_size", (sharded, other), {})
    assert not dispatch.is_same_size_handler(
        "is_same_size", (sharded, tp.ones((5, 5))), {}
    )


def test_is_pinned_reads_the_local_tensor(sharded):
    assert dispatch.is_pinned_handler("is_pinned", (tp.ones((2, 3)),), {}) is False
    assert dispatch.is_pinned_handler("is_pinned", (sharded,), {}) is False


def test_operation_args_drops_the_distributed_input(sharded):
    assert dispatch._operation_args((sharded, 1, 2)) == (1, 2)
    assert dispatch._operation_args((1, 2)) == (1, 2)


def test_replace_identity_walks_containers(sharded):
    result = dispatch._replace_identity(
        {"a": (sharded, 5), "b": [sharded]}, sharded, "value"
    )

    assert result == {"a": ("value", 5), "b": ["value"]}


def test_view_layout_propagates_sharding(sharded):
    placements, output = dispatch._view_layout(sharded, (3, 2))

    assert len(placements) == len(output)


def test_view_layout_falls_back_to_replication():
    value = SimpleNamespace(
        device_mesh=object(),
        placements=(Shard(0),),
        shape=(2, 3),
    )

    placements, output = dispatch._view_layout(value, (3, 2))

    assert placements == (Shard(0),)
    assert output == (Replicate(),)


# --- wrapping values -------------------------------------------------------


def test_wrap_dtensor_without_a_template_keeps_the_value():
    value = tp.ones(2)

    assert dispatch.wrap_dtensor(value, None) is value


def test_wrap_dtensor_leaves_plain_values_alone(sharded):
    assert dispatch.wrap_dtensor(5, sharded) == 5


def test_wrap_dtensor_builds_a_distributed_tensor(sharded):
    result = dispatch.wrap_dtensor(tp.ones((2, 3)), sharded)

    assert isinstance(result, DTensor)
    assert result.shape == (2, 3)
    assert result.placements == sharded.placements


def test_wrap_dtensor_maps_containers(sharded):
    result = dispatch.wrap_dtensor((tp.ones((2, 3)), 5), sharded)

    assert isinstance(result[0], DTensor)
    assert result[1] == 5


def test_wrap_dtensor_maps_lists(sharded):
    result = dispatch.wrap_dtensor([tp.ones(2)], sharded)

    assert isinstance(result[0], DTensor)


# --- dispatcher state ------------------------------------------------------


def test_dispatcher_starts_with_no_custom_rules():
    dispatcher = dispatch.OpDispatcher()

    assert dispatcher._rules == {}
    assert dispatcher._allow_implicit_replication is False


def test_dispatcher_registers_custom_handlers():
    dispatcher = dispatch.OpDispatcher()

    assert dispatcher._custom_op_handlers["as_strided"] is dispatch.as_strided_handler
    assert dispatcher._custom_op_handlers["convolution"]
    assert "native_dropout" in dispatcher._random_ops


def test_register_returns_and_stores_the_rule():
    dispatcher = dispatch.OpDispatcher()
    rule = lambda *args, **kwargs: None

    assert dispatcher.register("op", rule) is rule
    assert dispatcher._rules["op"] is rule


def test_implicit_replication_is_a_boolean_property():
    dispatcher = dispatch.OpDispatcher()

    dispatcher._allow_implicit_replication = 1
    assert dispatcher._allow_implicit_replication is True
    dispatcher._allow_implicit_replication = 0
    assert dispatcher._allow_implicit_replication is False


def test_allows_plain_auxiliary_operations():
    assert dispatch.OpDispatcher._allows_plain_auxiliary("gather") is True
    assert dispatch.OpDispatcher._allows_plain_auxiliary("custom") is False


def test_normalize_public_kwargs_renames_self():
    def operation(input, dim):
        pass

    assert dispatch.OpDispatcher._normalize_public_kwargs(
        operation, {"self": 1, "dim": 0}
    ) == {"input": 1, "dim": 0}


def test_normalize_public_kwargs_keeps_other_keywords():
    def operation(input, dim):
        pass

    assert dispatch.OpDispatcher._normalize_public_kwargs(
        operation, {"input": 1}
    ) == {"input": 1}


def test_normalize_public_kwargs_keeps_self_for_methods():
    def operation(self, dim):
        pass

    assert dispatch.OpDispatcher._normalize_public_kwargs(
        operation, {"self": 1, "dim": 0}
    ) == {"self": 1, "dim": 0}


# --- dispatcher validation -------------------------------------------------


def test_validate_requires_the_same_mesh(mesh, sharded):
    other = SimpleNamespace(device_mesh=object())

    with pytest.raises(ValueError, match="same device mesh"):
        dispatch.OpDispatcher()._validate([sharded, other], ())


def test_validate_accepts_scalar_plain_tensors(sharded):
    dispatch.OpDispatcher()._validate([sharded], (tp.tensor(2.0),))


def test_validate_rejects_non_scalar_plain_tensors(sharded):
    with pytest.raises(RuntimeError, match="to be scalar"):
        dispatch.OpDispatcher()._validate([sharded], (tp.ones(2),))


def test_validate_can_allow_non_scalar_plain_tensors(sharded):
    dispatch.OpDispatcher()._validate(
        [sharded], (tp.ones(2),), allow_non_scalar_plain=True
    )


def test_validate_without_distributed_values_is_a_no_op():
    dispatch.OpDispatcher()._validate([], (tp.ones(2),))


# --- propagation -----------------------------------------------------------


def test_propagate_uses_a_registered_rule(sharded):
    dispatcher = dispatch.OpDispatcher()
    dispatcher.register("op", lambda *args, **kwargs: (args, kwargs))
    value = tp.ones(2)

    result = dispatcher._propagate("op", (value,), {"k": 1})

    assert result[0][0] is value
    assert result[1] == {"k": 1}


def test_propagate_returns_none_without_a_rule(sharded):
    dispatcher = dispatch.OpDispatcher()

    assert dispatcher._propagate("completely_unknown", (sharded,), {}) is None


def test_propagate_returns_none_for_basic_indexing(sharded):
    def index(*args):
        pass

    assert dispatch.OpDispatcher()._propagate(index, (sharded, 0), {}) is None


def test_propagation_slow_path_requires_a_schema():
    dispatcher = dispatch.OpDispatcher()

    with pytest.raises(AssertionError, match="op_info.schema is required"):
        dispatcher._propagate_op_sharding_dispatch_slow_path(
            "op", (), {}, SimpleNamespace(schema=None), True
        )


def test_propagation_slow_path_stores_the_result(monkeypatch):
    dispatcher = dispatch.OpDispatcher()
    result = OutputSharding(None)
    monkeypatch.setattr(
        dispatcher.sharding_propagator,
        "propagate_op_sharding_non_cached",
        lambda schema: result,
    )
    info = SimpleNamespace(schema=OpSchema("op", (), {}))

    assert (
        dispatcher._propagate_op_sharding_dispatch_slow_path(
            "op", (), {}, info, True
        )
        is result
    )
    assert info.output_sharding is result


def test_propagation_slow_path_wraps_errors(monkeypatch):
    dispatcher = dispatch.OpDispatcher()

    def fail(schema):
        raise RuntimeError("boom")

    monkeypatch.setattr(
        dispatcher.sharding_propagator,
        "propagate_op_sharding_non_cached",
        fail,
    )
    info = SimpleNamespace(schema=OpSchema("op", (), {}))

    with pytest.raises(RuntimeError, match="Sharding propagation failed"):
        dispatcher._propagate_op_sharding_dispatch_slow_path(
            "op", (), {}, info, True
        )


# --- local results ---------------------------------------------------------


def test_local_results_call_the_operation(mesh):
    dispatcher = dispatch.OpDispatcher()
    info = SimpleNamespace(
        output_sharding=OutputSharding(None),
        mesh=mesh,
        local_args=(1, 2),
        local_kwargs={"k": 3},
        args_tree_spec=None,
    )

    result = dispatcher._dispatch_get_local_results_slow_path(
        lambda a, b, k: (a, b, k), (1, 2), info
    )

    assert result == (1, 2, 3)


def test_local_results_return_empty_outputs_for_non_participants(
    mesh, monkeypatch
):
    dispatcher = dispatch.OpDispatcher()
    monkeypatch.setattr(dispatch, "_participates", lambda mesh_value: False)
    info = SimpleNamespace(
        output_sharding=OutputSharding(None),
        mesh=mesh,
        local_args=(),
        local_kwargs={},
        args_tree_spec=None,
    )

    assert (
        dispatcher._dispatch_get_local_results_slow_path(
            lambda: 1, (), info
        )
        is None
    )


def test_local_results_require_an_output_sharding(mesh):
    with pytest.raises(AssertionError, match="output sharding is required"):
        dispatch.OpDispatcher()._dispatch_get_local_results_slow_path(
            lambda: 1, (), SimpleNamespace(output_sharding=None)
        )


def test_local_results_resolve_named_operations(mesh):
    dispatcher = dispatch.OpDispatcher()
    info = SimpleNamespace(
        output_sharding=OutputSharding(None),
        mesh=mesh,
        local_args=(-tp.ones(2),),
        local_kwargs={},
        args_tree_spec=None,
    )

    result = dispatcher._dispatch_get_local_results_slow_path(
        "relu", (-tp.ones(2),), info
    )

    assert result.tolist() == [0.0, 0.0]


def test_empty_local_result_uses_an_empty_vector_for_non_scalars():
    result = dispatch.OpDispatcher._empty_local_result(spec(shape=(2, 3)))

    assert result.shape == (0,)
    assert result.dtype == tp.float32


def test_empty_local_result_keeps_a_scalar_shape():
    result = dispatch.OpDispatcher._empty_local_result(spec(shape=()))

    assert result.shape == ()
    assert result.item() == 0.0


def test_empty_local_result_maps_containers():
    result = dispatch.OpDispatcher._empty_local_result(
        (spec(), "plain")
    )

    assert result[0].shape == (0,)
    assert result[1] is None


def test_empty_local_result_returns_none_for_other_values():
    assert dispatch.OpDispatcher._empty_local_result("value") is None


def test_empty_local_result_requires_metadata():
    with pytest.raises(RuntimeError, match="no tensor metadata"):
        dispatch.OpDispatcher._empty_local_result(
            DTensorSpec(FakeMesh(), (Replicate(),), None)
        )


# --- fast path tail --------------------------------------------------------


def test_fast_path_tail_updates_an_inplace_operand(mesh):
    value = distribute_tensor(tp.ones((2, 3)), mesh, [Replicate()])
    output = OutputSharding(
        DTensorSpec(
            mesh,
            (Shard(0),),
            TensorMeta((2, 3), (3, 1), tp.float32),
        )
    )

    result = dispatch.OpDispatcher()._dispatch_fast_path_python_tail(
        "op",
        (value,),
        {},
        mesh,
        output,
        None,
        True,
        True,
        False,
    )

    assert result is value
    assert value.placements == (Shard(0),)


def test_fast_path_tail_updates_out_variants(mesh):
    output = distribute_tensor(tp.ones((2, 3)), mesh, [Replicate()])
    sharding = OutputSharding(
        DTensorSpec(
            mesh,
            (Shard(0),),
            TensorMeta((2, 3), (3, 1), tp.float32),
        )
    )

    result = dispatch.OpDispatcher()._dispatch_fast_path_python_tail(
        "op",
        (),
        {"out": output},
        mesh,
        sharding,
        None,
        True,
        False,
        True,
    )

    assert result is output
    assert output.placements == (Shard(0),)


def test_fast_path_tail_wraps_regular_results(mesh):
    sharding = OutputSharding(
        DTensorSpec(
            mesh,
            (Replicate(),),
            TensorMeta((2, 3), (3, 1), tp.float32),
        )
    )

    result = dispatch.OpDispatcher()._dispatch_fast_path_python_tail(
        "op",
        (),
        {},
        mesh,
        sharding,
        tp.ones((2, 3)),
        True,
        False,
        False,
    )

    assert isinstance(result, DTensor)


def test_fast_path_tail_ignores_inplace_without_a_distributed_input(mesh):
    sharding = OutputSharding(None)

    assert (
        dispatch.OpDispatcher()._dispatch_fast_path_python_tail(
            "op",
            (),
            {},
            mesh,
            sharding,
            None,
            True,
            True,
            False,
        )
        is None
    )


# --- redistribution --------------------------------------------------------


def test_redistribute_local_args_rewrites_mismatched_specs(sharded, monkeypatch):
    from tensorplay.distributed.tensor import _redistribute

    dispatcher = dispatch.OpDispatcher()
    current = dispatch.OpDispatcher._spec_from_dtensor(sharded)
    target = DTensorSpec(
        sharded.device_mesh,
        (Replicate(),),
        TensorMeta((2, 3), (3, 1), tp.float32),
    )
    info = SimpleNamespace(
        args_tree_spec=None,
        flat_args_schema=(current,),
        local_args=(sharded.to_local(),),
        schema=OpSchema("op", (current,), {}),
    )
    calls = []
    monkeypatch.setattr(
        _redistribute,
        "redistribute_local_tensor",
        lambda tensor, source, destination: calls.append((source, destination))
        or tp.zeros((2, 3)),
    )

    dispatch.OpDispatcher.redistribute_local_args(
        info, OpSchema("op", (target,), {}), False
    )

    assert len(calls) == 1
    assert info.local_args[0].shape == (2, 3)


def test_redistribute_local_args_skips_matching_specs(sharded, monkeypatch):
    from tensorplay.distributed.tensor import _redistribute

    current = dispatch.OpDispatcher._spec_from_dtensor(sharded)
    info = SimpleNamespace(
        args_tree_spec=None,
        flat_args_schema=(current,),
        local_args=(sharded.to_local(),),
        schema=OpSchema("op", (current,), {}),
    )
    monkeypatch.setattr(
        _redistribute,
        "redistribute_local_tensor",
        lambda *args: pytest.fail("matching specs must not redistribute"),
    )

    dispatch.OpDispatcher.redistribute_local_args(
        info, OpSchema("op", (current,), {}), False
    )


def test_redistribute_local_args_can_take_plain_values(sharded):
    current = dispatch.OpDispatcher._spec_from_dtensor(sharded)
    target = DTensorSpec(
        sharded.device_mesh,
        (Replicate(),),
        TensorMeta((2, 3), (3, 1), tp.float32),
    )
    info = SimpleNamespace(
        args_tree_spec=None,
        flat_args_schema=(current,),
        local_args=(sharded.to_local(),),
        schema=OpSchema("op", (current,), {}),
    )

    dispatch.OpDispatcher.redistribute_local_args(
        info, OpSchema("op", (target, "extra"), {}), True
    )

    assert info.local_args[1] == "extra"


# --- operation info --------------------------------------------------------


def test_unwrap_to_op_info_converts_arguments(sharded):
    info = dispatch.OpDispatcher().unwrap_to_op_info(
        "add", (sharded, tp.tensor(2.0)), {}
    )

    assert info.mesh is sharded.device_mesh
    assert isinstance(info.schema, OpSchema)
    assert info.local_args[1].item() == 2.0


def test_unwrap_to_op_info_flattens_nested_arguments(sharded):
    info = dispatch.OpDispatcher().unwrap_to_op_info(
        "nested", ((sharded,), {"a": sharded}), {}
    )

    assert info.args_tree_spec is not None
    assert isinstance(info.local_args[0], tp.Tensor)


def test_unwrap_to_op_info_requires_a_mesh():
    with pytest.raises(AssertionError, match="no device mesh"):
        dispatch.OpDispatcher().unwrap_to_op_info("add", (5,), {})


def test_unwrap_to_op_info_can_skip_the_schema(sharded):
    info = dispatch.OpDispatcher()._unwrap_to_op_info_impl(
        "add", (sharded,), {}, False
    )

    assert info.schema is None


def test_spec_from_dtensor_reads_the_layout(sharded):
    result = dispatch.OpDispatcher._spec_from_dtensor(sharded)

    assert result.shape == (2, 3)
    assert result.placements == (Shard(0),)


def test_find_mesh_from_values_uses_distributed_arguments(sharded):
    assert (
        dispatch.OpDispatcher._find_mesh_from_values([5, sharded])
        is sharded.device_mesh
    )
    assert dispatch.OpDispatcher._find_mesh_from_values([5]) is None


# --- result wrapping -------------------------------------------------------


def test_wrap_returns_a_scalar_without_a_spec():
    result = dispatch.OpDispatcher.wrap(tp.tensor(1.0), None)

    assert result.dim() == 0


def test_wrap_rejects_a_non_scalar_without_a_spec():
    with pytest.raises(AssertionError, match="should be scalar"):
        dispatch.OpDispatcher.wrap(tp.ones(2), None)


def test_wrap_rejects_an_unexpected_spec():
    with pytest.raises(AssertionError, match="does not match result"):
        dispatch.OpDispatcher.wrap(tp.ones(2), "bad")


def test_wrap_builds_distributed_results(sharded):
    result = dispatch.OpDispatcher.wrap(tp.ones((2, 3)), spec(mesh=sharded.device_mesh))

    assert isinstance(result, DTensor)
    assert result.shape == (2, 3)


def test_wrap_maps_tuples(sharded):
    target = spec(placements=(Replicate(),), shape=(3, 2), mesh=sharded.device_mesh)
    result = dispatch.OpDispatcher.wrap(
        (tp.ones((2, 3)), tp.ones((3, 2))),
        (spec(mesh=sharded.device_mesh), target),
    )

    assert isinstance(result, tuple)
    assert result[1].shape == (3, 2)


def test_wrap_maps_lists(sharded):
    result = dispatch.OpDispatcher.wrap(
        [tp.ones((2, 3))], [spec(mesh=sharded.device_mesh)]
    )

    assert isinstance(result, list)
    assert isinstance(result[0], DTensor)


def test_wrap_rejects_a_misshapen_container(sharded):
    with pytest.raises(AssertionError, match="does not match result"):
        dispatch.OpDispatcher.wrap((tp.ones(2),), spec())


# --- plain scalar operands -------------------------------------------------


def test_scalar_operands_are_replicated(mesh):
    dispatcher = dispatch.OpDispatcher()

    result = dispatcher._try_replicate_spec_for_scalar_tensor(
        "add", tp.tensor(2.0), mesh
    )

    assert result.placements == (Replicate(),)


def test_one_element_operands_warn(mesh):
    dispatcher = dispatch.OpDispatcher()

    with pytest.warns(UserWarning, match="one-element"):
        result = dispatcher._try_replicate_spec_for_scalar_tensor(
            "add", tp.ones(1), mesh
        )

    assert result.placements == (Replicate(),)


def test_larger_plain_operands_are_rejected(mesh):
    dispatcher = dispatch.OpDispatcher()

    with pytest.raises(RuntimeError, match="must be scalar or distributed"):
        dispatcher._try_replicate_spec_for_scalar_tensor(
            "add", tp.ones(2), mesh
        )


def test_implicit_replication_allows_plain_operands(mesh):
    dispatcher = dispatch.OpDispatcher()
    dispatcher._allow_implicit_replication = True

    result = dispatcher._try_replicate_spec_for_scalar_tensor(
        "add", tp.ones(2), mesh
    )

    assert result.placements == (Replicate(),)


def test_auxiliary_operations_allow_plain_operands(mesh):
    dispatcher = dispatch.OpDispatcher()

    result = dispatcher._try_replicate_spec_for_scalar_tensor(
        "gather", tp.ones(2), mesh
    )

    assert result.placements == (Replicate(),)


def test_plain_operands_require_a_mesh():
    with pytest.raises(AssertionError, match="device mesh is required"):
        dispatch.OpDispatcher()._try_replicate_spec_for_scalar_tensor(
            "add", tp.ones(2), None
        )


# --- argument redistribution ---------------------------------------------


def test_apply_redistribution_without_suggestions_is_a_no_op(sharded):
    args = (sharded, 5)

    result_args, result_kwargs = dispatch.OpDispatcher._apply_redistribution(
        args, {}, SimpleNamespace(needs_redistribute=False)
    )

    assert result_args[0] is sharded
    assert result_kwargs == {}


def test_apply_redistribution_without_a_schema_is_a_no_op(sharded):
    args = (sharded,)

    result_args, _ = dispatch.OpDispatcher._apply_redistribution(
        args,
        {},
        SimpleNamespace(needs_redistribute=True, redistribute_schema=None),
    )

    assert result_args[0] is sharded


def test_apply_redistribution_rewrites_distributed_arguments(sharded):
    target = DTensorSpec(
        sharded.device_mesh,
        (Replicate(),),
        TensorMeta((2, 3), (3, 1), tp.float32),
    )
    schema = OpSchema("op", (target,), {})

    result_args, _ = dispatch.OpDispatcher._apply_redistribution(
        (sharded, 5),
        {},
        SimpleNamespace(needs_redistribute=True, redistribute_schema=schema),
    )

    assert isinstance(result_args[0], DTensor)
    assert result_args[0].placements == (Replicate(),)
    assert result_args[1] == 5


# --- non-finite check ------------------------------------------------------


def test_found_inf_reduce_requires_two_arguments():
    with pytest.raises(TypeError, match="non-finite check"):
        dispatch.found_inf_reduce_handler("op", (1,), {})


def test_found_inf_reduce_returns_none_without_a_gradient(sharded, monkeypatch):
    dispatcher = SimpleNamespace(
        unwrap_to_op_info=lambda operation, args, kwargs: SimpleNamespace(
            local_args=(tp.ones(2),), local_kwargs={}
        )
    )
    monkeypatch.setattr(DTensor, "_op_dispatcher", dispatcher)

    assert (
        dispatch.found_inf_reduce_handler(
            lambda *args, **kwargs: None,
            ([tp.ones(2)], tp.zeros(2)),
            {},
        )
        is None
    )


def test_found_inf_reduce_uses_the_gradient_layout(sharded, monkeypatch):
    gradient = distribute_tensor(
        tp.ones(2), sharded.device_mesh, [Replicate()]
    )
    target = tp.zeros(2)
    dispatcher = SimpleNamespace(
        unwrap_to_op_info=lambda operation, args, kwargs: SimpleNamespace(
            local_args=(tp.ones(2),), local_kwargs={}
        )
    )
    monkeypatch.setattr(DTensor, "_op_dispatcher", dispatcher)

    assert (
        dispatch.found_inf_reduce_handler(
            lambda *args, **kwargs: None, ([gradient], target), {}
        )
        is None
    )
