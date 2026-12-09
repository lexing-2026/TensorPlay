"""Decomposition tracing and layout propagation helpers."""

import operator
from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.tensor import _decompositions as decompositions
from tensorplay.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from tensorplay.distributed.tensor._op_schema import (
    OpSchema,
    OpStrategy,
    OutputSharding,
    RuntimeSchemaInfo,
)
from tensorplay.distributed.tensor.placement_types import Replicate, Shard, _StridedShard


class _FakeDTensor:
    def __init__(self, value=None, mesh=None, placements=None, shape=None):
        self.value = value
        self.device_mesh = mesh
        self.placements = placements
        self.shape = shape

    def to_local(self):
        return self.value

    def redistribute(self, mesh, placements):
        return ("redistributed", mesh, placements)


def _contiguous_stride(shape):
    stride = [1] * len(shape)
    for index in range(len(shape) - 2, -1, -1):
        stride[index] = stride[index + 1] * shape[index + 1]
    return tuple(stride)


def _spec(mesh="mesh", placement=None, shape=(2, 3)):
    return DTensorSpec(
        mesh,
        (placement or Replicate(),),
        tensor_meta=TensorMeta(shape, _contiguous_stride(shape), tp.float32),
    )


# --- public helpers -------------------------------------------------------


def test_local_values_pass_through(monkeypatch):
    monkeypatch.setattr(decompositions, "_dtensor_type", lambda: _FakeDTensor)

    assert decompositions.to_local(5) == 5


def test_distributed_values_use_their_local_tensor(monkeypatch):
    monkeypatch.setattr(decompositions, "_dtensor_type", lambda: _FakeDTensor)
    value = _FakeDTensor("local")

    assert decompositions.to_local(value) == "local"


def test_redistribution_delegates(monkeypatch):
    value = _FakeDTensor()

    assert decompositions.redistribute(value, "mesh", ("placement",)) == (
        "redistributed",
        "mesh",
        ("placement",),
    )


def test_local_maps_wrap_distributed_results(monkeypatch):
    monkeypatch.setattr(decompositions, "_dtensor_type", lambda: _FakeDTensor)
    value = _FakeDTensor(3, "mesh", ("placement",), shape=(2,))

    result = decompositions.local_map(lambda local: local + 1, value)

    assert isinstance(result, _FakeDTensor)
    assert result.value == 4
    assert result.device_mesh == "mesh"
    assert result.placements == ("placement",)
    assert result.shape == (2,)


def test_local_maps_call_plain_values_directly(monkeypatch):
    monkeypatch.setattr(decompositions, "_dtensor_type", lambda: _FakeDTensor)

    assert decompositions.local_map(lambda value, extra: value + extra, 2, extra=3) == 5


# --- registration and names ----------------------------------------------


def test_decompositions_are_registered():
    operation = object()
    function = lambda value: value

    assert decompositions.register_decomposition(operation)(function) is function
    assert decompositions.decomposition_table[operation] is function

    decompositions.decomposition_table.pop(operation)


def test_non_callable_decompositions_are_rejected():
    with pytest.raises(TypeError, match="must be callable"):
        decompositions.register_decomposition("op")(5)


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        ("torch.add", "add"),
        ("namespace::sub", "namespace::sub"),
        ("my_op_default", "my_op"),
        ("my_op_out", "my_op"),
        ("my_op_functional", "my_op"),
    ],
)
def test_operation_names_are_normalised(operation, expected):
    assert decompositions._operation_name(operation) == expected


def test_operation_names_use_attributes():
    class _Operation:
        name = "matmul"

    assert decompositions._operation_name(_Operation()) == "matmul"
    assert decompositions._operation_name(operator.neg) == "neg"


def test_table_lookups_fall_back_to_names():
    table = {"add": "by-name"}

    assert decompositions._safe_table_get(table, operator.add) == "by-name"
    assert decompositions._safe_table_get(table, "missing") is None


def test_unhashable_table_keys_are_tolerated():
    class _Table(dict):
        def get(self, key, default=None):
            if key is operator.add:
                raise TypeError("unhashable")
            return super().get(key, default)

    assert decompositions._safe_table_get(_Table(), operator.add) is None


# --- tree utilities -------------------------------------------------------


def test_tree_mapping_recurses_into_containers():
    value = {"a": [1, (2,)]}

    assert decompositions._tree_map(value, lambda item: item + 1) == {
        "a": [2, (3,)]
    }


def test_tree_values_flatten_containers():
    value = {"a": [1, (2, 3)], "b": 4}

    assert decompositions._tree_values(value) == [1, 2, 3, 4]


def test_tree_queries_short_circuit():
    assert decompositions._tree_any({"a": [1, 2]}, lambda item: item == 2) is True
    assert decompositions._tree_any({"a": [1]}, lambda item: item == 2) is False


def test_spec_leaves_only_keep_specs():
    spec = _spec()
    value = {"a": [spec, 1], "b": (spec,)}

    assert decompositions._spec_leaves(value) == [spec, spec]


# --- schema inference -----------------------------------------------------


def test_static_positional_arguments_are_detected():
    def operation(value, dim, *, keepdim=False, alpha=None):
        pass

    info = decompositions._infer_schema_info_from_op(operation)

    assert isinstance(info, RuntimeSchemaInfo)
    assert info.static_argnum == 1
    assert info.static_kwargkey == ["keepdim", "alpha"]
    assert info.needs_pytree is True


def test_operations_without_static_arguments_use_a_sentinel():
    def operation(first, second):
        pass

    assert decompositions._infer_schema_info_from_op(operation).static_argnum == 100


def test_uninspectable_operations_need_pytrees():
    info = decompositions._infer_schema_info_from_op(len)

    assert info.static_argnum == 100
    assert info.needs_pytree is True


def test_tensor_parameter_names_override_static_names():
    def operation(value, dim):
        pass

    info = decompositions._infer_schema_info_from_op(operation)

    assert info.static_argnum == 1


def test_keyword_only_tensor_names_are_not_static():
    def operation(value, *, input):
        pass

    assert decompositions._infer_schema_info_from_op(operation).static_kwargkey is None


# --- tensor metadata ------------------------------------------------------


def test_tensor_metadata_is_extracted():
    meta = decompositions._tensor_meta(tp.zeros(2, 3))

    assert meta.shape == (2, 3)
    assert meta.dtype == tp.float32


def test_callable_strides_are_supported():
    value = SimpleNamespace(shape=(2,), stride=lambda: (1,), dtype=tp.float32)

    assert decompositions._tensor_meta(value).stride == (1,)


def test_missing_metadata_returns_none():
    assert decompositions._tensor_meta(5) is None
    assert decompositions._tensor_meta(SimpleNamespace(shape=(2,), stride=(1,))) is None


def test_invalid_metadata_returns_none():
    value = SimpleNamespace(shape=("x",), stride=(1,), dtype=tp.float32)

    assert decompositions._tensor_meta(value) is None


def test_tensor_predicate_checks_the_local_type():
    assert decompositions._is_tensor(tp.zeros(1)) is True
    assert decompositions._is_tensor(1) is False


# --- call normalisation ---------------------------------------------------


def test_self_keyword_arguments_are_moved_to_the_front():
    def operation(value, dim):
        pass

    args, kwargs = decompositions._normalize_call_arguments(
        operation, (), {"self": 5, "dim": 0}
    )

    assert args == (5,)
    assert kwargs == {"dim": 0}


def test_explicit_self_arguments_are_untouched():
    def operation(value, dim):
        pass

    args, kwargs = decompositions._normalize_call_arguments(
        operation, (1,), {"self": 2}
    )

    assert args == (1,)
    assert kwargs == {"self": 2}


def test_plain_calls_forward_their_arguments():
    def operation(value, dim=0):
        return value + dim

    assert decompositions._call_with_plain_values(operation, (1,), {"dim": 2}) == 3


# --- placement tracking tensor --------------------------------------------


def test_tracking_tensors_store_their_spec_and_mode():
    spec = _spec()
    value = decompositions.PlacementTrackingTensor(tp.zeros(2), spec, "mode")

    assert value._spec is spec
    assert value._placement_mode == "mode"


def test_tracking_tensors_can_be_created_empty():
    value = decompositions.PlacementTrackingTensor()

    assert not hasattr(value, "_spec")


def test_tracking_tensors_wrap_existing_tensors():
    spec = _spec()
    value = decompositions.PlacementTrackingTensor.from_tensor(tp.ones(2), spec, "mode")

    assert value._spec is spec
    assert value._placement_mode == "mode"
    assert value.tolist() == [1.0, 1.0]


def test_tracking_tensors_reuse_their_own_type():
    value = decompositions.PlacementTrackingTensor(tp.ones(2), _spec(), "mode")

    assert decompositions.PlacementTrackingTensor.from_tensor(
        value, _spec(), "other"
    ) is value


def test_dispatch_without_tracking_returns_not_implemented():
    assert (
        decompositions.PlacementTrackingTensor.__tensorplay_dispatch__(
            tp.zeros(2), (), (tp.zeros(2),), {}
        )
        is NotImplemented
    )


def test_dispatch_without_a_mode_returns_not_implemented():
    value = decompositions.PlacementTrackingTensor(tp.zeros(2), _spec())

    assert (
        decompositions.PlacementTrackingTensor.__tensorplay_dispatch__(
            value, (), (value,), {}
        )
        is NotImplemented
    )


def test_dispatch_forwards_to_the_mode():
    class _Mode:
        def dispatch(self, function, args, kwargs):
            return (function, args, kwargs)

    value = decompositions.PlacementTrackingTensor(tp.zeros(2), _spec(), _Mode())

    result = decompositions.PlacementTrackingTensor.__tensorplay_dispatch__(
        value, (), (value,), {"key": value}
    )

    assert result[1] == (value,)


def test_tracking_tensors_become_plain_tensors():
    mode = decompositions.PlacementTrackingMode(None, None)
    value = decompositions.PlacementTrackingTensor(tp.zeros(2), _spec(), mode)

    assert type(mode._to_plain(value)) is not decompositions.PlacementTrackingTensor
    assert mode._to_plain(5) == 5


# --- placement tracking mode ----------------------------------------------


class _ShardingProp:
    def __init__(self, output_sharding=None, strategy=None):
        self.op_to_schema_info = {}
        self.op_to_schema_info_for_single_dim_strategy = {}
        self.decomp_strategy = SimpleNamespace(ensure_schema_info=lambda op: None)
        self.output_sharding = output_sharding
        self.strategy = strategy
        self.schemas = []

    def _operation_value(self, table, key):
        return table.get(key)

    def _select_strategy(self, strategy, schema):
        return self.strategy

    def propagate_op_sharding_non_cached(self, schema):
        self.schemas.append(schema)
        return self.output_sharding


def test_schema_information_prefers_the_direct_table():
    prop = _ShardingProp()
    prop.op_to_schema_info["op"] = "direct"
    mode = decompositions.PlacementTrackingMode(prop, "mesh")

    assert mode._schema_info("op") == "direct"


def test_schema_information_can_come_from_single_dimension_tables():
    prop = _ShardingProp()
    prop.op_to_schema_info_for_single_dim_strategy["op"] = "single"
    mode = decompositions.PlacementTrackingMode(prop, "mesh")

    assert mode._schema_info("op") == "single"


def test_schema_information_is_inferred_for_decompositions(monkeypatch):
    prop = _ShardingProp()
    ensured = []
    prop.decomp_strategy = SimpleNamespace(ensure_schema_info=ensured.append)
    monkeypatch.setattr(
        decompositions.DecompShardingStrategy,
        "has_decomp",
        classmethod(lambda cls, operation: True),
    )
    mode = decompositions.PlacementTrackingMode(prop, "mesh")

    mode._schema_info("op")

    assert ensured == ["op"]


def test_schema_information_is_missing_for_unknown_operations(monkeypatch):
    monkeypatch.setattr(
        decompositions.DecompShardingStrategy,
        "has_decomp",
        classmethod(lambda cls, operation: False),
    )
    mode = decompositions.PlacementTrackingMode(_ShardingProp(), "mesh")

    assert mode._schema_info("op") is None


def test_redistribution_requests_are_allowed_when_layouts_match():
    prop = _ShardingProp()
    mode = decompositions.PlacementTrackingMode(prop, "mesh")
    spec = _spec(placement=Replicate())
    schema = OpSchema("op", (spec,), {})
    output = OutputSharding(
        output_spec=spec,
        redistribute_schema=OpSchema("op", (_spec(placement=Replicate()),), {}),
        needs_redistribute=True,
    )

    mode._reject_redistribution(schema, output)


def test_redistribution_requests_are_rejected_when_layouts_differ():
    prop = _ShardingProp()
    mode = decompositions.PlacementTrackingMode(prop, "mesh")
    schema = OpSchema("op", (_spec(placement=Replicate()),), {})
    output = OutputSharding(
        output_spec=_spec(),
        redistribute_schema=OpSchema("op", (_spec(placement=Shard(0)),), {}),
        needs_redistribute=True,
    )

    with pytest.raises(RuntimeError, match="requires redistribution"):
        mode._reject_redistribution(schema, output)


def test_layouts_without_redistribution_are_ignored():
    mode = decompositions.PlacementTrackingMode(_ShardingProp(), "mesh")
    spec = _spec()
    output = OutputSharding(output_spec=spec, needs_redistribute=False)

    mode._reject_redistribution(OpSchema("op", (spec,), {}), output)


def test_output_specs_pass_specs_through():
    spec = _spec()
    mode = decompositions.PlacementTrackingMode(_ShardingProp(), "mesh")

    assert mode._output_spec(spec) is spec


def test_output_specs_extract_sharding_objects():
    spec = _spec()
    mode = decompositions.PlacementTrackingMode(
        _ShardingProp(), "mesh"
    )
    mode._current_schema = OpSchema("op", (), {})

    assert mode._output_spec(OutputSharding(output_spec=spec)) is spec


def test_output_specs_require_an_active_schema():
    mode = decompositions.PlacementTrackingMode(
        _ShardingProp(output_sharding=OutputSharding(output_spec=_spec())), "mesh"
    )

    with pytest.raises(RuntimeError, match="no active schema"):
        mode._output_spec(OutputSharding(output_spec=_spec()))


def test_strategies_are_selected_before_extracting_specs():
    selected = SimpleNamespace(output_specs=("one", "two"))
    prop = _ShardingProp(strategy=selected)
    mode = decompositions.PlacementTrackingMode(prop, "mesh")

    assert mode._output_spec(OpStrategy([])) == ("one", "two")


def test_missing_strategies_produce_none():
    mode = decompositions.PlacementTrackingMode(_ShardingProp(strategy=None), "mesh")

    assert mode._output_spec(OpStrategy([])) is None


def test_output_specs_default_to_the_attribute():
    mode = decompositions.PlacementTrackingMode(_ShardingProp(), "mesh")

    assert mode._output_spec(SimpleNamespace(output_spec="value")) == "value"


def test_wrapping_recurses_into_tuples_and_lists():
    spec = _spec()
    mode = decompositions.PlacementTrackingMode(_ShardingProp(), "mesh")

    wrapped = mode._wrap_output([tp.zeros(1), (tp.zeros(2),)], [spec, (spec,)])

    assert isinstance(wrapped, list)
    assert isinstance(wrapped[1], tuple)
    assert isinstance(wrapped[0], decompositions.PlacementTrackingTensor)


def test_wrapping_skips_values_without_specs():
    spec = _spec()
    mode = decompositions.PlacementTrackingMode(_ShardingProp(), "mesh")

    assert mode._wrap_output((1, 2), spec) == (1, 2)
    assert mode._wrap_output({"a": 1}, spec) == {"a": 1}


def test_wrapping_keeps_plain_values():
    spec = _spec()
    mode = decompositions.PlacementTrackingMode(_ShardingProp(), "mesh")

    assert mode._wrap_output(5, spec) == 5


def test_wrapping_attaches_tensor_metadata():
    spec = _spec()
    mode = decompositions.PlacementTrackingMode(_ShardingProp(), "mesh")

    wrapped = mode._wrap_output(tp.zeros(2), spec)

    assert isinstance(wrapped, decompositions.PlacementTrackingTensor)
    assert wrapped._spec.tensor_meta.shape == (2,)


def test_dispatching_builds_a_schema_and_wraps_the_result():
    spec = _spec()
    prop = _ShardingProp(output_sharding=OutputSharding(output_spec=spec))
    mode = decompositions.PlacementTrackingMode(prop, "mesh")
    value = decompositions.PlacementTrackingTensor(tp.ones(2), spec, mode)

    result = mode.dispatch(lambda tensor: tensor + 1, (value,), {})

    assert prop.schemas[0].op is not None
    assert result.tolist() == [2.0, 2.0]


def test_dispatching_without_a_rule_is_rejected():
    mode = decompositions.PlacementTrackingMode(
        _ShardingProp(output_sharding=None), "mesh"
    )
    value = decompositions.PlacementTrackingTensor(tp.ones(2), _spec(), mode)

    with pytest.raises(NotImplementedError, match="no placement rule"):
        mode.dispatch(lambda tensor: tensor, (value,), {})


def test_inputs_are_created_with_the_requested_layout():
    spec = _spec(shape=(2, 3))
    mode = decompositions.PlacementTrackingMode(_ShardingProp(), "cpu")

    value = mode.make_input(spec, Replicate())

    assert isinstance(value, decompositions.PlacementTrackingTensor)
    assert value.shape == (2, 3)
    assert value._spec.placements == (Replicate(),)


def test_inputs_require_tensor_metadata():
    mode = decompositions.PlacementTrackingMode(_ShardingProp(), "cpu")

    with pytest.raises(NotImplementedError, match="tensor metadata"):
        mode.make_input(DTensorSpec("mesh", (Replicate(),)), Replicate())


def test_inputs_fall_back_to_empty(monkeypatch):
    monkeypatch.setattr(decompositions.tensorplay, "empty_strided", None)
    spec = _spec(shape=(2,))
    mode = decompositions.PlacementTrackingMode(_ShardingProp(), "cpu")

    value = mode.make_input(spec, Shard(0))

    assert value.shape == (2,)


def test_inputs_fall_back_to_cpu_when_factories_fail(monkeypatch):
    real_factory = decompositions.tensorplay.empty_strided
    calls = []

    def fail_once(shape, stride, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError("no device")
        return real_factory(shape, stride, **kwargs)

    monkeypatch.setattr(decompositions.tensorplay, "empty_strided", fail_once)
    spec = _spec(shape=(2,))
    mode = decompositions.PlacementTrackingMode(_ShardingProp(), "cpu")

    value = mode.make_input(spec, Shard(0))

    assert value.shape == (2,)
    assert value.device.type == "cpu"


# --- decomposition strategy -----------------------------------------------


def test_direct_decompositions_are_runtime_strategies():
    operation = object()
    decompositions.decomposition_table[operation] = lambda value: value

    assert decompositions.DecompShardingStrategy._lookup_decomposition(operation)[0] == (
        "runtime"
    )

    decompositions.decomposition_table.pop(operation)


def test_decomposition_methods_are_runtime_strategies():
    class _Operation:
        def __tensorplay_decomposition__(self):
            pass

    assert (
        decompositions.DecompShardingStrategy._lookup_decomposition(_Operation())[0]
        == "runtime"
    )


def test_missing_decompositions_report_no_kind():
    assert decompositions.DecompShardingStrategy._lookup_decomposition("missing") == (
        "",
        None,
    )


def test_has_decomp_tracks_lookup_results():
    assert decompositions.DecompShardingStrategy.has_decomp("missing") is False


def test_schema_information_is_installed_once():
    prop = _ShardingProp()
    prop.op_to_schema_info["op"] = "existing"
    strategy = decompositions.DecompShardingStrategy(prop)

    strategy.ensure_schema_info("op")

    assert prop.op_to_schema_info["op"] == "existing"


def test_schema_information_is_inferred_when_missing():
    prop = _ShardingProp()
    strategy = decompositions.DecompShardingStrategy(prop)

    strategy.ensure_schema_info(lambda value, dim: value)

    assert isinstance(prop.op_to_schema_info[list(prop.op_to_schema_info)[0]], RuntimeSchemaInfo)


def test_fake_meshes_are_cached_per_device():
    strategy = decompositions.DecompShardingStrategy(_ShardingProp())

    first = strategy._get_fake_mesh("cpu")
    second = strategy._get_fake_mesh("cpu")

    assert first is second


def test_candidate_placements_include_every_shard_dimension():
    meta = TensorMeta((4, 5), (5, 1), tp.float32)
    schema = OpSchema(
        "op",
        (
            DTensorSpec("mesh", (Shard(0),), tensor_meta=meta),
            DTensorSpec("mesh", (Replicate(),), tensor_meta=meta),
        ),
        {},
    )

    candidates = decompositions.DecompShardingStrategy._get_candidate_placements(schema)

    assert (Shard(0), Shard(0)) in candidates
    assert (Shard(0), Replicate()) in candidates
    assert (Replicate(), Shard(1)) in candidates


def test_candidate_placements_expand_strided_shards():
    meta = TensorMeta((4, 5), (5, 1), tp.float32)
    schema = OpSchema(
        "op",
        (DTensorSpec("mesh", (_StridedShard(0, split_factor=2),), tensor_meta=meta),),
        {},
    )

    candidates = decompositions.DecompShardingStrategy._get_candidate_placements(schema)

    assert set(candidates) == {
        (_StridedShard(0, split_factor=2),),
        (Replicate(),),
        (_StridedShard(1, split_factor=2),),
    }


def test_plain_arguments_have_no_placement():
    meta = TensorMeta((4,), (1,), tp.float32)
    schema = OpSchema(
        "op", (DTensorSpec("mesh", (Shard(0),), tensor_meta=meta), 5), {}
    )

    candidates = decompositions.DecompShardingStrategy._get_candidate_placements(schema)

    assert all(candidate[1] is None for candidate in candidates)


def test_strategy_propagation_needs_specs():
    strategy = decompositions.DecompShardingStrategy(_ShardingProp())

    assert strategy.propagate_strategy(OpSchema("op", (1, 2), {})) is None


def test_strategy_propagation_needs_registered_decompositions(monkeypatch):
    strategy = decompositions.DecompShardingStrategy(_ShardingProp())

    def no_output(*args, **kwargs):
        raise NotImplementedError("no decomposition")

    monkeypatch.setattr(strategy, "_propagate_through_decomp", no_output)

    assert strategy.propagate_strategy(OpSchema("op", (_spec(),), {})) is None


def test_strategy_propagation_reports_failed_candidates(monkeypatch):
    strategy = decompositions.DecompShardingStrategy(_ShardingProp())

    def fail(*args, **kwargs):
        raise ValueError("bad")

    monkeypatch.setattr(strategy, "_propagate_through_decomp", fail)

    with pytest.raises(AssertionError, match="no valid placement strategy"):
        strategy.propagate_strategy(OpSchema("op", (_spec(),), {}))


def test_strategy_propagation_expands_valid_results(monkeypatch):
    prop = _ShardingProp()
    prop._wrap_with_op_strategy = lambda schema: "wrapped"
    strategy = decompositions.DecompShardingStrategy(prop)
    monkeypatch.setattr(
        strategy, "_propagate_through_decomp", lambda *args, **kwargs: (Shard(0),)
    )
    import tensorplay.distributed.tensor._ops.utils as op_utils

    recorded = {}

    def expand(mesh, schema, strategies, input_index, output_tensor_meta):
        recorded.update(
            mesh=mesh,
            schema=schema,
            strategies=strategies,
            input_index=input_index,
        )
        return "strategy"

    monkeypatch.setattr(op_utils, "expand_to_full_mesh_op_strategy", expand)

    result = strategy.propagate_strategy(OpSchema("op", (_spec(),), {}))

    assert result == "strategy"
    assert recorded["schema"] == "wrapped"
    assert recorded["input_index"] == 1


def test_decomposition_propagation_requires_a_placement():
    strategy = decompositions.DecompShardingStrategy(_ShardingProp())
    decompositions.decomposition_table["placementop"] = lambda value: value

    with pytest.raises(ValueError, match="must have a placement"):
        strategy._propagate_through_decomp(
            OpSchema("placementop", (_spec(),), {}),
            (None,),
            SimpleNamespace(device_type="cpu"),
        )

    decompositions.decomposition_table.pop("placementop")


def test_decompositions_without_results_produce_none(monkeypatch):
    class _Mode:
        def __init__(self, prop, mesh):
            pass

        def make_input(self, spec, placement):
            return decompositions.PlacementTrackingTensor(tp.zeros(2), spec, None)

    monkeypatch.setattr(decompositions, "PlacementTrackingMode", _Mode)
    decompositions.decomposition_table["noneop"] = lambda value: None
    strategy = decompositions.DecompShardingStrategy(_ShardingProp())

    assert (
        strategy._propagate_through_decomp(
            OpSchema("noneop", (_spec(),), {}), (Replicate(),), "mesh"
        )
        is None
    )

    decompositions.decomposition_table.pop("noneop")


def test_missing_decompositions_are_reported():
    strategy = decompositions.DecompShardingStrategy(_ShardingProp())

    with pytest.raises(NotImplementedError, match="no decomposition"):
        strategy._propagate_through_decomp(
            OpSchema("missing", (_spec(),), {}), (Replicate(),), "mesh"
        )


def test_graph_decompositions_are_executed():
    def decomposition(graph, node):
        return graph.call_function(
            operator.add, (node.args[0], node.args[1])
        )

    result = decompositions.DecompShardingStrategy._run_graph_decomposition(
        decomposition, "add", (tp.tensor(1.0), tp.tensor(2.0)), {}
    )

    assert result.tolist() == 3.0


def test_graph_decompositions_must_return_a_value():
    def decomposition(graph, node):
        return None

    with pytest.raises(NotImplementedError, match="no replacement"):
        decompositions.DecompShardingStrategy._run_graph_decomposition(
            decomposition, "add", (tp.tensor(1.0),), {}
        )
