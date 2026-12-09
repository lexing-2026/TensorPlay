"""Explicit sharding helpers: metadata, slicing, module plans and optimizer.

The shard containers are represented by small stand-ins exposing the two
methods the helpers rely on (``local_shards`` and ``to_local``); all remaining
values are real tensors, metadata records and plain modules.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed._shard import _utils as shard_utils
from tensorplay.distributed._shard import api as shard_api
from tensorplay.distributed._shard.metadata import ShardMetadata
from tensorplay.distributed._shard.sharded_optim import api as shard_optim
from tensorplay.distributed._shard.sharded_tensor import utils as st_utils
from tensorplay.distributed._shard.sharded_tensor.metadata import (
    ShardedTensorMetadata,
    TensorProperties,
)
from tensorplay.distributed._shard.sharding_plan.api import ShardingPlan, ShardingPlanner
from tensorplay.distributed.remote_device import _remote_device


def metadata(offsets, sizes, placement=None):
    return ShardMetadata(list(offsets), list(sizes), placement)


class FakeLocalShard:
    def __init__(self, value):
        self.metadata = value


class FakeLocalShardProxy:
    def __init__(self, tensor):
        self.tensor = tensor


class FakeShardedTensor:
    def __init__(self, shards=()):
        self._shards = list(shards)
        self.localized = False

    def local_shards(self):
        return self._shards

    def to_local(self):
        self.localized = True
        return "local"


class FakeSpec:
    def __init__(self, result=None):
        self.result = result if result is not None else object()
        self.calls = []

    def shard(self, tensor, **kwargs):
        self.calls.append((tensor, kwargs))
        return self.result


# --- slicing ---------------------------------------------------------------


def test_narrowing_one_dimension_uses_the_index():
    tensor = tp.arange(12).reshape(3, 4)

    narrowed = shard_utils.narrow_tensor_by_index(tensor, index=1, dim=0, length=2)

    assert tuple(narrowed.shape) == (2, 4)
    assert narrowed.tolist() == tensor[1:3].tolist()


def test_narrowing_with_metadata_cuts_every_dimension():
    tensor = tp.arange(20).reshape(4, 5)
    shard = metadata([1, 2], [2, 3])

    narrowed = shard_utils.narrow_tensor(tensor, shard)

    assert tuple(narrowed.shape) == (2, 3)
    assert narrowed.tolist() == tensor[1:3, 2:5].tolist()


def test_narrowing_ignores_metadata_for_higher_dimensions():
    tensor = tp.arange(20).reshape(4, 5)
    shard = metadata([0], [4])

    narrowed = shard_utils.narrow_tensor(tensor, shard)

    assert tuple(narrowed.shape) == (4, 5)


# --- remote devices --------------------------------------------------------


def test_a_rank_string_is_parsed_to_rank_and_device():
    assert st_utils._parse_and_validate_remote_device(None, "rank:2/cpu") == (
        2,
        "cpu",
    )


def test_a_bare_device_string_has_no_rank():
    assert st_utils._parse_and_validate_remote_device(None, "cpu") == (None, "cpu")


def test_an_unknown_remote_device_format_is_rejected():
    with pytest.raises(ValueError, match="Could not parse remote_device"):
        st_utils._parse_and_validate_remote_device(None, "1/2/3")


def test_an_existing_remote_device_is_reused():
    device = _remote_device("rank:1/cpu")

    assert st_utils._parse_and_validate_remote_device(None, device) == (1, "cpu")


# --- gather validation and sizes ------------------------------------------


def test_a_matching_gather_output_is_accepted():
    assert st_utils._validate_output_tensor_for_gather(tp.zeros(2, 3), (2, 3)) is None


def test_a_mismatching_gather_output_is_rejected():
    with pytest.raises(ValueError, match="does not match the global shape"):
        st_utils._validate_output_tensor_for_gather(tp.zeros(2, 3), (3, 2))


def test_a_single_nested_size_is_flattened():
    assert st_utils._flatten_tensor_size([(2, 3)]) == (2, 3)


def test_a_flat_size_is_converted_to_ints():
    assert st_utils._flatten_tensor_size([2, 3]) == (2, 3)


def test_mismatched_values_raise_a_custom_message():
    with pytest.raises(ValueError, match="sizes differ"):
        st_utils._raise_if_mismatch([1], [2], "sizes differ")


def test_matching_values_are_silent():
    assert st_utils._raise_if_mismatch([1], [1]) is None


# --- metadata construction -------------------------------------------------


def test_local_shard_metadata_is_collected_from_the_shards():
    shards = [FakeLocalShard(metadata([0], [2])), FakeLocalShard(metadata([2], [2]))]

    collected = st_utils.build_metadata_from_local_shards(shards)

    assert [item.shard_offsets for item in collected] == [[0], [2]]


def test_global_metadata_records_size_and_tensor_properties():
    properties = TensorProperties.create_from_tensor(tp.ones(2, 3))

    result = st_utils.build_global_metadata(
        [metadata([0, 0], [2, 3])], (2, 3), properties
    )

    assert isinstance(result, ShardedTensorMetadata)
    assert result.size == (2, 3)
    assert result.tensor_properties is properties


def test_recalculating_global_metadata_updates_the_size():
    original = st_utils.build_global_metadata(
        [metadata([0], [2])], (2,), TensorProperties()
    )

    returned = st_utils.recalc_global_sharded_tensor_metadata(original, (4,))

    assert returned is original
    assert original.size == (4,)


# --- sharding plans --------------------------------------------------------


def test_a_sharding_plan_defaults_to_no_output_plan():
    plan = ShardingPlan({"linear.weight": "spec"})

    assert plan.plan == {"linear.weight": "spec"}
    assert plan.output_plan is None
    assert plan.return_local_tensor is None


def test_a_planner_is_abstract():
    with pytest.raises(TypeError):
        ShardingPlanner()


def test_a_planner_subclass_builds_a_plan():
    class Planner(ShardingPlanner):
        def build_plan(self, module):
            return ShardingPlan({})

    assert Planner().build_plan(object()) == ShardingPlan({})


# --- optimizer wrapper -----------------------------------------------------


def test_named_params_split_sharded_tensors_per_shard(monkeypatch):
    monkeypatch.setattr(shard_optim, "ShardedTensor", FakeShardedTensor)
    sharded = FakeShardedTensor(
        [FakeLocalShardProxy(object()), FakeLocalShardProxy(object())]
    )
    plain = tp.ones(2)

    named = list(
        shard_optim.named_params_with_sharded_tensor({"w": sharded, "b": plain})
    )

    assert [name for name, _ in named] == ["w.local", "w.local", "b"]
    assert named[-1][1] is plain


def test_sharded_optimizer_optimises_local_shards(monkeypatch):
    monkeypatch.setattr(shard_optim, "ShardedTensor", FakeShardedTensor)
    shard = tp.ones(2)
    sharded = FakeShardedTensor([FakeLocalShardProxy(shard)])
    optimizer = shard_optim.ShardedOptimizer(
        {"w": sharded, "b": tp.ones(3)}, tp.optim.SGD, lr=0.1
    )

    assert len(optimizer.param_groups[0]["params"]) == 2
    assert optimizer.param_groups[0]["lr"] == 0.1
    assert isinstance(optimizer.state, dict)

    optimizer.zero_grad()
    optimizer.step()
    optimizer.add_param_group({"params": [tp.ones(1)]})

    assert len(optimizer.param_groups) == 2
    assert sum(len(group["params"]) for group in optimizer.param_groups) == 3


def test_sharded_optimizer_state_dict_records_named_parameters(monkeypatch):
    monkeypatch.setattr(shard_optim, "ShardedTensor", FakeShardedTensor)
    optimizer = shard_optim.ShardedOptimizer(
        {"w": FakeShardedTensor([FakeLocalShardProxy(tp.ones(2))])},
        tp.optim.SGD,
        lr=0.1,
    )

    state = optimizer.state_dict()

    assert state["named_params"] == ("w",)
    restored = shard_optim.ShardedOptimizer({"x": tp.ones(2)}, tp.optim.SGD, lr=0.1)
    restored.load_state_dict(state)

    assert restored.param_groups[0]["lr"] == 0.1


# --- functional sharding API ----------------------------------------------


def test_shard_tensor_delegates_to_the_spec():
    tensor = tp.ones(4)
    spec = FakeSpec()

    result = shard_api._shard_tensor(tensor, spec, src_rank=1, process_group="pg")

    assert result is spec.result
    assert spec.calls == [(tensor, {"src_rank": 1, "process_group": "pg"})]


def test_shard_parameter_replaces_the_module_parameter():
    class Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = tp.nn.Parameter(tp.ones(4))

    module = Module()
    spec = FakeSpec()

    returned = shard_api.shard_parameter(module, "weight", spec)

    assert returned is spec.result
    assert module._parameters["weight"] is spec.result


def test_shard_parameter_reads_plain_attributes():
    module = type("Module", (), {"value": tp.ones(2), "_parameters": {}})()

    returned = shard_api.shard_parameter(module, "value", FakeSpec())

    assert module._parameters["value"] is returned


def test_load_with_process_group_delegates_to_the_module():
    recorded = []

    module = type(
        "Module",
        (),
        {"load_state_dict": lambda self, state: recorded.append(state) or "loaded"},
    )()

    assert shard_api.load_with_process_group(module, {"a": 1}) == "loaded"
    assert recorded == [{"a": 1}]


def test_output_resharding_uses_the_spec_when_available():
    spec = FakeSpec("resharded")
    output = tp.ones(2)

    assert (
        shard_api._reshard_output(output, spec, process_group=None) == "resharded"
    )
    assert spec.calls == [(output, {})]


def test_output_resharding_without_a_spec_is_a_no_op():
    output = tp.ones(2)

    assert shard_api._reshard_output(output, None) is output
    assert shard_api._reshard_output(output, object()) is output


def test_collecting_a_local_shard_localises_container_output(monkeypatch):
    monkeypatch.setattr(shard_api, "ShardedTensor", FakeShardedTensor)
    sharded = FakeShardedTensor()

    assert shard_api._collect_local_shard(sharded) == "local"
    assert sharded.localized is True


def test_collecting_a_local_shard_keeps_plain_values(monkeypatch):
    monkeypatch.setattr(shard_api, "ShardedTensor", FakeShardedTensor)
    value = tp.ones(2)

    assert shard_api._collect_local_shard(value) is value


def test_shard_module_applies_flat_and_nested_entries():
    class Model(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = tp.nn.Linear(4, 3)

    model = Model()
    weight_spec = FakeSpec("weight-shard")
    bias_spec = FakeSpec("bias-shard")

    returned = shard_api.shard_module(
        model, {"linear.weight": weight_spec, "linear.bias": bias_spec}
    )

    assert returned is model
    assert model.linear._parameters["weight"] == "weight-shard"
    assert model.linear._parameters["bias"] == "bias-shard"


def test_shard_module_records_output_and_local_settings():
    model = tp.nn.Linear(2, 2)

    shard_api.shard_module(
        model,
        {},
        output_plan={"out": object()},
        return_local_tensor=["out"],
    )

    assert list(model._sharding_output_plan) == ["out"]
    assert model._return_local_tensor == {"out"}
