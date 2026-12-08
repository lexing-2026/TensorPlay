"""Loading and saving module state.

``state_dict`` flattens the parameters and persistent buffers of a module tree
into a mapping keyed by dotted names.  ``load_state_dict`` walks the tree again,
copies every matching entry into the live tensor, and reports keys that were
missing from the checkpoint or unexpected in it.  The ``assign`` mode replaces
the tensor objects instead of copying, and load hooks let a module customize
or observe the process.

These tests cover the key space, validation, strictness, hooks, the custom
save/load overrides, and assignment.
"""

from copy import deepcopy

import pytest

import tensorplay as tp
import tensorplay.nn as nn
from tensorplay.nn.modules.utils import consume_prefix_in_state_dict_if_present


def _nested_network():
    shared = nn.Linear(5, 5)
    block = nn.Module()
    block.conv1 = nn.Conv2d(3, 3, 3, bias=True)
    block.conv2 = nn.Conv2d(3, 3, 3, bias=False)
    net = nn.Module()
    net.linear1 = shared
    net.linear2 = shared
    net.bn = nn.BatchNorm2d(2)
    net.block = block
    net.add_module("empty", None)
    return net


# ---------------------------------------------------------------------------
# state_dict layout
# ---------------------------------------------------------------------------


def test_state_dict_lists_parameters_and_persistent_buffers():
    module = nn.Module()
    module.weight = nn.Parameter(tp.ones(2, 2))
    module.register_buffer("running", tp.zeros(2))
    module.register_buffer("scratch", tp.zeros(2), persistent=False)

    state = module.state_dict()

    assert sorted(state.keys()) == ["running", "weight"]


def test_state_dict_uses_dotted_names_for_nested_modules():
    net = _nested_network()

    state = net.state_dict()

    assert "linear1.weight" in state
    assert "block.conv1.bias" in state
    assert "block.conv2.weight" in state
    assert "block.conv2.bias" not in state
    assert "bn.running_mean" in state
    assert "empty" not in state


def test_state_dict_keep_vars_controls_the_tensor_type():
    module = nn.Linear(3, 4)

    detached = module.state_dict(keep_vars=False)
    kept = module.state_dict(keep_vars=True)

    assert isinstance(kept["weight"], nn.Parameter)
    assert not isinstance(detached["weight"], nn.Parameter)
    assert bool((detached["weight"] == kept["weight"]).all())


def test_state_dict_can_write_into_a_destination_with_a_prefix():
    module = nn.Linear(2, 3)
    destination = {}

    returned = module.state_dict(destination=destination, prefix="pre.")

    assert returned is destination
    assert sorted(destination.keys()) == ["pre.bias", "pre.weight"]


def test_state_dict_records_a_version_in_its_metadata():
    state = nn.BatchNorm2d(3).state_dict()

    assert state._metadata[""]["version"] == 2


# ---------------------------------------------------------------------------
# argument validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", ["", 2], ids=["empty_string", "integer"])
def test_load_state_dict_requires_a_mapping(bad):
    with pytest.raises(TypeError, match="Expected state_dict to be dict-like"):
        nn.Linear(2, 2).load_state_dict(bad)


def test_load_state_dict_rejects_a_non_tensor_value():
    module = nn.Linear(2, 2, bias=False)

    with pytest.raises(RuntimeError, match="expected tensorplay.Tensor or Tensor-like"):
        module.load_state_dict({"weight": ((1.0, 1.0), (2.0, 2.0))})


class _ScalarModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.threshold = nn.Parameter(tp.tensor(0.0))


def test_a_scalar_parameter_rejects_a_longer_tensor():
    module = _ScalarModule()

    with pytest.raises(RuntimeError, match="size mismatch for threshold"):
        module.load_state_dict({"threshold": tp.randn(3)})


def test_a_scalar_parameter_accepts_a_single_element_tensor():
    module = _ScalarModule()

    module.load_state_dict({"threshold": tp.tensor([1.0])})

    assert module.threshold.item() == 1.0


# ---------------------------------------------------------------------------
# copying and strictness
# ---------------------------------------------------------------------------


def test_load_state_dict_copies_parameters_and_buffers():
    net = _nested_network()
    state = net.state_dict()
    new_weight = tp.ones(5, 5)
    new_bias = tp.arange(1, 4, dtype=net.block.conv1.bias.dtype)
    new_mean = tp.randn(2)
    state["linear1.weight"] = new_weight
    state["block.conv1.bias"] = new_bias
    state["bn.running_mean"] = new_mean

    incompatible = net.load_state_dict(state)

    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []
    assert "Incompatible" not in str(incompatible)
    assert bool((net.linear1.weight == new_weight).all())
    assert bool((net.block.conv1.bias == new_bias).all())
    assert bool((net.bn.running_mean == new_mean).all())
    assert net.linear1 is net.linear2


def test_load_state_dict_reports_an_unexpected_key():
    net = _nested_network()
    state = net.state_dict()
    state["extra"] = tp.ones(5)

    with pytest.raises(RuntimeError, match="Unexpected key"):
        net.load_state_dict(state)

    incompatible = net.load_state_dict(state, strict=False)

    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == ["extra"]
    assert "Incompatible" in str(incompatible)


def test_load_state_dict_reports_a_missing_key():
    net = _nested_network()
    state = net.state_dict()
    del state["linear1.weight"]

    with pytest.raises(RuntimeError, match="Missing key"):
        net.load_state_dict(state)

    incompatible = net.load_state_dict(state, strict=False)

    assert incompatible.missing_keys == ["linear1.weight"]
    assert incompatible.unexpected_keys == []


def test_load_state_dict_reports_both_missing_and_unexpected_keys():
    net = _nested_network()
    state = net.state_dict()
    del state["linear1.weight"]
    state["extra.param"] = tp.ones(5)

    incompatible = net.load_state_dict(state, strict=False)

    assert incompatible.missing_keys == ["linear1.weight"]
    assert incompatible.unexpected_keys == ["extra.param"]


def test_load_state_dict_rejects_a_shape_mismatch_even_when_not_strict():
    net = _nested_network()
    state = net.state_dict()
    state["bn.running_mean"] = tp.rand(14, 4)

    with pytest.raises(RuntimeError, match="size mismatch"):
        net.load_state_dict(state)
    with pytest.raises(RuntimeError, match="size mismatch"):
        net.load_state_dict(state, strict=False)


def test_load_state_dict_leaves_keys_outside_the_partial_checkpoint_untouched():
    net = _nested_network()
    original = deepcopy(net.state_dict())
    state = {
        "linear1.weight": tp.ones(5, 5),
        "block.conv1.bias": tp.ones(3),
        "bn.running_mean": tp.randn(2),
        "nonexistent_key": tp.rand(3),
    }

    net.load_state_dict(state, strict=False)

    assert bool((net.linear1.weight == state["linear1.weight"]).all())
    assert bool((net.block.conv1.bias == state["block.conv1.bias"]).all())
    assert bool((net.bn.running_mean == state["bn.running_mean"]).all())
    for key in ("linear1.bias", "block.conv2.weight", "bn.num_batches_tracked"):
        assert bool((net.state_dict()[key] == original[key]).all())


def test_load_state_dict_consumes_the_ddp_prefix():
    net = _nested_network()
    state = net.state_dict()
    prefixed = {f"module.{key}": value for key, value in state.items()}

    consume_prefix_in_state_dict_if_present(prefixed, "module.")
    incompatible = net.load_state_dict(prefixed)

    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []
    assert "linear1.weight" in prefixed


# ---------------------------------------------------------------------------
# versioned migration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("version", [1, None], ids=["version_one", "no_version"])
def test_batchnorm_missing_num_batches_tracked_defaults_to_zero(version):
    module = nn.BatchNorm2d(3)
    state = module.state_dict()
    del state["num_batches_tracked"]
    if version is None:
        del state._metadata[""]["version"]
    else:
        state._metadata[""]["version"] = version

    module.load_state_dict(state)

    assert module.num_batches_tracked.dtype == tp.int64
    assert module.num_batches_tracked.item() == 0


# ---------------------------------------------------------------------------
# hooks
# ---------------------------------------------------------------------------


def test_load_state_dict_pre_hook_sees_the_local_scope():
    model = nn.Linear(1, 1)
    seen = []

    def hook(module, state_dict, prefix, local_metadata, strict, missing, unexpected, errors):
        seen.append((prefix, len(state_dict), strict))

    model.register_load_state_dict_pre_hook(hook)
    model.load_state_dict(model.state_dict())

    assert seen == [("", 2, True)]


def test_load_state_dict_post_hook_receives_the_incompatible_keys():
    model = nn.Linear(1, 1)
    reported = []

    def hook(module, incompatible_keys):
        reported.append(
            (tuple(incompatible_keys.missing_keys), tuple(incompatible_keys.unexpected_keys))
        )

    model.register_load_state_dict_post_hook(hook)
    model.load_state_dict({"weight": tp.ones(1, 1)}, strict=False)

    assert reported == [(("bias",), ())]


def test_load_state_dict_child_hook_runs_for_every_module():
    base = nn.Linear(1, 1)
    model = base
    for _ in range(3):
        model = nn.Sequential(*[deepcopy(model) for _ in range(10)])

    seen = []

    def hook(module, state_dict, prefix, local_metadata, strict, missing, unexpected, errors):
        seen.append(prefix)

    model[0][0].register_load_state_dict_pre_hook(hook)
    model.load_state_dict(model.state_dict())

    assert len(seen) == 1
    assert seen[0].endswith("0.0.")


# ---------------------------------------------------------------------------
# custom save / load
# ---------------------------------------------------------------------------


class _CustomState(nn.Module):
    def __init__(self):
        super().__init__()
        self.param = nn.Parameter(tp.ones(1))
        self.sub = nn.Linear(5, 5)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        destination[prefix + "serialized"] = self.param.data + 1

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        self.param.data.copy_(state_dict[prefix + "serialized"] - 1)


def test_custom_save_and_load_overrides():
    model = nn.Sequential(_CustomState())
    with tp.no_grad():
        model[0].param[0] = 10
        model[0].sub.weight[0, 0] = 555

    state = model.state_dict()

    assert state["0.serialized"].item() == 11
    assert "0.sub.weight" in state
    assert "0.param" not in state

    restored = nn.Sequential(_CustomState())
    restored.load_state_dict(state)

    assert restored[0].param[0].item() == 10
    assert restored[0].sub.weight[0, 0].item() == 555


def test_extra_state_round_trips_through_the_checkpoint():
    class WithExtra(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(tp.ones(1))
            self.value = 0

        def get_extra_state(self):
            return {"value": self.value}

        def set_extra_state(self, state):
            self.value = state["value"]

    source = WithExtra()
    source.value = 7
    state = source.state_dict()

    assert "_extra_state" in state

    restored = WithExtra()
    restored.load_state_dict(state)

    assert restored.value == 7


def test_a_missing_extra_state_is_reported():
    class WithExtra(nn.Module):
        def get_extra_state(self):
            return {}

        def set_extra_state(self, state):
            pass

    with pytest.raises(RuntimeError, match="_extra_state"):
        WithExtra().load_state_dict({})


# ---------------------------------------------------------------------------
# assignment
# ---------------------------------------------------------------------------


def test_assign_replaces_the_parameter_object():
    module = nn.Linear(3, 5)
    state = module.state_dict(keep_vars=True)
    replacement = state["weight"]

    module.load_state_dict(state, assign=True)

    assert module.weight is replacement


def test_assign_wraps_a_plain_tensor_in_a_parameter():
    module = nn.Linear(3, 5)
    state = module.state_dict(keep_vars=False)

    module.load_state_dict(state, assign=True)

    assert isinstance(module.weight, nn.Parameter)
    assert module.weight.requires_grad


def test_assign_without_requiring_gradients_keeps_the_flag():
    class Frozen(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(tp.ones(2), requires_grad=False)

    module = Frozen()
    state = module.state_dict(keep_vars=False)

    module.load_state_dict(state, assign=True)

    assert module.weight.requires_grad is False


def test_assign_still_validates_the_shape():
    module = nn.Linear(3, 5)
    state = module.state_dict()
    state["weight"] = tp.ones(2, 2)

    with pytest.raises(RuntimeError, match="size mismatch"):
        module.load_state_dict(state, assign=True)
