"""Name-keyed optimizer state dictionaries.

The optimizer wraps an ordinary optimizer and re-keys its state by parameter
fully qualified name, which makes checkpoints independent of parameter order.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed.optim.named_optimizer import (
    _gen_param_group_key,
    _NamedOptimizer,
)


def model():
    return tp.nn.Linear(3, 2)


def named(module):
    return dict(module.named_parameters())


def build(module, lr=0.1):
    return _NamedOptimizer(
        named(module), tp.optim.SGD, lr=lr, momentum=0.9
    )


# --- parameter group keys --------------------------------------------------

def test_a_group_key_sorts_and_joins_parameter_names():
    assert _gen_param_group_key(["b", "a"]) == "a/b"
    assert _gen_param_group_key(["x"]) == "x"


# --- initialization --------------------------------------------------------

def test_the_wrapped_optimizer_receives_every_parameter():
    module = model()
    optimizer = build(module)

    assert len(optimizer.param_groups) == 1
    assert len(optimizer.param_groups[0]["params"]) == len(list(module.parameters()))
    assert sorted(optimizer.ordered_param_keys) == sorted(named(module))


def test_explicit_param_groups_are_rejected_when_missing_a_parameter():
    module = model()
    first = next(iter(module.parameters()))
    groups = [{"params": [first]}]

    with pytest.warns(UserWarning, match="param_groups"):
        _NamedOptimizer(named(module), tp.optim.SGD, groups, lr=0.1)


def test_an_unknown_parameter_in_a_group_is_rejected():
    module = model()
    stranger = tp.zeros((2, 3), requires_grad=True)

    with pytest.raises(ValueError, match="missing"):
        _NamedOptimizer(
            named(module),
            tp.optim.SGD,
            [{"params": [stranger]}],
            lr=0.1,
        )


def test_param_groups_must_be_mappings_with_params():
    module = model()

    with pytest.raises(AssertionError, match="must be a dict"):
        _NamedOptimizer(named(module), tp.optim.SGD, ["oops"], lr=0.1)

    with pytest.raises(AssertionError, match="must contain key params"):
        _NamedOptimizer(named(module), tp.optim.SGD, [{"lr": 1.0}], lr=0.1)


def test_a_single_tensor_is_wrapped_in_a_list():
    module = model()
    parameter = next(iter(module.parameters()))
    group = {"params": parameter}

    optimizer = _NamedOptimizer(
        named(module), tp.optim.SGD, [group], lr=0.1
    )

    assert isinstance(optimizer.param_groups[0]["params"], list)


def test_a_non_tensor_parameter_is_rejected():
    module = model()

    with pytest.raises(TypeError, match="can only optimize Tensors"):
        _NamedOptimizer(
            named(module), tp.optim.SGD, [{"params": [3]}], lr=0.1
        )


def test_explicit_groups_order_the_keys_by_group():
    module = model()
    parameters = list(module.parameters())
    names = list(named(module))
    groups = [{"params": [parameters[1], parameters[0]]}]

    with pytest.warns(UserWarning):
        optimizer = _NamedOptimizer(
            named(module), tp.optim.SGD, groups, lr=0.1
        )

    assert optimizer.ordered_param_keys == [names[1], names[0]]


# --- state dictionaries ----------------------------------------------------

def test_the_state_dict_is_keyed_by_parameter_name():
    module = model()
    optimizer = build(module)
    for parameter in module.parameters():
        parameter.grad = tp.ones_like(parameter)
    optimizer.step()

    state_dict = optimizer.state_dict()

    assert set(state_dict["param_groups"][0]["params"]) == set(named(module))
    assert all(key.startswith(("weight", "bias")) for key in state_dict["state"])


def test_round_tripping_preserves_optimizer_state():
    module = model()
    optimizer = build(module)
    loss = module(tp.ones((1, 3))).sum()
    loss.backward()
    optimizer.step()

    saved = optimizer.state_dict()

    fresh_module = model()
    fresh_module.load_state_dict(module.state_dict())
    restored = build(fresh_module)
    restored.init_state()
    restored.load_state_dict(saved)

    after = restored.state_dict()
    for name, value in after["state"].items():
        for field, tensor in value.items():
            if isinstance(tensor, tp.Tensor):
                assert tp.allclose(tensor, saved["state"][name][field])


def test_loading_into_an_uninitialized_optimizer_is_rejected():
    module = model()
    optimizer = build(module)

    with pytest.raises(ValueError, match="initialize"):
        optimizer.load_state_dict(
            {"state": {}, "param_groups": []}
        )


def test_loading_a_missing_state_key_is_rejected():
    module = model()
    optimizer = build(module)
    for parameter in module.parameters():
        parameter.grad = tp.zeros_like(parameter)
    optimizer.step()

    saved = optimizer.state_dict()
    key = next(iter(saved["state"]))
    saved["state"][key] = {"mystery": tp.zeros(())}

    fresh = build(model())
    fresh.init_state()
    with pytest.raises(ValueError, match="Expects state"):
        fresh.load_state_dict(saved)


def test_loading_a_wrong_state_size_is_rejected():
    module = model()
    optimizer = build(module)
    for parameter in module.parameters():
        parameter.grad = tp.zeros_like(parameter)
    optimizer.step()

    saved = optimizer.state_dict()
    key = next(iter(saved["state"]))
    saved["state"][key] = {
        "momentum_buffer": tp.zeros(()),
        "extra": tp.zeros(()),
    }

    fresh = build(model())
    fresh.init_state()
    with pytest.raises(ValueError, match="equal length"):
        fresh.load_state_dict(saved)


def test_a_truncated_group_is_skipped_because_its_key_differs():
    module = model()
    optimizer = build(module)
    for parameter in module.parameters():
        parameter.grad = tp.zeros_like(parameter)
    optimizer.step()

    saved = optimizer.state_dict()
    saved["param_groups"][0]["params"] = saved["param_groups"][0]["params"][:1]

    fresh = build(model())
    fresh.init_state()
    # A group key is the sorted parameter list, so a truncated group no
    # longer matches and is silently skipped.
    fresh.load_state_dict(saved)

    assert fresh.param_groups[0]["lr"] == 0.1
    assert fresh.ordered_param_keys == list(named(model()))


def test_loading_an_unknown_group_key_is_skipped():
    module = model()
    optimizer = build(module)
    for parameter in module.parameters():
        parameter.grad = tp.zeros_like(parameter)
    optimizer.step()

    saved = optimizer.state_dict()
    saved["param_groups"].append({"params": ["absent"], "lr": 9.0})

    fresh = build(model())
    fresh.init_state()
    fresh.load_state_dict(saved)

    assert fresh.param_groups[0]["lr"] == 0.1


def test_a_group_with_an_extra_field_is_rejected():
    module = model()
    optimizer = build(module)
    for parameter in module.parameters():
        parameter.grad = tp.zeros_like(parameter)
    optimizer.step()

    saved = optimizer.state_dict()
    saved["param_groups"][0]["params"] = list(reversed(saved["param_groups"][0]["params"]))
    saved["param_groups"][0]["extra"] = 1

    fresh = build(model())
    fresh.init_state()
    with pytest.raises(ValueError, match="param_group size"):
        fresh.load_state_dict(saved)


# --- stepping and groups ---------------------------------------------------

def test_a_step_delegates_to_the_wrapped_optimizer():
    module = model()
    optimizer = build(module)
    before = [parameter.clone() for parameter in module.parameters()]
    for parameter in module.parameters():
        parameter.grad = tp.ones_like(parameter)

    optimizer.step()

    assert all(
        not tp.allclose(parameter, old)
        for parameter, old in zip(module.parameters(), before)
    )


def test_state_exposes_the_wrapped_optimizer_state():
    module = model()
    optimizer = build(module)

    assert optimizer.state is optimizer._optimizer.state


def test_adding_a_parameter_group_extends_the_key_order():
    module = model()
    optimizer = build(module)
    extra = tp.zeros((2, 3), requires_grad=True)
    optimizer.named_parameters["extra"] = extra

    optimizer.add_param_group({"params": [extra], "lr": 0.5})

    assert "extra" in optimizer.ordered_param_keys
    assert optimizer.param_groups[-1]["lr"] == 0.5


def test_adding_a_group_with_a_stranger_is_rejected():
    module = model()
    optimizer = build(module)

    with pytest.raises(ValueError, match="not in the module"):
        optimizer.add_param_group({"params": [tp.zeros(2, requires_grad=True)]})


def test_adding_a_non_mapping_group_is_rejected():
    optimizer = build(model())

    with pytest.raises(AssertionError, match="must be a dict"):
        optimizer.add_param_group(["nope"])


def test_initializing_state_runs_a_dummy_step():
    module = model()
    optimizer = build(module)

    optimizer.init_state()

    assert optimizer.state
