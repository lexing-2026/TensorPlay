"""State-dict helpers that bridge modules/optimizers and checkpoint files.

The helpers work on plain modules and optimizers, so the conversions run in a
single process and need no distributed state.
"""

import pytest

import tensorplay as tp
from tensorplay import nn
from tensorplay.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    get_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
    set_state_dict,
)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Linear(3, 2)

    def forward(self, value):
        return self.block(value)


def fresh_model():
    tp.manual_seed(0)
    return Tiny()


def trained(model, lr=0.5, momentum=0.9):
    optimizer = tp.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    model(tp.ones(3)).sum().backward()
    optimizer.step()
    return optimizer


def test_state_dict_options_defaults():
    options = StateDictOptions()

    assert options.full_state_dict is False
    assert options.cpu_offload is False
    assert options.ignore_frozen_params is False
    assert options.keep_submodule_prefixes is True
    assert options.strict is True
    assert options.broadcast_from_rank0 is False
    assert options.flatten_optimizer_state_dict is False


def test_model_state_dict_uses_dotted_names():
    model = fresh_model()

    state = get_model_state_dict(model)

    assert set(state) == {"block.weight", "block.bias"}
    assert state["block.weight"].shape == (2, 3)
    assert state["block.bias"].shape == (2,)


def test_model_state_dict_values_match_the_module():
    model = fresh_model()

    state = get_model_state_dict(model)

    assert bool(tp.equal(state["block.weight"], model.block.weight))
    assert bool(tp.equal(state["block.bias"], model.block.bias))


def test_full_state_dict_returns_independent_copies():
    model = fresh_model()

    state = get_model_state_dict(
        model, options=StateDictOptions(full_state_dict=True)
    )
    original = model.block.weight.flatten()[0].item()
    state["block.weight"] += 5

    assert model.block.weight.flatten()[0].item() == original


def test_model_state_dict_can_target_submodules():
    model = fresh_model()
    other = nn.Linear(3, 2)
    model.other = other

    state = get_model_state_dict(model, submodules={other})

    assert set(state) == {"other.weight", "other.bias"}


def test_frozen_parameters_can_be_skipped():
    model = fresh_model()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.block.bias.requires_grad_(True)

    state = get_model_state_dict(
        model, options=StateDictOptions(ignore_frozen_params=True)
    )

    assert set(state) == {"block.bias"}


def test_set_model_state_dict_restores_values():
    model = fresh_model()
    state = {
        "block.weight": tp.full((2, 3), 2.0),
        "block.bias": tp.full((2,), -1.0),
    }

    result = set_model_state_dict(model, state)

    assert model.block.weight.tolist() == [[2.0, 2.0, 2.0]] * 2
    assert model.block.bias.tolist() == [-1.0, -1.0]
    assert result.missing_keys == []
    assert result.unexpected_keys == []


def test_set_model_state_dict_rejects_missing_keys_by_default():
    model = fresh_model()

    with pytest.raises(RuntimeError, match="Missing key"):
        set_model_state_dict(model, {"block.weight": tp.ones(2, 3)})


def test_strict_mode_can_be_disabled():
    model = fresh_model()

    result = set_model_state_dict(
        model, {}, options=StateDictOptions(strict=False)
    )

    assert result.missing_keys == []


def test_optimizer_state_dict_layout():
    model = fresh_model()
    optimizer = trained(model)

    state = get_optimizer_state_dict(model, optimizer)

    assert set(state) == {"state", "param_groups"}
    assert state["param_groups"][0]["params"] == ["block.weight", "block.bias"]
    assert state["param_groups"][0]["lr"] == 0.5
    assert set(state["state"]) == {"block.weight", "block.bias"}
    assert "momentum_buffer" in state["state"]["block.weight"]


def test_a_fresh_optimizer_has_an_empty_state():
    model = fresh_model()
    optimizer = tp.optim.SGD(model.parameters(), lr=0.1)

    state = get_optimizer_state_dict(model, optimizer)

    assert state["state"] == {}
    assert state["param_groups"][0]["lr"] == 0.1


def test_optimizer_state_round_trips():
    model = fresh_model()
    source = trained(model)
    state = get_optimizer_state_dict(model, source)

    target = fresh_model()
    target_optimizer = tp.optim.SGD(
        target.parameters(), lr=0.5, momentum=0.9
    )
    set_optimizer_state_dict(target, target_optimizer, state)

    restored = get_optimizer_state_dict(target, target_optimizer)

    for name, entry in state["state"].items():
        assert bool(
            tp.equal(entry["momentum_buffer"], restored["state"][name]["momentum_buffer"])
        )
    assert restored["param_groups"][0]["lr"] == 0.5
    assert restored["param_groups"][0]["params"] == ["block.weight", "block.bias"]


def test_get_state_dict_returns_both_halves():
    model = fresh_model()
    optimizer = trained(model)

    model_state, optim_state = get_state_dict(model, optimizer)

    assert set(model_state) == {"block.weight", "block.bias"}
    assert set(optim_state) == {"state", "param_groups"}


def test_set_state_dict_applies_both_halves():
    model = fresh_model()
    optimizer = trained(model)
    model_state = get_model_state_dict(model)
    optim_state = get_optimizer_state_dict(model, optimizer)

    target = fresh_model()
    target_optimizer = tp.optim.SGD(
        target.parameters(), lr=0.5, momentum=0.9
    )
    set_state_dict(
        target,
        target_optimizer,
        model_state_dict=model_state,
        optim_state_dict=optim_state,
    )

    assert bool(tp.equal(target.block.weight, model.block.weight))
    assert target_optimizer.param_groups[0]["lr"] == 0.5


def test_set_state_dict_checks_the_model_keys():
    model = fresh_model()
    optimizer = tp.optim.SGD(model.parameters(), lr=0.1)
    model_state = get_model_state_dict(model)
    model_state["ghost"] = tp.ones(1)
    optim_state = get_optimizer_state_dict(model, optimizer)

    with pytest.raises(RuntimeError, match="missing model keys"):
        set_state_dict(
            fresh_model(),
            tp.optim.SGD(fresh_model().parameters(), lr=0.1),
            model_state_dict=model_state,
            optim_state_dict=optim_state,
        )
