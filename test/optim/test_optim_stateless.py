"""Checks for temporarily swapping parameters and packed optimizer state.

The context manager installs replacement parameters together with a
``state_dict``-shaped optimizer state, and it must put the live optimizer back
exactly as it was, even when the body raises.
"""

from copy import deepcopy

import pytest

import tensorplay as tp
from tensorplay import nn
from tensorplay.optim._stateless import swap_in_optimizer_params_and_state


class ChainedLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(2, 2)
        self.l2 = nn.Linear(2, 1)

    def forward(self, x):
        return self.l2(self.l1(x))


class _Boom(Exception):
    pass


def randn_like(param):
    fresh = tp.randn(param.shape, dtype=param.dtype)
    fresh.requires_grad_(param.requires_grad)
    return fresh


def init_optimizer(freeze_l1=False):
    module = ChainedLinear()
    if freeze_l1:
        for param in module.l1.parameters():
            param.requires_grad_(False)
        optimizer = tp.optim.AdamW(module.parameters(), lr=0.01)
    else:
        optimizer = tp.optim.AdamW(
            [
                {
                    "params": list(module.l1.parameters()),
                    "lr": 0.1,
                    "weight_decay": 0.01,
                },
                {
                    "params": list(module.l2.parameters()),
                    "lr": 0.01,
                    "weight_decay": 0.0,
                },
            ]
        )
    loss = module(tp.randn(4, 2)).sum()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return module, optimizer


def make_reparam_inputs():
    module, optimizer = init_optimizer()
    parameters = {name: randn_like(param) for name, param in module.named_parameters()}
    swapin = deepcopy(optimizer.state_dict())
    for per_param in swapin["state"].values():
        for key, value in per_param.items():
            if isinstance(value, tp.Tensor):
                per_param[key] = value + 0.1
    return module, optimizer, parameters, swapin


def assert_restored(optimizer, state_before, state_dict_before, params_before):
    assert optimizer.state is state_before
    restored = optimizer.state_dict()
    assert restored["param_groups"] == state_dict_before["param_groups"]
    assert set(restored["state"]) == set(state_dict_before["state"])
    for group, params in zip(optimizer.param_groups, params_before):
        assert group["params"] is params


# ---------------------------------------------------------------------------
# validation of the swap-in payload
# ---------------------------------------------------------------------------


def test_swap_in_rejects_uninitialized_optimizer_state():
    module = ChainedLinear()
    optimizer = tp.optim.AdamW(module.parameters(), lr=0.1)
    parameters = {name: randn_like(p) for name, p in module.named_parameters()}
    with pytest.raises(RuntimeError, match="requires initialized optimizer state"):
        with swap_in_optimizer_params_and_state(
            optimizer, parameters, optimizer.state_dict()
        ):
            pass


def test_swap_in_rejects_named_keyed_param_groups():
    _, optimizer, parameters, swapin = make_reparam_inputs()
    broken = deepcopy(swapin)
    broken["state"] = {"l1.weight": {}}
    broken["param_groups"][0]["params"] = ["l1.weight", "l1.bias"]
    with pytest.raises(RuntimeError, match="keyed by packed parameter ids"):
        with swap_in_optimizer_params_and_state(optimizer, parameters, broken):
            pass


def test_swap_in_rejects_non_mapping_state():
    _, optimizer, parameters, _ = make_reparam_inputs()
    with pytest.raises(RuntimeError, match=r"swapin_optim_state\['state'\] to be a dict"):
        with swap_in_optimizer_params_and_state(
            optimizer, parameters, {"state": [], "param_groups": []}
        ):
            pass


def test_swap_in_rejects_non_list_param_groups():
    _, optimizer, parameters, _ = make_reparam_inputs()
    with pytest.raises(
        RuntimeError, match=r"swapin_optim_state\['param_groups'\] to be a list"
    ):
        with swap_in_optimizer_params_and_state(
            optimizer, parameters, {"state": {}, "param_groups": {}}
        ):
            pass


def test_swap_in_rejects_group_count_and_size_mismatch():
    _, optimizer, parameters, swapin = make_reparam_inputs()

    fewer_groups = deepcopy(swapin)
    fewer_groups["param_groups"].pop()
    with pytest.raises(RuntimeError, match="different number of parameter groups"):
        with swap_in_optimizer_params_and_state(optimizer, parameters, fewer_groups):
            pass

    smaller_group = deepcopy(swapin)
    smaller_group["param_groups"][0]["params"].pop()
    with pytest.raises(RuntimeError, match="param group 0 has a different number of params"):
        with swap_in_optimizer_params_and_state(optimizer, parameters, smaller_group):
            pass


def test_swap_in_rejects_non_dict_per_parameter_state():
    _, optimizer, parameters, swapin = make_reparam_inputs()
    broken = deepcopy(swapin)
    first_id = broken["param_groups"][0]["params"][0]
    broken["state"][first_id] = tp.tensor(1.0)
    with pytest.raises(RuntimeError, match="state entries to be dictionaries"):
        with swap_in_optimizer_params_and_state(optimizer, parameters, broken):
            pass


def test_swap_in_rejects_unknown_state_keys():
    _, optimizer, parameters, swapin = make_reparam_inputs()
    broken = deepcopy(swapin)
    broken["state"]["global_step"] = 42
    with pytest.raises(RuntimeError, match=r"got extra keys \['global_step'\]"):
        with swap_in_optimizer_params_and_state(optimizer, parameters, broken):
            pass


def test_swap_in_requires_group_keys_to_match_the_live_optimizer():
    _, optimizer, parameters, swapin = make_reparam_inputs()

    extra = deepcopy(swapin)
    extra["param_groups"][0]["bogus"] = 1
    with pytest.raises(RuntimeError, match=r"Keys only in swap-in: \['bogus'\]"):
        with swap_in_optimizer_params_and_state(optimizer, parameters, extra):
            pass

    missing = deepcopy(swapin)
    del missing["param_groups"][0]["betas"]
    with pytest.raises(RuntimeError, match=r"Keys only in live: \['betas'\]"):
        with swap_in_optimizer_params_and_state(optimizer, parameters, missing):
            pass


def test_swap_in_rejects_too_few_parameters():
    _, optimizer, parameters, swapin = make_reparam_inputs()
    short = dict(list(parameters.items())[:-1])
    with pytest.raises(RuntimeError, match="match optimizer.param_groups ordering"):
        with swap_in_optimizer_params_and_state(optimizer, short, swapin):
            pass


def test_swap_in_rejects_tensor_keyed_state():
    _, optimizer, parameters, swapin = make_reparam_inputs()
    broken = deepcopy(swapin)
    broken["state"][tp.tensor(0)] = {}
    with pytest.raises(RuntimeError, match="state keyed by packed parameter ids"):
        with swap_in_optimizer_params_and_state(optimizer, parameters, broken):
            pass


# ---------------------------------------------------------------------------
# installed view and restoration
# ---------------------------------------------------------------------------


def test_swap_in_installs_parameters_and_state():
    _, optimizer, parameters, swapin = make_reparam_inputs()
    first_id = swapin["param_groups"][0]["params"][0]
    expected_exp_avg = swapin["state"][first_id]["exp_avg"].detach().tolist()

    with swap_in_optimizer_params_and_state(optimizer, parameters, swapin):
        installed = optimizer.param_groups[0]["params"][0]
        assert installed is list(parameters.values())[0]
        assert optimizer.state[installed]["exp_avg"].detach().tolist() == expected_exp_avg
        assert optimizer.param_groups[0]["lr"] == 0.1
        assert optimizer.param_groups[1]["lr"] == 0.01
        assert optimizer.state is not None


def test_swap_in_restores_after_exception():
    _, optimizer, parameters, swapin = make_reparam_inputs()
    state_before = optimizer.state
    state_dict_before = deepcopy(optimizer.state_dict())
    params_before = [group["params"] for group in optimizer.param_groups]

    with pytest.raises(_Boom):
        with swap_in_optimizer_params_and_state(optimizer, parameters, swapin):
            assert optimizer.state is not state_before
            assert optimizer.param_groups[0]["params"] is not params_before[0]
            first = optimizer.param_groups[0]["params"][0]
            optimizer.state[first]["step"] = tp.tensor(123.0)
            optimizer.state[first]["exp_avg"].add_(1.0)
            optimizer.param_groups[0]["lr"] = 5.0
            raise _Boom()

    assert_restored(optimizer, state_before, state_dict_before, params_before)
    assert optimizer.param_groups[0]["lr"] != 5.0


def test_swap_in_mutations_stay_scoped():
    _, optimizer, parameters, swapin = make_reparam_inputs()
    state_before = optimizer.state
    state_dict_before = deepcopy(optimizer.state_dict())
    params_before = [group["params"] for group in optimizer.param_groups]

    first_id = swapin["param_groups"][0]["params"][0]
    exp_avg_before = swapin["state"][first_id]["exp_avg"].detach().clone()
    step_before = swapin["state"][first_id]["step"]

    with swap_in_optimizer_params_and_state(optimizer, parameters, swapin):
        first = optimizer.param_groups[0]["params"][0]
        # Tensor slots are shared, so in-place math is visible afterwards.
        optimizer.state[first]["exp_avg"].add_(1.0)
        # Structural changes live in the shallow per-parameter copy.
        optimizer.state[first]["step"] = tp.tensor(123.0)
        optimizer.param_groups[0]["lr"] = 5.0

    assert_restored(optimizer, state_before, state_dict_before, params_before)
    assert tp.allclose(
        swapin["state"][first_id]["exp_avg"].detach(), exp_avg_before + 1.0
    )
    assert swapin["state"][first_id]["step"] is step_before


def test_swap_in_handles_missing_param_state_for_frozen_parameters():
    module, optimizer = init_optimizer(freeze_l1=True)
    swapin = deepcopy(optimizer.state_dict())
    all_ids = swapin["param_groups"][0]["params"]
    assert len(all_ids) == 4
    assert len(swapin["state"]) == 2
    frozen_id = all_ids[0]
    assert frozen_id not in swapin["state"]

    parameters = {name: randn_like(p) for name, p in module.named_parameters()}
    with swap_in_optimizer_params_and_state(optimizer, parameters, swapin):
        frozen = optimizer.param_groups[0]["params"][0]
        assert frozen.requires_grad is False
        optimizer.state[frozen]["step"] = tp.tensor(7.0)

    assert frozen_id not in swapin["state"]


def test_swap_in_round_trips_param_names():
    module = ChainedLinear()
    optimizer = tp.optim.AdamW(module.named_parameters(), lr=0.01)
    loss = module(tp.randn(4, 2)).sum()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    names_before = [group.get("param_names") for group in optimizer.param_groups]

    parameters = {name: randn_like(p) for name, p in module.named_parameters()}
    swapin = deepcopy(optimizer.state_dict())

    with swap_in_optimizer_params_and_state(optimizer, parameters, swapin):
        assert [group.get("param_names") for group in optimizer.param_groups] == names_before

    assert [group.get("param_names") for group in optimizer.param_groups] == names_before


def test_swap_in_reads_the_swapin_state_not_the_live_one():
    module = ChainedLinear()
    optimizer = tp.optim.SGD(module.parameters(), lr=0.1, momentum=0.9)
    module(tp.randn(4, 2)).sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    parameters = {name: randn_like(p) for name, p in module.named_parameters()}
    swapin = deepcopy(optimizer.state_dict())
    first_id = swapin["param_groups"][0]["params"][0]
    swapin["state"][first_id]["momentum_buffer"].fill_(0.5)

    with swap_in_optimizer_params_and_state(optimizer, parameters, swapin):
        first = optimizer.param_groups[0]["params"][0]
        assert tp.allclose(optimizer.state[first]["momentum_buffer"], tp.full_like(first, 0.5))
        first.grad = tp.ones_like(first)
        optimizer.step()

    # The live state was not touched by the swapped-in step.
    live_first = optimizer.param_groups[0]["params"][0]
    assert not tp.allclose(optimizer.state[live_first]["momentum_buffer"], tp.full_like(live_first, 0.5))
