"""Activation-checkpoint selection heuristics."""

import pytest

from tensorplay.distributed._tools.ilp_utils import Graph
from tensorplay.distributed._tools.sac_estimator import SACStats
from tensorplay.distributed._tools.sac_ilp import (
    SACDecision,
    get_optimal_checkpointing_policy_per_module,
    sac_milp,
)


def node(fqn, **fields):
    value = {"fqn": fqn, "is_leaf": False}
    value.update(fields)
    return value


def build(*nodes):
    graph = Graph(len(nodes))
    for item in nodes:
        graph.add_node(item)
    return graph


def stats(**overrides):
    values = {
        "func_names": ["a", "b", "c", "d"],
        "runtimes": [1.0, 2.0, 3.0, 0.0],
        "memory": [10, 10, 10, 10],
        "view_like_ops": [0],
        "rand_ops": [1],
        "saved_autograd_ops": [2],
        "inplace_ops": [],
        "force_store_random": False,
    }
    values.update(overrides)
    return SACStats(**values)


# --- region selection ------------------------------------------------------

def test_a_negative_budget_is_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        sac_milp(Graph(0), -1)


def test_regions_are_selected_best_score_first():
    graph = build(
        node("leaf", param_per_module=10, is_leaf=True, sac_memory=100),
        node("a", param_per_module=10, sac_memory=6, sac_runtime=3.0),
        node("b", param_per_module=10, sac_memory=6, sac_runtime=1.0),
    )

    selected, recompute, peak = sac_milp(graph, 30)

    assert list(selected) == ["b", "a"]
    assert recompute == 4.0
    assert peak == 18


def test_the_parameter_baseline_is_split_across_ranks():
    graph = build(
        node("a", param_per_module=10, sac_memory=6, sac_runtime=1.0),
        node("b", param_per_module=10, sac_memory=6, sac_runtime=1.0),
    )

    _, _, peak = sac_milp(graph, 0, world_size=2)

    assert peak == 10


def test_the_budget_rejects_regions_that_do_not_fit():
    graph = build(
        node("a", param_per_module=10, sac_memory=6, sac_runtime=1.0),
        node("b", param_per_module=10, sac_memory=6, sac_runtime=1.0),
    )

    selected, recompute, peak = sac_milp(graph, 0)

    assert selected == {}
    assert recompute == 0.0
    assert peak == 20


def test_a_zero_memory_budget_can_still_select_free_regions():
    graph = build(node("a", sac_memory=0, sac_runtime=1.0))

    selected, recompute, _ = sac_milp(graph, 0)

    assert selected == {"a": 1.0}
    assert recompute == 1.0


def test_leaf_nodes_are_never_selected():
    graph = build(node("leaf", is_leaf=True, sac_memory=1))

    assert sac_milp(graph, 10)[0] == {}


def test_allowed_units_restrict_the_candidates():
    graph = build(
        node("a", sac_memory=1, sac_runtime=1.0),
        node("b", sac_memory=1, sac_runtime=1.0),
    )

    selected, _, _ = sac_milp(graph, 10, ac_units=["a"])

    assert selected == {"a": 1.0}


def test_excluded_units_remove_their_descendants_but_not_themselves():
    graph = build(
        node("fsdp", sac_memory=1, sac_runtime=1.0),
        node("fsdp.child", sac_memory=1, sac_runtime=2.0),
        node("other", sac_memory=1, sac_runtime=1.0),
    )

    selected, _, _ = sac_milp(graph, 10, fsdp_units=["fsdp"])

    assert selected == {"fsdp": 1.0, "other": 1.0}


def test_overlapping_regions_are_not_selected_twice():
    graph = build(
        node("a.b", sac_memory=1, sac_runtime=1.0),
        node("a", sac_memory=1, sac_runtime=2.0),
    )

    selected, _, _ = sac_milp(graph, 10)

    assert selected == {"a.b": 1.0}


def test_runtime_defaults_to_the_forward_runtime():
    graph = build(node("a", sac_memory=4, fw_runtime_per_module=2.0))

    selected, recompute, _ = sac_milp(graph, 10)

    assert selected == {"a": 1.0}
    # Recomputation is charged from the explicit checkpoint runtime only.
    assert recompute == 0.0


def test_regions_without_runtime_are_sorted_first():
    graph = build(
        node("a", sac_memory=1, sac_runtime=5.0, fw_runtime_per_module=5.0),
        node("b", sac_memory=1),
    )

    selected, _, _ = sac_milp(graph, 10)

    assert list(selected) == ["b", "a"]


def test_the_baseline_runtime_sums_every_forward():
    graph = build(
        node("a", fw_runtime_per_module=1.5),
        node("b", fw_runtime_per_module=2.5),
    )

    _, recompute, _ = sac_milp(graph, 0)

    assert recompute == 0.0


# --- checkpoint policy -----------------------------------------------------

def test_the_decision_values_are_stable():
    assert int(SACDecision.RECOMPUTE) == 0
    assert int(SACDecision.SAVE) == 1


def test_an_invalid_policy_budget_is_rejected():
    for budget in (-0.1, 1.1):
        with pytest.raises(ValueError, match="between 0 and 1"):
            get_optimal_checkpointing_policy_per_module(stats(), budget)


def test_saved_and_view_operations_start_enabled():
    policy = get_optimal_checkpointing_policy_per_module(stats(), 0)

    assert policy == [1, 0, 1, 0]


def test_random_operations_are_not_saved_by_default():
    policy = get_optimal_checkpointing_policy_per_module(stats(), 1.0)

    assert policy[1] == 0
    assert policy[3] == 1


def test_random_operations_may_be_saved_when_forced():
    policy = get_optimal_checkpointing_policy_per_module(
        stats(force_store_random=True), 1.0
    )

    assert policy == [1, 1, 1, 1]


def test_the_budget_limits_new_saves():
    limited = get_optimal_checkpointing_policy_per_module(stats(), 0.5)

    assert limited == [1, 0, 1, 0]


def test_view_operations_are_always_enabled():
    policy = get_optimal_checkpointing_policy_per_module(
        stats(view_like_ops=[3]), 0
    )

    assert policy[3] == 1


def test_a_completely_frozen_policy_keeps_the_budget():
    policy = get_optimal_checkpointing_policy_per_module(
        stats(
            func_names=["a"],
            runtimes=[1.0],
            memory=[10],
            view_like_ops=[],
            rand_ops=[],
            saved_autograd_ops=[],
        ),
        1.0,
    )

    assert policy == [1]
