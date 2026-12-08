"""Token routing plans and the local dispatch/combine primitives.

The plans are plain Python lists built from an expert-index tensor, so the row
order, the guards and the autograd rules can be checked without a process
group.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed._token_switch import (
    Routing,
    TokenSwitch,
    TokenSwitchNCCL,
    _as_ints,
    _find_pkg_dir,
    _import_nccl_ep,
    _prepare_nccl4py,
)


def tokens():
    return tp.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])


def weights():
    return tp.tensor(
        [[0.5, 0.5], [0.6, 0.4], [0.7, 0.3], [0.8, 0.2]], dtype=tp.float32
    )


def indices():
    return tp.tensor([[0, 1], [1, 0]], dtype=tp.int64)


def outputs(rows=4):
    return (
        tp.zeros((rows, 2)),
        tp.zeros((rows, 2)),
        tp.zeros((rows, 2), dtype=tp.int64),
    )


# --- helpers ---------------------------------------------------------------


def test_values_are_normalised_to_integer_lists():
    assert _as_ints(3) == [3]
    assert _as_ints([1, 2]) == [1, 2]
    assert _as_ints((4, 5)) == [4, 5]
    assert _as_ints(tp.tensor([6, 7])) == [6, 7]


def test_a_package_directory_is_located_only_when_present():
    assert _find_pkg_dir("tensorplay") is not None
    assert _find_pkg_dir("definitely-not-an-installed-package") is None
    assert _find_pkg_dir("missing-parent.child") is None


def test_the_optional_routing_extension_is_absent():
    with pytest.raises(ImportError, match="optional token routing extension"):
        _prepare_nccl4py()
    with pytest.raises(ImportError, match="optional token routing extension"):
        _import_nccl_ep()


# --- routing ---------------------------------------------------------------


def test_a_routing_plan_is_immutable():
    plan = Routing(handle="rows", topk_idx=3)

    with pytest.raises(Exception):
        plan.handle = "other"


def test_assignments_are_ordered_by_token_and_choice():
    switch = TokenSwitch(num_experts=2)

    plan = switch.create_routing(indices())

    assert plan.handle == [(0, 0, 0), (1, 0, 1), (1, 1, 0), (0, 1, 1)]
    assert plan.topk_idx is not None


def test_the_per_expert_counts_are_not_used():
    switch = TokenSwitch(num_experts=2)

    plan = switch.create_routing(indices(), per_expert_token_counts=[99, 99])

    assert plan.handle == [(0, 0, 0), (1, 0, 1), (1, 1, 0), (0, 1, 1)]


def test_a_routing_plan_needs_two_dimensions():
    switch = TokenSwitch(num_experts=2)

    with pytest.raises(ValueError, match="two-dimensional"):
        switch.create_routing(tp.tensor([0, 1]))


@pytest.mark.parametrize("expert", [-1, 2])
def test_expert_indices_must_be_inside_the_configured_range(expert):
    switch = TokenSwitch(num_experts=2)

    with pytest.raises(ValueError, match="outside the configured range"):
        switch.create_routing(tp.tensor([[0, expert]]))


# --- dispatch --------------------------------------------------------------


def test_dispatch_copies_one_row_per_assignment():
    switch = TokenSwitch(num_experts=2)
    plan = switch.create_routing(indices())
    target = outputs()

    result = switch.dispatch(plan, tokens(), weights(), out=target)

    assert result == target
    # Tokens 0 and 1 each appear twice, ordered by the routing plan.
    assert target[0].tolist() == [[1.0, 2.0], [1.0, 2.0], [3.0, 4.0], [3.0, 4.0]]
    flat_weights = [value for row in target[1].tolist() for value in row]
    assert flat_weights == pytest.approx([0.5, 0.5, 0.5, 0.5, 0.6, 0.4, 0.6, 0.4])
    assert target[2].tolist() == [[0, 1], [0, 1], [1, 0], [1, 0]]
    assert switch._max_recv_tokens_per_rank == 4


def test_dispatch_keeps_the_largest_plan_it_has_seen():
    switch = TokenSwitch(num_experts=2)
    switch.dispatch(
        switch.create_routing(tp.tensor([[0]])),
        tokens()[:1],
        weights()[:1],
        out=outputs(1),
    )

    switch.dispatch(
        switch.create_routing(indices()), tokens(), weights(), out=outputs()
    )

    assert switch._max_recv_tokens_per_rank == 4


def test_dispatch_rejects_a_target_that_is_too_small():
    switch = TokenSwitch(num_experts=2)
    plan = switch.create_routing(indices())

    with pytest.raises(ValueError, match="dispatch output is too small"):
        switch.dispatch(plan, tokens(), weights(), out=outputs(2))


def test_dispatch_without_an_output_needs_a_capacity():
    switch = TokenSwitch(num_experts=2)
    plan = switch.create_routing(indices())

    with pytest.raises(ValueError, match="max_recv_tokens is required"):
        switch.dispatch(plan, tokens(), weights())


def test_the_autograd_dispatch_propagates_to_the_input_tokens():
    switch = TokenSwitch(num_experts=2)
    plan = switch.create_routing(tp.tensor([[0.0, 1.0], [1.0, 0.0]]))
    source = tp.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    topk_weights = tp.tensor(
        [[0.5, 0.5], [0.6, 0.4]], dtype=tp.float32, requires_grad=True
    )

    dispatched, dispatched_weights, _ = switch.dispatch(
        plan, source, topk_weights, max_recv_tokens=4
    )

    assert dispatched.tolist() == [[1.0, 2.0], [1.0, 2.0], [3.0, 4.0], [3.0, 4.0]]
    flat_weights = [value for row in dispatched_weights.tolist() for value in row]
    assert flat_weights == pytest.approx([0.5, 0.5, 0.5, 0.5, 0.6, 0.4, 0.6, 0.4])

    (dispatched * tp.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])).sum().backward()

    assert source.grad.tolist() == [[3.0, 3.0], [7.0, 7.0]]
    # The top-k weight rows are only copied, so the custom backward returns no
    # gradient for them.
    assert topk_weights.grad is None


def test_the_autograd_dispatch_needs_a_floating_index_tensor():
    switch = TokenSwitch(num_experts=2)
    plan = switch.create_routing(indices())
    source = tp.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)

    with pytest.raises(RuntimeError, match="floating point"):
        switch.dispatch(plan, source, weights()[:2], max_recv_tokens=4)


# --- combine ---------------------------------------------------------------


def test_combine_accumulates_expert_rows_into_tokens():
    switch = TokenSwitch(num_experts=2)
    plan = switch.create_routing(indices())

    result = switch.combine(plan, tokens(), out=tp.zeros((2, 2)))

    assert result.tolist() == [[4.0, 6.0], [12.0, 14.0]]


def test_combine_adds_to_an_existing_output():
    switch = TokenSwitch(num_experts=2)
    plan = switch.create_routing(indices())
    target = tp.ones((2, 2))

    switch.combine(plan, tokens(), out=target)

    assert target.tolist() == [[5.0, 7.0], [13.0, 15.0]]


def test_combine_rejects_an_input_that_is_too_small():
    switch = TokenSwitch(num_experts=2)
    plan = switch.create_routing(indices())

    with pytest.raises(ValueError, match="combine input is too small"):
        switch.combine(plan, tp.zeros((2, 2)), out=tp.zeros((2, 2)))


def test_the_autograd_combine_propagates_to_the_expert_rows():
    switch = TokenSwitch(num_experts=2)
    plan = switch.create_routing(indices())
    expert_tokens = tp.tensor(
        [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]], requires_grad=True
    )

    combined = switch.combine(plan, expert_tokens)

    assert combined.tolist() == [[3.0, 3.0], [7.0, 7.0]]

    combined.sum().backward()

    assert expert_tokens.grad.tolist() == [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]


# --- protocol variant ------------------------------------------------------


def test_the_protocol_variant_keeps_its_capacity():
    switch = TokenSwitchNCCL(
        process_group=None,
        num_experts=3,
        max_dispatch_tokens_per_rank=10,
        max_recv_tokens_per_rank=20,
        max_token_bytes=30,
    )

    assert switch.process_group is None
    assert switch.num_experts == 3
    assert switch._max_recv_tokens_per_rank == 20
