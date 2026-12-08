"""Stage backward helpers for pipelined training."""

import pytest

import tensorplay as tp
from tensorplay.distributed.pipelining import _backward


# --- small predicates ------------------------------------------------------


def test_only_tensors_count_as_values():
    assert _backward._is_tensor(tp.ones(2)) is True
    assert _backward._is_tensor(3) is False
    assert _backward._is_tensor(None) is False


def test_local_tensors_and_plain_values_pass_through():
    tensor = tp.ones(2)

    assert _backward._local_tensor(tensor) is tensor
    assert _backward._local_tensor(4) == 4


def test_null_coalescing_picks_the_present_value():
    left = tp.ones(2)
    right = tp.zeros(2)

    assert _backward._null_coalesce_accumulate(None, right) is right
    assert _backward._null_coalesce_accumulate(left, None) is left
    assert _backward._null_coalesce_accumulate(None, None) is None
    assert _backward._null_coalesce_accumulate(left, right).tolist() == [1.0, 1.0]


# --- gradient accumulation -------------------------------------------------


def test_a_missing_gradient_is_installed():
    value = tp.zeros(2)

    _backward._accumulate_grad(value, tp.ones(2))

    assert value.grad.tolist() == [1.0, 1.0]


def test_an_existing_gradient_accumulates():
    value = tp.zeros(2)
    _backward._accumulate_grad(value, tp.ones(2))

    _backward._accumulate_grad(value, tp.ones(2))

    assert value.grad.tolist() == [2.0, 2.0]


def test_a_missing_gradient_or_non_tensor_target_is_ignored():
    value = tp.zeros(2)

    _backward._accumulate_grad(value, None)
    _backward._accumulate_grad(5, tp.ones(2))

    assert value.grad is None


# --- gradient node lookup --------------------------------------------------


def test_a_leaf_tensor_resolves_to_its_accumulator():
    value = tp.ones(2).requires_grad_(True)

    assert _backward._get_grad_fn_or_grad_acc(value) is not None


def test_a_non_gradient_tensor_has_no_node():
    assert _backward._get_grad_fn_or_grad_acc(tp.ones(2)) is None
    assert _backward._get_grad_fn_or_grad_acc(3) is None


def test_a_reverse_graph_records_dependents():
    value = tp.ones(2).requires_grad_(True)
    result = value * 2
    node = _backward._get_grad_fn_or_grad_acc(result)

    reverse = _backward.construct_reverse_graph([node])

    assert node is not None
    assert len(reverse) >= 1


def test_a_closure_starts_from_the_roots():
    left = object()
    right = object()

    closure, visited = _backward.reverse_closure([left, right], (), {})

    assert closure == {left, right}
    assert visited == set()


def test_a_target_stops_the_closure():
    root = object()
    middle = object()
    downstream = object()

    closure, visited = _backward.reverse_closure(
        [root], {middle}, {root: [middle], middle: [downstream]}
    )

    assert closure == {root}
    assert visited == {middle}


def test_param_groups_pair_a_weight_with_its_consumers():
    weight = object()
    intermediate = object()
    stage_input = object()

    groups = _backward.get_param_groups(
        [stage_input],
        [weight],
        {weight: [intermediate], intermediate: [stage_input]},
    )

    assert len(groups) == 1
    assert groups[0]["params"] == {weight}
    assert groups[0]["intermediates"] == {stage_input}


def test_no_group_is_formed_without_a_stage_input():
    assert _backward.get_param_groups([], [object()], {}) == []


# --- autograd over selected inputs -----------------------------------------


def test_inputs_without_gradients_yield_nones():
    output = tp.ones(2)
    plain = tp.ones(2)

    assert _backward._autograd_grad_for_inputs([output], [plain]) == (None,)


def test_gradients_are_returned_in_input_order():
    left = tp.ones(2).requires_grad_(True)
    right = tp.ones(2).requires_grad_(True)
    output = left * 2 + right * 3

    grads = _backward._autograd_grad_for_inputs(
        [output], [left, right], [tp.ones(2)]
    )

    assert grads[0].tolist() == [2.0, 2.0]
    assert grads[1].tolist() == [3.0, 3.0]


# --- hooks -----------------------------------------------------------------


def test_a_prehook_can_rewrite_its_input():
    class _Node:
        def __init__(self):
            self.hooks = []

        def register_prehook(self, callback):
            self.hooks.append(callback)

    node = _Node()
    _backward._register_prehook(node, lambda grads: ("rewritten",))

    assert node.hooks[0](("original",)) == ("rewritten",)


def test_removing_a_hook_stops_it_rewriting():
    class _Node:
        def __init__(self):
            self.hooks = []

        def register_prehook(self, callback):
            self.hooks.append(callback)

    node = _Node()
    handle = _backward._register_prehook(node, lambda grads: ("rewritten",))

    handle.remove()

    assert node.hooks[0](("original",)) == ("original",)


def test_a_node_without_hooks_gets_a_no_op_handle():
    handle = _backward._register_prehook(object(), lambda grads: grads)

    handle.remove()


def test_intermediate_gradients_are_recorded_by_index():
    gradient = tp.ones(2)
    param_group = {"intermediates": {object(), object()}, "grads": None}
    hook = _backward._record_intermediate_grads(param_group, 1)

    result = hook((gradient,))

    assert len(param_group["grads"]) == 2
    assert param_group["grads"][1][0] is gradient
    assert param_group["grads"][0] is None
    assert result[0] is gradient


# --- whole-stage backward --------------------------------------------------


def test_a_stage_backward_returns_and_clears_input_gradients():
    value = tp.tensor([1.0, 2.0], requires_grad=True)
    output = value * 2

    grads = _backward.stage_backward(output, tp.ones(2), [value])

    assert grads[0].tolist() == [2.0, 2.0]
    assert value.grad is None


def test_explicit_output_gradients_scale_the_result():
    value = tp.tensor([1.0, 2.0], requires_grad=True)
    output = value * 2

    grads = _backward.stage_backward(output, tp.full((2,), 3.0), [value])

    assert grads[0].tolist() == [6.0, 6.0]


def test_only_selected_outputs_receive_gradients():
    value = tp.tensor([1.0, 2.0], requires_grad=True)
    first = value * 2
    second = value * 3

    grads = _backward.stage_backward(
        (first, second),
        (tp.ones(2), tp.ones(2)),
        [value],
        outputs_with_grads_idxs=[1],
    )

    assert grads[0].tolist() == [3.0, 3.0]


def test_every_tuple_output_is_backwarded():
    value = tp.tensor([1.0, 2.0], requires_grad=True)
    pair = (value * 2, value * 3)

    grads = _backward.stage_backward(pair, (tp.ones(2), tp.ones(2)), [value])

    assert grads[0].tolist() == [5.0, 5.0]


def test_a_mapping_output_is_backwarded():
    value = tp.tensor([1.0, 2.0], requires_grad=True)
    outputs = {"loss": value * 2, "aux": value * 3}

    grads = _backward.stage_backward(
        outputs, {"loss": tp.ones(2), "aux": tp.ones(2)}, [value]
    )

    assert grads[0].tolist() == [5.0, 5.0]


def test_a_value_without_gradients_produces_a_none():
    value = tp.tensor([3.0])

    assert _backward.stage_backward(value, None, [value]) == (None,)
    assert value.grad is None


def test_a_non_tensor_output_produces_a_none():
    assert _backward.stage_backward(5, None, [tp.ones(2)]) == (None,)


def test_a_tensor_output_needs_a_tensor_gradient():
    value = tp.ones(2).requires_grad_(True)

    with pytest.raises(AssertionError, match="expected a tensor gradient"):
        _backward.stage_backward(value * 2, 1.0, [value])


def test_a_mapping_gradient_cannot_describe_a_tuple_output():
    with pytest.raises(AssertionError, match="does not match"):
        _backward.stage_backward(
            (tp.ones(2),), {"a": tp.ones(2)}, [tp.ones(2)]
        )


def test_a_gradient_length_mismatch_is_reported():
    with pytest.raises(AssertionError, match="lengths differ"):
        _backward.stage_backward(
            (tp.ones(2), tp.ones(2)), (tp.ones(2),), [tp.ones(2)]
        )


def test_a_gradient_mapping_must_match_the_output_mapping():
    with pytest.raises(AssertionError, match="mapping does not match"):
        _backward.stage_backward(
            {"loss": tp.ones(2)}, {"other": tp.ones(2)}, [tp.ones(2)]
        )


def test_an_implicit_gradient_is_rejected_for_a_non_scalar():
    value = tp.tensor([1.0, 2.0], requires_grad=True)

    with pytest.raises(RuntimeError, match="failed to run stage backward"):
        _backward.stage_backward(value * 2, None, [value])


def test_a_stage_input_backward_accumulates_the_input_gradient():
    value = tp.tensor([1.0, 2.0], requires_grad=True)
    output = value * 3

    grads, groups = _backward.stage_backward_input([output], None, [value], [])

    assert grads[0].tolist() == [3.0, 3.0]
    assert value.grad.tolist() == [3.0, 3.0]
    assert groups == []


def test_a_stage_input_backward_captures_deferred_weight_groups():
    weight = tp.tensor([2.0], requires_grad=True)
    value = tp.tensor([3.0], requires_grad=True)
    output = value * weight

    grads, groups = _backward.stage_backward_input(
        [output], None, [value], [weight]
    )

    assert grads[0].tolist() == [2.0]
    assert len(groups) == 1

    _backward.stage_backward_weight([weight], groups)

    assert weight.grad.tolist() == [3.0]


def test_a_stage_input_backward_without_a_tensor_output():
    plain = tp.ones(2)

    grads, groups = _backward.stage_backward_input([5], None, [plain], [])

    assert grads == (None,)
    assert groups == []
