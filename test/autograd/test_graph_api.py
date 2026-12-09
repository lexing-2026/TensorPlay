"""Public graph API: node introspection, removable node hooks and multi-grad
hooks.

``autograd.graph`` exposes the running pass (``_current_graph_task_id``), the
question whether a node takes part in it (``_will_engine_execute_node``), node
hooks that hand back removable handles, and one hook over several tensors that
fires when all their gradients exist or as soon as the first does.
"""
import pytest

import tensorplay as tp
import tensorplay._C._autograd as native
from tensorplay.autograd import Function
from tensorplay.autograd.graph import (
    Node,
    increment_version,
    register_multi_grad_hook,
)

DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


class Double(Function):
    @staticmethod
    def forward(ctx, x):
        return x * 2

    @staticmethod
    def backward(ctx, grad):
        return grad * 2


class TwoOut(Function):
    @staticmethod
    def forward(ctx, x):
        return x * 2, x * 3

    @staticmethod
    def backward(ctx, grad_a, grad_b):
        return grad_a * 2 + grad_b * 3


# -- node introspection -----------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_every_grad_fn_is_a_graph_node(device):
    x = tp.randn(3, device=device, requires_grad=True)
    outputs = [x * 2, x.exp(), tp.cat([x, x], 0), Double.apply(x)]
    for out in outputs:
        assert isinstance(out.grad_fn, Node)
        assert isinstance(out.grad_fn.name(), str)
        assert out.grad_fn.name()


def test_the_graph_node_class_is_the_native_node():
    assert Node is tp._C.Node


def test_current_graph_task_id_outside_a_pass():
    assert native._current_graph_task_id() == -1


def test_current_graph_task_id_is_shared_by_every_node_of_one_pass():
    x = tp.randn(2, requires_grad=True)
    left = (x * 2).sum()
    right = (x * 3).sum()
    ids = []
    left.grad_fn.add_post_hook(
        lambda inputs, grads: (ids.append(native._current_graph_task_id()), inputs)[1])
    right.grad_fn.add_post_hook(
        lambda inputs, grads: (ids.append(native._current_graph_task_id()), inputs)[1])
    (left + right).backward()
    assert len(ids) == 2
    assert ids[0] == ids[1]
    assert ids[0] > 0


def test_current_graph_task_id_changes_between_passes():
    x = tp.randn(2, requires_grad=True)
    mid = x * 2
    ids = []
    mid.grad_fn.add_post_hook(
        lambda inputs, grads: (ids.append(native._current_graph_task_id()), inputs)[1])
    mid.sum().backward(retain_graph=True)
    mid.sum().backward(retain_graph=True)
    assert len(ids) == 2
    assert ids[0] != ids[1]


def test_will_engine_execute_is_true_for_the_running_node():
    x = tp.ones(2, requires_grad=True)
    mid = x * 2
    node = mid.grad_fn
    seen = []
    node.add_post_hook(
        lambda inputs, grads: (seen.append(native._will_engine_execute_node(node)),
                               inputs)[1])
    mid.sum().backward()
    assert seen == [True]


def test_will_engine_execute_is_false_for_a_node_outside_the_pass():
    x = tp.ones(2, requires_grad=True)
    used = (x * 2).sum()
    unused = (x * 3).sum()
    seen = []
    used.grad_fn.add_post_hook(
        lambda inputs, grads: (
            seen.append(native._will_engine_execute_node(unused.grad_fn)), inputs)[1])
    used.backward()
    assert seen == [False]


def test_will_engine_execute_is_false_for_a_branch_filtered_out_by_inputs():
    x = tp.ones(2, requires_grad=True)
    y = tp.ones(2, requires_grad=True)
    product = x * y
    seen = []
    product.grad_fn.add_post_hook(
        lambda inputs, grads: (
            seen.append(native._will_engine_execute_node(
                native.collect_next_edges(y)[0][0])), inputs)[1])
    product.sum().backward(inputs=(x,))
    assert seen == [False]
    assert y.grad is None


def test_will_engine_execute_requires_a_running_pass():
    x = tp.ones(2, requires_grad=True)
    with pytest.raises(RuntimeError, match="backward pass"):
        native._will_engine_execute_node((x * 2).grad_fn)


# -- removable node hooks ---------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_a_node_hook_handle_stops_the_hook_when_removed(device):
    x = tp.ones(3, device=device, requires_grad=True)
    mid = x * 2
    calls = []
    handle = mid.grad_fn.register_hook(
        lambda inputs, grads: (calls.append(1), inputs)[1])
    mid.sum().backward(retain_graph=True)
    assert calls == [1]
    handle.remove()
    x.grad = None
    mid.sum().backward()
    assert calls == [1]
    assert x.grad.tolist() == [2.0] * 3


def test_a_node_hook_handle_is_a_context_manager():
    x = tp.ones(4, requires_grad=True)
    mid = x * 2
    calls = []
    with mid.grad_fn.register_hook(
            lambda inputs, grads: (calls.append(1), inputs)[1]):
        mid.sum().backward(retain_graph=True)
    assert calls == [1]
    x.grad = None
    mid.sum().backward()
    assert calls == [1]


def test_a_pre_hook_handle_removes_the_pre_hook():
    x = tp.ones(2, requires_grad=True)
    mid = x * 3
    calls = []
    handle = mid.grad_fn.register_prehook(
        lambda grads: (calls.append(1), [g * 5 for g in grads])[1])
    mid.sum().backward(retain_graph=True)
    assert x.grad.tolist() == [15.0, 15.0]
    handle.remove()
    x.grad = None
    mid.sum().backward()
    assert calls == [1]
    assert x.grad.tolist() == [3.0, 3.0]


def test_removing_one_hook_keeps_the_other_registered():
    x = tp.ones(2, requires_grad=True)
    mid = x * 2
    calls = []
    first = mid.grad_fn.register_hook(
        lambda inputs, grads: (calls.append("first"), inputs)[1])
    mid.grad_fn.register_hook(
        lambda inputs, grads: (calls.append("second"), inputs)[1])
    mid.sum().backward(retain_graph=True)
    assert calls == ["first", "second"]
    first.remove()
    calls.clear()
    mid.sum().backward()
    assert calls == ["second"]


def test_a_node_hook_returning_none_keeps_the_gradients():
    x = tp.ones(3, requires_grad=True)
    mid = x * 2
    calls = []

    def hook(inputs, grads):
        calls.append(len(inputs))
        return None

    mid.grad_fn.register_hook(hook)
    mid.sum().backward()
    assert calls == [1]
    assert x.grad.tolist() == [2.0] * 3


def test_a_node_hook_replaces_one_gradient_per_input_edge():
    x = tp.ones(2, requires_grad=True)
    y = tp.ones(2, requires_grad=True)
    combined = tp.cat([x, y], 0)
    seen = []

    def hook(inputs, grads):
        seen.append(len(inputs))
        return [grad * 4 for grad in inputs]

    combined.grad_fn.register_hook(hook)
    combined.sum().backward()
    assert seen == [2]
    assert x.grad.tolist() == [4.0, 4.0]
    assert y.grad.tolist() == [4.0, 4.0]


def test_a_pre_hook_may_decline_to_replace():
    x = tp.ones(2, requires_grad=True)
    mid = x * 3
    calls = []
    mid.grad_fn.register_prehook(
        lambda grads: (calls.append(grads[0].sum().item()), None)[1])
    mid.sum().backward()
    assert calls == [2.0]
    assert x.grad.tolist() == [3.0, 3.0]


def test_an_error_from_a_node_hook_aborts_the_pass():
    x = tp.ones(2, requires_grad=True)
    mid = x * 2

    def explode(inputs, grads):
        raise ValueError("node hook failed")

    mid.grad_fn.register_hook(explode)
    with pytest.raises(ValueError, match="node hook failed"):
        mid.sum().backward()
    assert x.grad is None


def test_an_active_node_hook_runs_on_every_pass():
    x = tp.ones(2, requires_grad=True)
    mid = x * 2
    calls = []
    mid.grad_fn.register_hook(
        lambda inputs, grads: (calls.append(native._current_graph_task_id()),
                               inputs)[1])
    mid.sum().backward(retain_graph=True)
    mid.sum().backward()
    assert len(calls) == 2


# -- Function pre-hook contract ---------------------------------------------


def test_a_function_prehook_receives_one_entry_per_output():
    x = tp.ones(2, requires_grad=True)
    out = Double.apply(x)
    seen = []
    out.grad_fn.register_prehook(
        lambda grads: (seen.append(len(grads)), grads)[1])
    out.sum().backward()
    assert seen == [1]


def test_a_function_prehook_replacement_reaches_the_formula():
    x = tp.ones(2, requires_grad=True)
    out = Double.apply(x)
    out.grad_fn.register_prehook(lambda grads: [grads[0] * 3])
    out.sum().backward()
    # 3 * 2 (the function's own factor)
    assert x.grad.tolist() == [6.0, 6.0]


def test_a_multi_output_function_prehook_sees_both_gradients():
    x = tp.ones(2, requires_grad=True)
    first, second = TwoOut.apply(x)
    seen = []
    first.grad_fn.register_prehook(
        lambda grads: (seen.append([g.sum().item() for g in grads]), grads)[1])
    (first.sum() + second.sum()).backward()
    assert seen == [[2.0, 2.0]]
    assert x.grad.tolist() == [5.0, 5.0]


def test_a_function_prehook_runs_before_the_formula_and_its_hook_after():
    x = tp.ones(2, requires_grad=True)
    order = []

    class Traced(Double):
        @staticmethod
        def backward(ctx, grad):
            order.append("backward")
            return grad * 2

    out = Traced.apply(x)
    out.grad_fn.register_prehook(
        lambda grads: (order.append("pre"), grads)[1])
    out.grad_fn.register_hook(
        lambda inputs, grads: (order.append("post"), inputs)[1])
    out.sum().backward()
    assert order == ["pre", "backward", "post"]


# -- multi-grad hooks -------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_multi_grad_all_fires_once_the_used_gradients_arrive(device):
    a = tp.randn(2, 3, device=device, requires_grad=True)
    b = tp.randn(2, 3, device=device, requires_grad=True)
    c = a * b
    d = a * b
    seen = []
    register_multi_grad_hook((a, b, c, d), lambda grads: seen.append(
        [grad is not None for grad in grads]))
    c.sum().backward(retain_graph=True)
    assert seen == [[True, True, True, False]]


def test_multi_grad_all_ignores_a_tensor_filtered_out_by_inputs():
    a = tp.randn(2, 3, requires_grad=True)
    b = tp.randn(2, 3, requires_grad=True)
    c = a * b
    seen = []
    register_multi_grad_hook((a, b, c), lambda grads: seen.append(
        [grad is not None for grad in grads]))
    c.sum().backward(retain_graph=True)
    assert seen == [[True, True, True]]
    a.grad = None
    b.grad = None
    c.sum().backward(inputs=(a,), retain_graph=True)
    assert seen == [[True, True, True], [True, False, True]]
    assert b.grad is None


def test_multi_grad_all_runs_on_every_pass():
    a = tp.randn(2, requires_grad=True)
    b = tp.randn(2, requires_grad=True)
    c = a * b
    seen = []
    register_multi_grad_hook((a, b, c), lambda grads: seen.append(
        [grad is not None for grad in grads]))
    c.sum().backward(retain_graph=True)
    a.grad = None
    b.grad = None
    c.sum().backward()
    assert len(seen) == 2


def test_multi_grad_all_reports_none_for_an_unused_tensor():
    x = tp.ones(2, requires_grad=True)
    used = x * 2
    unused = x * 3
    seen = []
    register_multi_grad_hook((used, unused), lambda grads: seen.append(
        [grad is not None for grad in grads]))
    used.sum().backward()
    assert seen == [[True, False]]


def test_multi_grad_any_fires_once_per_pass():
    a = tp.ones(2, requires_grad=True)
    b = tp.full(2, 3.0, requires_grad=True)
    c = a * b
    seen = []
    register_multi_grad_hook(
        (a, b), lambda grad: seen.append(grad.sum().item()), mode="any")
    c.sum().backward(retain_graph=True)
    assert len(seen) == 1
    # Whichever accumulator ran first, its gradient is the other factor
    # broadcast over the two elements.
    assert seen[0] in (2.0, 6.0)
    a.grad = None
    b.grad = None
    c.sum().backward()
    assert len(seen) == 2


def test_multi_grad_any_skips_tensors_without_a_gradient():
    a = tp.ones(2, requires_grad=True)
    constant = tp.ones(2)
    seen = []
    register_multi_grad_hook(
        (a, constant), lambda grad: seen.append(grad.sum().item()), mode="any")
    (a * 2).sum().backward()
    assert seen == [4.0]


def test_a_multi_grad_handle_removes_every_underlying_hook():
    a = tp.ones(2, requires_grad=True)
    b = tp.ones(2, requires_grad=True)
    c = a * b
    seen = []
    handle = register_multi_grad_hook(
        (a, b), lambda grads: seen.append([g is not None for g in grads]))
    c.sum().backward(retain_graph=True)
    assert seen == [[True, True]]
    handle.remove()
    a.grad = None
    b.grad = None
    c.sum().backward()
    assert seen == [[True, True]]


def test_multi_grad_rejects_an_unknown_mode():
    a = tp.ones(2, requires_grad=True)
    with pytest.raises(ValueError, match="one of"):
        register_multi_grad_hook((a,), lambda grads: None, mode="some")


def test_a_function_node_hook_handle_removes_the_hook():
    x = tp.ones(2, requires_grad=True)
    out = Double.apply(x)
    calls = []
    handle = out.grad_fn.register_hook(
        lambda inputs, grads: (calls.append(1), inputs)[1])
    out.sum().backward(retain_graph=True)
    assert calls == [1]
    handle.remove()
    x.grad = None
    out.sum().backward()
    assert calls == [1]
    assert x.grad.tolist() == [2.0, 2.0]


def test_a_function_node_prehook_handle_removes_the_hook():
    x = tp.ones(2, requires_grad=True)
    out = Double.apply(x)
    calls = []
    handle = out.grad_fn.register_prehook(
        lambda grads: (calls.append(1), [g * 3 for g in grads])[1])
    out.sum().backward(retain_graph=True)
    assert calls == [1]
    handle.remove()
    x.grad = None
    out.sum().backward()
    assert calls == [1]
    assert x.grad.tolist() == [2.0, 2.0]


def test_will_engine_execute_honours_the_inputs_of_grad():
    x = tp.ones(2, requires_grad=True)
    y = tp.ones(2, requires_grad=True)
    total = (x * y).sum()
    seen = []
    total.grad_fn.register_hook(
        lambda inputs, grads: (
            seen.append((
                native._current_graph_task_id() >= 0,
                native._will_engine_execute_node(
                    native.collect_next_edges(x)[0][0]),
                native._will_engine_execute_node(
                    native.collect_next_edges(y)[0][0]),
            )), inputs)[1])
    (grad_x,) = tp.autograd.grad(total, x, retain_graph=True)
    assert grad_x.tolist() == [1.0, 1.0]
    assert seen == [(True, True, False)]


def test_increment_version_bumps_the_counter_without_touching_data():
    x = tp.ones(3)
    before = x._version
    increment_version(x)
    assert x._version == before + 1
    assert x.tolist() == [1.0, 1.0, 1.0]
