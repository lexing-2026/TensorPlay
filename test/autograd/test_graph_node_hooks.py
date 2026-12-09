"""Node hooks: what they see, what they may change, and when they run.

A node accepts a pre-hook, which sees the gradient arriving from the node's
consumers and may hand back a replacement, and a post-hook, which sees the
gradients the node computed for each of its inputs and may replace those
instead.  Both run once per node per pass, in registration order, with the
tensor-level hooks and the retained-gradient slots in between.
"""
import pytest

import tensorplay as tp
from tensorplay.autograd import Function

DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


class Mul(Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        return a * b

    @staticmethod
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        return grad * b, grad * a


@pytest.mark.parametrize("device", DEVICES)
def test_a_pre_hook_sees_the_gradient_arriving_at_the_node(device):
    x = tp.randn(3, device=device, requires_grad=True)
    mid = x * 3
    seen = []
    mid.grad_fn.add_pre_hook(lambda grads: (seen.append(grads[0].tolist()),
                                            grads)[1])
    mid.sum().backward()
    assert seen == [[1.0, 1.0, 1.0]]
    assert x.grad.tolist() == [3.0, 3.0, 3.0]


@pytest.mark.parametrize("device", DEVICES)
def test_a_pre_hook_can_replace_the_gradient_the_node_consumes(device):
    x = tp.randn(3, device=device, requires_grad=True)
    mid = x * 3
    mid.grad_fn.add_pre_hook(lambda grads: [grad * 5 for grad in grads])
    mid.sum().backward()
    assert x.grad.tolist() == [15.0, 15.0, 15.0]


def test_pre_hooks_chain_their_replacements():
    x = tp.randn(3, requires_grad=True)
    mid = x * 2
    mid.grad_fn.add_pre_hook(lambda grads: [grad * 2 for grad in grads])
    mid.grad_fn.add_pre_hook(lambda grads: [grad * 3 for grad in grads])
    mid.sum().backward()
    assert x.grad.tolist() == [12.0, 12.0, 12.0]


def test_pre_hooks_run_in_registration_order():
    x = tp.randn(2, requires_grad=True)
    mid = x * 2
    order = []
    mid.grad_fn.add_pre_hook(lambda grads: (order.append("first"), grads)[1])
    mid.grad_fn.add_pre_hook(lambda grads: (order.append("second"), grads)[1])
    mid.sum().backward()
    assert order == ["first", "second"]


@pytest.mark.parametrize("device", DEVICES)
def test_a_post_hook_sees_the_gradients_it_hands_on(device):
    # First argument: one gradient per input edge.  Second: the incoming
    # gradients the node consumed (one per output).  Returning the first
    # keeps them, which is the shape a replacing hook must return.
    x = tp.randn(3, device=device, requires_grad=True)
    y = tp.randn(3, device=device, requires_grad=True)
    combined = tp.cat([x, y], 0)
    seen = []
    combined.grad_fn.add_post_hook(
        lambda inputs, grads: (seen.append((len(inputs), len(grads))),
                               inputs)[1])
    combined.sum().backward()
    assert seen == [(2, 1)]
    assert x.grad.tolist() == [1.0] * 3
    assert y.grad.tolist() == [1.0] * 3


def test_a_post_hook_can_replace_the_gradients_it_hands_on():
    x = tp.randn(3, requires_grad=True)
    y = tp.randn(3, requires_grad=True)
    combined = tp.cat([x, y], 0)
    combined.grad_fn.add_post_hook(
        lambda inputs, grads: [grad * 5 for grad in inputs])
    combined.sum().backward()
    assert x.grad.tolist() == [5.0, 5.0, 5.0]
    assert y.grad.tolist() == [5.0, 5.0, 5.0]


def test_post_hooks_run_in_registration_order():
    x = tp.randn(2, requires_grad=True)
    mid = x * 2
    order = []
    mid.grad_fn.add_post_hook(
        lambda inputs, grads: (order.append("first"), inputs)[1])
    mid.grad_fn.add_post_hook(
        lambda inputs, grads: (order.append("second"), inputs)[1])
    mid.sum().backward()
    assert order == ["first", "second"]


def test_a_pre_hook_runs_before_the_node_and_a_post_hook_after():
    x = tp.ones(2, requires_grad=True)
    mid = x * 3
    seen = []
    mid.grad_fn.add_pre_hook(
        lambda grads: (seen.append(("pre", grads[0].tolist())), grads)[1])
    mid.grad_fn.add_post_hook(
        lambda inputs, grads: (seen.append(("post", inputs[0].tolist())),
                               inputs)[1])
    mid.sum().backward()
    assert seen == [("pre", [1.0, 1.0]), ("post", [3.0, 3.0])]


def test_a_tensor_hook_runs_before_a_node_pre_hook():
    x = tp.randn(3, requires_grad=True)
    mid = x * 2
    order = []
    mid.register_hook(lambda grad: (order.append("tensor"), grad)[1])
    mid.grad_fn.add_pre_hook(lambda grads: (order.append("node"), grads)[1])
    mid.sum().backward()
    assert order == ["tensor", "node"]


def test_a_retained_gradient_is_filled_after_the_tensor_hook():
    # The tensor hook hands its result on, so the retained slot is still
    # empty while the hook runs; by the time the node's own hooks run the
    # value has been written.
    x = tp.randn(3, requires_grad=True)
    mid = x * 2
    mid.retain_grad()
    seen = []
    mid.register_hook(
        lambda grad: (seen.append(("tensor", mid.grad is None)), grad)[1])
    mid.grad_fn.add_pre_hook(
        lambda grads: (seen.append(("node", mid.grad.tolist())), grads)[1])
    mid.sum().backward()
    assert seen == [("tensor", True), ("node", [1.0, 1.0, 1.0])]
    assert mid.grad.tolist() == [1.0, 1.0, 1.0]


@pytest.mark.parametrize("device", DEVICES)
def test_node_hooks_run_with_grad_mode_off(device):
    x = tp.randn(2, device=device, requires_grad=True)
    mid = x * 3
    seen = []
    mid.grad_fn.add_pre_hook(
        lambda grads: (seen.append(tp.is_grad_enabled()), grads)[1])
    mid.grad_fn.add_post_hook(
        lambda inputs, grads: (seen.append(tp.is_grad_enabled()), inputs)[1])
    mid.sum().backward()
    assert seen == [False, False]


def test_node_hooks_fire_once_for_each_pass():
    x = tp.randn(2, requires_grad=True)
    mid = x * 2
    counts = []
    mid.grad_fn.add_pre_hook(lambda grads: (counts.append(1), grads)[1])
    mid.grad_fn.add_post_hook(
        lambda inputs, grads: (counts.append(1), inputs)[1])
    mid.sum().backward(retain_graph=True)
    mid.sum().backward(retain_graph=True)
    assert counts == [1, 1, 1, 1]


def test_a_shared_node_runs_its_hooks_once_in_a_diamond():
    x = tp.randn(3, requires_grad=True)
    mid = x * 2
    counts = []
    mid.grad_fn.add_pre_hook(lambda grads: (counts.append(1), grads)[1])
    (mid.sum() + mid.exp().sum()).backward()
    assert counts == [1]


def test_a_node_outside_the_pass_keeps_its_hooks_quiet():
    x = tp.randn(2, requires_grad=True)
    y = tp.randn(2, requires_grad=True)
    unused = x * y
    counts = []
    unused.grad_fn.add_pre_hook(lambda grads: (counts.append(1), grads)[1])
    (x * 2).sum().backward()
    assert counts == []


def test_hooks_belong_to_the_graph_that_owns_the_node():
    x = tp.randn(2, requires_grad=True)
    first = x * 2
    second = x * 3
    counts = []
    first.grad_fn.add_pre_hook(lambda grads: (counts.append(1), grads)[1])
    second.sum().backward()
    assert counts == []
    first.sum().backward()
    assert counts == [1]


def test_an_accumulator_hook_changes_the_leaf_gradient():
    x = tp.randn(3, requires_grad=True)
    total = x.sum()
    acc = total.grad_fn.next_functions[0][0]
    acc.add_pre_hook(lambda grads: [grad * 7 for grad in grads])
    total.backward()
    assert x.grad.tolist() == [7.0, 7.0, 7.0]


def test_an_accumulator_hook_on_a_reused_leaf_runs_once_per_pass():
    x = tp.randn(3, requires_grad=True)
    product = x * x
    acc = product.grad_fn.next_functions[0][0]
    counts = []
    acc.add_pre_hook(lambda grads: (counts.append(1), grads)[1])
    product.sum().backward()
    assert counts == [1]
    assert x.grad.tolist() == (x * 2).tolist()


def test_an_error_in_a_pre_hook_stops_the_pass():
    x = tp.randn(2, requires_grad=True)
    mid = x * 2

    def explode(grads):
        raise ValueError("pre-hook failed")

    mid.grad_fn.add_pre_hook(explode)
    with pytest.raises(ValueError, match="pre-hook failed"):
        mid.sum().backward()
    assert x.grad is None


def test_an_error_in_a_post_hook_stops_the_pass():
    x = tp.randn(2, requires_grad=True)
    mid = x * 2

    def explode(inputs, grads):
        raise ValueError("post-hook failed")

    mid.grad_fn.add_post_hook(explode)
    with pytest.raises(ValueError, match="post-hook failed"):
        mid.sum().backward()
    assert x.grad is None


def test_a_pre_hook_may_be_attached_after_the_graph_was_built():
    x = tp.ones(2, requires_grad=True)
    mid = x * 2
    mid.grad_fn.add_pre_hook(lambda grads: [grad * 4 for grad in grads])
    mid.sum().backward()
    assert x.grad.tolist() == [8.0, 8.0]


@pytest.mark.parametrize("device", DEVICES)
def test_a_custom_function_node_runs_pre_and_post_hooks(device):
    x = tp.randn(3, device=device, requires_grad=True)
    y = tp.randn(3, device=device, requires_grad=True)
    result = Mul.apply(x, y)
    seen = []

    def pre(grads):
        seen.append(("pre", len(grads)))
        return grads

    def post(inputs, grads):
        seen.append(("post", len(inputs)))
        return inputs

    result.grad_fn.add_pre_hook(pre)
    result.grad_fn.add_post_hook(post)
    result.sum().backward()
    assert seen == [("pre", 1), ("post", 2)]
    assert x.grad.tolist() == y.tolist()
    assert y.grad.tolist() == x.tolist()


def test_a_pre_hook_on_a_custom_function_node_can_change_the_result():
    x = tp.ones(3, requires_grad=True)
    y = tp.ones(3) * 2
    result = Mul.apply(x, y)
    result.grad_fn.add_pre_hook(lambda grads: [grad * 3 for grad in grads])
    result.sum().backward()
    assert x.grad.tolist() == [6.0, 6.0, 6.0]


def test_a_multi_output_node_sees_one_gradient_per_output():
    x = tp.randn(4, requires_grad=True)
    parts = x.split(2)
    counts = []
    parts[0].grad_fn.add_pre_hook(
        lambda grads: (counts.append(len(grads)), grads)[1])
    (parts[0].sum() + parts[1].sum()).backward()
    assert counts == [2]
    assert x.grad.tolist() == [1.0, 1.0, 1.0, 1.0]


@pytest.mark.parametrize("device", DEVICES)
def test_hooks_see_tensors_on_the_device_of_the_tensor(device):
    x = tp.randn(2, device=device, requires_grad=True)
    mid = x * 2
    devices = []
    mid.grad_fn.add_pre_hook(
        lambda grads: (devices.append(str(grads[0].device)), grads)[1])
    mid.sum().backward()
    assert devices == [str(x.device)]


def test_a_post_hook_that_returns_the_gradients_unchanged_keeps_them():
    x = tp.ones(3, requires_grad=True)
    mid = x * 2
    mid.grad_fn.add_post_hook(lambda inputs, grads: inputs)
    mid.sum().backward()
    assert x.grad.tolist() == [2.0, 2.0, 2.0]


def test_a_pre_hook_runs_even_when_the_gradient_is_zero():
    x = tp.ones(3, requires_grad=True)
    mid = x * 2
    seen = []
    mid.grad_fn.add_pre_hook(
        lambda grads: (seen.append(grads[0].tolist()), grads)[1])
    (mid.sum() * 0.0).backward()
    assert seen == [[0.0, 0.0, 0.0]]
    assert x.grad.tolist() == [0.0, 0.0, 0.0]


def test_hooks_run_after_a_partial_backward_request():
    x = tp.randn(3, requires_grad=True)
    y = tp.randn(3, requires_grad=True)
    combined = tp.cat([x, y], 0)
    seen = []
    combined.grad_fn.add_post_hook(
        lambda inputs, grads: (seen.append(len(inputs)), inputs)[1])
    (grad_x,) = tp.autograd.grad(combined.sum(), x)
    assert seen == [2]
    assert grad_x.tolist() == [1.0, 1.0, 1.0]
    assert y.grad is None


def test_post_accumulate_hooks_run_in_registration_order_on_one_leaf():
    parameter = tp.nn.Parameter(tp.zeros(2))
    order = []
    parameter.register_post_accumulate_grad_hook(
        lambda tensor: order.append("first"))
    parameter.register_post_accumulate_grad_hook(
        lambda tensor: order.append("second"))
    parameter.sum().backward()
    assert order == ["first", "second"]
    assert parameter.grad.tolist() == [1.0, 1.0]


def test_post_accumulate_hooks_follow_the_order_of_leaf_execution():
    first = tp.nn.Parameter(tp.zeros(2))
    second = tp.nn.Parameter(tp.zeros(2))
    order = []
    first.register_post_accumulate_grad_hook(
        lambda tensor: order.append("first"))
    second.register_post_accumulate_grad_hook(
        lambda tensor: order.append("second"))
    (first.sum() + second.sum()).backward()
    assert order == ["second", "first"]


def test_a_removed_post_accumulate_hook_stops_running():
    parameter = tp.nn.Parameter(tp.zeros(2))
    calls = []
    handle = parameter.register_post_accumulate_grad_hook(
        lambda tensor: calls.append(1))
    handle.remove()
    parameter.sum().backward()
    assert calls == []
    assert parameter.grad.tolist() == [1.0, 1.0]


def test_a_post_accumulate_hook_that_returns_a_tensor_is_ignored():
    parameter = tp.nn.Parameter(tp.zeros(2))
    calls = []
    parameter.register_post_accumulate_grad_hook(
        lambda tensor: calls.append(1) or tensor * 5)
    parameter.sum().backward()
    assert calls == [1]
    assert parameter.grad.tolist() == [1.0, 1.0]
