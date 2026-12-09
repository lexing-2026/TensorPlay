"""How the engine walks a graph.

The pass starts at the outputs and climbs toward the leaves, visiting each
node once per pass even when several consumers ask for it, accumulating
into leaves and, when asked, into the inputs named in the call.  Tests here
observe the order of the walk, the bookkeeping a pass exposes from inside
(keep-graph flag, grad mode, final callbacks) and the way a gradient that
is itself differentiable wires a second graph.
"""
import pytest

import tensorplay as tp
from tensorplay.autograd import Function

DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_a_pass_climbs_from_the_output_towards_the_leaf(device):
    x = tp.randn(2, device=device, requires_grad=True)
    first = x * 2
    second = first.exp()
    third = second.sin()
    order = []
    third.grad_fn.add_pre_hook(lambda grads: (order.append("sin"), grads)[1])
    second.grad_fn.add_pre_hook(lambda grads: (order.append("exp"), grads)[1])
    first.grad_fn.add_pre_hook(lambda grads: (order.append("mul"), grads)[1])
    third.sum().backward()
    assert order == ["sin", "exp", "mul"]


@pytest.mark.parametrize("device", DEVICES)
def test_two_root_outputs_accumulate_into_one_leaf(device):
    x = tp.randn(3, device=device, requires_grad=True)
    left = (x * 2).sum()
    right = (x * 3).sum()
    tp.autograd.backward([left, right])
    assert x.grad.tolist() == [5.0, 5.0, 5.0]


@pytest.mark.parametrize("device", DEVICES)
def test_a_pass_through_named_inputs_leaves_the_others_alone(device):
    x = tp.randn(3, device=device, requires_grad=True)
    y = tp.randn(3, device=device, requires_grad=True)
    total = (x * y).sum()
    total.backward(inputs=[x])
    assert x.grad.tolist() == y.tolist()
    assert y.grad is None


@pytest.mark.parametrize("device", DEVICES)
def test_grad_tensors_weight_the_output_gradient(device):
    x = tp.randn(3, device=device, requires_grad=True)
    out = x * 3
    out.backward(tp.tensor([1.0, 2.0, 3.0], device=device))
    assert x.grad.tolist() == [3.0, 6.0, 9.0]


def test_a_gradient_of_the_wrong_shape_is_refused():
    x = tp.randn(3, requires_grad=True)
    with pytest.raises(RuntimeError):
        (x * 2).sum().backward(tp.ones(2))


def test_a_non_scalar_output_needs_an_explicit_gradient():
    x = tp.randn(3, requires_grad=True)
    with pytest.raises(RuntimeError,
                       match="only for scalar outputs"):
        (x * 2).backward()


@pytest.mark.parametrize("retain", [True, False])
def test_the_keep_graph_flag_is_visible_inside_the_pass(retain):
    x = tp.randn(2, requires_grad=True)
    middle = x * 2
    seen = []
    middle.grad_fn.add_pre_hook(
        lambda grads: (seen.append(
            tp._C._autograd._get_current_graph_task_keep_graph()), grads)[1])
    middle.sum().backward(retain_graph=retain)
    assert seen == [retain]


def test_the_keep_graph_flag_is_true_outside_a_pass():
    assert tp._C._autograd._get_current_graph_task_keep_graph() is True


def test_a_pass_runs_with_grad_mode_off():
    x = tp.randn(2, requires_grad=True)
    middle = x * 2
    seen = []
    middle.grad_fn.add_pre_hook(
        lambda grads: (seen.append(tp.is_grad_enabled()), grads)[1])
    middle.sum().backward()
    assert seen == [False]


@pytest.mark.parametrize("device", DEVICES)
def test_final_callbacks_run_once_the_pass_has_finished(device):
    x = tp.randn(2, device=device, requires_grad=True)
    calls = []

    class Callback(Function):
        @staticmethod
        def forward(ctx, tensor):
            return tensor * 2

        @staticmethod
        def backward(ctx, grad):
            tp._C._autograd.queue_callback(lambda: calls.append(1))
            return grad * 2

    Callback.apply(x).sum().backward()
    assert calls == [1]
    assert x.grad.tolist() == [2.0, 2.0]


def test_a_final_callback_sees_the_accumulated_gradient():
    x = tp.randn(2, requires_grad=True)
    seen = []

    class Callback(Function):
        @staticmethod
        def forward(ctx, tensor):
            return tensor * 2

        @staticmethod
        def backward(ctx, grad):
            tp._C._autograd.queue_callback(
                lambda: seen.append(x.grad.tolist()))
            return grad * 2

    Callback.apply(x).sum().backward()
    assert seen == [[2.0, 2.0]]


def test_a_final_callback_outside_a_pass_is_refused():
    with pytest.raises(RuntimeError,
                       match="Final callbacks can only be installed"):
        tp._C._autograd.queue_callback(lambda: None)


def test_create_graph_makes_the_gradient_itself_differentiable():
    x = tp.tensor([0.5, -1.0, 2.0], dtype=tp.float64, requires_grad=True)
    (grad,) = tp.autograd.grad((x ** 3).sum(), x, create_graph=True)
    assert grad.requires_grad
    assert grad.grad_fn is not None
    expected = [3 * value ** 2 for value in x.tolist()]
    assert grad.tolist() == pytest.approx(expected)
    (second,) = tp.autograd.grad(grad.sum(), x)
    assert second.tolist() == pytest.approx([6 * value for value in x.tolist()])


def test_a_gradient_request_for_an_unrelated_tensor_fails():
    x = tp.randn(3, requires_grad=True)
    y = tp.randn(3, requires_grad=True)
    with pytest.raises(RuntimeError, match="not used in the graph"):
        tp.autograd.grad((x * 2).sum(), y)


def test_allow_unused_reports_none_for_an_unrelated_tensor():
    x = tp.randn(3, requires_grad=True)
    y = tp.randn(3, requires_grad=True)
    (grad,) = tp.autograd.grad((x * 2).sum(), y, allow_unused=True)
    assert grad is None


@pytest.mark.parametrize("device", DEVICES)
def test_a_gradient_request_over_several_outputs_sums_them(device):
    x = tp.randn(3, device=device, requires_grad=True)
    first = (x * 2).sum()
    second = (x * 3).sum()
    (grad,) = tp.autograd.grad([first, second], x)
    assert grad.tolist() == [5.0, 5.0, 5.0]


def test_a_second_derivative_of_a_shared_term():
    x = tp.tensor([1.0, 2.0], dtype=tp.float64, requires_grad=True)
    (first,) = tp.autograd.grad((x * x).sum(), x, create_graph=True)
    (second,) = tp.autograd.grad(first.sum(), x)
    assert first.tolist() == [2.0, 4.0]
    assert second.tolist() == [2.0, 2.0]


def test_a_pass_over_a_two_level_chain_differentiates_twice():
    x = tp.tensor([2.0], dtype=tp.float64, requires_grad=True)
    y = x * x
    z = y * y
    (grad,) = tp.autograd.grad(z.sum(), x, create_graph=True)
    # z = x^4, so dz/dx = 4x^3 = 32 at x = 2.
    assert grad.tolist() == pytest.approx([32.0])
    (second,) = tp.autograd.grad(grad.sum(), x, create_graph=True)
    # d2z/dx2 = 12x^2 = 48.
    assert second.tolist() == pytest.approx([48.0])
    (third,) = tp.autograd.grad(second.sum(), x)
    # d3z/dx3 = 24x = 48.
    assert third.tolist() == pytest.approx([48.0])


def test_a_node_sees_the_combined_gradient_of_its_two_consumers():
    x = tp.randn(3, requires_grad=True)
    middle = x * 2
    seen = []
    middle.grad_fn.add_pre_hook(
        lambda grads: (seen.append(grads[0].tolist()), grads)[1])
    (middle.sum() + (middle * 3).sum()).backward()
    assert seen == [[4.0, 4.0, 4.0]]
    assert x.grad.tolist() == [8.0, 8.0, 8.0]


@pytest.mark.parametrize("device", DEVICES)
def test_indices_do_not_carry_a_gradient_into_the_graph(device):
    a = tp.randn(5, 5, device=device, requires_grad=True)
    y = tp.randn(5, 5, device=device, requires_grad=True)
    middle = a + y
    picked = tp.max(middle, 1, True)[1].repeat(1, 5).double()
    (picked + middle).sum().backward()
    assert a.grad.tolist() == [[1.0] * 5] * 5
    assert y.grad.tolist() == [[1.0] * 5] * 5


@pytest.mark.parametrize("device", DEVICES)
def test_a_detached_branch_contributes_nothing_to_the_pass(device):
    x = tp.randn(3, device=device, requires_grad=True)
    middle = x * 2
    detached = middle.detach()
    (middle.sum() + (detached * 3).sum()).backward()
    assert x.grad.tolist() == [2.0, 2.0, 2.0]
