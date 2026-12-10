"""Lifetimes of nodes, hooks and stored values.

A node dies with the tensor that owns it once nothing else refers to the
graph.  A hook that closes over its own node or tensor makes a cycle, which
the cycle collector has to reclaim; a hook that captures nothing does so
immediately.  A value a custom Function stores lives until the pass that
consumes it, or until the graph is dropped when the pass keeps the graph.
"""
import gc
import weakref

import pytest

import tensorplay as tp
from tensorplay.autograd import Function


class Marker:
    """Weak-referenceable sentinel whose lifetime we follow."""


class PythonMul(Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * 2

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return grad * 2


class PythonExp(Function):
    @staticmethod
    def forward(ctx, x):
        y = x.exp()
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad):
        (y,) = ctx.saved_tensors
        return grad * y


class PythonSplit(Function):
    @staticmethod
    def forward(ctx, x):
        return x[:2].clone(), x[2:].clone()

    @staticmethod
    def backward(ctx, grad_first, grad_second):
        return tp.cat([grad_first, grad_second])


NODE_TYPES = {
    "builtin": lambda a: a * 2,
    "function": lambda a: PythonMul.apply(a),
}

STATES = {
    "none": lambda b: None,
    "backward": lambda b: b.sum().backward(),
    "retain": lambda b: b.sum().backward(retain_graph=True),
}


def _collect_marker(node_type, hook_type):
    a = tp.randn(4, requires_grad=True)
    b = NODE_TYPES[node_type](a)
    marker = Marker()
    marker_ref = weakref.ref(marker)

    if hook_type == "tensor":

        def hook(grad):
            marker
            return grad

        b.register_hook(hook)
    elif hook_type == "node":

        def hook(grads):
            marker
            return grads

        b.grad_fn.add_pre_hook(hook)
    elif hook_type != "none":
        raise AssertionError(hook_type)

    return a, b, marker, marker_ref


@pytest.mark.parametrize("state", sorted(STATES))
@pytest.mark.parametrize("hook_type", ["none", "tensor", "node"])
@pytest.mark.parametrize("node_type", sorted(NODE_TYPES))
def test_a_hook_closure_is_reclaimed_when_the_graph_is_dropped(
    node_type, hook_type, state
):
    a, b, marker, marker_ref = _collect_marker(node_type, hook_type)
    STATES[state](b)
    del a, b, marker
    gc.collect()
    assert marker_ref() is None


@pytest.mark.parametrize("state", sorted(STATES))
@pytest.mark.parametrize("node_type", sorted(NODE_TYPES))
def test_a_post_accumulate_hook_is_reclaimed_with_the_leaf(node_type, state):
    a = tp.randn(4, requires_grad=True)
    b = NODE_TYPES[node_type](a)
    marker = Marker()
    marker_ref = weakref.ref(marker)

    def hook(tensor):
        marker  # noqa: F821  # the capture; released by the del below

    a.register_post_accumulate_grad_hook(hook)
    STATES[state](b)
    del a, b, marker, hook
    gc.collect()
    assert marker_ref() is None


def test_a_tensor_releases_its_node_when_it_is_dropped():
    x = tp.randn(3, requires_grad=True)
    product = x * 2
    node_ref = weakref.ref(product.grad_fn)
    del product
    gc.collect()
    assert node_ref() is None


class Recorder(Function):
    """Stores its input and hands the context back for later reading."""

    contexts = []

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        Recorder.contexts.append(ctx)
        return x * 2

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return grad * 2


def test_a_stored_value_is_readable_until_the_pass_runs():
    x = tp.randn(3, requires_grad=True)
    result = Recorder.apply(x)
    ctx = Recorder.contexts[-1]
    assert ctx.saved_tensors[0].tolist() == x.tolist()
    result.sum().backward()
    with pytest.raises(RuntimeError, match="backward through the graph a second time"):
        ctx.saved_tensors


def test_a_kept_graph_keeps_the_stored_value_readable():
    x = tp.randn(3, requires_grad=True)
    result = Recorder.apply(x)
    ctx = Recorder.contexts[-1]
    result.sum().backward(retain_graph=True)
    assert ctx.saved_tensors[0].tolist() == x.tolist()
    result.sum().backward()
    with pytest.raises(RuntimeError, match="backward through the graph a second time"):
        ctx.saved_tensors


@pytest.mark.parametrize("use_hooks", [False, True])
def test_a_stored_output_is_released_with_its_graph(use_hooks):
    x = tp.randn(3, requires_grad=True)
    enabled = gc.isenabled()
    gc.disable()
    try:
        if use_hooks:
            with tp.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
                result = PythonExp.apply(x)
        else:
            result = PythonExp.apply(x)
        result_ref = weakref.ref(result)
        ctx_ref = weakref.ref(result.grad_fn._py_ctx)
        del result
        assert result_ref() is None
        assert ctx_ref() is None
    finally:
        if enabled:
            gc.enable()


@pytest.mark.parametrize("use_hooks", [False, True])
def test_a_stored_output_preserves_its_gradient_edge(use_hooks):
    x = tp.zeros(3, requires_grad=True)
    if use_hooks:
        with tp.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
            result = PythonExp.apply(x)
    else:
        result = PythonExp.apply(x)
    (saved,) = result.grad_fn._py_ctx.saved_tensors
    assert saved.grad_fn is result.grad_fn
    (first,) = tp.autograd.grad(result.sum(), x, create_graph=True)
    (second,) = tp.autograd.grad(first.sum(), x)
    assert first.tolist() == second.tolist() == [1.0, 1.0, 1.0]


def test_an_inplace_change_to_a_stored_output_invalidates_the_save():
    x = tp.zeros(3, requires_grad=True)
    result = PythonExp.apply(x)
    with tp.no_grad():
        result.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        result.sum().backward()


@pytest.mark.parametrize("node_type", sorted(NODE_TYPES))
def test_one_output_of_a_shared_node_can_disappear_first(node_type):
    a = tp.randn(4, requires_grad=True)
    make = (lambda t: t.split(2)) if node_type == "builtin" else (
        lambda t: PythonSplit.apply(t))
    first, second = make(a)
    assert first.grad_fn._raw_ptr() == second.grad_fn._raw_ptr()
    del first
    second.sum().backward()
    assert a.grad.tolist() == [0.0, 0.0, 1.0, 1.0]


def test_a_shared_node_runs_once_for_both_outputs():
    a = tp.randn(4, requires_grad=True)
    first, second = a.split(2)
    counts = []
    first.grad_fn.add_pre_hook(lambda grads: (counts.append(1), grads)[1])
    (first.sum() + second.sum()).backward()
    assert counts == [1]
    assert a.grad.tolist() == [1.0, 1.0, 1.0, 1.0]


def test_a_deep_chain_of_builtin_operations_is_destroyed():
    x = tp.randn(2)
    for _ in range(2000):
        x = x + tp.randn(2)
    del x
    gc.collect()


def test_a_deep_chain_of_custom_functions_is_destroyed():
    class Identity(Function):
        @staticmethod
        def forward(ctx, tensor):
            return tensor.clone()

        @staticmethod
        def backward(ctx, grad):
            return grad

    x = tp.randn(2)
    for _ in range(2000):
        x = Identity.apply(x)
    del x
    gc.collect()


def test_a_deep_chain_still_differentiates():
    x = tp.ones(2, requires_grad=True)
    y = x
    for _ in range(200):
        y = y * 1.0 + 0.0
    y.sum().backward()
    assert x.grad.tolist() == [1.0, 1.0]


def test_a_hook_that_captures_its_own_tensor_is_collected():
    x = tp.randn(3, requires_grad=True)
    tensor = x * 2
    marker = Marker()
    marker_ref = weakref.ref(marker)

    def hook(grad):
        tensor  # noqa: F821  # the capture; released by the del below
        marker  # noqa: F821
        return grad

    tensor.register_hook(hook)
    del x, tensor, hook, marker
    gc.collect()
    assert marker_ref() is None


def test_a_removed_hook_stops_holding_its_capture():
    x = tp.randn(3, requires_grad=True)
    tensor = x * 2
    marker = Marker()
    marker_ref = weakref.ref(marker)

    def hook(grad):
        marker  # noqa: F821  # the capture; released by the del below
        return grad

    handle = tensor.register_hook(hook)
    handle.remove()
    del x, tensor, hook, marker, handle
    gc.collect()
    assert marker_ref() is None


def test_repeated_graphs_leave_no_uncollected_cycles():
    refs = []
    for _ in range(50):
        x = tp.randn(2, requires_grad=True)
        tensor = x * 2
        marker = Marker()
        refs.append(weakref.ref(marker))

        def hook(grads, marker=marker):
            marker
            return grads

        tensor.grad_fn.add_pre_hook(hook)
        tensor.sum().backward()
        del x, tensor, marker, hook
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_a_graph_that_was_never_run_is_released_with_its_output():
    x = tp.randn(3, requires_grad=True)
    product = x * x
    node_ref = weakref.ref(product.grad_fn)
    del product
    gc.collect()
    assert node_ref() is None
    assert x.grad is None


def test_a_retained_gradient_does_not_keep_the_graph_alive():
    x = tp.randn(3, requires_grad=True)
    middle = x * 2
    middle.retain_grad()
    total = middle.sum()
    total.backward()
    node_ref = weakref.ref(middle.grad_fn)
    del middle, total
    gc.collect()
    assert node_ref() is None


def test_pack_hook_replaces_the_original_saved_intermediate():
    original = []

    class SaveIntermediate(Function):
        @staticmethod
        def forward(ctx, x):
            saved = x.clone()
            original.append(tp._C._WeakTensorRef(saved))
            ctx.save_for_backward(saved)
            return x * x

        @staticmethod
        def backward(ctx, grad):
            (saved,) = ctx.saved_tensors
            return 2 * saved * grad

    x = tp.ones(3, requires_grad=True)
    with tp.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t):
        result = SaveIntermediate.apply(x)
    assert original[0].expired()
    result.sum().backward()
    assert x.grad.tolist() == [2.0, 2.0, 2.0]
