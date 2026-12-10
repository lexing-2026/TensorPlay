"""Node lifetime: when a grad_fn and the objects its hooks capture go away.

The rules the engine has to honor:

* A graph node dies with the last tensor that owns it.  Dropping the node
  reference is enough unless a hook keeps a Python object that points back at
  the node, in which case the cycle is the collector's to break.
* A hook that captures ``grad_fn`` (the node wrapper) closes a cycle
  ``wrapper -> node -> hook -> captured wrapper``.  Nothing but the collector
  can break it, so ``gc.collect()`` must reclaim the node and the object the
  hook captured.
* A hook that captures nothing of the graph must not delay reclamation at all:
  a plain reference-count drop is enough.

Every case is observed through a ``Marker`` the hook captures and a weakref
to it, so the assertion is about actual reclamation, not about bookkeeping.
"""
import gc
import weakref

import pytest

import tensorplay as tp
from tensorplay.autograd import Function

DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


class Marker:
    """Stand-in for whatever a hook closes over."""


class Mul(Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * 2

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return grad * 2


class MulNoSave(Function):
    """A Function with nothing saved: its context is not a graph cycle."""

    @staticmethod
    def forward(ctx, x):
        return x * 2

    @staticmethod
    def backward(ctx, grad):
        return grad * 2


def _build(device, python_node):
    a = tp.ones(2, device=device, requires_grad=True)
    b = Mul.apply(a) if python_node else a * 2
    return a, b


def _graph_case(device, python_node, hook_kind, backward):
    """One cell of the lifetime matrix: (node type, hook kind, backward state).

    Returns a weakref to the marker the hook captures plus a weakref to the
    node wrapper.  The caller decides whether reclamation is by refcount or
    only after a collection.
    """
    a, b = _build(device, python_node)
    marker = Marker()
    marker_ref = weakref.ref(marker)
    wrapper = b.grad_fn
    node_ref = weakref.ref(wrapper)

    def capture_plain(*args):
        marker
        return None

    def capture_node(*args):
        wrapper
        marker
        return None

    if hook_kind == "tensor":
        def plain_tensor_hook(grad):
            marker
            return None

        b.register_hook(plain_tensor_hook)
    elif hook_kind == "tensor_capture":
        def tensor_hook(grad):
            wrapper
            marker
            return grad

        b.register_hook(tensor_hook)
    elif hook_kind == "node":
        b.grad_fn.register_hook(capture_plain)
    elif hook_kind == "node_capture":
        b.grad_fn.register_hook(capture_node)

    if backward == "backward":
        b.sum().backward()
    elif backward == "retain_graph":
        b.sum().backward(retain_graph=True)

    return a, b, marker, wrapper, marker_ref, node_ref


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("backward", ["none", "backward", "retain_graph"])
def test_cpp_node_dies_with_its_tensors(device, backward):
    """No hook: the last owner dropping the node is the end of it."""
    a, b, marker, wrapper, marker_ref, node_ref = _graph_case(
        device, False, "none", backward
    )
    del a, b, marker, wrapper
    gc.collect()
    assert node_ref() is None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("backward", ["none", "backward", "retain_graph"])
def test_cpp_node_hook_that_captures_nothing_frees_by_refcount(device, backward):
    a, b, marker, wrapper, marker_ref, node_ref = _graph_case(
        device, False, "node", backward
    )
    del a, b, marker, wrapper
    # No collection: dropping the Python references is enough.
    assert marker_ref() is None
    assert node_ref() is None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("backward", ["none", "backward", "retain_graph"])
def test_cpp_node_hook_that_captures_the_node_frees_on_collection(device, backward):
    a, b, marker, wrapper, marker_ref, node_ref = _graph_case(
        device, False, "node_capture", backward
    )
    del a, b, marker, wrapper
    gc.collect()
    assert marker_ref() is None
    assert node_ref() is None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("backward", ["none", "backward", "retain_graph"])
def test_cpp_tensor_hook_that_captures_the_node_frees_on_collection(device, backward):
    a, b, marker, wrapper, marker_ref, node_ref = _graph_case(
        device, False, "tensor_capture", backward
    )
    del a, b, marker, wrapper
    gc.collect()
    assert marker_ref() is None
    assert node_ref() is None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("backward", ["none", "backward", "retain_graph"])
def test_python_node_hook_that_captures_nothing_frees_by_refcount(device, backward):
    enabled = gc.isenabled()
    gc.disable()
    try:
        # Keep the leaf alive to verify that saving it does not pin the graph.
        a, b, marker, wrapper, marker_ref, node_ref = _graph_case(
            device, True, "node", backward
        )
        ctx_ref = weakref.ref(wrapper._py_ctx)
        del b, marker, wrapper
        assert ctx_ref() is None
        assert marker_ref() is None
        assert node_ref() is None
    finally:
        if enabled:
            gc.enable()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("backward", ["none", "backward", "retain_graph"])
def test_python_node_hook_that_captures_the_node_frees_on_collection(device, backward):
    a, b, marker, wrapper, marker_ref, node_ref = _graph_case(
        device, True, "node_capture", backward
    )
    del a, b, marker, wrapper
    gc.collect()
    assert marker_ref() is None
    assert node_ref() is None


@pytest.mark.parametrize("device", DEVICES)
def test_python_tensor_hook_that_captures_the_node_frees_on_collection(device):
    a, b, marker, wrapper, marker_ref, node_ref = _graph_case(
        device, True, "tensor_capture", "none"
    )
    del a, b, marker, wrapper
    gc.collect()
    assert marker_ref() is None
    assert node_ref() is None


@pytest.mark.parametrize("device", DEVICES)
def test_grad_fn_is_one_object_per_node(device):
    """The wrapper identity is stable, so a captured grad_fn is "the" node."""
    _, b = _build(device, False)
    assert b.grad_fn is b.grad_fn
    a, c = _build(device, True)
    assert c.grad_fn is c.grad_fn


@pytest.mark.parametrize("device", DEVICES)
def test_python_node_without_saved_tensors_frees_by_refcount(device):
    """Nothing anchors the context, so no collection is needed either."""
    a = tp.ones(2, device=device, requires_grad=True)
    b = MulNoSave.apply(a)
    wrapper = b.grad_fn
    marker = Marker()
    marker_ref = weakref.ref(marker)

    def hook(*args):
        marker  # noqa: F821  # the capture; released by the del below

    wrapper.register_hook(hook)
    node_ref = weakref.ref(wrapper)
    del a, b, wrapper, marker, hook
    assert node_ref() is None
    assert marker_ref() is None


@pytest.mark.parametrize("device", DEVICES)
def test_leaf_post_accumulate_hook_is_released(device):
    """A post-accumulate hook lives on the tensor, and goes with it."""
    param = tp.ones(3, device=device, requires_grad=True)
    marker = Marker()
    marker_ref = weakref.ref(marker)

    def hook(_param):
        marker  # noqa: F821  # the capture; released by the del below

    param.register_post_accumulate_grad_hook(hook)
    (param * 2).sum().backward()
    del param, hook, marker
    gc.collect()
    assert marker_ref() is None


@pytest.mark.parametrize("device", DEVICES)
def test_node_chain_is_released_end_to_end(device):
    """A three-node chain is reclaimed once the head is dropped."""
    a = tp.ones(2, device=device, requires_grad=True)
    b = a * 2
    c = b * 3
    middle = b.grad_fn
    middle_ref = weakref.ref(middle)
    del a, b, c, middle
    gc.collect()
    assert middle_ref() is None


@pytest.mark.parametrize("device", DEVICES)
def test_saved_variables_stay_until_backward_then_release(device):
    """Saved tensors keep the graph alive; a backward pass lets them go."""
    a = tp.ones(2, device=device, requires_grad=True)
    b = Mul.apply(a)
    wrapper = b.grad_fn
    node_ref = weakref.ref(wrapper)
    keep = b
    del b
    gc.collect()
    assert node_ref() is not None, "an output still owns the node; the wrapper dies with it"
    keep.sum().backward()
    del keep, wrapper
    gc.collect()
    assert node_ref() is None


@pytest.mark.parametrize("device", DEVICES)
def test_retained_graph_keeps_the_node_after_backward(device):
    a = tp.ones(2, device=device, requires_grad=True)
    b = Mul.apply(a)
    wrapper = b.grad_fn
    node_ref = weakref.ref(wrapper)
    b.sum().backward(retain_graph=True)
    gc.collect()
    assert node_ref() is not None
    del a, b, wrapper
    gc.collect()
    assert node_ref() is None


@pytest.mark.parametrize("device", DEVICES)
def test_context_with_output_attribute_is_collectable(device):
    class SaveOutputAttribute(Function):
        @staticmethod
        def forward(ctx, x):
            ctx.output = x * 2
            return ctx.output

        @staticmethod
        def backward(ctx, grad):
            return grad * 2

    x = tp.ones(2, device=device, requires_grad=True)
    y = SaveOutputAttribute.apply(x)
    ctx_ref = weakref.ref(y.grad_fn._py_ctx)
    y_ref = weakref.ref(y)
    gc.collect()
    assert y_ref() is y
    assert ctx_ref() is y.grad_fn._py_ctx
    del y
    gc.collect()
    assert y_ref() is None
    assert ctx_ref() is None


@pytest.mark.parametrize("device", DEVICES)
def test_downstream_output_keeps_custom_context_and_hook_alive(device):
    x = tp.ones(2, device=device, requires_grad=True)
    y = Mul.apply(x)
    ctx_ref = weakref.ref(y.grad_fn._py_ctx)
    calls = []

    def hook(grad_inputs, grad_outputs):
        calls.append(None)

    handle = y.grad_fn.register_hook(hook)
    z = y.sum()
    del y
    gc.collect()
    assert ctx_ref() is not None
    z.backward(retain_graph=True)
    assert calls == [None]
    assert x.grad.tolist() == [2.0, 2.0]
    del z
    assert ctx_ref() is None
    handle.remove()
    handle.remove()
