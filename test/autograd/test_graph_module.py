"""The saved-tensor hook context.

``saved_tensors_hooks`` interposes a pack step when a node stores a value
for its backward pass and an unpack step when the value is read back.  The
context covers the values stored while it is active, exactly one pack per
stored slot and one unpack when the slot is read, and only the innermost
context is consulted.  ``save_on_cpu`` is the shipped pack/unpack pair that
moves device values to host memory.
"""
import pytest

import tensorplay as tp
from tensorplay.autograd import Function

DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


class Square(Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * x

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return 2 * x * grad


@pytest.mark.parametrize("device", DEVICES)
def test_pack_runs_for_every_value_a_node_stores(device):
    packed = []

    def pack(tensor):
        packed.append(tuple(tensor.shape))
        return tensor.clone()

    x = tp.randn(3, device=device, requires_grad=True)
    with tp.autograd.graph.saved_tensors_hooks(pack, lambda p: p):
        x * x
    assert packed == [(3,), (3,)]


@pytest.mark.parametrize("device", DEVICES)
def test_unpack_runs_once_for_every_stored_value(device):
    unpacked = []

    def unpack(tensor):
        unpacked.append(tuple(tensor.shape))
        return tensor

    x = tp.randn(3, device=device, requires_grad=True)
    with tp.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), unpack):
        product = x * x
    product.sum().backward()
    assert unpacked == [(3,), (3,)]
    assert x.grad.tolist() == (2 * x).tolist()


def test_a_pack_hook_may_hand_an_opaque_object_to_the_unpack_hook():
    opened = []

    def pack(tensor):
        return ("box", tensor.clone())

    def unpack(box):
        opened.append(box[0])
        return box[1]

    x = tp.randn(3, requires_grad=True)
    with tp.autograd.graph.saved_tensors_hooks(pack, unpack):
        product = x * x
    product.sum().backward()
    assert opened
    assert set(opened) == {"box"}
    assert tp.allclose(x.grad, 2 * x)


def test_the_same_tensor_stored_twice_is_packed_twice():
    packed = []

    def pack(tensor):
        packed.append(tensor.tolist())
        return tensor.clone()

    x = tp.ones(3, requires_grad=True)
    with tp.autograd.graph.saved_tensors_hooks(pack, lambda p: p):
        x * x
    assert packed == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]


def test_the_innermost_context_supplies_the_hooks():
    log = []

    def outer_pack(tensor):
        log.append("outer pack")
        return tensor.clone()

    def outer_unpack(tensor):
        log.append("outer unpack")
        return tensor

    def inner_pack(tensor):
        log.append("inner pack")
        return tensor.clone()

    def inner_unpack(tensor):
        log.append("inner unpack")
        return tensor

    with tp.autograd.graph.saved_tensors_hooks(outer_pack, outer_unpack):
        with tp.autograd.graph.saved_tensors_hooks(inner_pack, inner_unpack):
            x = tp.randn(3, requires_grad=True)
            product = x * x
        product.sum().backward()
    assert log == ["inner pack", "inner pack", "inner unpack", "inner unpack"]


def test_hooks_stop_applying_when_the_context_exits():
    packed = []

    def pack(tensor):
        packed.append(1)
        return tensor.clone()

    x = tp.ones(3, requires_grad=True)
    with tp.autograd.graph.saved_tensors_hooks(pack, lambda p: p):
        inside = x * x
    outside = x * x
    assert packed == [1, 1]
    assert tp.autograd.graph._hook_stack == []
    assert inside.grad_fn is not None and outside.grad_fn is not None


def test_an_error_in_the_body_leaves_no_hooks_installed():
    x = tp.ones(3, requires_grad=True)
    with pytest.raises(RuntimeError, match="body failed"):
        with tp.autograd.graph.saved_tensors_hooks(lambda t: t, lambda p: p):
            raise RuntimeError("body failed")
    assert tp.autograd.graph._hook_stack == []


def test_an_error_in_a_pack_hook_surfaces_and_leaves_no_hooks():
    def pack(tensor):
        raise ValueError("pack failed")

    x = tp.randn(3, requires_grad=True)
    with pytest.raises(ValueError, match="pack failed"):
        with tp.autograd.graph.saved_tensors_hooks(pack, lambda p: p):
            x * x
    assert tp.autograd.graph._hook_stack == []


def test_an_error_in_an_unpack_hook_surfaces_from_backward():
    def unpack(tensor):
        raise RuntimeError("unpack failed")

    x = tp.randn(3, requires_grad=True)
    with pytest.raises(RuntimeError, match="unpack failed"):
        with tp.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), unpack):
            product = x * x
        product.sum().backward()
    assert tp.autograd.graph._hook_stack == []


@pytest.mark.parametrize("device", DEVICES)
def test_values_a_custom_function_stores_go_through_the_hooks(device):
    packed = []
    unpacked = []

    def pack(tensor):
        packed.append(tuple(tensor.shape))
        return tensor.clone()

    def unpack(tensor):
        unpacked.append(tuple(tensor.shape))
        return tensor

    x = tp.randn(3, device=device, requires_grad=True)
    with tp.autograd.graph.saved_tensors_hooks(pack, unpack):
        result = Square.apply(x)
    result.sum().backward()
    assert packed == [(3,)]
    assert unpacked == [(3,)]
    assert tp.allclose(x.grad, 2 * x)


def test_saved_tensor_hooks_names_the_same_context():
    module = tp.autograd.graph
    assert module.saved_tensor_hooks is module.saved_tensors_hooks


def test_the_graph_module_exposes_its_public_names():
    exported = set(tp.autograd.graph.__all__)
    assert {
        "Node",
        "disable_saved_tensors_hooks",
        "register_multi_grad_hook",
        "saved_tensors_hooks",
        "save_on_cpu",
    } <= exported


@pytest.mark.parametrize("device", DEVICES)
def test_save_on_cpu_keeps_the_gradient_on_the_tensor_device(device):
    x = tp.randn(4, device=device, requires_grad=True)
    with tp.autograd.graph.save_on_cpu():
        product = x * x
        exponent = x.exp()
    product.sum().backward()
    assert str(x.grad.device) == str(x.device)
    assert tp.allclose(x.grad, 2 * x)
    x.grad = None
    exponent.sum().backward()
    assert str(x.grad.device) == str(x.device)
    assert tp.allclose(x.grad, x.exp())


def test_save_on_cpu_round_trips_a_cpu_tensor_without_changing_it():
    x = tp.ones(4, requires_grad=True)
    with tp.autograd.graph.save_on_cpu():
        product = x * x
    product.sum().backward()
    assert x.grad.tolist() == [2.0, 2.0, 2.0, 2.0]


@pytest.mark.skipif(not tp.cuda.is_available(), reason="needs CUDA")
def test_save_on_cpu_packs_host_copies_of_device_values():
    value = tp.randn(4, device="cuda")
    with tp.autograd.graph.save_on_cpu():
        pack, unpack = tp.autograd.graph._hook_stack[-1]
        packed = pack(value)
        assert str(packed[0].device) == "cpu"
        restored = unpack(packed)
        assert str(restored.device) == str(value.device)
        assert restored.tolist() == value.tolist()


def test_nested_contexts_unwind_back_to_the_outer_pair():
    outer_calls = []

    def outer_pack(tensor):
        outer_calls.append("pack")
        return tensor.clone()

    def inner_pack(tensor):
        return tensor.clone()

    x = tp.ones(3, requires_grad=True)
    with tp.autograd.graph.saved_tensors_hooks(outer_pack, lambda p: p):
        with tp.autograd.graph.saved_tensors_hooks(inner_pack, lambda p: p):
            x * x
        assert len(outer_calls) == 0
        x * x
    assert len(outer_calls) == 2
    assert tp.autograd.graph._hook_stack == []


def test_disable_saved_tensors_hooks_suppresses_an_outer_pair():
    x = tp.randn(3, requires_grad=True)
    packs = []
    with tp.autograd.graph.saved_tensors_hooks(
            lambda t: (packs.append(1), t)[1], lambda t: t):
        with tp.autograd.graph.disable_saved_tensors_hooks():
            (Square.apply(x).sum()).backward()
    assert packs == []
    assert tp.allclose(x.grad, 2 * x)


def test_hooks_resume_after_a_disabled_block_exits():
    x = tp.randn(3, requires_grad=True)
    packs = []
    with tp.autograd.graph.saved_tensors_hooks(
            lambda t: (packs.append(1), t)[1], lambda t: t):
        with tp.autograd.graph.disable_saved_tensors_hooks():
            (Square.apply(x).sum()).backward()
        x.grad = None
        (Square.apply(x).sum()).backward()
    assert packs == [1]
