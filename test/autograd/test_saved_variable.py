import pytest

import tensorplay as tp


def test_inference_tensor_cannot_be_saved_for_backward():
    with tp.inference_mode():
        inf_t = tp.ones((4,), dtype=tp.float32)
    x = tp.ones((4,), dtype=tp.float32, requires_grad=True)
    with pytest.raises(RuntimeError, match="Inference tensors cannot be saved for backward"):
        _ = (x * inf_t).sum()


def test_saved_tensor_pack_hook_inplace_mutation_rejected():
    x = tp.ones((4,), dtype=tp.float32, requires_grad=True)

    def bad_pack(t):
        t.add_(1.0)
        return t

    with pytest.raises(RuntimeError, match="pack hook is modifying its input in place"):
        with tp.autograd.graph.saved_tensors_hooks(bad_pack, lambda packed: packed):
            _ = (x * x).sum()


def test_saved_tensor_pack_hook_runs_under_no_grad_and_preserves_gradients():
    seen_grad_enabled = []
    seen_requires_grad = []

    def pack(t):
        seen_grad_enabled.append(tp.is_grad_enabled())
        seen_requires_grad.append(t.requires_grad)
        return t.clone()

    def unpack(packed):
        return packed

    x = tp.tensor([2.0, 3.0, 4.0], requires_grad=True)
    with tp.autograd.graph.saved_tensors_hooks(pack, unpack):
        y = (x * x).sum()
    y.backward()

    assert seen_grad_enabled and all(flag is False for flag in seen_grad_enabled)
    assert seen_requires_grad and all(flag is False for flag in seen_requires_grad)
    assert tp.allclose(x.grad, tp.tensor([4.0, 6.0, 8.0]))
