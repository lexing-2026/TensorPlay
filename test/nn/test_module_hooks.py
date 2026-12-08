"""Hooks attached to a module or to every module.

A module can be observed and modified through several hook families.  Forward
pre-hooks rewrite the arguments, forward hooks rewrite the result, full
backward pre-hooks rewrite the incoming gradient and full backward hooks
rewrite the outgoing gradient.  Global variants apply to every module reached
during a call and run before the local ones.  A separate family observes the
state dictionary and the contents of the incompatible-key report, and
registration hooks observe new submodules, parameters and buffers.

The checks below drive each family independently and then exercise the points
where they interact: ordering, replacement, error propagation and removal.
"""

from collections import namedtuple

import pytest

import tensorplay as tp
from tensorplay.nn.modules import module as module_hooks


class _Scaled(tp.nn.Module):
    """Multiply the input by ``factor``, ignoring extra keyword arguments."""

    def __init__(self, factor=3.0):
        super().__init__()
        self.factor = factor

    def forward(self, x, shift=None):
        out = x * self.factor
        if shift is not None:
            out = out + shift
        return out


class _Pair(tp.nn.Module):
    """Take two positional values so a hook can see a multi-slot tuple."""

    def forward(self, x, scale):
        return x * scale


class _Speechless(tp.nn.Module):
    def forward(self, x):
        raise RuntimeError("forward failed")


def _ones(shape=(2, 2), requires_grad=False):
    return tp.ones(shape, requires_grad=requires_grad)


# ---------------------------------------------------------------------------
# forward pre-hooks
# ---------------------------------------------------------------------------


def test_forward_pre_hook_sees_the_positional_arguments():
    module = _Pair()
    seen = []
    module.register_forward_pre_hook(lambda m, args: seen.append(args))

    module(_ones(), 4.0)

    assert len(seen) == 1
    assert isinstance(seen[0], tuple)
    assert len(seen[0]) == 2


def test_forward_pre_hook_may_replace_the_input():
    module = _Scaled()
    module.register_forward_pre_hook(lambda m, args: (args[0] * 0,))
    out = module(_ones())
    assert bool((out == 0).all())


def test_forward_pre_hook_may_return_a_bare_value():
    module = _Scaled()
    module.register_forward_pre_hook(lambda m, args: args[0] * 0 + 1)
    out = module(_ones())
    assert bool((out == 3).all())


def test_forward_pre_hook_returning_none_keeps_the_input():
    module = _Scaled()
    module.register_forward_pre_hook(lambda m, args: None)
    out = module(_ones())
    assert bool((out == 3).all())


def test_forward_pre_hook_with_kwargs_may_edit_keywords():
    module = _Scaled()
    seen = []

    def hook(m, args, kwargs):
        seen.append(dict(kwargs))
        kwargs["shift"] = kwargs["shift"] * 0
        return args, kwargs

    module.register_forward_pre_hook(hook, with_kwargs=True)
    out = module(_ones(), shift=_ones() * 5)

    assert seen[0]["shift"].shape == (2, 2)
    assert bool((out == 3).all())


def test_forward_pre_hook_with_kwargs_rejects_a_foreign_return():
    module = _Scaled()
    module.register_forward_pre_hook(lambda m, args, kwargs: 5, with_kwargs=True)

    with pytest.raises(RuntimeError, match="must return None or a tuple"):
        module(_ones())


def test_forward_pre_hooks_run_in_registration_order():
    module = _Scaled()
    order = []
    module.register_forward_pre_hook(lambda m, args: order.append("first"))
    module.register_forward_pre_hook(lambda m, args: order.append("second"))
    module.register_forward_pre_hook(
        lambda m, args: order.append("prepended"), prepend=True
    )

    module(_ones())

    assert order == ["prepended", "first", "second"]


def test_forward_pre_hook_can_remove_itself_while_running():
    module = _Scaled()
    calls = []
    handle = None

    def hook(m, args):
        calls.append(1)
        handle.remove()

    handle = module.register_forward_pre_hook(hook)
    module(_ones())
    module(_ones())

    assert calls == [1]
    assert not module._forward_pre_hooks


# ---------------------------------------------------------------------------
# forward hooks
# ---------------------------------------------------------------------------


def test_forward_hook_observes_input_and_output():
    module = _Scaled()
    seen = []
    module.register_forward_hook(lambda m, args, out: seen.append((args, out)))

    result = module(_ones())

    assert len(seen) == 1
    args, out = seen[0]
    assert isinstance(args, tuple) and len(args) == 1
    assert out is result


def test_forward_hook_return_value_replaces_the_output():
    module = _Scaled()
    module.register_forward_hook(lambda m, args, out: out * 0 + 7.0)
    assert bool((module(_ones()) == 7.0).all())


def test_forward_hook_with_kwargs_sees_the_keywords():
    module = _Scaled()
    seen = []
    module.register_forward_hook(
        lambda m, args, kwargs, out: seen.append(sorted(kwargs)), with_kwargs=True
    )

    module(_ones(), shift=_ones())

    assert seen == [["shift"]]


def test_forward_hooks_chain_their_results():
    module = _Scaled()
    module.register_forward_hook(lambda m, args, out: out + 1.0)
    module.register_forward_hook(lambda m, args, out: out * 2.0)

    assert bool((module(_ones()) == 8.0).all())


def test_forward_hooks_run_in_registration_order():
    module = _Scaled()
    order = []
    module.register_forward_hook(lambda m, args, out: order.append("first"))
    module.register_forward_hook(lambda m, args, out: order.append("second"))
    module.register_forward_hook(
        lambda m, args, out: order.append("prepended"), prepend=True
    )

    module(_ones())

    assert order == ["prepended", "first", "second"]


def test_forward_hook_exception_stops_later_hooks():
    module = _Scaled()
    order = []

    def failing(m, args, out):
        order.append("first")
        raise ValueError("hook failed")

    module.register_forward_hook(failing)
    module.register_forward_hook(lambda m, args, out: order.append("second"))

    with pytest.raises(ValueError, match="hook failed"):
        module(_ones())
    assert order == ["first"]


def test_always_called_hook_runs_when_forward_raises():
    module = _Speechless()
    calls = []
    module.register_forward_hook(lambda m, args, out: None)
    module.register_forward_hook(
        lambda m, args, out: calls.append("always"), always_call=True
    )

    with pytest.raises(RuntimeError, match="forward failed"):
        module(_ones())
    assert calls == ["always"]


def test_forward_hook_can_remove_itself_while_running():
    module = _Scaled()
    calls = []
    handle = None

    def hook(m, args, out):
        calls.append(1)
        handle.remove()

    handle = module.register_forward_hook(hook)
    module(_ones())
    module(_ones())

    assert calls == [1]
    assert not module._forward_hooks


# ---------------------------------------------------------------------------
# backward hooks
# ---------------------------------------------------------------------------


def test_full_backward_hook_reports_grad_input_and_grad_output():
    module = _Scaled()
    seen = []
    module.register_full_backward_hook(
        lambda m, grad_input, grad_output: seen.append((grad_input, grad_output))
    )

    value = _ones(requires_grad=True)
    module(value).sum().backward()

    assert len(seen) == 1
    grad_input, grad_output = seen[0]
    assert isinstance(grad_input, tuple) and len(grad_input) == 1
    assert isinstance(grad_output, tuple) and len(grad_output) == 1
    assert bool((grad_input[0] == 3.0).all())
    assert bool((grad_output[0] == 1.0).all())


def test_full_backward_hook_may_replace_the_input_gradient():
    module = _Scaled()
    module.register_full_backward_hook(
        lambda m, grad_input, grad_output: tuple(g * 2 for g in grad_input)
    )

    value = _ones(requires_grad=True)
    module(value).sum().backward()

    assert bool((value.grad == 6.0).all())


def test_full_backward_hook_returning_none_keeps_the_gradient():
    module = _Scaled()
    module.register_full_backward_hook(lambda m, grad_input, grad_output: None)

    value = _ones(requires_grad=True)
    module(value).sum().backward()

    assert bool((value.grad == 3.0).all())


def test_full_backward_pre_hook_may_replace_the_output_gradient():
    module = _Scaled()
    seen = []
    module.register_full_backward_pre_hook(
        lambda m, grad_output: (seen.append(grad_output), tuple(g * 0 for g in grad_output))[1]
    )

    value = _ones(requires_grad=True)
    module(value).sum().backward()

    assert len(seen) == 1
    assert bool((value.grad == 0).all())


def test_full_backward_hook_pads_non_tensor_slots_with_none():
    module = _Pair()
    seen = []
    module.register_full_backward_hook(
        lambda m, grad_input, grad_output: seen.append(grad_input)
    )

    value = _ones(requires_grad=True)
    module(value, 2.0).sum().backward()

    assert len(seen[0]) == 2
    assert seen[0][0] is not None
    assert seen[0][1] is None


def test_full_backward_hook_rejects_a_wrong_gradient_count():
    module = _Scaled()
    module.register_full_backward_hook(lambda m, grad_input, grad_output: ())

    value = _ones(requires_grad=True)
    with pytest.raises(RuntimeError, match="got 0, but expected 1"):
        module(value).sum().backward()


def test_full_backward_pre_hook_rejects_a_wrong_gradient_count():
    module = _Scaled()
    module.register_full_backward_pre_hook(lambda m, grad_output: ())

    value = _ones(requires_grad=True)
    with pytest.raises(RuntimeError, match="got 0, but expected 1"):
        module(value).sum().backward()


def test_backward_hook_warns_when_no_input_requires_grad():
    module = tp.nn.Linear(2, 2)
    calls = []
    module.register_full_backward_hook(
        lambda m, grad_input, grad_output: calls.append(grad_input)
    )

    with pytest.warns(UserWarning, match="Full backward hook is firing"):
        module(_ones()).sum().backward()

    assert len(calls) == 1


def test_backward_hook_warns_when_the_output_is_not_a_tensor():
    module = _Scaled()
    module.register_full_backward_hook(lambda m, grad_input, grad_output: None)
    module.register_forward_hook(lambda m, args, out: 5)

    with pytest.warns(UserWarning, match="should be a Tensor or a tuple"):
        module(_ones())


# ---------------------------------------------------------------------------
# global hooks
# ---------------------------------------------------------------------------


class _Net(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = tp.nn.Linear(2, 2)
        self.second = tp.nn.Linear(2, 2)

    def forward(self, x):
        return self.second(self.first(x))


def test_global_forward_hook_fires_for_every_reached_module():
    order = []
    handle = module_hooks.register_module_forward_hook(
        lambda m, args, out: order.append(type(m).__name__)
    )
    try:
        _Net()(_ones())
    finally:
        handle.remove()

    assert order == ["Linear", "Linear", "_Net"]


def test_global_forward_hooks_run_before_local_hooks():
    order = []
    module = _Scaled()
    handle = module_hooks.register_module_forward_hook(
        lambda m, args, out: order.append("global")
    )
    module.register_forward_hook(lambda m, args, out: order.append("local"))
    try:
        module(_ones())
    finally:
        handle.remove()

    assert order == ["global", "local"]


def test_global_forward_hook_may_replace_the_output():
    module = _Scaled()
    handle = module_hooks.register_module_forward_hook(
        lambda m, args, out: out * 0 + 1.0
    )
    try:
        assert bool((module(_ones()) == 1.0).all())
    finally:
        handle.remove()


def test_global_forward_pre_hook_may_replace_the_input():
    module = _Scaled()
    handle = module_hooks.register_module_forward_pre_hook(
        lambda m, args: (args[0] * 0,)
    )
    try:
        assert bool((module(_ones()) == 0).all())
    finally:
        handle.remove()


def test_global_forward_hook_with_kwargs_receives_them():
    module = _Scaled()
    seen = []
    handle = module_hooks.register_module_forward_hook(
        lambda m, args, kwargs, out: seen.append(sorted(kwargs)), with_kwargs=True
    )
    try:
        module(_ones(), shift=_ones())
    finally:
        handle.remove()

    assert seen == [["shift"]]


def test_global_always_called_hook_runs_when_forward_raises():
    calls = []
    handle = module_hooks.register_module_forward_hook(
        lambda m, args, out: calls.append(type(m).__name__), always_call=True
    )
    try:
        with pytest.raises(RuntimeError, match="forward failed"):
            _Speechless()(_ones())
    finally:
        handle.remove()

    assert calls == ["_Speechless"]


def test_global_backward_hooks_fire_and_can_be_removed():
    calls = []
    handle = module_hooks.register_module_full_backward_hook(
        lambda m, grad_input, grad_output: calls.append(type(m).__name__)
    )
    try:
        value = _ones(requires_grad=True)
        _Scaled()(value).sum().backward()
    finally:
        handle.remove()

    assert calls == ["_Scaled"]

    value = _ones(requires_grad=True)
    _Scaled()(value).sum().backward()
    assert calls == ["_Scaled"]


def test_global_backward_pre_hook_runs_before_the_local_one():
    order = []
    module = _Scaled()
    handle = module_hooks.register_module_full_backward_pre_hook(
        lambda m, grad_output: order.append("global")
    )
    module.register_full_backward_pre_hook(
        lambda m, grad_output: order.append("local")
    )
    try:
        value = _ones(requires_grad=True)
        module(value).sum().backward()
    finally:
        handle.remove()

    assert order == ["global", "local"]


def test_removing_a_global_hook_stops_further_calls():
    calls = []
    handle = module_hooks.register_module_forward_hook(
        lambda m, args, out: calls.append(1)
    )
    module = _Scaled()
    module(_ones())
    handle.remove()
    module(_ones())

    assert calls == [1]


# ---------------------------------------------------------------------------
# state dictionary hooks
# ---------------------------------------------------------------------------


def test_state_dict_pre_hook_receives_prefix_and_keep_vars():
    module = tp.nn.Linear(2, 2)
    seen = []
    module.register_state_dict_pre_hook(
        lambda m, prefix, keep_vars: seen.append((prefix, keep_vars))
    )

    module.state_dict()
    module.state_dict(keep_vars=True)

    assert seen == [("", False), ("", True)]


def test_state_dict_post_hook_sees_the_metadata():
    module = tp.nn.Linear(2, 2)
    seen = {}
    module.register_state_dict_post_hook(
        lambda m, destination, prefix, local_metadata: seen.update(local_metadata)
    )

    module.state_dict()

    assert "version" in seen


def test_public_state_dict_post_hook_must_return_none():
    module = tp.nn.Linear(2, 2)
    module.register_state_dict_post_hook(lambda m, d, prefix, meta: {"extra": 1})

    with pytest.raises(RuntimeError, match="must return None"):
        module.state_dict()


def test_load_state_dict_pre_hook_may_edit_the_checkpoint():
    source = tp.nn.Linear(2, 2)
    for parameter in source.parameters():
        parameter.data.fill_(2.0)

    destination = tp.nn.Linear(2, 2)

    def hook(module, state_dict, prefix, local_metadata, strict,
             missing_keys, unexpected_keys, error_msgs):
        state_dict["weight"] = state_dict["weight"] * 0

    destination.register_load_state_dict_pre_hook(hook)
    destination.load_state_dict(source.state_dict())

    assert bool((destination.weight == 0).all())
    assert bool((destination.bias == 2.0).all())


def test_load_state_dict_pre_hook_may_add_an_error():
    module = tp.nn.Linear(2, 2)

    def hook(module, state_dict, prefix, local_metadata, strict,
             missing_keys, unexpected_keys, error_msgs):
        error_msgs.append("custom failure")

    module.register_load_state_dict_pre_hook(hook)

    with pytest.raises(RuntimeError, match="custom failure"):
        module.load_state_dict({})


def test_load_state_dict_post_hook_sees_the_incompatible_keys():
    module = tp.nn.Linear(2, 2)
    seen = []
    module.register_load_state_dict_post_hook(
        lambda m, incompatible: seen.append(list(incompatible.missing_keys))
    )

    module.load_state_dict({}, strict=False)

    assert seen == [["weight", "bias"]]


# ---------------------------------------------------------------------------
# registration hooks
# ---------------------------------------------------------------------------


def test_module_registration_hook_sees_new_submodules():
    seen = []
    handle = module_hooks.register_module_module_registration_hook(
        lambda m, name, submodule: seen.append((name, type(submodule).__name__))
    )
    try:
        tp.nn.Sequential(tp.nn.Linear(2, 2), tp.nn.ReLU())
    finally:
        handle.remove()

    assert seen == [("0", "Linear"), ("1", "ReLU")]


def test_parameter_registration_hook_sees_new_parameters():
    seen = []
    handle = module_hooks.register_module_parameter_registration_hook(
        lambda m, name, parameter: seen.append((name, tuple(parameter.shape)))
    )

    class _Holder(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = tp.nn.Parameter(tp.ones(2, 3))

    try:
        _Holder()
    finally:
        handle.remove()

    assert seen == [("weight", (2, 3))]


def test_buffer_registration_hook_sees_new_buffers():
    seen = []
    handle = module_hooks.register_module_buffer_registration_hook(
        lambda m, name, buffer: seen.append((name, tuple(buffer.shape)))
    )

    class _Holder(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("running", tp.zeros(4))

    try:
        _Holder()
    finally:
        handle.remove()

    assert seen == [("running", (4,))]


# ---------------------------------------------------------------------------
# handle and serialization behaviour
# ---------------------------------------------------------------------------


def test_hooks_do_not_enter_the_state_dict():
    module = tp.nn.Linear(2, 2)
    module.register_forward_hook(lambda m, args, out: None)

    assert set(module.state_dict()) == {"weight", "bias"}


def test_handle_removal_can_be_scoped():
    module = _Scaled()
    with module.register_forward_hook(lambda m, args, out: out * 0 + 1.0):
        assert bool((module(_ones()) == 1.0).all())

    assert bool((module(_ones()) == 3.0).all())
    assert not module._forward_hooks


def test_deep_copy_keeps_hooks():
    import copy

    module = _Scaled()
    calls = []
    module.register_forward_hook(lambda m, args, out: calls.append(1))

    clone = copy.deepcopy(module)
    clone(_ones())

    assert calls == [1]


def test_hook_output_named_tuple_is_preserved():
    Output = namedtuple("Output", "content")

    class _Structured(tp.nn.Module):
        def forward(self, x):
            return Output((x, x * 2))

    module = _Structured()
    seen = []
    module.register_forward_hook(
        lambda m, args, out: seen.append(type(out).__name__)
    )

    result = module(_ones())

    assert type(result).__name__ == "Output"
    assert seen == ["Output"]
