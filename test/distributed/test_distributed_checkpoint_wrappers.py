"""Activation checkpointing wrappers and the composable checkpoint API."""

import pytest

import tensorplay as tp
import tensorplay.distributed._composable.checkpoint_activation as checkpoint_activation
from tensorplay.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    ActivationWrapper,
    CheckpointImpl,
    CheckpointWrapper,
    OffloadWrapper,
    apply_activation_checkpointing,
    checkpoint_wrapper,
    offload_wrapper,
)
from tensorplay.distributed._composable.checkpoint_activation import _no_hook


class _Scaled(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = tp.nn.Linear(2, 2)

    def forward(self, value, scale=1.0):
        return self.linear(value) * scale


# --- wrapping --------------------------------------------------------------

def test_the_default_implementation_is_non_reentrant():
    wrapper = checkpoint_wrapper(tp.nn.Linear(2, 2))

    assert isinstance(wrapper, CheckpointWrapper)
    assert wrapper.checkpoint_impl is CheckpointImpl.NO_REENTRANT


def test_a_wrapped_module_still_computes_and_backpropagates():
    module = tp.nn.Linear(2, 2)
    wrapper = checkpoint_wrapper(module)
    value = tp.ones((1, 2), requires_grad=True)

    output = wrapper(value)
    output.sum().backward()

    assert output.shape == (1, 2)
    assert module.weight.grad is not None


def test_a_reentrant_wrapper_packs_keyword_arguments():
    wrapper = checkpoint_wrapper(
        _Scaled(), checkpoint_impl=CheckpointImpl.REENTRANT
    )

    output = wrapper(tp.ones((1, 2)), scale=3.0)

    assert output.shape == (1, 2)


def test_a_custom_checkpoint_function_receives_the_module():
    calls = []

    def fake_checkpoint(module, *args, **kwargs):
        calls.append((module, args, kwargs))
        return module(*args, **kwargs)

    module = _Scaled()
    wrapper = checkpoint_wrapper(module, checkpoint_fn=fake_checkpoint)
    value = tp.ones((1, 2))

    wrapper(value, scale=2.0)

    assert calls[0][0] is module
    assert calls[0][1] == (value,)
    assert calls[0][2] == {"scale": 2.0}


def test_attributes_forward_to_the_wrapped_module():
    wrapper = checkpoint_wrapper(tp.nn.Linear(3, 2))

    assert wrapper.in_features == 3
    assert wrapper.out_features == 2


def test_indexing_forwards_to_the_wrapped_sequence():
    wrapper = checkpoint_wrapper(tp.nn.Sequential(tp.nn.Linear(2, 2), tp.nn.ReLU()))

    assert isinstance(wrapper[0], tp.nn.Linear)


def test_the_parameter_prefix_is_hidden():
    module = tp.nn.Sequential(tp.nn.Linear(2, 2), tp.nn.Linear(2, 2))
    wrapper = checkpoint_wrapper(module)

    names = [name for name, _ in wrapper.named_parameters()]

    assert names == [name for name, _ in module.named_parameters()]


def test_the_state_dict_prefix_is_hidden():
    module = tp.nn.Linear(2, 2)
    wrapper = checkpoint_wrapper(module)

    assert set(wrapper.state_dict()) == set(module.state_dict())


def test_a_plain_state_dict_loads_through_the_pre_hook():
    module = tp.nn.Linear(2, 2)
    wrapper = checkpoint_wrapper(tp.nn.Linear(2, 2))
    plain = module.state_dict()

    wrapper.load_state_dict(plain)

    assert tp.allclose(
        wrapper._checkpoint_wrapped_module.weight, module.weight
    )


def test_the_base_wrapper_cannot_be_instantiated():
    with pytest.raises(TypeError):
        ActivationWrapper(tp.nn.Linear(2, 2))


def test_an_offload_wrapper_forwards_calls():
    module = tp.nn.Linear(2, 2)
    wrapper = offload_wrapper(module)

    assert isinstance(wrapper, OffloadWrapper)
    assert wrapper(tp.ones((1, 2))).shape == (1, 2)


# --- automatic application ------------------------------------------------

def test_matching_children_are_wrapped():
    module = tp.nn.Sequential(tp.nn.Linear(2, 2), tp.nn.ReLU())

    apply_activation_checkpointing(
        module, check_fn=lambda child: isinstance(child, tp.nn.Linear)
    )

    assert isinstance(module[0], CheckpointWrapper)
    assert isinstance(module[1], tp.nn.ReLU)


def test_the_root_module_is_never_wrapped():
    module = tp.nn.Linear(2, 2)

    apply_activation_checkpointing(module)

    assert not isinstance(module, CheckpointWrapper)


def test_a_wrap_policy_takes_precedence_over_the_predicate():
    module = tp.nn.Sequential(tp.nn.Linear(2, 2), tp.nn.ReLU())
    seen = []

    def policy(child, name, depth):
        seen.append((name, depth))
        return name == "1"

    apply_activation_checkpointing(
        module, check_fn=lambda child: True, auto_wrap_policy=policy
    )

    assert isinstance(module[0], tp.nn.Linear)
    assert isinstance(module[1], CheckpointWrapper)
    assert seen == [("0", -1), ("1", -1)]


def test_children_of_unwrapped_modules_are_visited():
    module = tp.nn.Sequential(tp.nn.Linear(2, 2))

    apply_activation_checkpointing(
        module, check_fn=lambda child: isinstance(child, tp.nn.Linear)
    )

    assert isinstance(module[0], CheckpointWrapper)


# --- composable checkpoint API --------------------------------------------

def test_the_composable_api_enables_checkpointing():
    module = tp.nn.Linear(2, 2)

    returned = checkpoint_activation.checkpoint(module)
    output = module(tp.ones((1, 2)))
    output.sum().backward()

    assert returned is module
    assert module.weight.grad is not None


def test_the_composable_state_records_the_arguments():
    module = tp.nn.Linear(2, 2)

    checkpoint_activation.checkpoint(module, preserve_rng_state=False)

    state = checkpoint_activation.checkpoint.state(module)
    assert state.enabled is True
    assert state.kwargs == {"preserve_rng_state": False, "use_reentrant": False}
    assert state.original_forward is not None
    assert state.wrapped_forward is not None


def test_enabling_twice_is_rejected():
    module = tp.nn.Linear(2, 2)
    checkpoint_activation.checkpoint(module)

    with pytest.raises(RuntimeError, match="already enabled"):
        checkpoint_activation.checkpoint(module)


def test_reentrant_checkpointing_is_not_supported():
    with pytest.raises(NotImplementedError, match="reentrant"):
        checkpoint_activation.checkpoint(tp.nn.Linear(2, 2), use_reentrant=True)


def test_unknown_keywords_are_rejected():
    with pytest.raises(ValueError, match="unexpected keyword"):
        checkpoint_activation.checkpoint(tp.nn.Linear(2, 2), bogus=1)


def test_a_non_module_is_rejected():
    with pytest.raises(TypeError, match="expects a module"):
        checkpoint_activation.checkpoint(3)


def test_disabling_the_hook_runs_the_original_forward():
    module = tp.nn.Linear(2, 2)
    checkpoint_activation.checkpoint(module)

    with _no_hook(module):
        assert checkpoint_activation.checkpoint.state(module).enabled is False
        output = module(tp.ones((1, 2)))

    assert checkpoint_activation.checkpoint.state(module).enabled is True
    assert output.shape == (1, 2)


def test_state_is_created_lazily_per_module():
    first = tp.nn.Linear(2, 2)
    second = tp.nn.Linear(2, 2)

    assert checkpoint_activation.checkpoint.state(first) is not checkpoint_activation.checkpoint.state(second)
