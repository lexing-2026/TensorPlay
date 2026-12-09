"""Automatic FSDP wrapping policies and the wrap context."""

import copy

import pytest

import tensorplay as tp
from tensorplay.distributed.fsdp import wrap as wrap_module


class Recorder(tp.nn.Module):
    def __init__(self, module, **kwargs):
        super().__init__()
        self.wrapped = module
        self.kwargs = kwargs

    def forward(self, *args, **kwargs):
        return self.wrapped(*args, **kwargs)


def linear():
    return tp.nn.Linear(2, 2)


# --- simple policies -------------------------------------------------------

def test_always_wrap_accepts_everything():
    assert wrap_module.always_wrap_policy() is True
    assert wrap_module.always_wrap_policy(linear(), recurse=False) is True


def test_the_module_policy_wraps_on_the_leaf_decision():
    policy = wrap_module.ModuleWrapPolicy({tp.nn.Linear})

    assert policy(linear(), recurse=False) is True
    assert policy(tp.nn.ReLU(), recurse=False) is False
    assert policy(tp.nn.ReLU(), recurse=True) is True


def test_the_module_policy_representation_lists_its_classes():
    policy = wrap_module.ModuleWrapPolicy({tp.nn.Linear})

    assert "Linear" in repr(policy)


def test_transformer_and_module_policies_agree():
    module = linear()

    assert wrap_module.transformer_auto_wrap_policy(
        module, False, 0, {tp.nn.Linear}
    ) is True
    assert wrap_module._wrap_module_cls_individually(
        module, (tp.nn.Linear,), False
    ) is True


def test_the_lambda_policy_calls_the_function_on_leaves():
    policy = lambda module: isinstance(module, tp.nn.Linear)

    assert wrap_module.lambda_auto_wrap_policy(
        linear(), False, 0, policy
    ) is True
    assert wrap_module.lambda_auto_wrap_policy(tp.nn.ReLU(), False, 0, policy) is False
    assert wrap_module.lambda_auto_wrap_policy(tp.nn.ReLU(), True, 0, policy) is True


def test_the_or_policy_matches_any_policy():
    policies = [wrap_module.always_wrap_policy, wrap_module.size_based_auto_wrap_policy]

    assert wrap_module._or_policy(
        linear(), False, 0, policies
    ) is True


# --- size-based policy -----------------------------------------------------

def test_small_modules_are_not_wrapped():
    assert wrap_module.size_based_auto_wrap_policy(
        linear(), False, 10, min_num_params=100
    ) is False


def test_large_modules_are_wrapped():
    assert wrap_module.size_based_auto_wrap_policy(
        linear(), False, 100, min_num_params=100
    ) is True


def test_leaf_forced_modules_are_skipped_on_recurse():
    assert wrap_module.size_based_auto_wrap_policy(
        tp.nn.MultiheadAttention(2, 2), True, 100, min_num_params=1
    ) is False


def test_excluded_containers_are_skipped_on_leaf_decision():
    assert wrap_module.size_based_auto_wrap_policy(
        tp.nn.ModuleList([linear()]), False, 100, min_num_params=1
    ) is False


def test_the_force_leaf_set_can_be_overridden():
    assert wrap_module.size_based_auto_wrap_policy(
        tp.nn.ReLU(), True, 100, min_num_params=1
    ) is True
    assert wrap_module.size_based_auto_wrap_policy(
        tp.nn.ReLU(), True, 100, min_num_params=1, force_leaf_modules={tp.nn.ReLU}
    ) is False


# --- custom policy ---------------------------------------------------------

def test_a_custom_policy_wraps_true_decisions():
    model = tp.nn.Sequential(linear(), tp.nn.ReLU())
    policy = wrap_module.CustomPolicy(lambda module: isinstance(module, tp.nn.Linear))

    result = policy._run_policy(model, set(), {"lr": 1})

    assert result == {model[0]: {"lr": 1}}


def test_a_custom_policy_merges_configuration_mappings():
    model = tp.nn.Sequential(linear())
    policy = wrap_module.CustomPolicy(
        lambda module: {"mixed_precision": None}
        if isinstance(module, tp.nn.Linear)
        else False
    )

    result = policy._run_policy(model, set(), {"lr": 1})

    assert result[model[0]] == {"lr": 1, "mixed_precision": None}


def test_an_empty_mapping_means_no_wrapping():
    policy = wrap_module.CustomPolicy(lambda module: {})

    assert policy._run_policy(tp.nn.Sequential(linear()), set(), {}) == {}


def test_an_invalid_policy_decision_is_rejected():
    policy = wrap_module.CustomPolicy(lambda module: "nope")

    with pytest.raises(ValueError, match="must return"):
        policy._run_policy(tp.nn.Sequential(linear()), set(), {})


def test_the_module_policy_skips_ignored_and_root_modules():
    model = tp.nn.Sequential(linear(), linear())
    policy = wrap_module.ModuleWrapPolicy({tp.nn.Linear})

    result = policy._run_policy(model, {model[1]}, {})

    assert result == {model[0]: {}}


# --- tree helpers ----------------------------------------------------------

def test_a_post_order_pass_replaces_leaves():
    model = tp.nn.Sequential(tp.nn.ReLU(), tp.nn.Sequential(tp.nn.ReLU()))

    def wrap_leaf(module):
        return Recorder(module) if isinstance(module, tp.nn.ReLU) else None

    result = wrap_module._post_order_apply(model, wrap_leaf)

    assert result is model
    assert isinstance(model[0], Recorder)
    assert isinstance(model[1][0], Recorder)


def test_a_post_order_pass_ignores_the_root_replacement():
    model = tp.nn.ReLU()

    result = wrap_module._post_order_apply(model, lambda module: Recorder(module))

    assert result is model
    assert not isinstance(model, Recorder)


def test_a_wrap_function_only_targets_configured_modules():
    model = tp.nn.Sequential(linear())
    calls = []

    fn = wrap_module._construct_wrap_fn(
        model, {model[0]: {"tag": 1}}, lambda module, **kwargs: calls.append((module, kwargs))
    )

    assert fn(model) is None
    assert fn(model[0]) is None
    assert calls == [(model[0], {"tag": 1})]

    fn_target = wrap_module._construct_wrap_fn(
        model, {model[0]: {}}, lambda module, **kwargs: ("wrapped", module)
    )
    assert fn_target(model) is None
    assert fn_target(model[0]) == ("wrapped", model[0])


def test_mixed_precision_overrides_only_selected_classes():
    model = tp.nn.Sequential(tp.nn.Linear(2, 2), tp.nn.ReLU())
    targets = {}

    result = wrap_module._run_mixed_precision_override_policy(
        model,
        {tp.nn.Linear},
        set(),
        {"mixed_precision": "fp16"},
        targets,
    )

    assert result[model[0]]["mixed_precision"] is None
    assert model[0] in result
    assert model[1] not in result


def test_mixed_precision_skips_ignored_modules():
    model = tp.nn.Sequential(tp.nn.Linear(2, 2))

    result = wrap_module._run_mixed_precision_override_policy(
        model, {tp.nn.Linear}, {model[0]}, {}, {}
    )

    assert result == {}


# --- explicit wrapping -----------------------------------------------------

def test_wrap_is_inert_outside_a_context():
    module = linear()

    assert wrap_module.wrap(module) is module


def test_a_wrap_context_wraps_modules():
    module = linear()

    with wrap_module.enable_wrap(wrapper_cls=Recorder, tag="x"):
        wrapped = wrap_module.wrap(module)

    assert isinstance(wrapped, Recorder)
    assert wrapped.kwargs == {"tag": "x"}
    assert wrapped.wrapped is module


def test_explicit_arguments_override_context_options():
    module = linear()

    with wrap_module.enable_wrap(wrapper_cls=Recorder, tag="x"):
        wrapped = wrap_module.wrap(module, tag="y")

    assert wrapped.kwargs == {"tag": "y"}


def test_nested_contexts_are_rejected():
    with wrap_module.enable_wrap(wrapper_cls=Recorder):
        with pytest.raises(RuntimeError, match="nested"):
            with wrap_module.enable_wrap(wrapper_cls=Recorder):
                pass


def test_the_context_restores_the_previous_state():
    module = linear()

    with wrap_module.enable_wrap(wrapper_cls=Recorder):
        assert wrap_module._ConfigAutoWrap.in_autowrap_context is True

    assert wrap_module._ConfigAutoWrap.in_autowrap_context is False
    assert wrap_module.wrap(module) is module


def test_a_missing_wrapper_class_is_rejected():
    with pytest.raises(AssertionError, match="wrapper_cls"):
        wrap_module._ConfigAutoWrap.enable_autowrap_context({})
    with pytest.raises(AssertionError, match="wrapper_cls"):
        wrap_module._wrap(linear(), None)


def test_wrap_overrides_are_merged():
    module = linear()
    module._wrap_overrides = {"tag": "override"}

    wrapped = wrap_module._wrap(module, Recorder, tag="default")

    assert wrapped.kwargs == {"tag": "override"}


# --- recursive wrapping ----------------------------------------------------

def test_recursive_wrapping_replaces_children():
    model = tp.nn.Sequential(linear(), tp.nn.ReLU())

    wrapped, numel = wrap_module._recursive_wrap(
        model,
        wrap_module.always_wrap_policy,
        Recorder,
        set(),
        set(),
    )

    assert isinstance(wrapped, Recorder)
    assert isinstance(wrapped.wrapped[0], Recorder)
    assert numel > 0


def test_only_wrapping_children_leaves_the_root_alone():
    model = tp.nn.Sequential(linear())

    wrapped, _ = wrap_module._recursive_wrap(
        model,
        wrap_module.always_wrap_policy,
        Recorder,
        set(),
        set(),
        only_wrap_children=True,
    )

    assert wrapped is model
    assert isinstance(model[0], Recorder)


def test_already_wrapped_modules_are_rejected():
    model = tp.nn.Sequential(Recorder(linear()))

    with pytest.raises(AssertionError, match="already wrapped"):
        wrap_module._recursive_wrap(
            model,
            wrap_module.always_wrap_policy,
            Recorder,
            set(),
            set(),
        )


def test_recursive_wrapping_requires_a_policy_and_wrapper():
    with pytest.raises(AssertionError, match="auto_wrap_policy"):
        wrap_module._recursive_wrap(linear(), None, Recorder, set(), set())

    with pytest.raises(AssertionError, match="wrapper_cls"):
        wrap_module._recursive_wrap(
            linear(), wrap_module.always_wrap_policy, None, set(), set()
        )
