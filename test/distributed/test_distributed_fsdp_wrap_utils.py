"""Module selection helpers used by automatic wrapping."""

import warnings

import pytest

import tensorplay as tp
from tensorplay.distributed.fsdp import _wrap_utils
from tensorplay.distributed.fsdp.wrap import ModuleWrapPolicy


class Recorder(tp.nn.Module):
    def __init__(self, module, **kwargs):
        super().__init__()
        self.wrapped = module
        self.kwargs = kwargs


def linear():
    return tp.nn.Linear(2, 2)


# --- post-order module listing --------------------------------------------

def test_children_come_before_their_parents():
    model = tp.nn.Sequential(linear(), tp.nn.Sequential(tp.nn.ReLU()))

    names = [name for name, _ in _wrap_utils._get_post_order_named_modules(model)]

    assert names[-1] == ""
    assert names.index("0") < names.index("")
    assert names.index("1.0") < names.index("1")


def test_a_shared_module_is_listed_once():
    shared = linear()
    model = tp.nn.Sequential(shared, shared)

    names = [name for name, _ in _wrap_utils._get_post_order_named_modules(model)]

    assert names.count("0") == 1
    assert names.count("1") == 0


def test_a_single_module_lists_itself():
    module = linear()

    assert _wrap_utils._get_post_order_named_modules(module) == [("", module)]


# --- parameter name resolution --------------------------------------------

def test_parameter_names_are_qualified_by_module_path():
    model = tp.nn.Sequential(linear())

    result = _wrap_utils._get_managed_param_to_fqn(model, root_prefix="root")

    assert set(result.values()) == {"root.0.weight", "root.0.bias"}


def test_ignored_parameters_are_removed():
    module = linear()
    ignored = {module.weight}

    result = _wrap_utils._get_managed_param_to_fqn(module, ignored_params=ignored)

    assert list(result.values()) == ["bias"]


def test_a_visited_module_is_not_revisited():
    shared = linear()
    model = tp.nn.Sequential(shared, shared)
    visited = set()

    result = _wrap_utils._get_managed_param_to_fqn(
        model, visited_modules=visited
    )

    assert "1" not in result.values()
    assert len(result) == 2


def test_parameters_of_a_leaf_are_named_directly():
    module = linear()

    result = _wrap_utils._get_managed_param_to_fqn(module)

    assert result[module.weight] == "weight"
    assert result[module.bias] == "bias"


# --- frozen parameter validation ------------------------------------------

def test_mixed_requires_grad_values_are_rejected():
    module = linear()
    module.weight.requires_grad_(False)

    with pytest.raises(ValueError, match="mixed requires_grad"):
        _wrap_utils._validate_frozen_params(
            module, modules_to_wrap={module}, use_orig_params=False
        )


def test_mixed_requires_grad_values_only_warn_with_orig_params():
    module = linear()
    module.weight.requires_grad_(False)

    with pytest.warns(UserWarning, match="mixed requires_grad"):
        _wrap_utils._validate_frozen_params(
            module, modules_to_wrap={module}, use_orig_params=True
        )


def test_uniform_parameters_are_accepted():
    module = linear()

    _wrap_utils._validate_frozen_params(module, modules_to_wrap={module})


def test_a_fully_frozen_module_is_accepted():
    module = linear()
    for parameter in module.parameters():
        parameter.requires_grad_(False)

    _wrap_utils._validate_frozen_params(module, modules_to_wrap={module})


def test_modules_outside_the_wrap_set_are_skipped():
    module = linear()
    module.weight.requires_grad_(False)

    _wrap_utils._validate_frozen_params(module, modules_to_wrap=set())


# --- mixed precision warning ----------------------------------------------

def test_overridden_classes_produce_a_warning():
    with pytest.warns(UserWarning, match="Mixed precision was disabled"):
        _wrap_utils._warn_on_overridden_mixed_precision({tp.nn.Linear})


def test_no_overrides_produce_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _wrap_utils._warn_on_overridden_mixed_precision(set())


# --- nested wrapping check -------------------------------------------------

def test_a_plain_tree_has_no_nested_sharding(monkeypatch):
    monkeypatch.setattr(
        _wrap_utils, "_get_module_fsdp_state", lambda module: None
    )

    _wrap_utils._check_nested_wrapping(tp.nn.Sequential(linear()))


def test_an_already_sharded_module_is_rejected(monkeypatch):
    model = tp.nn.Sequential(linear())
    monkeypatch.setattr(
        _wrap_utils,
        "_get_module_fsdp_state",
        lambda module: object() if module is model[0] else None,
    )

    with pytest.raises(ValueError, match="existing sharding"):
        _wrap_utils._check_nested_wrapping(model)


# --- automatic wrapping ----------------------------------------------------

def test_a_policy_wraps_selected_modules(monkeypatch):
    monkeypatch.setattr(
        _wrap_utils, "_get_module_fsdp_state", lambda module: None
    )
    model = tp.nn.Sequential(linear(), tp.nn.ReLU())

    result = _wrap_utils._auto_wrap(
        model,
        ModuleWrapPolicy({tp.nn.Linear}),
        set(),
        set(),
        {},
        Recorder,
    )

    assert result is model
    assert isinstance(model[0], Recorder)
    assert not isinstance(model[1], Recorder)


def test_a_callable_policy_wraps_only_children(monkeypatch):
    monkeypatch.setattr(
        _wrap_utils, "_get_module_fsdp_state", lambda module: None
    )
    model = tp.nn.Sequential(tp.nn.ReLU())

    result = _wrap_utils._auto_wrap(
        model,
        lambda module, recurse, nonwrapped_numel: True,
        set(),
        set(),
        {},
        Recorder,
    )

    assert result is model
    assert isinstance(model[0], Recorder)
    assert not isinstance(model, Recorder)
