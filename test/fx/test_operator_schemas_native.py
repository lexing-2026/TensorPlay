"""Call-signature inspection and argument normalization.

A graph node records the arguments of a call, not the call signature, so any
consumer that wants to know which parameter each argument belongs to has to
bind the recorded arguments against the operation's own signature.  These
tests cover that binding, the containers it produces, the type-matching helper
used to check that a recorded argument fits an annotation, and the guards that
refuse call forms a graph cannot represent.
"""

import inspect
import numbers
import operator
from typing import Any

import pytest

import tensorplay as tp
from tensorplay.graph import Graph, GraphModule, symbolic_trace
from tensorplay.graph.operator_schemas import (
    ArgsKwargsPair,
    _manual_overrides,
    _normalize_function_or_error,
    check_for_mutable_operation,
    create_type_hint,
    get_signature_for_operation,
    normalize_function,
    normalize_module,
    type_matches,
)


class Scaled(tp.nn.Module):
    def forward(self, x, scale=2.0):
        return x * scale


class Wrapped(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = Scaled()

    def forward(self, x):
        return self.inner(x)


def _with_default(a, b=2):
    return a + b


def _positional_only(a, /, b=2):
    return a + b


def _varargs(a, *rest):
    return a


# ---------------------------------------------------------------------------
# Function normalization
# ---------------------------------------------------------------------------


def test_defaults_are_materialized_as_keywords():
    result = normalize_function(_with_default, (1,))
    assert isinstance(result, ArgsKwargsPair)
    assert result.args == (1,)
    assert result.kwargs == {"b": 2}


def test_explicit_keyword_overrides_the_default():
    result = normalize_function(_with_default, (1,), {"b": 5})
    assert result == ArgsKwargsPair((1,), {"b": 5})


def test_keyword_only_form_promotes_positional_arguments():
    result = normalize_function(_with_default, (1,), normalize_to_only_use_kwargs=True)
    assert result.args == ()
    assert result.kwargs == {"a": 1, "b": 2}


def test_positional_only_parameters_stay_positional():
    result = normalize_function(
        _positional_only, (1,), normalize_to_only_use_kwargs=True
    )
    assert result.args == (1,)
    assert result.kwargs == {"b": 2}


def test_variadic_signatures_are_not_normalized():
    assert normalize_function(_varargs, (1, 2, 3)) is None


def test_arguments_that_do_not_bind_return_none():
    assert normalize_function(_with_default, (1, 2, 3)) is None
    assert normalize_function(_with_default, (), {}) is None


def test_unknown_signature_returns_none():
    assert normalize_function(dict, ({},)) is None


def test_ambiguous_registered_signatures_raise():
    target = _with_default
    first = inspect.signature(_with_default)
    second = inspect.Signature(
        [inspect.Parameter("c", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    )
    _manual_overrides[target] = [first, second]
    try:
        with pytest.raises(RuntimeError, match="ambiguous"):
            normalize_function(target, (1,))
    finally:
        _manual_overrides.pop(target, None)


def test_normalize_or_error_rejects_unbindable_calls():
    assert _normalize_function_or_error(_with_default, (1,)) == ArgsKwargsPair(
        (1,), {"b": 2}
    )
    with pytest.raises(RuntimeError, match="failed to normalize"):
        _normalize_function_or_error(_varargs, (1,))


def test_signature_lookup_reports_the_signature_and_no_return_schema():
    signatures = get_signature_for_operation(_with_default)
    assert len(signatures) == 1
    assert list(signatures[0].parameters) == ["a", "b"]

    signatures, return_schemas = get_signature_for_operation(
        _with_default, return_schemas=True
    )
    assert signatures is not None and return_schemas is None


def test_signature_lookup_returns_none_for_uninspectable_targets():
    assert get_signature_for_operation(dict) is None


# ---------------------------------------------------------------------------
# Module normalization
# ---------------------------------------------------------------------------


def test_module_normalization_reaches_nested_children():
    wrapper = Wrapped()
    result = normalize_module(wrapper, "inner", (tp.tensor([1.0]),))
    assert result.args == (tp.tensor([1.0]),)
    assert result.kwargs == {"scale": 2.0}


def test_module_normalization_honours_keyword_only_mode():
    value = tp.tensor([1.0])
    result = normalize_module(
        Wrapped(), "inner", (value,), normalize_to_only_use_kwargs=True
    )
    assert result.args == ()
    assert result.kwargs == {"x": value, "scale": 2.0}


def test_module_normalization_reports_a_missing_path():
    with pytest.raises(RuntimeError, match="does not exist"):
        normalize_module(Wrapped(), "inner.conv", (tp.tensor([1.0]),))


# ---------------------------------------------------------------------------
# Node-level delegation
# ---------------------------------------------------------------------------


def test_node_normalization_delegates_by_node_kind():
    def fn(x, y=2.0):
        return x * y

    module = symbolic_trace(fn)
    mul = module.graph.nodes[2]
    assert mul.target is operator.mul
    assert mul.normalized_arguments(module) == ArgsKwargsPair(
        (mul.args[0], mul.args[1]),
        {},
    )

    graph = Graph()
    x = graph.placeholder("x")
    call = graph.call_module("body", (x,))
    graph.output(call)
    root = GraphModule({"body": Scaled()}, graph)
    assert call.normalized_arguments(root).kwargs == {"scale": 2.0}

    placeholder = graph.placeholders[0]
    assert placeholder.normalized_arguments(root) is None


# ---------------------------------------------------------------------------
# Mutability guards
# ---------------------------------------------------------------------------


def test_trailing_underscore_names_are_rejected():
    def add_(value, other):
        return value

    with pytest.raises(RuntimeError, match="mutates an input"):
        check_for_mutable_operation(add_, (1, 2), {})
    check_for_mutable_operation(operator.add, (1, 2), {})


def test_explicit_output_arguments_are_rejected():
    with pytest.raises(RuntimeError, match="explicit output"):
        check_for_mutable_operation(operator.add, (1, 2), {"out": tp.zeros(2)})
    check_for_mutable_operation(operator.add, (1, 2), {"out": None})
    check_for_mutable_operation(operator.add, (1, 2), {})


def test_guard_reads_the_name_of_the_target():
    class Holder:
        def __call__(self, value):
            return value

    check_for_mutable_operation(Holder(), (1,), {})


# ---------------------------------------------------------------------------
# Type hints and matching
# ---------------------------------------------------------------------------


def test_homogeneous_lists_keep_their_element_type():
    assert create_type_hint([1, 2]) == list[int]


def test_empty_containers_keep_their_shape():
    assert create_type_hint([]) == list[Any]
    assert create_type_hint(()) == tuple[Any, ...]


def test_mixed_container_types_warn_and_widen_to_any():
    with pytest.warns(UserWarning, match="could not infer"):
        hint = create_type_hint([1, "a"])
    assert hint == list[Any]


def test_hint_for_non_containers_returns_the_value():
    assert create_type_hint(3) == 3
    assert create_type_hint("text") == "text"


def test_type_matching_accepts_any_and_object():
    assert type_matches(object, int)
    assert type_matches(int, int)
    assert type_matches(Any, int)


def test_type_matching_for_unions():
    assert type_matches(int | str, int)
    assert not type_matches(int | str, float)


def test_type_matching_for_lists():
    assert type_matches(list[int], list[int])
    assert not type_matches(list[int], list[str])
    assert type_matches(list, list)


def test_type_matching_for_tuples():
    assert type_matches(tuple[int, ...], tuple[int, int])
    assert not type_matches(tuple[int, ...], tuple[int, str])
    assert not type_matches(tuple[int, int], tuple[int])
    assert type_matches(tuple, tuple)


def test_type_matching_for_numbers_and_subclasses():

    assert type_matches(numbers.Number, int)
    assert type_matches(numbers.Number, float)
    assert not type_matches(numbers.Number, str)
    assert type_matches(int, bool)


def test_argument_typed_as_any_does_not_match_a_concrete_annotation():
    assert not type_matches(int, Any)
    assert not type_matches(list[int], Any)


# ---------------------------------------------------------------------------
# Container shape
# ---------------------------------------------------------------------------


def test_pair_exposes_positional_and_keyword_fields():
    pair = ArgsKwargsPair((1,), {"b": 2})
    assert pair.args == (1,)
    assert pair.kwargs == {"b": 2}
    assert tuple(pair) == ((1,), {"b": 2})
