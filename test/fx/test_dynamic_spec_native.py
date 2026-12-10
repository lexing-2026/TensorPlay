"""Declarative shape specifications: their validation, rendering, and how they
are matched against the values supplied at a call site.
"""

import pytest

import tensorplay as tp
from tensorplay.graph.experimental._spec_binding import _bind_spec_to_args, _walk_spec
from tensorplay.graph.experimental.dynamic_spec import (
    STATIC,
    DictSpec,
    IntVar,
    ObjectSpec,
    ParamsSpec,
    SeqSpec,
    ShapeVar,
    ShapesSpec,
    TensorSpec,
    _resolve_dynamic_shapes,
    dynamic_spec,
)


class _Pair:
    def __init__(self, left, right):
        self.left = left
        self.right = right


def _takes_one(x):
    return x


def _takes_varargs(x, *rest, **opts):
    return x


def _takes_three(a, b, c):
    return a


class _ForwardModule(tp.nn.Module):
    def forward(self, x):
        return x


# --- variables ------------------------------------------------------------------------------


def test_integer_variables_are_distinct_and_describe_their_bounds():
    first = IntVar("n", min=1, max=8, optimization_hint=4)
    second = IntVar("n")
    assert first is not second
    assert first.name == "n"
    assert (first.min, first.max, first.optimization_hint) == (1, 8, 4)
    assert repr(first).startswith("IntVar(n#")
    assert "min=1" in repr(first) and "max=8" in repr(first)
    assert "optimization_hint=4" in repr(first)
    assert repr(second).startswith("IntVar(n#")
    assert "min=" not in repr(second)


def test_integer_variables_hash_by_identity():
    var = IntVar("n")
    assert {var: 1}[var] == 1
    # Each variable is its own key even when the names coincide.
    table = {IntVar("n"): 1, IntVar("n"): 2}
    assert len(table) == 2


def test_integer_variable_json_form():
    var = IntVar("n", min=0, optimization_hint=2)
    payload = var.to_jsonable()
    assert payload["type"] == "IntVar"
    assert payload["name"] == "n"
    assert payload["min"] == 0
    assert payload["optimization_hint"] == 2


def test_shape_variables_start_at_zero():
    default = ShapeVar()
    assert default.min == 0
    assert isinstance(default, IntVar)
    assert repr(default).startswith("ShapeVar(anon#")
    assert "min=0" in repr(default)

    named = ShapeVar("d", max=10)
    assert named.to_jsonable()["type"] == "ShapeVar"

    with pytest.raises(ValueError, match="non-negative lower bound"):
        ShapeVar(min=-1)


# --- structural specifications --------------------------------------------------------------


def test_tensor_specification_renders_one_line_per_dimension():
    batch = ShapeVar("d", max=10)
    spec = TensorSpec([batch, 3, STATIC])
    assert len(spec) == 3
    assert spec[1] == 3
    assert list(spec)[0] is batch
    assert repr(spec) == "\n".join(
        ["Tensor:", "  0: " + repr(batch), "  1: 3", "  2: None"]
    )
    assert spec.to_jsonable() == {
        "type": "TensorSpec",
        "dims": [batch.to_jsonable(), 3, None],
    }


def test_tensor_specification_rejects_non_integer_dimensions():
    with pytest.raises(TypeError, match="dim 0 must be an integer specification"):
        TensorSpec([1.5])


def test_object_specification_tracks_attribute_names():
    spec = ObjectSpec({"t": TensorSpec([1])})
    assert "t" in spec
    assert list(spec) == ["t"]
    assert len(spec) == 1
    assert list(spec.items())[0][0] == "t"
    assert spec.to_jsonable()["fields"]["t"]["type"] == "TensorSpec"


def test_object_specification_indents_nested_multiline_values():
    spec = ObjectSpec({"t": TensorSpec([1])})
    lines = repr(spec).splitlines()
    assert lines[0] == "object_spec:"
    assert lines[1] == "  .t:"
    assert lines[2].startswith("    Tensor:")


def test_dict_specification_keeps_key_order():
    var = ShapeVar("d")
    spec = DictSpec({1: var, "k": 2})
    assert list(spec) == [1, "k"]
    assert repr(spec).splitlines()[1] == "  [1]: " + repr(var)
    assert spec.to_jsonable()["entries"] == {
        "1": var.to_jsonable(),
        "k": 2,
    }


def test_dict_specification_requires_string_or_integer_keys():
    with pytest.raises(TypeError, match="keys must be strings or integers"):
        DictSpec({1.5: 1})


def test_sequence_specification_is_position_based():
    spec = SeqSpec([1, ShapeVar("d")])
    assert len(spec) == 2
    assert spec[0] == 1
    assert repr(spec).startswith("seq_spec:")
    assert spec.to_jsonable()["entries"][0] == 1


# --- parameter specifications ---------------------------------------------------------------


def test_params_specification_splits_variadic_entries():
    spec = ParamsSpec({"x": 1, "*args": [2], "**kwargs": {"z": 3}})
    assert spec.named_args == {"x": 1}
    assert spec.varargs == [2]
    assert spec.varkw == {"z": 3}
    assert repr(spec).splitlines() == ["x: 1", "*args: [2]", "**kwargs: {'z': 3}"]
    assert spec.to_jsonable() == {
        "type": "ParamsSpec",
        "params": {"x": 1, "*args": [2], "**kwargs": {"z": 3}},
    }


def test_params_specification_returns_copies():
    spec = ParamsSpec({"x": 1, "*args": [2], "**kwargs": {"z": 3}})
    spec.named_args["y"] = 2
    spec.varargs.append(4)
    spec.varkw["w"] = 5
    assert spec.named_args == {"x": 1}
    assert spec.varargs == [2]
    assert spec.varkw == {"z": 3}


def test_params_specification_validates_variadic_keys():
    with pytest.raises(ValueError, match="'\\*args' must be a list"):
        ParamsSpec({"*args": 1})
    with pytest.raises(ValueError, match="'\\*\\*kwargs' must be a dictionary"):
        ParamsSpec({"**kwargs": 1})
    with pytest.raises(ValueError, match="unknown variadic specification key"):
        ParamsSpec({"*bad": 1})


def test_shapes_specification_wraps_a_mapping():
    spec = ShapesSpec(params={"x": 1})
    assert isinstance(spec.params, ParamsSpec)
    assert spec.assumptions == []
    assert repr(spec).splitlines() == ["shapes_spec:", "  params:", "    x: 1"]
    assert spec.to_jsonable()["params"]["params"] == {"x": 1}


def test_shapes_specification_rejects_unsupported_inputs():
    with pytest.raises(NotImplementedError, match="global shape specifications"):
        ShapesSpec(globals=1)
    with pytest.raises(TypeError, match="params must be a ParamsSpec"):
        ShapesSpec(params=3)
    with pytest.raises(TypeError, match="assumption 0 must be a symbolic boolean"):
        ShapesSpec(assumptions=[1])


def test_shapes_specification_without_params_renders_only_the_header():
    assert repr(ShapesSpec()) == "shapes_spec:"
    assert ShapesSpec().params is None


# --- attaching a specification --------------------------------------------------------------


def test_specification_attaches_to_the_function_itself():
    def target(y):
        return y

    decorated = dynamic_spec({"y": 1})(target)
    assert decorated is target
    assert isinstance(_resolve_dynamic_shapes(decorated, None), ShapesSpec)


def test_specification_cannot_be_attached_twice():
    def fn(y):
        return y

    dynamic_spec({"y": 1})(fn)
    with pytest.raises(ValueError, match="already attached"):
        dynamic_spec({"y": 1})(fn)


def test_specification_requires_something_to_attach():
    with pytest.raises(TypeError, match="requires a specification"):
        dynamic_spec(None)
    with pytest.raises(TypeError, match="must be a dictionary or a specification object"):
        dynamic_spec(3)


def test_call_site_specification_is_used_when_nothing_is_attached():
    assert _resolve_dynamic_shapes(_takes_one, None) is None
    assert _resolve_dynamic_shapes(_takes_one, "call-site") == "call-site"
    module = _ForwardModule()
    assert _resolve_dynamic_shapes(module, "call-site") == "call-site"


def test_attached_and_call_site_specifications_conflict():
    decorated = dynamic_spec({"x": 1})(lambda z: z)
    with pytest.raises(ValueError, match="either an attached specification"):
        _resolve_dynamic_shapes(decorated, "call-site")


# --- walking values -------------------------------------------------------------------------


def test_missing_specification_walks_flat():
    assert _walk_spec(None, tp.ones(2, 3), "spec['x']") == [None]


def test_tensor_specification_requires_a_matching_rank():
    spec = TensorSpec([2, 3])
    assert _walk_spec(spec, tp.ones(2, 3), "spec['x']") == [spec]
    with pytest.raises(ValueError, match="tensor rank does not match"):
        _walk_spec(spec, tp.ones(2, 3, 4), "spec['x']")
    with pytest.raises(ValueError, match="tensor specification requires a tensor"):
        _walk_spec(spec, [1, 2], "spec['x']")


def test_sequence_specification_covers_positions_in_order():
    spec = SeqSpec([1, None])
    assert _walk_spec(spec, [1, 2, 3], "spec['s']") == [1, None, None]
    with pytest.raises(ValueError, match="specification contains unused positions"):
        _walk_spec(SeqSpec([1, 2, 3]), [1], "spec['s']")
    with pytest.raises(ValueError, match="sequence specification requires a sequence"):
        _walk_spec(SeqSpec([1]), tp.ones(2), "spec['s']")


def test_dict_specification_rejects_unknown_or_missing_entries():
    spec = DictSpec({"a": 1})
    assert _walk_spec(spec, {"a": 5}, "spec['d']") == [1]
    with pytest.raises(ValueError, match="mapping specification requires a dictionary"):
        _walk_spec(spec, [5], "spec['d']")
    with pytest.raises(ValueError, match="unknown mapping entries \\['a'\\]"):
        _walk_spec(spec, {"b": 5}, "spec['d']")


def test_object_specification_requires_the_attribute():
    pair = _Pair(1, 2)
    assert _walk_spec(ObjectSpec({"left": 1}), pair, "spec['o']") == [1]
    assert _walk_spec(ObjectSpec({}), pair, "spec['o']") == [None]
    with pytest.raises(ValueError, match="object has no attribute 'missing'"):
        _walk_spec(ObjectSpec({"missing": 1}), pair, "spec['o']")


def test_integer_specification_rejects_bools_and_floats():
    spec = IntVar("n")
    assert _walk_spec(spec, 4, "spec['n']") == [spec]
    with pytest.raises(ValueError, match="integer specification requires an integer"):
        _walk_spec(spec, 4.0, "spec['n']")
    with pytest.raises(ValueError, match="integer specification requires an integer"):
        _walk_spec(spec, True, "spec['n']")


def test_unsupported_specification_is_a_type_error():
    with pytest.raises(TypeError, match="unsupported specification float"):
        _walk_spec(1.5, 1, "spec['n']")


# --- binding a specification to a call ------------------------------------------------------


def test_binding_matches_named_varargs_and_keyword_arguments():
    spec = ShapesSpec(
        params={"x": TensorSpec([2, 3]), "*args": [1], "**kwargs": {"flag": 0}}
    )
    leaves, flat_args, input_spec = _bind_spec_to_args(
        _takes_varargs, (tp.ones(2, 3), 7), {"flag": 5}, spec
    )
    assert [repr(leaf) for leaf in leaves] == [
        repr(TensorSpec([2, 3])),
        "1",
        "0",
    ]
    assert len(flat_args) == 3
    assert input_spec.num_leaves == 3


def test_binding_without_params_leaves_every_input_unspecified():
    leaves, flat_args, _ = _bind_spec_to_args(_takes_one, (tp.ones(2),), None, ShapesSpec())
    assert leaves == [None]
    assert len(flat_args) == 1


def test_binding_unwraps_a_module_forward():
    leaves, _, _ = _bind_spec_to_args(
        _ForwardModule(), (3,), None, ShapesSpec(params={"x": 1})
    )
    assert leaves == [1]


def test_binding_rejects_entries_for_absent_arguments():
    with pytest.raises(ValueError, match="do not match supplied arguments: \\['y'\\]"):
        _bind_spec_to_args(
            _takes_one, (tp.ones(2),), None, ShapesSpec(params={"y": 1})
        )


def test_binding_reports_a_leaf_count_mismatch():
    spec = ShapesSpec(params={"x": ObjectSpec({"left": 1, "right": 2})})
    with pytest.raises(AssertionError, match="spec traversal produced 2 leaves, expected 1"):
        _bind_spec_to_args(_takes_one, (_Pair(1, 2),), None, spec)


def test_binding_keeps_the_flattened_inputs():
    leaves, flat_args, input_spec = _bind_spec_to_args(
        _takes_three, (1, [2, 3], 4), None, ShapesSpec()
    )
    assert leaves == [None, None, None, None]
    assert flat_args == [1, 2, 3, 4]
    assert input_spec.num_leaves == 4
