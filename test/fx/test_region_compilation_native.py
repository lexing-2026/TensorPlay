"""Region compilation and scalar tensorization.

Two rewrite families meet here. `tensorify_python_scalars` lifts Python
numbers that appear as operands into tensor values, and the regional compilers
replace explicitly marked graph regions with compiled callables. Both are
driven by node metadata, so the tests build the marks themselves and check the
rewritten graph by running it.
"""

import operator

import pytest

import tensorplay as tp
from tensorplay.graph import symbolic_trace
from tensorplay.graph.passes import ShapeProp
from tensorplay.graph.passes._tensorify_python_scalars import (
    _is_scalar,
    tensorify_python_scalars,
)
from tensorplay.graph.passes.graph_drawer import HAS_PYDOT, GraphDrawer
from tensorplay.graph.passes.regional_compile import regional_compile
from tensorplay.graph.passes.regional_compile_invoke_subgraph import (
    _decode,
    _encode,
    regional_compile_invoke_subgraph,
)


def _values(value):
    return [float(item) for item in value.reshape(-1)]


def _targets(gm):
    return [(node.op, getattr(node.target, "__name__", node.target)) for node in gm.graph.nodes]


# --- scalar tensorization -----------------------------------------------------------


def test_tensorify_turns_a_scalar_operand_into_a_tensor():
    gm = symbolic_trace(lambda x: operator.mul(x, 2.0))
    node = gm.graph.nodes[1]
    assert node.args == (gm.graph.nodes[0], 2.0)
    assert tensorify_python_scalars(gm) is gm
    assert isinstance(node.args[1], tp.Tensor)
    gm.graph.lint()
    assert _values(gm(tp.tensor([1.0, 2.0]))) == [2.0, 4.0]


def test_tensorify_reaches_a_scalar_shape_argument():
    gm = symbolic_trace(lambda x: tp.nn.functional.softmax(x, dim=-1))
    node = gm.graph.nodes[1]
    assert node.args[1] == -1
    tensorify_python_scalars(gm)
    assert isinstance(node.args[1], tp.Tensor)
    assert tuple(gm(tp.tensor([1.0, 2.0])).shape) == (2,)


def test_tensorify_respects_the_scalar_types():
    gm = symbolic_trace(lambda x: operator.mul(x, 2.0))
    tensorify_python_scalars(gm, scalar_types=(int,))
    # Floats are outside the requested set and stay Python values.
    assert gm.graph.nodes[1].args[1] == 2.0


def test_tensorify_leaves_scalars_nested_in_containers():
    gm = symbolic_trace(lambda x: tp.reshape(x, [2, 2]))
    node = gm.graph.nodes[1]
    tensorify_python_scalars(gm)
    # The rewrite is triggered by a top-level scalar operand; a shape list is
    # not one, so its entries stay integers.
    assert node.args[1] == [2, 2]
    assert tuple(gm(tp.ones(4)).shape) == (2, 2)


def test_is_scalar_covers_python_numbers_only():
    assert [_is_scalar(value) for value in (True, 1, 2.0, 1 + 0j)] == [True] * 4
    assert [_is_scalar(value) for value in ("x", None)] == [False, False]


# --- marked region compilation ---------------------------------------------------------


def _mark(node, marker):
    node.meta["custom"] = {"compile_with_tp": marker}


def test_regional_compile_fuses_and_compiles_a_marked_region():
    gm = symbolic_trace(lambda x: (x * 2.0).exp())
    ShapeProp([tp.ones(2)])(gm)
    mul, exp = gm.graph.nodes[1], gm.graph.nodes[2]
    calls = []

    def compiler(region, examples):
        calls.append((region, examples))
        return lambda value: region(value)

    for node in (mul, exp):
        _mark(node, {"tp_region": "r0", "compiler": compiler})
    expected = _values(gm(tp.ones(2)))
    result = regional_compile(gm)
    assert result is gm
    assert len(calls) == 1
    assert [tuple(value.shape) for value in calls[0][1]] == [(2,)]
    assert _targets(gm) == [("placeholder", "x"), ("call_function", "<lambda>"), ("output", "output")]
    assert _values(gm(tp.ones(2))) == expected


def test_regional_compile_accepts_the_compile_alias():
    gm = symbolic_trace(lambda x: (x * 2.0).exp())
    ShapeProp([tp.ones(2)])(gm)
    calls = []

    def compiler(region, examples):
        calls.append(region)
        return lambda value: value * 3.0

    _mark(gm.graph.nodes[1], {"tp_region": "r", "compile": compiler})
    regional_compile(gm)
    assert len(calls) == 1
    # Only the marked product was replaced: (1 * 3).exp().
    assert _values(gm(tp.ones(2)))[0] == pytest.approx(20.085537, rel=1e-5)


def test_regional_compile_keeps_a_marked_region_without_a_compiler():
    gm = symbolic_trace(lambda x: x.exp())
    ShapeProp([tp.ones(2)])(gm)
    _mark(gm.graph.nodes[1], {"tp_region": "r1"})
    regional_compile(gm)
    targets = _targets(gm)
    assert targets[1][0] == "call_module"
    assert targets[1][1].startswith("__marked_region_")
    assert _values(gm(tp.ones(2)))[0] == pytest.approx(2.718282, rel=1e-5)


def test_regional_compile_ignores_absent_or_empty_marks():
    gm = symbolic_trace(lambda x: x.exp() * 2.0)
    before = _targets(gm)
    regional_compile(gm)
    assert _targets(gm) == before

    gm = symbolic_trace(lambda x: x.exp())
    gm.graph.nodes[1].meta["custom"] = {"compile_with_tp": None}
    regional_compile(gm)
    assert _targets(gm) == [("placeholder", "x"), ("call_method", "exp"), ("output", "output")]


def test_regional_compile_rejects_a_non_callable_artifact():
    gm = symbolic_trace(lambda x: x.exp())
    ShapeProp([tp.ones(2)])(gm)
    _mark(gm.graph.nodes[1], {"tp_region": "r2", "compiler": lambda region, examples: 3})
    with pytest.raises(TypeError, match="must return a callable"):
        regional_compile(gm)


def test_regional_compile_without_values_passes_no_examples():
    gm = symbolic_trace(lambda x: x.exp())
    seen = []
    _mark(gm.graph.nodes[1], {"tp_region": "r3", "compiler": lambda region, examples: seen.append(examples) or (lambda value: value)})
    regional_compile(gm)
    assert seen == [[]]


# --- nested region invocation -----------------------------------------------------------

_OPAQUE_MARK = {
    "opaque_region": True,
    "nested_output_template": ("tensor",),
    "nested_output_count": 1,
}


def test_invoke_subgraph_replaces_an_opaque_region():
    gm = symbolic_trace(lambda x: tp.nn.functional.relu(x))
    node = gm.graph.nodes[1]
    mark = dict(_OPAQUE_MARK, opaque_callable=lambda value: value + 1.0)
    node.meta["custom"] = mark
    regional_compile_invoke_subgraph(gm)
    assert node.target.name.startswith("tensorplay::nested_region_")
    assert mark["nested_region_compiled"] is True
    assert mark["nested_custom_op"] == node.target.name
    # The callable sees the node's arguments, so the result is x + 1.
    assert _values(gm(tp.tensor([1.0, -2.0]))) == [2.0, -1.0]


def test_invoke_subgraph_passes_all_call_arguments():
    gm = symbolic_trace(lambda x: operator.mul(x, 2.0))
    node = gm.graph.nodes[1]
    node.meta["custom"] = dict(_OPAQUE_MARK, opaque_callable=lambda value, scale: value * scale + 1.0)
    regional_compile_invoke_subgraph(gm)
    assert _values(gm(tp.ones(2))) == [3.0, 3.0]


def test_invoke_subgraph_requires_a_callable_region():
    gm = symbolic_trace(lambda x: operator.mul(x, 2.0))
    gm.graph.nodes[1].meta["custom"] = dict(_OPAQUE_MARK)
    with pytest.raises(TypeError, match="no callable runtime"):
        regional_compile_invoke_subgraph(gm)


def test_invoke_subgraph_requires_output_metadata():
    gm = symbolic_trace(lambda x: operator.mul(x, 2.0))
    gm.graph.nodes[1].meta["custom"] = {"opaque_region": True, "opaque_callable": lambda value: value}
    with pytest.raises(RuntimeError, match="output metadata is incomplete"):
        regional_compile_invoke_subgraph(gm)


def test_invoke_subgraph_checks_the_declared_output_count():
    gm = symbolic_trace(lambda x: operator.mul(x, 2.0))
    gm.graph.nodes[1].meta["custom"] = dict(
        _OPAQUE_MARK, opaque_callable=lambda value, scale: value, nested_output_count=2
    )
    regional_compile_invoke_subgraph(gm)
    with pytest.raises(RuntimeError, match="expected 2"):
        gm(tp.ones(2))


def test_invoke_subgraph_skips_an_already_compiled_region():
    gm = symbolic_trace(lambda x: operator.mul(x, 2.0))
    gm.graph.nodes[1].meta["custom"] = dict(_OPAQUE_MARK, opaque_callable=lambda value: value, nested_region_compiled=True)
    regional_compile_invoke_subgraph(gm)
    assert gm.graph.nodes[1].target is operator.mul
    assert _values(gm(tp.ones(2))) == [2.0, 2.0]


def test_encode_and_decode_round_trip_nested_arguments():
    inputs = []
    template = _encode((1.0, [2, {"k": 3}], slice(0, 1)), inputs)
    assert inputs == []
    assert template[0] == "tuple"
    assert _decode(template, ()) == (1.0, [2, {"k": 3}], slice(0, 1, None))

    gm = symbolic_trace(lambda x, y: operator.add(x, y))
    first, second = gm.graph.nodes[0], gm.graph.nodes[1]
    inputs = []
    template = _encode((first, {"k": second}), inputs)
    assert inputs == [first, second]
    assert _decode(template, ("first", "second")) == ("first", {"k": "second"})


# --- drawing ------------------------------------------------------------------------------


def test_graph_drawer_requires_the_optional_backend():
    gm = symbolic_trace(lambda x: x.exp())
    if HAS_PYDOT:
        GraphDrawer(gm, "demo")
        return
    with pytest.raises(RuntimeError, match="requires the pydot package"):
        GraphDrawer(gm, "demo")
