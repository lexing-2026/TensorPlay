"""Canonicalisation and decomposition passes.

``NormalizeOperators`` only rewrites when the rewrite provably keeps the value;
``DecomposePass`` expands composites into primitives while leaving the fused
ones alone.  The tests pin both the shapes of the rewritten graphs and the
numbers they produce.
"""

import operator

import pytest

import tensorplay as tp
from tensorplay.graph import symbolic_trace
from tensorplay.graph.passes import NormalizeOperators, ShapeProp
from tensorplay.graph.passes.decompose import (
    DecomposePass,
    DecomposeRowNormalizations,
    fused_composite_names,
    row_normalization_names,
)

_SAMPLE = tp.tensor([0.3, 0.8])


def _normalize(fn, sample=_SAMPLE):
    module = symbolic_trace(fn)
    ShapeProp(module).propagate(sample)
    return module, NormalizeOperators()(module)


def _ops(module):
    return [
        getattr(node.target, "__name__", str(node.target))
        for node in module.graph.nodes
        if node.op not in {"placeholder", "output"}
    ]


# --- commutative literals ------------------------------------------------------------


def test_literal_moves_to_the_right_of_commutative_ops():
    module, changed = _normalize(lambda x: operator.add(1.0, operator.mul(x, 2.0)))
    assert changed.modified is True
    add = next(node for node in module.graph.nodes if node.name == "add")
    assert add.args[0].name == "mul" and add.args[1] == 1.0
    assert module(tp.ones(2)).sum().item() == pytest.approx(6.0)


def test_already_ordered_call_is_left_alone():
    module, changed = _normalize(lambda x: operator.add(operator.mul(x, 2.0), 1.0))
    assert changed.modified is False


def test_two_literals_are_not_reordered():
    from tensorplay.graph import Graph

    graph = Graph()
    folded = graph.call_function(operator.add, (2.0, 3.0))
    x = graph.placeholder("x")
    graph.output(graph.call_function(operator.add, (folded, x)))
    from tensorplay.graph import GraphModule

    module = GraphModule(None, graph)
    assert NormalizeOperators()(module).modified is False
    add = next(node for node in module.graph.nodes if node.name == "add_0")
    assert add.args == (folded, x)


# --- identity folding ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: (x + 0.0).exp(),
        lambda x: (x - 0.0).exp(),
        lambda x: (x * 1.0).exp(),
        lambda x: (x / 1.0).exp(),
        lambda x: (x**1.0).exp(),
        lambda x: (-(-x)).exp(),
    ],
)
def test_identity_operations_fold_away(fn):
    module, changed = _normalize(fn)
    assert changed.modified is True
    assert _ops(module) == ["exp"]
    assert module(_SAMPLE).sum().item() == pytest.approx(fn(_SAMPLE).sum().item(), rel=1e-6)


def test_non_identity_operation_stays():
    module, changed = _normalize(lambda x: (x + 1.0).exp())
    assert changed.modified is False
    assert _ops(module) == ["add", "exp"]


def test_folding_needs_known_values():
    # Without a propagated sample there is nothing to compare, so the pass
    # keeps the node rather than guessing.
    module = symbolic_trace(lambda x: (x + 0.0).exp())
    assert NormalizeOperators()(module).modified is False


def test_folding_is_blocked_when_the_result_is_returned():
    module, changed = _normalize(lambda x: x + 0.0)
    assert changed.modified is False
    assert _ops(module) == ["add"]


def test_folding_is_blocked_when_the_dtype_would_change():
    ints = tp.tensor([1, 2])
    assert (ints + 0.0).dtype != ints.dtype
    module = symbolic_trace(lambda x: (x + 0.0).exp())
    ShapeProp(module).propagate(ints)
    assert NormalizeOperators()(module).modified is False


# --- in-place rewrites ----------------------------------------------------------------------


def test_inplace_op_becomes_out_of_place():
    module = symbolic_trace(lambda x: operator.imul(operator.iadd(x, 1.0), 2.0))
    changed = NormalizeOperators()(module)
    assert changed.modified is True
    assert _ops(module) == ["add", "mul"]
    assert module(tp.ones(2)).sum().item() == pytest.approx(8.0)


def test_inplace_op_kept_when_the_operand_is_shared():
    module = symbolic_trace(lambda x: operator.mul(operator.iadd(x, 1.0), x))
    assert NormalizeOperators()(module).modified is False
    # The read of `x` after the in-place step sees the updated value.
    assert module(tp.ones(2)).sum().item() == pytest.approx(8.0)


def test_normalize_is_idempotent():
    module, _ = _normalize(lambda x: (x + 0.0).exp())
    assert NormalizeOperators()(module).modified is False


# --- decomposition ---------------------------------------------------------------------------

FUSED = fused_composite_names()
ROW = row_normalization_names()


def test_registry_contents():
    assert {"silu", "gelu", "softplus", "threshold", "log1p", "expm1"} <= FUSED
    assert ROW == frozenset({"softmax", "log_softmax", "group_norm"})
    assert "mish" not in FUSED


@pytest.mark.parametrize(
    "name, fn",
    [
        ("mish", lambda v: tp.mish(v)),
        ("tanhshrink", lambda v: tp.tanhshrink(v)),
        ("exp2", lambda v: tp.exp2(v)),
        ("sec", lambda v: tp.sec(v)),
        ("csc", lambda v: tp.csc(v)),
        ("cot", lambda v: tp.cot(v)),
        ("rad2deg", lambda v: tp.rad2deg(v)),
        ("deg2rad", lambda v: tp.deg2rad(v)),
        ("squared_difference", lambda v: tp.squared_difference(v, v + 1)),
        ("lerp", lambda v: tp.lerp(v, v * 2, 0.25)),
        ("addcmul", lambda v: tp.addcmul(v, v, v + 1, value=0.5)),
        ("addcdiv", lambda v: tp.addcdiv(v, v + 1, v + 2, value=0.5)),
        ("relu6", lambda v: tp.relu6(v)),
        ("hardshrink", lambda v: tp.hardshrink(v)),
        ("softshrink", lambda v: tp.softshrink(v)),
        ("clamp", lambda v: tp.clamp(v, -0.5, 1.0)),
        ("selu", lambda v: tp.selu(v)),
        ("square", lambda v: tp.square(v)),
    ],
)
def test_composite_expands_and_keeps_the_value(name, fn):
    module = symbolic_trace(fn)
    changed = DecomposePass()(module)
    assert changed.modified is True
    assert name not in _ops(module)
    assert module(_SAMPLE).sum().item() == pytest.approx(fn(_SAMPLE).sum().item(), rel=1e-5)


@pytest.mark.parametrize("name", sorted(FUSED - {"threshold"}))
def test_fused_composites_are_kept(name):
    module = symbolic_trace(lambda v: getattr(tp, name)(v))
    assert DecomposePass()(module).modified is False
    assert name in _ops(module)


def test_mish_reaches_the_primitive_set():
    module = symbolic_trace(lambda v: tp.mish(v))
    DecomposePass()(module)
    assert _ops(module) == ["exp", "add", "log", "gt", "where", "tanh", "mul"]


def test_plain_graph_is_untouched():
    module = symbolic_trace(lambda v: v.exp())
    assert DecomposePass()(module).modified is False


# --- row normalisations ------------------------------------------------------------------------


def test_softmax_expands_into_reductions():
    module = symbolic_trace(lambda v: tp.softmax(v, 0))
    changed = DecomposeRowNormalizations()(module)
    assert changed.modified is True
    assert _ops(module) == ["amax", "sub", "exp", "sum", "truediv"]
    assert module(tp.tensor([1.0, 2.0])).sum().item() == pytest.approx(1.0)


def test_log_softmax_expands_into_reductions():
    module = symbolic_trace(lambda v: tp.log_softmax(v, 0))
    changed = DecomposeRowNormalizations()(module)
    assert changed.modified is True
    assert _ops(module) == ["amax", "sub", "exp", "sum", "log", "sub"]
    expected = tp.log_softmax(tp.tensor([1.0, 2.0]), 0)
    assert module(tp.tensor([1.0, 2.0])).sum().item() == pytest.approx(expected.sum().item())


def test_softmax_declines_a_dtype_request():
    module = symbolic_trace(lambda v: tp.softmax(v, 0, tp.float32))
    assert DecomposeRowNormalizations()(module).modified is False


def test_group_norm_needs_the_input_shape():
    fn = lambda v: tp.group_norm(v, 2, tp.ones(4), tp.zeros(4), 1e-5)
    module = symbolic_trace(fn)
    assert DecomposeRowNormalizations()(module).modified is False

    sample = tp.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]])
    ShapeProp(module).propagate(sample)
    assert DecomposeRowNormalizations()(module).modified is True
    assert "group_norm" not in _ops(module)
    got, expected = module(sample), fn(sample)
    assert float((got - expected).abs().max()) == pytest.approx(0.0, abs=1e-6)


def test_group_norm_declines_an_indivisible_group_count():
    module = symbolic_trace(lambda v: tp.group_norm(v, 3, tp.ones(4), tp.zeros(4), 1e-5))
    # Four channels cannot be split into three groups, so the rule steps back.
    module.graph.nodes[0].meta["val"] = tp.ones((2, 4))
    assert DecomposeRowNormalizations()(module).modified is False


# --- operator spellings the capture path used to lose -------------------------------------------


def test_threshold_traces_and_stays_fused():
    module = symbolic_trace(lambda v: tp.threshold(v, 0.5, 0.1))
    assert _ops(module) == ["threshold"]
    data = tp.tensor([0.3, 0.8, -2.0])
    assert module(data).sum().item() == pytest.approx(float(tp.threshold(data, 0.5, 0.1).sum()))
    assert DecomposePass()(module).modified is False


def test_pad_traces():
    module = symbolic_trace(lambda v: tp.pad(v, (1, 1)))
    assert _ops(module) == ["pad"]
    data = tp.tensor([1.0, 2.0])
    assert float(module(data).sum()) == pytest.approx(float(tp.pad(data, (1, 1)).sum()))
