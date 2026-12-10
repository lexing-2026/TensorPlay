"""Syntax rewriting for traced functions, plus the debugger hook and the small
records those experiments carry.

``AST_Rewriter`` turns ``assert`` into a graph-visible check and ``y: T = v``
into an annotation, which is what lets shape assertions survive capture.  The
tests define the subject functions inside the test bodies: rewriting a function
defined at module scope would collide with the name already bound there.
"""

import pytest

import tensorplay as tp
from tensorplay.graph import symbolic_trace
from tensorplay.graph.experimental._config import (
    AggressiveGuardFreeMode,
    use_duck_shape,
)
from tensorplay.graph.experimental.debug import insert_pdb, set_trace
from tensorplay.graph.experimental.refinement_types import Equality
from tensorplay.graph.experimental.rewriter import (
    AST_Rewriter,
    RewritingTracer,
    _rewrite,
)

# The rewritten bodies refer to these two names, so a module under test has to
# provide them for the recompiled function to resolve.
from tensorplay.graph.annotate import annotate  # noqa: F401
from tensorplay.graph.experimental.rewriter import _graph_assert as graph_assert  # noqa: F401


def _annotated():
    def fn(x):
        y: int = 3
        assert y > 0, "positive"
        return x + y

    return fn


def _failing():
    def fn(x):
        assert False, "boom"
        return x

    return fn


def _shape_checked():
    def fn(v):
        assert v.shape[0] == 2
        return v.exp()

    return fn


def _unvalued_annotation():
    def fn(x):
        y: int  # noqa: F842  # the unvalued annotation is the subject here
        return x

    return fn


class _Asserting(tp.nn.Module):
    def forward(self, x):
        assert x.shape[0] > 0
        return x.exp()


# --- syntax rewriting ------------------------------------------------------------------


def test_rewritten_function_still_computes():
    rewritten = _rewrite(_annotated())
    assert rewritten.__name__ == "fn"
    assert rewritten(1.0) == 4.0


def test_assertions_become_graph_checks():
    with pytest.raises(AssertionError, match="boom"):
        _rewrite(_failing())(1.0)


def test_annotation_needs_a_value():
    with pytest.raises(SyntaxError, match="annotated assignment requires a value"):
        AST_Rewriter().rewrite(_unvalued_annotation())


def test_rewriter_rejects_non_functions():
    with pytest.raises(TypeError, match="expected a Python function"):
        AST_Rewriter().rewrite(len)


def test_rewrite_rejects_unsupported_objects():
    with pytest.raises(TypeError, match="expected a function or module"):
        _rewrite(3)


# --- tracing through the rewriter --------------------------------------------------------


def test_rewriting_tracer_captures_the_rewritten_body():
    module = RewritingTracer().trace(_annotated(), {"x": tp.ones(2)})
    assert module(tp.ones(2)).sum().item() == pytest.approx(8.0)


def test_shape_assertion_holds_during_capture():
    module = RewritingTracer().trace(_shape_checked(), {"v": tp.ones(2)})
    assert module(tp.ones(2)).sum().item() == pytest.approx(5.436563491821289)


def test_module_forward_is_rewritten():
    rewritten = _rewrite(_Asserting())
    assert type(rewritten).__name__ == "_Asserting"
    assert rewritten is not None
    assert rewritten(tp.ones(2)).sum().item() == pytest.approx(5.436563491821289)


def test_builtin_modules_can_be_rewritten():
    rewritten = _rewrite(tp.nn.ReLU())
    assert rewritten(tp.tensor([-1.0, 2.0])).tolist() == [0.0, 2.0]


# --- debugger hook ----------------------------------------------------------------------------


def test_insert_pdb_prefixes_the_body():
    assert insert_pdb(["a\n"]) == ["import pdb; pdb.set_trace()", "a\n"]


def test_set_trace_adds_a_breakpoint_to_the_generated_code():
    module = symbolic_trace(lambda v: v.exp())
    assert "pdb.set_trace()" not in module.code
    out = set_trace(module)
    assert out is module
    assert "pdb.set_trace()" in module.code


def test_set_trace_validates_its_argument():
    with pytest.raises(TypeError, match="expected GraphModule"):
        set_trace("nope")


# --- configuration and records ----------------------------------------------------------------


def test_configuration_flags_have_their_defaults():
    assert use_duck_shape is True
    assert int(AggressiveGuardFreeMode.DISABLED) == 0
    assert AggressiveGuardFreeMode(2).name == "SKIP_RANGE_ANALYSIS"


def test_equality_record_compares_both_sides():
    record = Equality(1, 2)
    assert str(record) == "1 = 2"
    assert repr(record) == "1 = 2"
    assert record == Equality(1, 2)
    assert hash(record) == hash(Equality(1, 2))
    assert record != Equality(1, 3)
    assert record != "1 = 2"


def test_equality_record_has_no_extra_attributes():
    record = Equality("a", "b")
    with pytest.raises(AttributeError):
        record.extra = 1
