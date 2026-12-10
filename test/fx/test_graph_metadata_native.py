"""Graph metadata surfaces: optional type annotations, gradual tensor types,
pass plumbing, node provenance, and the thread-local context that traces carry
through rewrites.

Each piece is small on its own; together they decide what a rewritten node
remembers about where it came from, so the tests pin their exact outputs.
"""

import operator

import pytest

from tensorplay.graph import symbolic_trace
from tensorplay.graph.annotate import annotate
from tensorplay.graph.passes.infra.pass_base import PassBase, PassResult
from tensorplay.graph.tensor_type import Dyn, TensorType, is_consistent, is_more_precise
from tensorplay.graph.traceback import (
    NodeSource,
    NodeSourceAction,
    annotate as annotate_meta,
    annotate_fn,
    format_stack,
    get_current_meta,
    get_current_replay_node,
    get_graph_provenance_json,
    has_preserved_node_meta,
    preserve_node_meta,
    reset_grad_fn_seq_nr,
    set_current_meta,
    set_current_replay_node,
    set_grad_fn_seq_nr,
    set_stack_trace,
)


# --- optional type annotations -------------------------------------------------------


def test_annotate_records_the_type_on_the_symbolic_value():
    def fn(x):
        annotate(x, int)
        return x

    gm = symbolic_trace(fn)
    assert gm.graph.nodes[0].type is int


def test_annotate_refuses_a_second_type():
    def fn(x):
        annotate(x, int)
        annotate(x, str)
        return x

    with pytest.raises(RuntimeError, match="already has type information"):
        symbolic_trace(fn)


def test_annotate_passes_non_symbolic_values_through():
    value = object()
    assert annotate(value, int) is value


# --- gradual tensor types ---------------------------------------------------------------


def test_tensor_type_exposes_its_dimensions():
    shape = TensorType([2, Dyn])
    assert shape.dims == (2, Dyn)
    assert repr(shape) == f"TensorType[{shape.dims!r}]"
    assert shape == TensorType([2, Dyn])
    assert hash(shape) == hash(TensorType((2, Dyn)))
    assert shape != TensorType([2])


def test_tensor_type_subscript_forms():
    assert TensorType[2, Dyn] == TensorType((2, Dyn))
    assert TensorType[[2]] == TensorType(([2],))
    assert TensorType((2,)).dims == (2,)


def test_dyn_is_a_single_wildcard():
    assert Dyn == Dyn
    assert str(Dyn) == "Dyn"
    assert repr(Dyn) == "Dyn"
    assert hash(Dyn) == hash(Dyn)


def test_is_consistent_treats_dyn_as_a_wildcard():
    assert is_consistent(Dyn, TensorType([2])) is True
    assert is_consistent(TensorType([2, Dyn]), TensorType([2, 3])) is True
    assert is_consistent(TensorType([2]), TensorType([2, 3])) is False
    assert is_consistent(TensorType([2]), 3) is False


def test_is_more_precise_orders_information():
    # Anything is at least as precise as a wildcard.
    assert is_more_precise(TensorType([2, 3]), Dyn) is True
    # A wildcard carries no information about a concrete shape.
    assert is_more_precise(Dyn, TensorType([2, 3])) is False
    assert is_more_precise(TensorType([2, Dyn]), TensorType([2, 3])) is False
    assert is_more_precise(TensorType([2, 3]), TensorType([2, 3])) is True


# --- pass plumbing ------------------------------------------------------------------------


def test_pass_result_is_a_two_field_tuple():
    gm = symbolic_trace(lambda x: x)
    result = PassResult(gm, True)
    assert result._fields == ("graph_module", "modified")
    assert result.graph_module is gm and result.modified is True
    with pytest.raises(AttributeError):
        result.modified = False


def test_pass_base_is_abstract():
    with pytest.raises(TypeError):
        PassBase()


def test_pass_base_runs_checks_around_the_pass():
    gm = symbolic_trace(lambda x: x)
    events = []

    class Recording(PassBase):
        def requires(self, graph_module):
            events.append("requires")

        def call(self, graph_module):
            events.append("call")
            return PassResult(graph_module, False)

        def ensures(self, graph_module):
            events.append("ensures")

    result = Recording()(gm)
    assert events == ["requires", "call", "ensures"]
    assert result.modified is False


def test_pass_base_defaults_are_no_ops():
    class Plain(PassBase):
        def call(self, graph_module):
            return PassResult(graph_module, True)

    gm = symbolic_trace(lambda x: x)
    assert Plain()(gm).modified is True


# --- node provenance ------------------------------------------------------------------------


def _node():
    return symbolic_trace(lambda x: operator.mul(x, 2.0)).graph.nodes[1]


def test_node_source_describes_a_node():
    node = _node()
    source = NodeSource(node, "p", NodeSourceAction.CREATE)
    assert source.name == "mul"
    assert source.target == str(node.target)
    assert source.graph_id == id(node.graph)
    assert source.to_dict() == {
        "name": "mul",
        "target": str(node.target),
        "graph_id": id(node.graph),
        "pass_name": "p",
        "action": "create",
        "from_node": [],
    }


def test_node_source_without_a_node_is_empty():
    source = NodeSource(None)
    assert (source.name, source.target, source.graph_id) == ("", "", -1)
    assert source.to_dict()["action"] == ""
    assert source.to_dict()["from_node"] == []


def test_node_source_joins_actions():
    node = _node()
    source = NodeSource(node, "p", [NodeSourceAction.CREATE, NodeSourceAction.REPLACE])
    assert source.to_dict()["action"] == "create+replace"
    with pytest.raises(TypeError, match="NodeSourceAction"):
        NodeSource(node, "p", ["create"])


def test_node_source_equality_and_hashing():
    node = _node()
    first = NodeSource(node, "p", NodeSourceAction.CREATE)
    second = NodeSource(node, "p", NodeSourceAction.CREATE)
    assert first == second
    assert hash(first) == hash(second)
    assert first != NodeSource(node, "other", NodeSourceAction.CREATE)


def test_node_source_inherits_the_recorded_history():
    node = _node()
    node.meta["from_node"] = [NodeSource(node, "earlier", NodeSourceAction.CREATE)]
    source = NodeSource(node, "p", NodeSourceAction.REPLACE)
    assert [item.pass_name for item in source.from_node] == ["earlier"]


def test_node_source_prints_its_chain_with_indentation():
    node = _node()
    parent = NodeSource(node, "parent")
    parent.from_node = [NodeSource(node, "child")]
    text = parent.print_readable(1)
    assert text.splitlines()[0].startswith("    (name=mul, pass_name=parent")
    assert text.splitlines()[1].startswith("        (name=mul, pass_name=child")
    # The printer stops instead of recursing without bound.
    assert parent.print_readable(10) == ""


def test_graph_provenance_lists_function_nodes_only():
    gm = symbolic_trace(lambda x: (operator.mul(x, 2.0), x.exp()))
    mul, exp = gm.graph.nodes[1], gm.graph.nodes[2]
    mul.meta["from_node"] = [NodeSource(mul, "earlier", NodeSourceAction.CREATE)]
    provenance = get_graph_provenance_json(gm.graph)
    assert list(provenance) == ["mul"]
    assert provenance["mul"][0]["pass_name"] == "earlier"
    assert exp.op == "call_method"


# --- tracing context ----------------------------------------------------------------------------


def test_preserve_node_meta_toggles_and_restores():
    assert has_preserved_node_meta() is False
    with preserve_node_meta():
        assert has_preserved_node_meta() is True
        set_stack_trace(["first\n", "second\n"])
        assert format_stack() == ["first\nsecond\n"]
        set_stack_trace([])
        assert format_stack() == [""]
    assert has_preserved_node_meta() is False


def test_stack_trace_is_ignored_without_preservation():
    set_stack_trace(["ignored\n"])
    assert get_current_meta() == {}
    assert len(format_stack()) > 0


def test_annotate_context_merges_and_restores():
    with annotate_meta({"first": 1}):
        assert get_current_meta()["custom"] == {"first": 1}
        with annotate_meta({"second": 2}):
            assert get_current_meta()["custom"] == {"first": 1, "second": 2}
        # The annotation mapping is shared with the enclosing scope, so the
        # inner entry remains visible after the inner context exits.
        assert get_current_meta()["custom"]["first"] == 1
    assert get_current_meta().get("custom") is None


def test_annotate_fn_applies_only_during_the_call():
    @annotate_fn({"tag": True})
    def decorated():
        return get_current_meta()["custom"]

    assert decorated() == {"tag": True}
    assert get_current_meta().get("custom") is None
    assert decorated.__name__ == "decorated"


def test_current_replay_node_is_scoped():
    node = _node()
    with set_current_replay_node(node):
        assert get_current_replay_node() is node
        with set_current_replay_node(None):
            assert get_current_replay_node() is None
        assert get_current_replay_node() is node
    assert get_current_replay_node() is None


def test_grad_fn_sequence_counts_nesting():
    with preserve_node_meta():
        set_grad_fn_seq_nr(3)
        set_grad_fn_seq_nr(4)
        assert get_current_meta()["grad_fn_seq_nr"] == [3, 4]
        assert get_current_meta()["in_grad_fn"] == 2
        reset_grad_fn_seq_nr()
        assert get_current_meta()["grad_fn_seq_nr"] == [3]
        assert get_current_meta()["in_grad_fn"] == 1
        reset_grad_fn_seq_nr()
        # With nesting exhausted there is no sequence left to unwind.
        with pytest.raises(RuntimeError, match="not active"):
            reset_grad_fn_seq_nr()
    # Outside preservation the call returns without touching anything.
    reset_grad_fn_seq_nr()


def test_set_current_meta_copies_node_metadata():
    node = _node()
    with preserve_node_meta():
        node.meta = {"kept": 1}
        with set_current_meta(node, "pass"):
            meta = dict(get_current_meta())
            assert meta["kept"] == 1
            assert meta["from_node"][0].pass_name == "pass"
            assert meta["from_node"][0].action == [NodeSourceAction.CREATE]
        # Without node metadata the context leaves the ambient state alone.
        node.meta = {}
        with set_current_meta(node, "pass"):
            assert dict(get_current_meta()) == {}
