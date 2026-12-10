"""Node and graph bookkeeping.

A recorded node knows its operation, its arguments, the nodes it reads, and the
nodes that read it.  Editing any of those pieces has to keep the two sides of
each edge in agreement, keep the derived name unique inside the graph, and keep
the node's position consistent with a topological walk.  These tests cover that
bookkeeping, the textual forms a node renders in, and the copy/query/codegen
helpers built on top of it.
"""

import copy
import operator

import pytest

import tensorplay as tp
from tensorplay.graph import Graph, GraphCaptureError
from tensorplay.graph.node import (
    has_side_effect,
    is_random_function,
    map_aggregate,
    map_arg,
)


def _chain():
    graph = Graph()
    x = graph.placeholder("x")
    neg = graph.call_function(operator.neg, (x,))
    invert = graph.call_function(operator.invert, (neg,))
    graph.output(invert)
    return graph


# ---------------------------------------------------------------------------
# Argument and edge bookkeeping
# ---------------------------------------------------------------------------


def test_map_arg_replaces_nodes_and_keeps_container_shapes():
    graph = _chain()
    x, neg, invert, _ = graph.nodes
    mapped = map_arg(
        {"a": [neg], "b": (neg, invert), "c": slice(neg)}, lambda node: node.name
    )
    assert mapped == {"a": ["neg"], "b": ("neg", "invert"), "c": slice(None, "neg", None)}
    assert map_arg(neg, lambda node: 1) == 1


def test_map_aggregate_applies_to_every_leaf():
    assert map_aggregate({1: (2, [3])}, lambda value: value * 2) == {
        1: (4, [6])
    }
    assert map_aggregate(5, lambda value: value + 1) == 6


def test_all_input_nodes_deduplicates_and_covers_keywords():
    graph = Graph()
    x = graph.placeholder("x")
    y = graph.placeholder("y")
    node = graph.call_function(operator.add, (x, x), {"other": y})
    assert node.all_input_nodes == [x, y]
    assert x.users == {node}
    assert y.users == {node}


def test_title_case_navigation_between_neighbours():
    graph = _chain()
    x, neg, invert, output = graph.nodes
    assert x.prev is None
    assert x.next is neg
    assert neg.next is invert and invert.prev is neg
    assert output.next is None


def test_rewriting_arguments_updates_the_users_sets():
    graph = _chain()
    x, neg, invert, _ = graph.nodes
    invert.update_arg(0, x)
    assert invert.args == (x,)
    assert neg.users == set()
    assert x.users == {neg, invert}

    invert.insert_arg(1, neg)
    assert invert.args == (x, neg)
    assert neg.users == {invert}

    invert.update_kwarg("alpha", 2)
    assert invert.kwargs == {"alpha": 2}

    with pytest.raises(IndexError, match="argument index out of range"):
        invert.insert_arg(10, x)


def test_argument_containers_are_coerced_on_assignment():
    graph = _chain()
    neg = graph.nodes[1]
    x = graph.nodes[0]
    neg.args = [x]
    assert neg.args == (x,)
    neg.kwargs = [("alpha", 1)]
    assert neg.kwargs == {"alpha": 1}


def test_prepend_and_append_move_a_node_beside_another():
    graph = _chain()
    x, neg, invert, output = graph.nodes

    invert.prepend(x)
    assert [node.name for node in graph.nodes] == ["neg", "x", "invert", "output"]

    invert.append(neg)
    assert [node.name for node in graph.nodes] == ["x", "invert", "neg", "output"]

    neg.prepend(neg)  # a node is already where it would be put
    assert [node.name for node in graph.nodes] == ["x", "invert", "neg", "output"]


def test_moving_a_node_outside_its_graph_is_refused():
    graph = _chain()
    other = Graph()
    foreign = other.placeholder("y")
    with pytest.raises(GraphCaptureError, match="same graph"):
        graph.nodes[0].prepend(foreign)


def test_derived_and_explicit_names_stay_unique():
    graph = Graph()
    x = graph.placeholder("x")
    first = graph.call_function(operator.add, (x, x))
    assert first.name == "add"
    second = graph.call_function(operator.add, (first, x))
    assert second.name == "add_0"

    second.name = "add"
    # The requested name is taken, so the node keeps a unique variant of it.
    assert second.name == "add_1"
    first.name = "scaled"
    assert first.name == "scaled"
    graph.output(second)
    graph.lint()


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def test_format_node_reports_users_and_targets():
    graph = _chain()
    x, neg, invert, output = graph.nodes
    assert "num_users=1" in neg.format_node()
    assert "placeholder[target=x]" in x.format_node()
    assert "call_function[target=operator.neg]" in neg.format_node()
    assert "args = (%x,)" in neg.format_node()
    assert output.format_node() == "return invert"


def test_format_node_collects_a_signature_for_placeholders():
    graph = Graph()
    x = graph.placeholder("x", default_value=3)
    y = graph.placeholder("y")
    graph.output(graph.call_function(operator.add, (x, y)))

    names: list[str] = []
    returns: list[str] = []
    assert x.format_node(names, returns) is None
    assert names == ["x = 3"]
    x.type = int
    y.type = str
    names.clear()
    y.format_node(names, returns)
    assert names == ["y: str"]


def test_format_node_marks_get_attr_targets_as_paths():
    graph = Graph()
    x = graph.placeholder("x")
    attr = graph.get_attr("body.weight")
    graph.output(graph.call_function(operator.mul, (x, attr)))
    assert "get_attr[target=body.weight]" in attr.format_node()


def test_repr_is_the_node_name():
    graph = _chain()
    assert repr(graph.nodes[1]) == "neg"
    assert str(graph.nodes[1]) == "neg"


# ---------------------------------------------------------------------------
# Purity
# ---------------------------------------------------------------------------


def test_placeholders_and_outputs_are_impure():
    graph = _chain()
    assert graph.nodes[0].is_impure()
    assert graph.nodes[-1].is_impure()


def test_pure_calls_are_not_impure():
    graph = _chain()
    assert not graph.nodes[1].is_impure()


def test_in_place_methods_are_impure():
    graph = Graph()
    x = graph.placeholder("x")
    assert graph.call_method("relu_", (x,)).is_impure()
    assert not graph.call_method("relu", (x,)).is_impure()


def test_random_calls_are_impure_unless_excluded():
    graph = Graph()
    sampled = graph.call_function(tp.rand, (2,))
    assert sampled.is_impure()
    assert not sampled.is_impure(impure_random=False)


def test_side_effect_markers_make_a_call_impure():
    graph = Graph()
    x = graph.placeholder("x")
    marked = graph.call_function(operator.neg, (x,))
    marked.meta["side_effect"] = True
    assert marked.is_impure()


def test_purity_helpers_recognise_names_and_sampling():
    assert has_side_effect(tp.Tensor.add_)
    assert not has_side_effect(operator.add)
    assert is_random_function(tp.randn)
    assert is_random_function(tp.rand)
    assert not is_random_function(operator.add)


# ---------------------------------------------------------------------------
# Copying
# ---------------------------------------------------------------------------


def test_node_copy_remaps_inputs_and_copies_metadata():
    graph = _chain()
    neg = graph.nodes[1]
    neg.meta["val"] = [2]
    neg.tag = "probe"
    neg.type = int

    target = Graph()
    x = target.placeholder("x")
    copied = target.node_copy(neg, lambda node: x)

    assert copied.op == "call_function" and copied.target is operator.neg
    assert copied.args == (x,)
    assert copied.meta == {"val": [2]}
    assert copied.tag == "probe"
    assert copied.type is int
    assert copied.graph is target
    assert x.users == {copied}


def test_deepcopy_rebuilds_every_node_and_keeps_output_metadata():
    graph = _chain()
    graph.output_node.meta["val"] = "tensor"
    clone = copy.deepcopy(graph)

    assert [(node.op, node.name) for node in clone.nodes] == [
        ("placeholder", "x"),
        ("call_function", "neg"),
        ("call_function", "invert"),
        ("output", "output"),
    ]
    assert clone.output_node.meta == {"val": "tensor"}
    assert clone.nodes[1].graph is clone
    assert graph.nodes[1].graph is graph


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------


def test_find_nodes_by_kind_and_target():
    graph = _chain()
    assert [node.name for node in graph.find_nodes(op="call_function")] == [
        "neg",
        "invert",
    ]
    assert [node.name for node in graph.find_nodes(op="call_function", target=operator.invert)] == [
        "invert",
    ]
    assert graph.find_nodes(op="call_function", target=operator.mul) == []
    assert [node.name for node in graph.find_nodes()] == ["x", "neg", "invert", "output"]


def test_find_nodes_reads_named_module_targets():
    graph = Graph()
    x = graph.placeholder("x")
    call = graph.call_module("body", (x,))
    graph.output(call)
    assert [node.name for node in graph.find_nodes(op="call_module", target="body")] == [
        "body",
    ]


def test_nodes_sort_in_emission_order():
    graph = _chain()
    shuffled = [graph.nodes[3], graph.nodes[1], graph.nodes[0]]
    assert [node.name for node in sorted(shuffled)] == ["x", "neg", "output"]


# ---------------------------------------------------------------------------
# Lint
# ---------------------------------------------------------------------------


def test_lint_accepts_a_well_formed_graph():
    graph = _chain()
    graph.lint()


def test_lint_rejects_a_reference_to_another_graph():
    graph = _chain()
    other = Graph()
    foreign = other.placeholder("y")
    graph.nodes[1].args = (foreign,)
    with pytest.raises(GraphCaptureError, match="from another graph"):
        graph.lint()
    graph.nodes[1].args = (graph.nodes[0],)
    graph.lint()


# ---------------------------------------------------------------------------
# Text output
# ---------------------------------------------------------------------------


def test_python_code_returns_text_without_a_root_and_a_code_object_with_one():
    graph = _chain()
    text = graph.python_code()
    assert isinstance(text, str) and "def forward(" in text
    code = graph.python_code(root_module="self")
    assert hasattr(code, "src") and "def forward(" in code.src


def test_generated_code_hook_is_scoped_to_the_block():
    graph = _chain()

    # A hook is installed by a factory that receives the hook already in place
    # (none, here) and returns the one to use.
    with graph.on_generate_code(lambda previous: lambda body: ["# inner", *body]):
        assert "# inner" in graph.python_code(root_module="self").src

    assert "# inner" not in graph.python_code(root_module="self").src


def test_tabular_print_lists_every_node():
    graph = _chain()
    rows = graph.print_tabular().splitlines()
    assert all(column in rows[0] for column in ("opcode", "name", "target", "args"))
    assert len(rows) == len(list(graph.nodes)) + 1


def test_dot_output_marks_kinds_and_edges():
    graph = _chain()
    dot = graph.to_dot(graph_name="Probe", rankdir="LR")
    assert dot.startswith("digraph Probe")
    assert "rankdir=LR" in dot
    assert '"neg" -> "invert";' in dot
    assert "ellipse" in dot and "box" in dot


def test_generated_code_reaches_child_modules_through_the_root():
    graph = Graph()
    x = graph.placeholder("x")
    out = graph.call_module("body", (x,))
    graph.output(out)
    assert "self.body" in graph.python_code(root_module="self").src

