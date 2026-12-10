"""Splitting a graph into components by tag.

Each component becomes a child graph module; the parent graph calls them in tag
order and passes values across the boundary as inputs.  Splitting changes
neither the answers nor the metadata the nodes carried.
"""

from typing import Any, Dict, List

import pytest

import tensorplay as tp
from tensorplay.graph import GraphModule, symbolic_trace
from tensorplay.graph.passes.split_utils import split_by_tags


class _TwoBranch(tp.nn.Module):
    def forward(self, x, y):
        x = x + x
        y = y * y
        return x - y


class _ThreeLinears(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = tp.nn.Linear(4, 6)
        self.l2 = tp.nn.Linear(4, 6)
        self.l3 = tp.nn.Linear(12, 6)

    def forward(self, x1, x2):
        v1 = self.l1(x1)
        v2 = self.l2(x2)
        return self.l3(tp.cat([v1, v2], 1))


def _tag_by_name(graph, mapping: Dict[str, str], default: str) -> None:
    for node in graph.nodes:
        node.tag = mapping.get(node.name, default)


def test_split_preserves_node_meta():
    """Metadata recorded on a node survives being copied into a component."""

    graph_module = symbolic_trace(_TwoBranch())
    for node in graph_module.graph.nodes:
        node.meta["name"] = node.name
        if node.name == "add":
            node.tag = "a"
        elif node.name == "mul":
            node.tag = "b"
        elif node.name == "sub":
            node.tag = "c"

    split = split_by_tags(graph_module, ["a", "b", "c"])

    for _, child in split.named_children():
        for node in child.graph.nodes:
            if node.op == "output":
                continue
            assert "name" in node.meta
            assert node.meta["name"] == node.name

    # The parent's inputs are copies too, and they keep what they carried.
    for node in split.graph.nodes:
        if node.op == "placeholder":
            assert "name" in node.meta
            assert node.meta["name"] == node.name


def test_split_by_tags_preserves_results():
    module = _ThreeLinears()
    graph_module = symbolic_trace(module)
    for node in graph_module.graph.nodes:
        node.tag = "green"
        if node.name == "linear":
            node.tag = "red"
        elif node.name == "linear_0":
            node.tag = "blue"

    split = split_by_tags(graph_module, ["red", "blue", "green"])

    x1, x2 = tp.randn(2, 4), tp.randn(2, 4)
    assert tp.allclose(split(x1, x2), module(x1, x2))


def test_components_are_called_in_tag_order():
    """The parent graph calls its components in the order the tags were given."""

    module = _ThreeLinears()
    graph_module = symbolic_trace(module)
    for node in graph_module.graph.nodes:
        node.tag = "green"
        if node.name == "linear":
            node.tag = "red"
        elif node.name == "linear_0":
            node.tag = "blue"

    split = split_by_tags(graph_module, ["red", "blue", "green"])

    called = [
        node.target for node in split.graph.nodes if node.op == "call_module"
    ]
    assert called == ["red", "blue", "green"]

    orders = {
        name: child.meta["component_order"]
        for name, child in split.named_children()
    }
    assert orders == {"red": 0, "blue": 1, "green": 2}


def test_each_component_receives_only_what_it_reads():
    module = _ThreeLinears()
    graph_module = symbolic_trace(module)
    for node in graph_module.graph.nodes:
        node.tag = "green"
        if node.name == "linear":
            node.tag = "red"
        elif node.name == "linear_0":
            node.tag = "blue"

    split = split_by_tags(graph_module, ["red", "blue", "green"])
    inputs = {
        name: [node.name for node in child.graph.nodes if node.op == "placeholder"]
        for name, child in split.named_children()
    }

    assert inputs["red"] == ["x1"]
    assert inputs["blue"] == ["x2"]
    # The third component joins the two results, so it takes both.
    assert inputs["green"] == ["linear", "linear_0"]


def test_every_node_needs_a_requested_tag():
    graph_module = symbolic_trace(_TwoBranch())
    for node in graph_module.graph.nodes:
        if node.name == "add":
            node.tag = "a"

    with pytest.raises(AssertionError):
        split_by_tags(graph_module, ["a"])


def test_tags_must_be_non_empty_and_unique():
    graph_module = symbolic_trace(_TwoBranch())
    with pytest.raises(ValueError):
        split_by_tags(graph_module, [])

    _tag_by_name(graph_module.graph, {}, "a")
    with pytest.raises(ValueError):
        split_by_tags(graph_module, ["a", "a"])


def test_split_rejects_a_non_graph_module():
    with pytest.raises(TypeError):
        split_by_tags(_TwoBranch(), ["a"])


def test_return_tuple_wraps_every_component_result():
    """With ``return_tuple`` the components report a one-tuple of results."""

    graph_module = symbolic_trace(_TwoBranch())
    for node in graph_module.graph.nodes:
        node.tag = "a"

    split = split_by_tags(graph_module, ["a"], return_tuple=True)
    (child,) = list(split.children())
    assert isinstance(child.graph.output_node.args[0], tuple)
    assert len(child.graph.output_node.args[0]) == 1

    x, y = tp.randn(2, 3), tp.randn(2, 3)
    assert tp.allclose(split(x, y), x + x - y * y)


def test_shared_component_reads_one_value_from_the_parent():
    """A value used by two components is computed once in the parent."""

    class _FanOut(tp.nn.Module):
        def forward(self, x):
            shared = tp.relu(x)
            return tp.neg(shared) + tp.sigmoid(shared)

    graph_module = symbolic_trace(_FanOut())
    for node in graph_module.graph.nodes:
        node.tag = "left" if node.name == "neg" else "right"
        if node.name == "relu":
            node.tag = "value"

    split = split_by_tags(graph_module, ["value", "left", "right"])
    sample = tp.randn(2, 3)
    assert tp.allclose(split(sample), tp.neg(tp.relu(sample)) + tp.sigmoid(tp.relu(sample)))
    # Only one relu survives: the parent runs it once and shares the result.
    relu_nodes = [
        node
        for child in split.children()
        for node in child.graph.nodes
        if node.op == "call_function" and "relu" in str(node.target)
    ]
    assert len(relu_nodes) == 1


def test_fqn_mapping_is_empty_for_an_inlined_graph():
    """Attribute paths are only remapped when a graph calls child modules."""

    module = _ThreeLinears()
    graph_module = symbolic_trace(module)
    for node in graph_module.graph.nodes:
        node.tag = "all"

    split, mapping = split_by_tags(graph_module, ["all"], return_fqn_mapping=True)
    assert isinstance(split, GraphModule)
    # Every module was inlined during tracing, so no submodule path was moved.
    assert mapping == {}


def test_split_output_type_is_preserved():
    class _Shape(tp.nn.Module):
        def forward(self, x):
            return tp.relu(x * 0.5)

    graph_module = symbolic_trace(_Shape())
    for node in graph_module.graph.nodes:
        node.tag = "single"

    split = split_by_tags(graph_module, ["single"])
    sample = tp.randn(2, 3)
    assert type(split(sample)) is type(_Shape()(sample))
    assert tp.allclose(split(sample), _Shape()(sample))
