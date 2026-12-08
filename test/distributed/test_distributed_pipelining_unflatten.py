"""Module outlining and naming helpers for pipelined graphs."""

import pytest

import tensorplay as tp
from tensorplay.distributed.pipelining import _unflatten
from tensorplay.graph import symbolic_trace
from tensorplay.graph.graph import Graph


class _Node:
    def __init__(self, meta=None):
        self.meta = meta or {}


# --- naming ----------------------------------------------------------------


def test_a_module_path_becomes_an_identifier():
    assert _unflatten._safe_name("block.inner", set()) == "block_inner"


def test_punctuation_is_replaced():
    assert _unflatten._safe_name("a-b/c", set()) == "a_b_c"


def test_a_leading_digit_is_prefixed():
    assert _unflatten._safe_name("3layer", set()) == "outlined_3layer"


def test_an_empty_path_gets_a_default_name():
    assert _unflatten._safe_name("", set()) == "outlined"


def test_an_identifier_is_disambiguated():
    used = {"block"}

    first = _unflatten._safe_name("block", used)
    second = _unflatten._safe_name("block", used)

    assert first == "block_0"
    assert second == "block_1"
    assert used == {"block", "block_0", "block_1"}


# --- module stack metadata -------------------------------------------------


def test_a_stack_mapping_uses_its_last_entry():
    node = _Node({"nn_module_stack": {"layer": ("root.sub", 0)}})

    assert _unflatten._module_stack_path(node) == "root.sub"


def test_a_stack_mapping_with_a_string_value():
    node = _Node({"nn_module_stack": {"layer": "root.sub"}})

    assert _unflatten._module_stack_path(node) == "root.sub"


def test_a_stack_sequence_uses_its_last_entry():
    node = _Node({"nn_module_stack": ("root", "sub")})

    assert _unflatten._module_stack_path(node) == "sub"


def test_a_string_stack_is_returned_as_is():
    node = _Node({"nn_module_stack": "root.sub"})

    assert _unflatten._module_stack_path(node) == "root.sub"


def test_a_missing_stack_is_empty():
    assert _unflatten._module_stack_path(_Node()) == ""
    assert _unflatten._module_stack_path(_Node({"nn_module_stack": {}})) == ""


def test_the_top_level_path_is_the_first_component():
    node = _Node({"nn_module_stack": {"layer": ("root.sub", 0)}})

    assert _unflatten._top_level_module_path(node) == "root"


def test_a_missing_top_level_path_is_empty():
    assert _unflatten._top_level_module_path(_Node()) == ""


# --- attribute helpers -----------------------------------------------------


def test_a_nested_attribute_is_resolved():
    class _Box:
        pass

    root = _Box()
    root.child = _Box()
    root.child.value = 5

    assert _unflatten._resolve_attr(root, "child.value") == 5


def test_a_missing_attribute_propagates():
    with pytest.raises(AttributeError):
        _unflatten._resolve_attr(object(), "missing")


def test_a_reference_can_be_attached_to_a_module():
    class _Module(tp.nn.Module):
        pass

    class _Source:
        pass

    source = _Source()
    source.child = tp.nn.ReLU()
    module = _Module()

    _unflatten._attach_reference(module, source, "child")

    assert module.child is source.child


def test_an_existing_attribute_is_kept():
    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.child = tp.nn.Sigmoid()

    class _Source:
        pass

    source = _Source()
    source.child = tp.nn.ReLU()
    module = _Module()
    existing = module.child

    _unflatten._attach_reference(module, source, "child")

    assert module.child is existing


def test_a_missing_source_attribute_is_ignored():
    class _Module(tp.nn.Module):
        pass

    class _Source:
        pass

    module = _Module()

    _unflatten._attach_reference(module, _Source(), "missing")

    assert not hasattr(module, "missing")


def test_empty_references_are_ignored():
    class _Module(tp.nn.Module):
        pass

    module = _Module()

    _unflatten._attach_reference(module, None, "child")
    _unflatten._attach_reference(module, object(), "")

    assert not hasattr(module, "child")


# --- node metadata ---------------------------------------------------------


def test_node_metadata_is_copied_independently():
    graph = Graph()
    source = graph.placeholder("source")
    target = graph.placeholder("target")
    source.meta = {"value": 1}
    source.tag = "label"
    source.size_bytes = 9

    _unflatten._copy_node_metadata(source, target)

    assert target.meta == {"value": 1}
    assert target.meta is not source.meta
    assert target.tag == "label"
    assert target.size_bytes == 9

    target.meta["value"] = 2
    assert source.meta == {"value": 1}


# --- outlining -------------------------------------------------------------


class _TwoLayer(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = tp.nn.Linear(3, 3)
        self.second = tp.nn.Linear(3, 3)

    def forward(self, x):
        return self.second(tp.relu(self.first(x)))


def test_outlining_requires_a_graph():
    with pytest.raises(TypeError, match="expected Graph"):
        _unflatten._outline_submodules(object())


def test_an_outlined_graph_keeps_the_original_behavior():
    module = _TwoLayer()
    traced = symbolic_trace(module)
    example = tp.ones(2, 3)
    expected = traced(example)

    outlined = _unflatten._outline_submodules(traced.graph)

    assert isinstance(outlined, type(traced))
    assert outlined(example).tolist() == expected.tolist()


def test_outlining_keeps_the_graph_shape():
    traced = symbolic_trace(_TwoLayer())

    outlined = _unflatten._outline_submodules(traced.graph)

    assert [node.op for node in outlined.graph.nodes] == [
        node.op for node in traced.graph.nodes
    ]
