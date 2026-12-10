"""Readable rendering of a graph with selected metadata.

``print_readable`` normally shows just the code a node turned into.  A caller
that keeps its own annotations in ``node.meta`` can name the keys it wants and
see them next to the statement they describe.
"""

import tensorplay as tp
from tensorplay.graph import symbolic_trace


class _Trig(tp.nn.Module):
    def forward(self, x):
        return tp.sin(x) + tp.cos(x)


def _annotate(graph, key, values):
    """Give successive call nodes the successive entries of ``values``."""

    index = 0
    for node in graph.nodes:
        if node.op != "call_function":
            continue
        node.meta[key] = values(index)
        index += 1


def test_listed_meta_keys_appear_next_to_each_statement():
    graph_module = symbolic_trace(_Trig())
    _annotate(graph_module.graph, "my_custom_key", lambda index: f"value_{index}")
    _annotate(graph_module.graph, "another_key", lambda index: index * 10)

    output = graph_module.print_readable(
        print_output=False, additional_meta=["my_custom_key", "another_key"]
    )

    assert "my_custom_key: value_0" in output
    assert "another_key: 0" in output
    assert "my_custom_key: value_1" in output
    assert "another_key: 10" in output
    assert "my_custom_key: value_2" in output
    assert "another_key: 20" in output


def test_keys_that_are_not_in_the_metadata_are_omitted():
    graph_module = symbolic_trace(_Trig())
    _annotate(graph_module.graph, "existing_key", lambda index: "exists")

    output = graph_module.print_readable(
        print_output=False, additional_meta=["existing_key", "nonexistent_key"]
    )

    assert "existing_key: exists" in output
    assert "nonexistent_key" not in output


def test_sequence_numbers_render():
    graph_module = symbolic_trace(_Trig())
    _annotate(graph_module.graph, "seq_nr", lambda index: index)

    output = graph_module.print_readable(print_output=False, additional_meta=["seq_nr"])

    assert "seq_nr: 0" in output
    assert "seq_nr: 1" in output
    assert "seq_nr: 2" in output


def test_no_requested_metadata_still_renders_the_code():
    graph_module = symbolic_trace(_Trig())

    output = graph_module.print_readable(print_output=False, additional_meta=None)

    assert "sin" in output


class _Inner(tp.nn.Module):
    def forward(self, x):
        return tp.relu(x)


class _Outer(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = _Inner()

    def forward(self, x):
        return self.inner(tp.sin(x))


def test_nested_modules_annotate_the_flat_graph():
    graph_module = symbolic_trace(_Outer())
    _annotate(graph_module.graph, "layer", lambda index: "outer")

    output = graph_module.print_readable(print_output=False, additional_meta=["layer"])

    assert "layer: outer" in output


def test_metadata_comes_before_the_rest_of_the_comment():
    graph_module = symbolic_trace(_Trig())
    _annotate(graph_module.graph, "custom", lambda index: {"test": "value"})
    _annotate(graph_module.graph, "my_key", lambda index: "my_value")

    output = graph_module.print_readable(print_output=False, additional_meta=["my_key"])

    for line in output.splitlines():
        if "my_key: my_value" not in line:
            continue
        if "#" not in line:
            continue
        comment = line.rsplit("#", 1)[1]
        assert comment.strip().startswith("my_key: my_value")
        break
    else:
        raise AssertionError("the requested metadata was not rendered")


def test_an_empty_selection_adds_nothing():
    graph_module = symbolic_trace(_Trig())

    output = graph_module.print_readable(print_output=False, additional_meta=[])

    assert "sin" in output
    assert "#" not in output.split("\n")[2]


def test_several_keys_are_comma_separated():
    graph_module = symbolic_trace(_Trig())
    _annotate(graph_module.graph, "key1", lambda index: "val1")
    _annotate(graph_module.graph, "key2", lambda index: "val2")
    _annotate(graph_module.graph, "key3", lambda index: "val3")

    output = graph_module.print_readable(
        print_output=False, additional_meta=["key1", "key2", "key3"]
    )

    assert "key1: val1" in output
    assert "key2: val2" in output
    assert "key3: val3" in output
    assert ", " in output


class _Mixed(tp.nn.Module):
    def forward(self, x):
        a = tp.sin(x)
        b = tp.cos(x)
        return tp.relu(a + b)


def test_sequence_numbers_across_several_operations():
    graph_module = symbolic_trace(_Mixed())
    _annotate(graph_module.graph, "seq_nr", lambda index: 100 + index)

    output = graph_module.print_readable(print_output=False, additional_meta=["seq_nr"])

    assert "seq_nr: 100" in output
    assert "seq_nr: 101" in output
    assert "seq_nr: 102" in output
    assert "seq_nr: 103" in output
