"""Provenance records: what a node came from, in what pass, and whether two such
records describe the same history.
"""

import tensorplay as tp
from tensorplay.graph.traceback import (
    get_graph_provenance_json,
    NodeSource,
    NodeSourceAction,
)


def _source(pass_name="test_pass", action=NodeSourceAction.CREATE):
    return NodeSource(node=None, pass_name=pass_name, action=action)


def test_a_record_without_a_node_renders_empty_fields():
    source = _source()
    assert str(source).strip() == "(name=, pass_name=test_pass, action=create, graph_id=-1)"
    assert source.to_dict() == {
        "name": "",
        "target": "",
        "pass_name": "test_pass",
        "action": "create",
        "graph_id": -1,
        "from_node": [],
    }


def test_a_record_survives_a_round_trip_through_its_mapping():
    source = _source()
    assert NodeSource._from_dict(source.to_dict()) == source


def test_records_report_the_node_and_its_history():
    graph = tp.graph.Graph()
    node = graph.call_function(tp.add, (1, 2))
    nested = _source()
    node.meta["from_node"] = [nested]

    source = NodeSource(node=node, pass_name="test_pass", action=NodeSourceAction.CREATE)
    rendered = str(source).strip().splitlines()
    assert rendered[0] == (
        f"(name=add, pass_name=test_pass, action=create, graph_id={id(graph)})"
    )
    assert rendered[1] == "    (name=, pass_name=test_pass, action=create, graph_id=-1)"

    payload = source.to_dict()
    assert payload["name"] == "add"
    assert payload["graph_id"] == id(graph)
    assert payload["from_node"] == [nested.to_dict()]


def test_equal_records_collapse_in_sets_and_mappings():
    first = _source()
    second = _source()
    assert first == second
    assert hash(first) == hash(second)
    assert len({first, second}) == 1
    table = {first: "value1", second: "value2"}
    assert len(table) == 1
    assert table[first] == "value2"


def test_records_differ_by_pass_and_by_action():
    left = _source(pass_name="test_pass_1")
    right = _source(pass_name="test_pass_2")
    assert left != right
    assert hash(left) != hash(right)

    created = _source(action=NodeSourceAction.CREATE)
    replaced = _source(action=NodeSourceAction.REPLACE)
    assert created != replaced
    assert hash(created) != hash(replaced)


def test_two_records_of_the_same_node_agree():
    graph = tp.graph.Graph()
    node = graph.call_function(tp.exp, (1,))
    first = NodeSource(node=node, pass_name="p", action=NodeSourceAction.CREATE)
    second = NodeSource(node=node, pass_name="p", action=NodeSourceAction.CREATE)
    assert first == second
    assert hash(first) == hash(second)


def test_provenance_json_covers_rewritten_function_nodes():
    graph = tp.graph.Graph()
    node = graph.call_function(tp.neg, (1,))
    node.meta["from_node"] = [_source(pass_name="rewrote")]
    provenance = get_graph_provenance_json(graph)
    assert set(provenance) == {node.name}
    entry = provenance[node.name][0]
    assert entry["pass_name"] == "rewrote"
    assert entry["action"] == "create"
