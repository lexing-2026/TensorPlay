"""Node classification events recorded while finding accelerator subgraphs.

The finder walks a graph once, records why each node was kept or dropped, and
can persist that log to disk for debugging.  Four dump modes are supported:
silent, full log, one tracked node, and every node with a non-trivial history.
"""

import os

import pytest

import tensorplay as tp
from tensorplay.graph import symbolic_trace
from tensorplay.graph.passes.operator_support import OperatorSupportBase
from tensorplay.graph.passes.shape_prop import ShapeProp
from tensorplay.graph.passes.splitter_base import (
    ALL_SUFFIX,
    ENV_TRACKER_NODES,
    NODES_SUFFIX,
    GraphNetAccNodesFinder,
    NodeEventTracker,
)


class _Supports(OperatorSupportBase):
    def __init__(self, names):
        self.names = tuple(names)

    def is_node_supported(self, submodules, node):
        return any(name in str(node.target) for name in self.names)


class _ScalarThenTensor(tp.nn.Module):
    """A supported chain ending in a host scalar, plus a host-side reader."""

    def forward(self, x, y):
        n = x.sum().item()
        return tp.relu(y) * n, y + n


def _build(names=("relu", "sum", "item", "mul")):
    graph_module = symbolic_trace(_ScalarThenTensor())
    ShapeProp(graph_module).propagate(tp.rand(2, 2), tp.rand(2, 2))
    return graph_module, _Supports(names)


def _find(graph_module, support, tracker, allow_non_tensor=False):
    finder = GraphNetAccNodesFinder(graph_module, support, allow_non_tensor)
    finder.tracker = tracker
    return finder()


def _events_of(tracker, name):
    return [tracker.events[index] for index in tracker.node_events[name]]


def test_tracker_records_support_decisions():
    graph_module, support = _build()
    tracker = NodeEventTracker(0, "/tmp/unused")

    acc_nodes = _find(graph_module, support, tracker)

    assert {node.name for node in acc_nodes} == {"relu", "sum_0"}

    # Nodes the backend cannot run, and nodes that are not callable at all.
    assert _events_of(tracker, "x")[0].desc == "init_cpu|not_callable"
    assert _events_of(tracker, "output")[0].desc == "init_cpu|not_callable"
    assert _events_of(tracker, "add")[0].desc == "init_cpu|operator_support"

    # Supported nodes start in the accelerator set.
    assert _events_of(tracker, "relu")[0].desc == "init_acc|callable_and_operator_supported"

    # A supported node producing a non-tensor that a host node consumes leaves.
    item_events = _events_of(tracker, "item")
    assert len(item_events) == 2
    assert item_events[1].desc == "acc_del|non_tensor_output_with_cpu_user"

    # A supported node that reads that scalar leaves as well, naming the producer.
    mul_events = _events_of(tracker, "mul")
    assert len(mul_events) == 2
    assert mul_events[1].desc == "acc_del|user_of_new_cpu_node"
    assert mul_events[1].dep is not None
    assert mul_events[1].dep.name == "item"


def test_tracker_is_silent_in_mode_zero(tmp_path):
    graph_module, support = _build()
    base = str(tmp_path / "mode0")
    tracker = NodeEventTracker(0, base)

    _find(graph_module, support, tracker)

    assert not os.path.exists(base + ALL_SUFFIX)
    assert not os.path.exists(base + NODES_SUFFIX)
    assert tracker.events  # the log still exists in memory


def test_tracker_dumps_every_event_in_mode_one(tmp_path):
    graph_module, support = _build()
    base = str(tmp_path / "mode1")
    tracker = NodeEventTracker(1, base)

    _find(graph_module, support, tracker)

    all_file = base + ALL_SUFFIX
    assert os.path.exists(all_file)
    assert not os.path.exists(base + NODES_SUFFIX)

    expected = []
    for name, descriptions in tracker.to_dict().items():
        expected.append(f"Node: {name}:")
        expected.extend(descriptions)
    with open(all_file) as stream:
        assert stream.read().splitlines() == expected

    # The textual form is "<producer>: <verdict> <dependency>", with "#" for none.
    assert "item: acc_del|non_tensor_output_with_cpu_user #" in expected
    assert "mul: acc_del|user_of_new_cpu_node item" in expected


def test_tracker_dumps_a_single_node_in_mode_two(tmp_path, monkeypatch):
    graph_module, support = _build()
    base = str(tmp_path / "mode2")
    monkeypatch.setenv(ENV_TRACKER_NODES, "mul")
    tracker = NodeEventTracker(2, base)

    _find(graph_module, support, tracker)

    assert os.path.exists(base + ALL_SUFFIX)
    with open(base + NODES_SUFFIX) as stream:
        assert stream.read().splitlines() == [
            "===== Tracking node mul =====",
            "|-mul: init_acc|callable_and_operator_supported #",
            "|-mul: acc_del|user_of_new_cpu_node item",
            "| |-item: init_acc|callable_and_operator_supported #",
            "| |-item: acc_del|non_tensor_output_with_cpu_user #",
            "===== End of tracking node mul =====",
        ]


def test_tracker_dumps_multi_event_nodes_in_mode_three(tmp_path):
    graph_module, support = _build()
    base = str(tmp_path / "mode3")
    tracker = NodeEventTracker(3, base)

    _find(graph_module, support, tracker)

    with open(base + NODES_SUFFIX) as stream:
        assert stream.read().splitlines() == [
            "===== Tracking node item =====",
            "|-item: init_acc|callable_and_operator_supported #",
            "|-item: acc_del|non_tensor_output_with_cpu_user #",
            "===== End of tracking node item =====",
            "===== Tracking node mul =====",
            "|-mul: init_acc|callable_and_operator_supported #",
            "|-mul: acc_del|user_of_new_cpu_node item",
            "| |-item: init_acc|callable_and_operator_supported #",
            "| |-item: acc_del|non_tensor_output_with_cpu_user #",
            "===== End of tracking node mul =====",
        ]


def test_recursive_tracking_follows_the_dependency(tmp_path):
    graph_module, support = _build()
    base = str(tmp_path / "recursive")
    tracker = NodeEventTracker(2, base)
    _find(graph_module, support, tracker)

    lines = []
    tracker.print_node("mul", recursive=True, tab="", writer=lines.append)

    assert lines == [
        "mul: init_acc|callable_and_operator_supported #",
        "mul: acc_del|user_of_new_cpu_node item",
        "| item: init_acc|callable_and_operator_supported #",
        "| item: acc_del|non_tensor_output_with_cpu_user #",
    ]


def test_allow_non_tensor_skips_the_reduction():
    graph_module, support = _build()
    tracker = NodeEventTracker(0, "/tmp/unused")

    acc_nodes = _find(graph_module, support, tracker, allow_non_tensor=True)

    assert {node.name for node in acc_nodes} == {"relu", "sum_0", "item", "mul"}
    # Nothing is dropped, so every node keeps a single verdict.
    for name in ("item", "mul"):
        assert len(_events_of(tracker, name)) == 1
