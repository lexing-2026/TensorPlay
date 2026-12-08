"""Operator coverage summaries over traced graphs."""

import csv

import pytest

import tensorplay as tp
from tensorplay.distributed.tensor.debug import _op_coverage


class _Graph:
    def __init__(self, nodes):
        self.nodes = nodes


class _GraphHolder:
    def __init__(self, nodes):
        self.graph = _Graph(nodes)


@pytest.fixture(autouse=True)
def _clear_graphs():
    _op_coverage.graphs.clear()
    try:
        yield
    finally:
        _op_coverage.graphs.clear()


def model():
    return tp.nn.Sequential(tp.nn.Linear(3, 2), tp.nn.ReLU(), tp.nn.ReLU())


# --- compiler hook ---------------------------------------------------------


def test_the_compiler_hook_records_the_graph_module():
    graph_module = object()

    result = _op_coverage.fwd_bwd_compiler(graph_module)

    assert result is graph_module
    assert _op_coverage.graphs == [graph_module]


# --- node access -----------------------------------------------------------


def test_nodes_are_read_through_a_graph_attribute():
    assert _op_coverage._graph_nodes(_GraphHolder([1, 2])) == [1, 2]


def test_nodes_are_read_directly_when_the_object_is_a_graph():
    assert _op_coverage._graph_nodes(_Graph([3])) == [3]


def test_an_object_without_nodes_yields_none():
    assert _op_coverage._graph_nodes(object()) == []


# --- target naming ---------------------------------------------------------


def test_a_function_reports_its_name():
    assert _op_coverage._target_name(tp.add) == "add"


def test_a_class_reports_its_qualified_name():
    assert _op_coverage._target_name(tp.nn.Linear) == "Linear"


def test_other_objects_fall_back_to_their_text_form():
    assert _op_coverage._target_name("namespace.add") == "namespace.add"


# --- graph capture ---------------------------------------------------------


def test_a_model_is_traced_into_one_graph_module():
    graphs = _op_coverage.get_tp_decomp_graphs(model(), (tp.randn(2, 3),))

    assert len(graphs) == 1
    assert hasattr(graphs[0], "graph")
    assert _op_coverage.graphs == graphs


def test_a_previous_capture_is_discarded(monkeypatch):
    _op_coverage.graphs.append("stale")

    graphs = _op_coverage.get_tp_decomp_graphs(model(), (tp.randn(2, 3),))

    assert "stale" not in _op_coverage.graphs
    assert len(graphs) == 1


def test_a_failed_trace_falls_back_to_the_module_graph(monkeypatch):
    holder = _GraphHolder([])

    def fail(*args, **kwargs):
        raise RuntimeError("cannot trace")

    monkeypatch.setattr(_op_coverage, "_capture_graph", fail)

    graphs = _op_coverage.get_tp_decomp_graphs(holder, ())

    assert graphs == [holder.graph]


def test_without_any_graph_nothing_is_collected(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("cannot trace")

    monkeypatch.setattr(_op_coverage, "_capture_graph", fail)

    assert _op_coverage.get_tp_decomp_graphs(object(), ()) == []


# --- support lookup --------------------------------------------------------


def test_an_unregistered_operation_is_not_supported():
    def custom(*args):
        return None

    assert _op_coverage._supported(custom) is False


def test_a_traced_linear_operation_is_supported():
    graphs = _op_coverage.get_tp_decomp_graphs(model(), (tp.randn(2, 3),))
    targets = [
        node.target
        for node in _op_coverage._graph_nodes(graphs[0])
        if getattr(node, "op", None) == "call_function"
    ]

    supported = {
        _op_coverage._target_name(target): _op_coverage._supported(target)
        for target in targets
    }

    assert supported["linear"] is True
    assert supported["relu"] is False


# --- coverage summary ------------------------------------------------------


def test_operations_are_counted_and_sorted_by_frequency(capsys):
    rows = _op_coverage.print_op_coverage_summary(model(), (tp.randn(2, 3),))

    assert rows[0][0] == "relu"
    assert rows[0][2] == 2
    assert rows[1][0] == "linear"
    assert rows[1][2] == 1
    assert all(len(row) == 4 for row in rows)
    assert isinstance(rows[0][3], bool)

    output = capsys.readouterr().out
    assert "Operator" in output
    assert "Total Count" in output


def test_only_function_calls_are_counted(monkeypatch):
    class _Node:
        op = "placeholder"
        target = tp.add

    monkeypatch.setattr(
        _op_coverage, "_graph_nodes", lambda graph_module: [_Node()]
    )

    rows = _op_coverage.print_op_coverage_summary(object(), ())

    assert rows == []


def test_a_csv_summary_is_written_to_the_working_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    rows = _op_coverage.print_op_coverage_summary(
        model(), (tp.randn(2, 3),), output_csv=True
    )
    capsys.readouterr()

    with (tmp_path / "op_summary.csv").open(newline="", encoding="utf-8") as stream:
        written = list(csv.reader(stream))

    assert written[0] == ["Operator", "Schema", "Total Count", "Supported"]
    assert len(written) == len(rows) + 1
    assert written[1][0] == rows[0][0]


def test_no_csv_is_written_without_the_flag(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    _op_coverage.print_op_coverage_summary(model(), (tp.randn(2, 3),))
    capsys.readouterr()

    assert sorted(path.name for path in tmp_path.iterdir()) == []
