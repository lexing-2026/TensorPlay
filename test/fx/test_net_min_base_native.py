"""Searching a graph for the nodes that make two runs disagree."""

from unittest import mock

import pytest

import tensorplay as tp
from tensorplay.graph import GraphModule, symbolic_trace
from tensorplay.graph.passes.net_min_base import (
    GraphNetMinimizerResultMismatchError,
    _MinimizerBase,
    _MinimizerSettingBase,
)


class _SimpleModule(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = tp.nn.Linear(10, 5)
        self.linear2 = tp.nn.Linear(5, 5)  # traced node name is "linear_0"
        self.relu = tp.nn.ReLU()

    def forward(self, x):
        x = self.linear(x)
        x = self.linear2(x)
        x = self.relu(x)
        return x


def _callable_names(module):
    """Names of the nodes a slice actually executes, without its plumbing."""

    return [
        node.name
        for node in module.graph.nodes
        if node.op in {"call_function", "call_module", "call_method"}
    ]


def _make_minimizer(traverse_method="block"):
    return _MinimizerBase(
        module=symbolic_trace(_SimpleModule()),
        sample_input=(tp.randn(2, 10),),
        settings=_MinimizerSettingBase(traverse_method=traverse_method),
        compare_fn=mock.MagicMock(),
    )


def _culprits_when(culprit_names):
    """Run a block search where any slice containing every name disagrees."""

    minimizer = _make_minimizer()

    def run_and_compare_side_effect(
        split_module, submod_name, output_names, report_idx=-1
    ):
        submodule = getattr(split_module, submod_name)
        if set(culprit_names) <= set(_callable_names(submodule)):
            raise GraphNetMinimizerResultMismatchError

    with mock.patch.object(
        _MinimizerBase, "_run_and_compare", side_effect=run_and_compare_side_effect
    ):
        culprits = minimizer.minimize()
    return {node.name for node in culprits}


def test_no_discrepancy_returns_an_empty_set():
    minimizer = _make_minimizer()
    shared = tp.zeros((2, 5))
    minimizer.compare_fn.return_value = (0, True)

    with (
        mock.patch.object(_MinimizerBase, "run_a", return_value=shared),
        mock.patch.object(_MinimizerBase, "run_b", return_value=shared),
    ):
        culprits = minimizer.minimize()

    assert culprits == set()


@pytest.mark.parametrize(
    "culprit_names",
    [
        ["linear", "linear_0", "relu"],
        ["linear"],
        ["relu"],
        ["linear_0"],
        ["linear_0", "relu"],
        ["linear", "linear_0"],
    ],
)
def test_block_search_isolates_the_bad_block(culprit_names):
    assert _culprits_when(culprit_names) == set(culprit_names)


def test_block_search_can_stop_after_the_first_pass():
    minimizer = _make_minimizer()

    def run_and_compare_side_effect(
        split_module, submod_name, output_names, report_idx=-1
    ):
        submodule = getattr(split_module, submod_name)
        if {"linear_0", "relu"} <= set(_callable_names(submodule)):
            raise GraphNetMinimizerResultMismatchError

    with mock.patch.object(
        _MinimizerBase, "_run_and_compare", side_effect=run_and_compare_side_effect
    ):
        minimizer.minimize(find_last_node=True)

    lines = [line for report in minimizer.reports for line in report]
    assert any("Finish pass 1" in line for line in lines)
    # Only the end of the block is searched, so the start pass never runs.
    assert not any("Finish pass 2" in line for line in lines)


def test_sequential_traverse_stops_at_the_first_culprit():
    minimizer = _make_minimizer(traverse_method="sequential")
    visited = []

    def run_and_compare_side_effect(
        split_module, submod_name, output_names, report_idx=-1
    ):
        visited.append(list(output_names))
        if "linear_0" in output_names:
            raise GraphNetMinimizerResultMismatchError

    with mock.patch.object(
        _MinimizerBase, "_run_and_compare", side_effect=run_and_compare_side_effect
    ):
        culprits = minimizer.minimize()

    assert {node.name for node in culprits} == {"linear_0"}
    assert [names[0] for names in visited] == ["linear", "linear_0"]


def test_sequential_traverse_find_all_keeps_going():
    minimizer = _make_minimizer(traverse_method="sequential")
    minimizer.settings.find_all = True

    def run_and_compare_side_effect(
        split_module, submod_name, output_names, report_idx=-1
    ):
        if output_names and output_names[0] in {"linear", "relu"}:
            raise GraphNetMinimizerResultMismatchError

    with mock.patch.object(
        _MinimizerBase, "_run_and_compare", side_effect=run_and_compare_side_effect
    ):
        culprits = minimizer.minimize()

    assert {node.name for node in culprits} == {"linear", "relu"}


def test_sequential_traverse_records_every_visit_in_the_report():
    minimizer = _make_minimizer(traverse_method="sequential")

    with mock.patch.object(_MinimizerBase, "_run_and_compare"):
        minimizer.minimize()

    assert minimizer.iteration == 3
    assert any("Visit node: linear_0" in line for report in minimizer.reports for line in report)


def test_binary_traverse_isolates_a_single_node():
    minimizer = _make_minimizer(traverse_method="binary")

    def run_and_compare_side_effect(
        split_module, submod_name, output_names, report_idx=-1
    ):
        submodule = getattr(split_module, submod_name)
        if "relu" in _callable_names(submodule):
            raise GraphNetMinimizerResultMismatchError

    with mock.patch.object(
        _MinimizerBase, "_run_and_compare", side_effect=run_and_compare_side_effect
    ):
        culprits = minimizer.minimize()

    assert {node.name for node in culprits} == {"relu"}


def test_skip_traverse_needs_the_nodes_to_skip():
    minimizer = _make_minimizer(traverse_method="skip")

    with pytest.raises(RuntimeError):
        minimizer.minimize()


def test_skip_traverse_checks_the_runs_between_skipped_nodes():
    minimizer = _make_minimizer(traverse_method="skip")
    checked = []

    def run_and_compare_side_effect(
        split_module, submod_name, output_names, report_idx=-1
    ):
        submodule = getattr(split_module, submod_name)
        checked.append(_callable_names(submodule))

    with mock.patch.object(
        _MinimizerBase, "_run_and_compare", side_effect=run_and_compare_side_effect
    ):
        culprits = minimizer.minimize(skip_nodes=["linear_0"])

    assert culprits == set()
    # The skipped node splits the graph into a leading and a trailing run.
    assert ["linear"] in checked
    assert ["relu"] in checked


def test_defined_traverse_reports_an_empty_set():
    minimizer = _make_minimizer(traverse_method="defined")

    def run_and_compare_side_effect(
        split_module, submod_name, output_names, report_idx=-1
    ):
        raise GraphNetMinimizerResultMismatchError

    with mock.patch.object(
        _MinimizerBase, "_run_and_compare", side_effect=run_and_compare_side_effect
    ):
        culprits = minimizer.minimize()

    assert culprits == set()


def test_run_errors_are_wrapped():
    minimizer = _make_minimizer(traverse_method="defined")

    def run_and_compare_side_effect(*args, **kwargs):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        with mock.patch.object(
            _MinimizerBase, "_run_and_compare", side_effect=run_and_compare_side_effect
        ):
            minimizer._run_and_compare(None, None, None)

    with mock.patch.object(
        _MinimizerBase, "_get_submod_inputs", return_value=((), ())
    ), mock.patch.object(_MinimizerBase, "run_a", side_effect=RuntimeError("boom")):
        split_module, submod_name = minimizer._build_submodule(set(minimizer._collect_nodes(None, None)))
        with pytest.raises(Exception):
            minimizer._run_and_compare(split_module, submod_name, ["relu"])

    assert minimizer.settings.traverse_method == "defined"


def test_unknown_traverse_method_is_rejected():
    minimizer = _make_minimizer(traverse_method="nonsense")

    with pytest.raises(RuntimeError):
        minimizer.minimize()


def test_placeholder_count_must_match_the_sample_input():
    with pytest.raises(AssertionError):
        _MinimizerBase(
            module=symbolic_trace(_SimpleModule()),
            sample_input=(tp.randn(2, 10), tp.randn(2, 10)),
            settings=_MinimizerSettingBase(),
            compare_fn=mock.MagicMock(),
        )


def test_a_non_graph_module_is_rejected():
    with pytest.raises(AssertionError):
        _MinimizerBase(
            module=_SimpleModule(),
            sample_input=(tp.randn(2, 10),),
            settings=_MinimizerSettingBase(),
            compare_fn=mock.MagicMock(),
        )


def test_settings_render_as_key_value_lines():
    text = str(_MinimizerSettingBase(traverse_method="binary"))

    assert "traverse_method: binary" in text
    assert "find_all: False" in text


class _DifferentSecondImplementation(_MinimizerBase):
    """An implementation pair that really runs, where ``run_b`` zeroes the result."""

    def run_a(self, mod, inputs, report_idx=-1):
        return mod(*inputs)

    def run_b(self, mod, inputs, report_idx=-1):
        return mod(*inputs) * 0


def _compare(a, b, names):
    discrepancy = tp.abs(a - b).sum()
    return float(discrepancy.item()), bool((discrepancy < 1e-6).item())


def test_a_real_run_finds_the_node_that_changes_the_result():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = tp.nn.Linear(4, 4)

        def forward(self, x):
            return tp.relu(self.linear(x))

    minimizer = _DifferentSecondImplementation(
        module=symbolic_trace(M()),
        sample_input=(tp.randn(2, 4),),
        compare_fn=_compare,
        settings=_MinimizerSettingBase(traverse_method="sequential"),
    )

    culprits = minimizer.minimize()

    assert [node.name for node in culprits] == ["linear"]
    assert minimizer.results


def test_the_slice_carries_only_the_selected_nodes():
    minimizer = _make_minimizer()
    node = next(
        node for node in minimizer.module.graph.nodes if node.name == "linear_0"
    )

    split_module, submod_name = minimizer._build_submodule({node})

    submodule = getattr(split_module, submod_name)
    assert _callable_names(submodule) == ["linear_0"]
    assert isinstance(split_module, GraphModule)
