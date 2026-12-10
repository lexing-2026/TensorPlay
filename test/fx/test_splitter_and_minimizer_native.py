"""Accelerator/host splitting: node classification, region assembly, tagging,
and the machinery that replays a model to capture each child's inputs.

The splitter is exercised against real execution: shape propagation runs the
graph once, the split module is called and compared with the original, and the
same checks are repeated with an accelerator sample when one is present.
"""

import pytest

import tensorplay as tp
from tensorplay.graph import symbolic_trace
from tensorplay.graph.passes import ShapeProp
from tensorplay.graph.passes.net_min_base import (
    GraphNetMinimizerBadModuleError,
    GraphNetMinimizerResultMismatchError,
    GraphNetMinimizerRunFuncError,
    _MinimizerSettingBase,
)
from tensorplay.graph.passes.operator_support import OperatorSupport
from tensorplay.graph.passes.splitter_base import (
    GraphNetAccNodesFinder,
    GraphNetSplitterInternalError,
    NodeEvent,
    NodeEventTracker,
    SplitResult,
    Subgraph,
    _SplitterBase,
    _SplitterSettingBase,
    generate_inputs_for_submodules,
)

_MUL_SUPPORT = OperatorSupport({"_operator.mul": None})


def _trace():
    return symbolic_trace(lambda x: x.exp() * 2.0)


def _splitter(sample=None, **settings):
    sample = tp.ones(2) if sample is None else sample
    options = {"skip_fusion": True}
    options.update(settings)
    return _SplitterBase(_trace(), [sample], _MUL_SUPPORT, _SplitterSettingBase(**options))


class _NoParams(tp.nn.Module):
    def forward(self, x):
        return x.exp()


class _WithChild(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = _NoParams()

    def forward(self, x):
        return self.inner(x) * 2.0


# --- settings -------------------------------------------------------------------


def test_splitter_settings_defaults():
    settings = _SplitterSettingBase()
    assert settings.min_acc_module_size == 1
    assert settings.skip_fusion is False
    assert settings.allow_non_tensor is False
    assert settings.max_acc_splits == -1
    assert settings.move_non_tensor_nodes_on_boundary is False


def test_splitter_settings_take_explicit_values():
    settings = _SplitterSettingBase(
        min_acc_module_size=3,
        skip_fusion=True,
        allow_non_tensor=True,
        max_acc_splits=2,
        move_non_tensor_nodes_on_boundary=True,
    )
    assert settings.min_acc_module_size == 3
    assert settings.skip_fusion is True
    assert settings.allow_non_tensor is True
    assert settings.max_acc_splits == 2
    assert settings.move_non_tensor_nodes_on_boundary is True


# --- event tracking ----------------------------------------------------------------


def test_node_event_renders_its_dependency():
    gm = _trace()
    exp, mul = gm.graph.nodes[1], gm.graph.nodes[2]
    assert NodeEvent(exp, "kept", mul).to_str() == "exp: kept mul"
    assert NodeEvent(exp, "kept").to_str() == "exp: kept #"


def test_tracker_records_and_prints_events_per_node():
    gm = _trace()
    exp, mul = gm.graph.nodes[1], gm.graph.nodes[2]
    tracker = NodeEventTracker(0, "/tmp/unused")
    tracker.add(exp, "first", mul)
    tracker.add(exp, "second")
    out = []
    tracker.print_node("exp", writer=out.append)
    assert out == ["exp: first mul", "exp: second #"]
    assert tracker.to_dict() == {"exp": ["exp: first mul", "exp: second #"]}


def test_tracker_prints_all_nodes_and_follows_dependencies():
    gm = _trace()
    exp, mul = gm.graph.nodes[1], gm.graph.nodes[2]
    tracker = NodeEventTracker(0, "/tmp/unused")
    tracker.add(exp, "kept", mul)
    tracker.add(mul, "kept")
    out = []
    tracker.print_all(writer=out.append)
    assert out == ["Node: exp:", "exp: kept mul", "Node: mul:", "mul: kept #"]
    out = []
    tracker.print_node("exp", recursive=True, tab="|-", writer=out.append)
    assert out == ["|-exp: kept mul", "| |-mul: kept #"]


# --- accelerator node discovery ------------------------------------------------------


def test_finder_needs_values_to_keep_tensor_nodes():
    gm = _trace()
    finder = GraphNetAccNodesFinder(gm, _MUL_SUPPORT, False)
    # Without propagated values nothing looks like a tensor, so the supported
    # product is dropped again.
    assert finder() == set()


def test_finder_keeps_supported_nodes_when_non_tensor_is_allowed():
    gm = _trace()
    finder = GraphNetAccNodesFinder(gm, _MUL_SUPPORT, True)
    assert [node.name for node in finder()] == ["mul"]


def test_finder_selects_supported_nodes_after_propagation():
    gm = _trace()
    ShapeProp([tp.ones(2)])(gm)
    finder = GraphNetAccNodesFinder(gm, _MUL_SUPPORT, False)
    assert [node.name for node in finder()] == ["mul"]
    assert finder.tracker.to_dict()["exp"] == ["exp: init_cpu|operator_support #"]


def test_finder_drops_non_tensor_outputs_with_cpu_users():
    gm = symbolic_trace(lambda x: (x.exp(), x.size(0)))
    ShapeProp([tp.ones(2)])(gm)
    finder = GraphNetAccNodesFinder(gm, _MUL_SUPPORT, False)
    # The size call yields a plain integer consumed off the accelerator, so it
    # must not stay there even though its target was not in the support set.
    assert all(node.name != "exp" for node in finder())


# --- region structure -------------------------------------------------------------------


def test_find_deps_records_callable_inputs():
    splitter = _splitter()
    deps = {node.name: {value.name for value in values} for node, values in splitter.deps.items()}
    assert deps == {"mul": {"exp"}}


def test_find_reverse_deps_points_at_users():
    splitter = _splitter()
    reverse = {
        node.name: {value.name for value in values}
        for node, values in splitter.find_reverse_deps().items()
    }
    assert reverse == {"exp": {"mul"}}


def test_starter_nodes_seed_from_inputs():
    splitter = _splitter()
    cpu, acc = splitter.starter_nodes()
    assert {node.name for node in cpu} == {"exp"}
    assert acc == set()


def test_put_nodes_into_subgraphs_alternates_devices():
    splitter = _splitter()
    subgraphs = splitter.put_nodes_into_subgraphs()
    assert [(part.is_acc, [node.name for node in part.nodes]) for part in subgraphs] == [
        (False, ["exp"]),
        (True, ["mul"]),
    ]
    assert subgraphs[0].device_ordinal is None


def test_remove_small_acc_subgraphs_merges_into_the_host_region():
    splitter = _splitter()
    splitter.settings.min_acc_module_size = 5
    subgraphs = splitter.put_nodes_into_subgraphs()
    merged = splitter.remove_small_acc_subgraphs(subgraphs)
    assert [(part.is_acc, [node.name for node in part.nodes]) for part in merged] == [
        (False, ["exp", "mul"])
    ]


def test_tag_names_regions_and_maps_nodes():
    splitter = _splitter()
    subgraphs = splitter.put_nodes_into_subgraphs()
    splitter.tag(subgraphs)
    assert splitter.tags == ["_run_on_cpu_0", "_run_on_acc_1"]
    assert splitter.get_node_submodule_map() == {
        "exp": "_run_on_cpu_0",
        "mul": "_run_on_acc_1",
    }
    with pytest.raises(GraphNetSplitterInternalError, match="already tagged"):
        splitter.tag(subgraphs)


def test_node_support_preview_lists_both_categories():
    splitter = _splitter()
    preview = splitter.node_support_preview()
    lines = preview.splitlines()
    assert lines[0] == "Supported node types in the model:"
    assert "_operator.mul: " in lines[1]
    assert "Unsupported node types in the model:" in lines
    assert any(line.startswith("exp: ") for line in lines)


def test_split_preserves_the_result():
    sample = tp.tensor([1.0, 2.0])
    splitter = _splitter(sample)
    original = _trace()
    split_module = splitter()
    got = split_module(sample)
    assert [float(item) for item in got.reshape(-1)] == [
        float(item) for item in original(sample).reshape(-1)
    ]


def test_splitter_rejects_a_plain_module():
    with pytest.raises(AssertionError, match="expected GraphModule"):
        _SplitterBase(_NoParams(), [tp.ones(2)], _MUL_SUPPORT, _SplitterSettingBase())


@pytest.mark.skipif(not tp.cuda.is_available(), reason="no accelerator available")
def test_split_runs_on_an_accelerator_sample():
    sample = tp.ones(2).cuda()
    splitter = _splitter(sample)
    split_module = splitter()
    got = split_module(sample)
    assert got.device == sample.device
    assert [float(item) for item in got.reshape(-1)] == [
        float(item) for item in _trace()(sample).reshape(-1)
    ]


def test_split_result_names_its_fields():
    splitter = _splitter()
    result = SplitResult(splitter().root, {}, "_run_on_cpu_")
    assert SplitResult._fields == (
        "split_module",
        "submodule_inputs",
        "non_acc_submodule_prefix",
    )
    assert result.non_acc_submodule_prefix == "_run_on_cpu_"


# --- submodule input capture --------------------------------------------------------------


def test_generate_inputs_collects_child_arguments():
    model = _WithChild()
    captured = generate_inputs_for_submodules(model, [tp.ones(2)], ["inner"])
    assert list(captured) == ["inner"]
    assert [tuple(value.shape) for value in captured["inner"]] == [(2,)]


def test_generate_inputs_can_deepcopy_the_capture():
    model = _WithChild()
    sample = tp.ones(2)
    shared = generate_inputs_for_submodules(model, [sample], ["inner"])["inner"][0]
    copied = generate_inputs_for_submodules(model, [sample], ["inner"], deepcopy=True)["inner"][0]
    assert copied is not shared
    assert [float(item) for item in copied.reshape(-1)] == [1.0, 1.0]


def test_generate_inputs_requires_named_modules():
    with pytest.raises(TypeError, match="named_modules"):
        generate_inputs_for_submodules(3, [tp.ones(2)], [])


@pytest.mark.skipif(not tp.cuda.is_available(), reason="no accelerator available")
def test_generate_inputs_captures_accelerator_values():
    captured = generate_inputs_for_submodules(_WithChild(), [tp.ones(2).cuda()], ["inner"])
    assert captured["inner"][0].device == tp.ones(2).cuda().device


# --- minimizer surface ----------------------------------------------------------------------


def test_minimizer_errors_are_distinct_exception_types():
    errors = (
        GraphNetMinimizerBadModuleError,
        GraphNetMinimizerRunFuncError,
        GraphNetMinimizerResultMismatchError,
    )
    assert len({id(error) for error in errors}) == 3
    assert all(issubclass(error, Exception) for error in errors)
    with pytest.raises(GraphNetMinimizerBadModuleError):
        raise GraphNetMinimizerBadModuleError("bad module")


def test_minimizer_settings_defaults():
    settings = _MinimizerSettingBase()
    assert settings.accumulate_error is False
    assert settings.traverse_method == "sequential"
    assert settings.find_all is False
    assert settings.return_intermediate is False
    assert settings.all_outputs is False


def test_minimizer_settings_take_explicit_values():
    settings = _MinimizerSettingBase(
        accumulate_error=True,
        traverse_method="binary",
        find_all=True,
        return_intermediate=True,
        all_outputs=True,
    )
    assert settings.accumulate_error is True
    assert settings.traverse_method == "binary"
    assert settings.find_all is True
    assert settings.return_intermediate is True
    assert settings.all_outputs is True
