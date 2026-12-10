"""Inference-time graph rewriting: folding normalization layers into affine
layers, dropping dropout, and the small helpers around them.
"""

import pytest

import tensorplay as tp
from tensorplay.graph import symbolic_trace
from tensorplay.graph.experimental.optimization import (
    _fuse_affine_normalization,
    _parent_name,
    extract_subgraph,
    fuse,
    gen_mkl_autotuner,
    matches_module_pattern,
    MklSubgraph,
    modules_to_mkldnn,
    optimize_for_inference,
    remove_dropout,
    replace_node_module,
    UnionFind,
    use_mkl_length,
)
from tensorplay.graph.tracer import NodePathTracer


class _ConvNet(tp.nn.Module):
    def __init__(self, training=False):
        super().__init__()
        self.conv = tp.nn.Conv2d(3, 4, 3)
        self.bn = tp.nn.BatchNorm2d(4)
        self.drop = tp.nn.Dropout(0.5)
        self.train(training)

    def forward(self, x):
        return self.drop(self.bn(self.conv(x)))


class _LinearNet(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = tp.nn.Linear(4, 6)
        self.bn = tp.nn.BatchNorm1d(6)

    def forward(self, x):
        return self.bn(self.fc(x))


def _module_graph(module):
    return NodePathTracer().trace(module)


def _node(graph, target):
    return next(node for node in graph.graph.nodes if node.target == target)


# --- union find -----------------------------------------------------------------------------


def test_union_find_starts_empty():
    finder = UnionFind(3)
    assert finder.parent == [None, None, None]
    assert finder.size == [0, 0, 0]
    finder.make_set(1)
    assert finder.parent == [None, 1, None]
    assert finder.size == [0, 1, 0]


def test_union_find_requires_initialized_elements():
    finder = UnionFind(2)
    with pytest.raises(ValueError, match="element 0 has not been initialized"):
        finder.find(0)
    with pytest.raises(ValueError, match="size must be non-negative"):
        UnionFind(-1)


def test_union_find_joins_by_size():
    finder = UnionFind(4)
    for index in range(4):
        finder.make_set(index)
    assert finder.find(0) == 0
    assert finder.join(0, 1) == 0
    assert finder.join(2, 3) == 2
    # Sets of equal size are merged under the left-hand representative.
    assert finder.join(1, 3) == 0
    assert finder.find(3) == 0
    assert finder.size[0] == 4
    # Re-joining the same elements is a no-op.
    assert finder.join(3, 0) == 0


# --- module paths and patterns --------------------------------------------------------------


def test_parent_name_splits_on_the_last_dot():
    assert _parent_name("a.b.c") == ("a.b", "c")
    assert _parent_name("x") == ("", "x")


def test_pattern_matching_requires_a_producer_and_two_modules():
    graph_module = _module_graph(_LinearNet())
    modules = dict(graph_module.named_modules())
    bn_node = _node(graph_module, "bn")

    assert matches_module_pattern((tp.nn.Linear, tp.nn.BatchNorm1d), bn_node, modules)
    assert not matches_module_pattern((tp.nn.Conv2d, tp.nn.BatchNorm1d), bn_node, modules)
    # A single-entry pattern never matches by construction.
    assert not matches_module_pattern((tp.nn.Linear,), bn_node, modules)


def test_pattern_matching_needs_module_targets():
    graph_module = _module_graph(tp.nn.ReLU())
    modules = dict(graph_module.named_modules())
    output = graph_module.graph.nodes[-1]
    assert not matches_module_pattern((tp.nn.ReLU, tp.nn.ReLU), output, modules)


def test_replacing_a_module_updates_the_graph_and_the_parent():
    graph_module = _module_graph(_LinearNet())
    modules = dict(graph_module.named_modules())
    fc_node = _node(graph_module, "fc")
    replacement = tp.nn.Linear(4, 6)

    replace_node_module(fc_node, modules, replacement)
    assert modules["fc"] is replacement
    assert graph_module.fc is replacement


def test_replacing_a_module_reports_bad_targets():
    graph_module = _module_graph(_LinearNet())
    fc_node = _node(graph_module, "fc")
    with pytest.raises(AttributeError, match="module path '' does not exist"):
        replace_node_module(fc_node, {}, tp.nn.ReLU())

    traced = symbolic_trace(lambda x: tp.exp(x))
    function_node = next(node for node in traced.graph.nodes if node.op == "call_function")
    with pytest.raises(TypeError, match="module target must be a string"):
        replace_node_module(function_node, {}, tp.nn.ReLU())


# --- folding normalization ------------------------------------------------------------------


def test_folding_needs_evaluation_mode_statistics_and_a_channel_count():
    layer = tp.nn.Linear(4, 6)
    with pytest.raises(ValueError, match="requires evaluation mode"):
        _fuse_affine_normalization(layer, tp.nn.BatchNorm1d(6))

    without_stats = tp.nn.BatchNorm1d(6, track_running_stats=False).eval()
    with pytest.raises(ValueError, match="requires running statistics"):
        _fuse_affine_normalization(tp.nn.Linear(4, 6), without_stats)

    with pytest.raises(ValueError, match="layer has no output channel metadata"):
        _fuse_affine_normalization(tp.nn.Identity(), tp.nn.BatchNorm1d(6).eval())


def test_folding_folds_statistics_into_the_linear_layer():
    layer = tp.nn.Linear(4, 6)
    norm = tp.nn.BatchNorm1d(6).eval()
    norm.running_mean.copy_(tp.arange(6.0))
    norm.running_var.copy_(tp.arange(6.0) + 1.0)

    original_weight = layer.weight.detach().clone()
    with tp.no_grad():
        _fuse_affine_normalization(layer, norm)
    assert not tp.equal(layer.weight, original_weight)
    assert layer.weight.shape == (6, 4)


def test_folding_outside_a_no_grad_region_is_rejected_by_the_parameter_check():
    layer = tp.nn.Linear(4, 6)
    norm = tp.nn.BatchNorm1d(6).eval()
    # The folded weight is a computed value, so it may only be installed as a
    # parameter while tracking is off.
    with pytest.raises(ValueError, match="Cannot assign non-leaf Tensor"):
        _fuse_affine_normalization(layer, norm)


def test_convolution_and_normalization_are_fused_in_the_graph():
    model = _ConvNet()
    graph_module = fuse(model)
    assert [node.target for node in graph_module.graph.nodes if node.op == "call_module"] == [
        "conv",
        "drop",
    ]
    # The original model keeps its normalization layer.
    assert isinstance(model.bn, tp.nn.BatchNorm2d)

    sample = tp.randn(2, 3, 8, 8)
    with tp.no_grad():
        assert tp.allclose(graph_module(sample), model(sample), atol=1e-5)


def test_fusing_a_traced_module_works_without_tracing_again():
    model = _ConvNet(training=False)
    traced = NodePathTracer().trace(model)
    fused = fuse(traced, no_trace=True)
    assert [node.target for node in fused.graph.nodes if node.op == "call_module"] == [
        "conv",
        "drop",
    ]


def test_fusing_leaves_a_training_module_alone():
    model = _ConvNet(training=True)
    graph_module = fuse(model)
    assert [node.target for node in graph_module.graph.nodes if node.op == "call_module"] == [
        "conv",
        "bn",
        "drop",
    ]


# --- dropout removal ------------------------------------------------------------------------


def test_dropout_modules_are_removed():
    model = _ConvNet()
    graph_module = remove_dropout(model)
    assert [node.target for node in graph_module.graph.nodes if node.op == "call_module"] == [
        "conv",
        "bn",
    ]
    sample = tp.randn(2, 3, 8, 8)
    with tp.no_grad():
        assert tp.allclose(graph_module(sample), model(sample), atol=1e-6)


# --- subgraph extraction and layout helpers -------------------------------------------------


def test_subgraph_extraction_keeps_the_requested_boundaries():
    graph_module = _module_graph(_LinearNet())
    fc_node = _node(graph_module, "fc")
    subgraph = extract_subgraph(
        graph_module, [fc_node], [graph_module.graph.nodes[0]], [fc_node]
    )
    assert [(node.op, node.target) for node in subgraph.graph.nodes] == [
        ("placeholder", "x"),
        ("call_module", "fc"),
        ("output", "output"),
    ]


def test_mkl_subgraph_records_its_nodes():
    graph_module = _module_graph(_LinearNet())
    subgraph = MklSubgraph(graph_module.graph)
    assert subgraph.nodes == []
    assert subgraph.start_nodes == []
    assert subgraph.end_nodes == []

    subgraph.nodes = [1, 2, 3]
    assert use_mkl_length(subgraph) is True
    subgraph.nodes = [1, 2]
    assert use_mkl_length(subgraph) is False


def test_autotuner_requires_a_sane_iteration_budget():
    with pytest.raises(ValueError, match="iters must be positive"):
        gen_mkl_autotuner([], iters=0)
    with pytest.raises(ValueError, match="warmup must be non-negative"):
        gen_mkl_autotuner([], warmup=-1)


def test_autotuner_declines_without_native_layout_support():
    heuristic = gen_mkl_autotuner([1])
    graph_module = _module_graph(_LinearNet())
    subgraph = MklSubgraph(graph_module.graph)
    subgraph.nodes = [_node(graph_module, "fc")]
    subgraph.start_nodes = [graph_module.graph.nodes[0]]
    subgraph.end_nodes = [_node(graph_module, "bn")]
    with pytest.raises(NotImplementedError, match="autotuning requires native layout"):
        heuristic(subgraph)


def test_layout_conversion_declines_for_supported_modules():
    graph_module = _module_graph(_LinearNet())
    modules = dict(graph_module.named_modules())
    with pytest.raises(NotImplementedError, match="native layout conversion is unavailable"):
        modules_to_mkldnn([_node(graph_module, "fc")], modules)


# --- end-to-end inference preparation -------------------------------------------------------


def test_inference_preparation_returns_a_graph_module():
    result = optimize_for_inference(_LinearNet())
    assert isinstance(result, tp.graph.GraphModule)
    sample = tp.randn(2, 4)
    with tp.no_grad():
        assert result(sample).shape == (2, 6)


def test_inference_preparation_can_skip_the_folding_step():
    model = _ConvNet(training=True)
    result = optimize_for_inference(model, {"conv_bn_fuse": False})
    assert [node.target for node in result.graph.nodes if node.op == "call_module"] == [
        "conv",
        "bn",
    ]


def test_layout_optimization_requires_a_heuristic_mapping():
    with pytest.raises(ValueError, match="requires a heuristic mapping"):
        optimize_for_inference(_LinearNet(), {"mkldnn_layout_optimize": True})
    with pytest.raises(NotImplementedError, match="not available without native layout"):
        optimize_for_inference(
            _LinearNet(), {"mkldnn_layout_optimize": {"heuristic": {}}}
        )


def test_inference_preparation_traces_plain_modules():
    assert isinstance(symbolic_trace(_LinearNet()), tp.graph.GraphModule)
