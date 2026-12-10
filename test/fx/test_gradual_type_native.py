"""Gradual tensor types.

Annotations describe what is known about each value: concrete sizes, ``Dyn``
where nothing is known.  The checker walks a graph once, refines types as the
operations demand, and rejects annotations that contradict the operations.
"""

import pytest

import tensorplay as tp
from tensorplay.graph import symbolic_trace
from tensorplay.graph.annotate import annotate
from tensorplay.graph.experimental.graph_gradual_typechecker import (
    GraphTypeChecker,
    broadcast_types,
)
from tensorplay.graph.experimental.rewriter import RewritingTracer
from tensorplay.graph.tensor_type import (
    Dyn,
    TensorType,
    is_consistent,
    is_more_precise,
)

NewType = TensorType


def _conv3x3(in_planes, out_planes, stride=1):
    return tp.nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=False,
    )


def _check(traced):
    GraphTypeChecker({}, traced).type_check()
    return traced.graph


def _type_of(graph, name):
    for node in graph.nodes:
        if node.name == name:
            return node.type
    raise AssertionError(f"no node named {name}")


def test_parameter_annotations_reach_the_graph():
    class M(tp.nn.Module):
        def forward(
            self, x: TensorType((1, 2, 3, Dyn)), y: Dyn, z: TensorType[Dyn, 3, Dyn]
        ):
            return tp.add(x, y) + z

    graph = symbolic_trace(M()).graph

    placeholders = [node for node in graph.nodes if node.op == "placeholder"]
    assert [node.type for node in placeholders] == [
        TensorType((1, 2, 3, Dyn)),
        Dyn,
        TensorType((Dyn, 3, Dyn)),
    ]


def test_annotate_attaches_a_type_to_a_value():
    class M(tp.nn.Module):
        def forward(self, x):
            y = annotate(x, TensorType((1, 2, 3, Dyn)))
            return tp.add(x, y)

    graph = symbolic_trace(M()).graph
    placeholder = [node for node in graph.nodes if node.op == "placeholder"][0]
    assert placeholder.type == TensorType((1, 2, 3, Dyn))


def test_annotate_rejects_a_second_type():
    class M(tp.nn.Module):
        def forward(self, x: TensorType((1, 2, 3))):
            return annotate(x, TensorType((4, 5)))

    with pytest.raises(RuntimeError):
        symbolic_trace(M())


def test_consistency_relation():
    assert is_consistent(TensorType((1, 2, 3)), TensorType((1, Dyn, 3)))
    assert is_consistent(int, Dyn)
    assert is_consistent(int, int)
    assert not is_consistent(TensorType((1, 2, 3)), TensorType((1, 2, 3, 5)))
    assert not is_consistent(TensorType((1, 2, 3)), int)


def test_precision_relation():
    assert is_more_precise(TensorType((1, 2, 3)), TensorType((1, Dyn, 3)))
    assert is_more_precise(int, Dyn)
    assert is_more_precise(int, int)
    assert not is_more_precise(TensorType((1, 2, 3)), TensorType((1, 2, 3, 5)))
    assert not is_more_precise(TensorType((1, 2, 3)), int)


def test_broadcasting_right_aligned_shapes():
    t1 = TensorType((1, 2, 3, 4))
    t2 = TensorType((1, 2, 1, 4))
    assert broadcast_types(t1, t2) == (
        TensorType((1, 2, 3, 4)),
        TensorType((1, 2, 3, 4)),
    )

    empty = TensorType(())
    row = TensorType((4, 1))
    assert broadcast_types(empty, row) == (row, row)
    assert broadcast_types(TensorType((4, 4, 4)), TensorType([1])) == (
        TensorType((4, 4, 4)),
        TensorType((4, 4, 4)),
    )


def test_broadcasting_pads_the_shorter_rank():
    assert broadcast_types(TensorType((2, 3, 4)), TensorType((1, 2, 1, 4))) == (
        TensorType((1, 2, 3, 4)),
        TensorType((1, 2, 3, 4)),
    )


def test_broadcasting_keeps_unknown_dimensions():
    assert broadcast_types(TensorType((1, 2, 3, Dyn)), TensorType((2, 3, 4))) == (
        TensorType((1, 2, 3, Dyn)),
        TensorType((1, 2, 3, 4)),
    )


def test_add_with_broadcast_records_the_expanded_operands():
    class M(tp.nn.Module):
        def forward(self, x: TensorType((1, 2, 3, Dyn)), y: TensorType((2, 3, 4))):
            return tp.add(x, y)

    graph = _check(symbolic_trace(M()))

    for node in graph.nodes:
        if node.op == "call_function":
            assert node.meta["broadcast"] is True
    assert _type_of(graph, "add") == TensorType((1, 2, 3, Dyn))


def test_add_with_a_host_scalar_keeps_the_tensor_type():
    class M(tp.nn.Module):
        def forward(self, x: int, y: TensorType((2, 3, 4))):
            return tp.add(x, y)

    graph = _check(symbolic_trace(M()))
    assert _type_of(graph, "add") == TensorType((2, 3, 4))
    assert graph.output_node.type == TensorType((2, 3, 4))


def test_add_rejects_incompatible_sizes():
    class M(tp.nn.Module):
        def forward(self, x: TensorType((1, 2, 3, Dyn)), y: TensorType((1, 2, 3))):
            return tp.add(x, y)

    with pytest.raises(TypeError):
        _check(symbolic_trace(M()))


def test_add_accepts_a_parameterised_dimension():
    class M(tp.nn.Module):
        def forward(self, x: TensorType((1, 2, Dyn)), y: TensorType((1, 2, 3))):
            return tp.add(x, y)

    graph = _check(symbolic_trace(M()))
    assert _type_of(graph, "add") == TensorType((1, 2, Dyn))
    assert graph.output_node.type == TensorType((1, 2, Dyn))


def test_reshape_to_a_known_shape():
    class M(tp.nn.Module):
        def forward(self, x: TensorType((1, 6))):
            return tp.reshape(x, [1, 2, 3])

    graph = _check(symbolic_trace(M()))
    assert _type_of(graph, "reshape") == TensorType((1, 2, 3))
    assert graph.output_node.type == TensorType((1, 2, 3))


def test_reshape_rejects_a_different_element_count():
    class M(tp.nn.Module):
        def forward(self, x: TensorType((1, 5))):
            return tp.reshape(x, [1, 2, 3])

    with pytest.raises(TypeError):
        _check(symbolic_trace(M()))


def test_reshape_rejects_an_inexact_inferred_dimension():
    class M(tp.nn.Module):
        def forward(self, x: TensorType((1, 5))):
            return tp.reshape(x, [1, 2, -1])

    with pytest.raises(TypeError):
        _check(symbolic_trace(M()))


def test_reshape_infers_a_missing_dimension():
    class M(tp.nn.Module):
        def forward(self, x: TensorType((1, 15))):
            return tp.reshape(x, [1, 5, -1])

    graph = _check(symbolic_trace(M()))
    # The inferred dimension stays unknown: divisibility is checked, the exact
    # size is not derived.
    assert _type_of(graph, "reshape") == TensorType((1, 5, Dyn))


def test_reshape_cannot_infer_from_an_unknown_dimension():
    class M(tp.nn.Module):
        def forward(self, x: TensorType((Dyn, 5))):
            return tp.reshape(x, [1, 2, -1])

    with pytest.raises(TypeError):
        _check(symbolic_trace(M()))


def test_transpose_swaps_the_dimensions():
    class M(tp.nn.Module):
        def forward(self, x: TensorType((1, 2, 3, 5))):
            return tp.transpose(x, 0, 1)

    graph = _check(symbolic_trace(M()))
    assert _type_of(graph, "transpose") == TensorType((2, 1, 3, 5))
    assert graph.output_node.type == TensorType((2, 1, 3, 5))


def test_transpose_rejects_a_missing_dimension():
    class M(tp.nn.Module):
        def forward(self, x: TensorType((1, 2, 3, 5))):
            return tp.transpose(x, 0, 10)

    with pytest.raises(TypeError):
        _check(symbolic_trace(M()))


def test_flatten_merges_the_requested_range():
    class M(tp.nn.Module):
        def forward(self, x: TensorType((2, 3, 4, 5))):
            return tp.flatten(x, 1, -1)

    graph = _check(symbolic_trace(M()))
    assert _type_of(graph, "flatten") == TensorType((2, 60))


class _BatchNormBlock(tp.nn.Module):
    def __init__(self, planes):
        super().__init__()
        self.bn1 = tp.nn.BatchNorm2d(planes)

    def forward(self, x: TensorType((2, 2, 5, 4))):
        identity = x
        out: TensorType((2, 2, Dyn, 4)) = self.bn1(x)
        out += identity
        return out


class _BatchNormBlockOnUnknown(tp.nn.Module):
    def __init__(self, planes):
        super().__init__()
        self.bn1 = tp.nn.BatchNorm2d(planes)

    def forward(self, x: Dyn):
        identity = x
        out: TensorType((2, 2, Dyn, 4)) = self.bn1(x)
        out += identity
        return out


class _BatchNormBlockOnWrongRank(tp.nn.Module):
    def __init__(self, planes):
        super().__init__()
        self.bn1 = tp.nn.BatchNorm2d(planes)

    def forward(self, x: TensorType((2, 2, 5))):
        identity = x
        out: TensorType((2, 2, Dyn, 4)) = self.bn1(x)
        out += identity
        return out


def test_batch_norm_keeps_the_spatial_shape():
    graph = _check(RewritingTracer().trace(_BatchNormBlock(2)))

    for node in graph.nodes:
        if node.op not in {"placeholder", "call_function", "output"}:
            continue
        assert node.type == TensorType((2, 2, 5, 4)), node.op


def test_batch_norm_rejects_a_wrong_rank():
    with pytest.raises(TypeError):
        _check(RewritingTracer().trace(_BatchNormBlockOnWrongRank(2)))


def test_batch_norm_refines_an_unknown_input_and_rejects_a_channel_mismatch():
    graph = _check(RewritingTracer().trace(_BatchNormBlockOnUnknown(2)))
    placeholder = [node for node in graph.nodes if node.op == "placeholder"][0]
    assert placeholder.type == TensorType((Dyn, Dyn, Dyn, Dyn))
    assert graph.output_node.type == TensorType((Dyn, Dyn, Dyn, Dyn))

    with pytest.raises(TypeError):
        _check(RewritingTracer().trace(_BatchNormBlockOnUnknown(1)))


class _ConvBlock(tp.nn.Module):
    def __init__(self, inplanes, planes, stride=1):
        super().__init__()
        self.conv1 = _conv3x3(inplanes, planes, stride)
        self.bn1 = tp.nn.BatchNorm2d(planes)

    def forward(self, x: Dyn):
        identity = x
        out: TensorType((2, 2, Dyn, 4)) = self.conv1(x)
        out += identity
        return out


class _ConvBlockStatic(tp.nn.Module):
    def __init__(self, inplanes, planes, stride=1):
        super().__init__()
        self.conv1 = _conv3x3(inplanes, planes, stride)
        self.bn1 = tp.nn.BatchNorm2d(planes)

    def forward(self, x: TensorType((5, 2, 3, 4))):
        identity = x
        out = self.conv1(x)
        out += identity
        return out


def test_conv_refines_an_unknown_input_to_its_rank():
    graph = _check(RewritingTracer().trace(_ConvBlock(2, 2)))
    placeholder = [node for node in graph.nodes if node.op == "placeholder"][0]
    assert placeholder.type == TensorType((Dyn, Dyn, Dyn, Dyn))

    conv = [node for node in graph.nodes if "conv2d" in str(node.target)][0]
    assert conv.type == TensorType((2, 2, Dyn, 4))
    assert graph.output_node.type == TensorType((Dyn, Dyn, Dyn, Dyn))


def test_conv_with_static_input_matches_the_eager_output():
    module = _ConvBlockStatic(2, 2)
    expected = module(tp.rand(5, 2, 3, 4))
    graph = _check(RewritingTracer().trace(module))

    conv = [node for node in graph.nodes if "conv2d" in str(node.target)][0]
    assert conv.type == TensorType((5, 2, 3, 4))
    assert tuple(graph.output_node.type.dims) == tuple(expected.shape)

    with pytest.raises(TypeError):
        _check(RewritingTracer().trace(_ConvBlockStatic(1, 2)))
