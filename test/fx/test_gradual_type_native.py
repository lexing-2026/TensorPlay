"""Gradual tensor types.

Annotations describe what is known about each value: concrete sizes, ``Dyn``
where nothing is known.  The checker walks a graph once, refines types as the
operations demand, and rejects annotations that contradict the operations.
"""

import pytest
import sympy

import tensorplay as tp
from tensorplay.graph import symbolic_trace
from tensorplay.graph.annotate import annotate
from tensorplay.graph.experimental.graph_gradual_typechecker import (
    GraphTypeChecker,
    Refine,
    broadcast_types,
)
from tensorplay.graph.experimental.refinement_types import Equality
from tensorplay.graph.experimental.unify_refinements import infer_symbolic_types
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


class _ResidualBlock(tp.nn.Module):
    def __init__(self, inplanes, planes, stride=1):
        super().__init__()
        self.conv1 = _conv3x3(inplanes, planes, stride)
        self.bn1 = tp.nn.BatchNorm2d(planes)

    def forward(self, x: TensorType((5, 2, 3, 4))):
        identity = x
        out = self.conv1(x)
        out += identity
        return out


def test_conv_with_residual_keeps_the_annotation_and_checks_channels():
    module = _ResidualBlock(2, 2)
    expected = module(tp.rand(5, 2, 3, 4))
    graph = _check(RewritingTracer().trace(module))

    annotated = TensorType((5, 2, 3, 4))
    for node in graph.nodes:
        if node.op in {"placeholder", "call_function"}:
            assert node.type == annotated, node.op
    assert tuple(graph.output_node.type.dims) == tuple(expected.shape)

    with pytest.raises(TypeError):
        _check(RewritingTracer().trace(_ResidualBlock(1, 2)))


def _conv_module(inplanes, outplanes, kernel, stride, padding, dilation, groups):
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = tp.nn.Conv2d(
                inplanes,
                outplanes,
                kernel,
                stride,
                padding,
                dilation,
                groups,
                bias=False,
            )

        def forward(self, x):
            return self.conv1(x)

    return M()


# annotation, eager sample, in, out, kernel, stride, padding, dilation, groups,
# intermediate annotation
_CONV_STATIC_CASES = [
    ((1, 2, 3, 5), (1, 2, 3, 5), 2, 2, 1, 1, 1, 1, 1, (1, Dyn, Dyn, 7)),
    ((2, 5, 6, 9), (2, 5, 6, 9), 5, 5, 2, 2, 2, 2, 5, (2, Dyn, 4, 6)),
    ((10, 15, 13, 14), (10, 15, 13, 14), 15, 15, 3, 3, 3, 3, 5, (10, 15, Dyn, 5)),
    ((10, Dyn, 13, 14), (10, 15, 13, 14), 15, 15, 3, 2, 3, 3, 5, (10, 15, 7, 7)),
    ((Dyn, Dyn, Dyn, 3), (1, 2, 2, 3), 2, 2, 3, 2, 3, 3, 2, (1, Dyn, Dyn, Dyn)),
]


def test_conv_fully_static_annotations_agree_with_the_eager_output():
    for case in _CONV_STATIC_CASES:
        annotation, sample = case[0], case[1]
        module = _conv_module(*case[2:9])
        traced = RewritingTracer().trace(module)
        for node in traced.graph.nodes:
            if node.op == "placeholder":
                node.type = TensorType(annotation)
        eager = module(tp.rand(*sample))
        GraphTypeChecker({}, traced).type_check()
        assert is_consistent(
            traced.graph.output_node.type, TensorType(tuple(eager.shape))
        ), annotation


def test_conv_intermediate_annotation_bounds_the_output():
    for case in _CONV_STATIC_CASES:
        annotation, sample, intermediate = case[0], case[1], case[9]
        module = _conv_module(*case[2:9])
        traced = RewritingTracer().trace(module)
        for node in traced.graph.nodes:
            if node.op == "placeholder":
                node.type = TensorType(annotation)
            if node.op == "call_function":
                node.type = TensorType(intermediate)
        eager = module(tp.rand(*sample))
        GraphTypeChecker({}, traced).type_check()
        output = traced.graph.output_node.type
        assert is_consistent(output, TensorType(tuple(eager.shape)))
        # The join keeps whichever side carries more information, so an
        # annotation that is itself unknown does not erase the computed extent.
        if Dyn not in intermediate:
            assert output == TensorType(intermediate)


class _BasicBlock(tp.nn.Module):
    def __init__(self, inplanes, planes, stride=1):
        super().__init__()
        self.conv1 = _conv3x3(inplanes, planes, stride)
        self.bn1 = tp.nn.BatchNorm2d(planes)
        self.relu = tp.nn.ReLU(inplace=True)
        self.conv2 = _conv3x3(planes, planes)
        self.bn2 = tp.nn.BatchNorm2d(planes)
        self.stride = stride

    def forward(self, x: TensorType((2, 2, 4, 5))):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = out + identity
        out = self.relu(out)
        return out


def test_basic_block_output_matches_the_eager_shape():
    module = _BasicBlock(2, 2)
    expected = module(tp.rand(2, 2, 4, 5))
    traced = RewritingTracer().trace(module)
    GraphTypeChecker({}, traced).type_check()

    output = traced.graph.output_node.type
    assert isinstance(output, TensorType)
    assert tuple(output.dims) == tuple(expected.shape)


class _ConvPoolChain(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = tp.nn.Conv2d(3, 6, 5)
        self.pool = tp.nn.MaxPool2d(2, 2)
        self.conv2 = tp.nn.Conv2d(6, 16, 5)
        self.fc1 = tp.nn.Linear(5, 120)
        self.pool2 = tp.nn.AdaptiveAvgPool2d((6, 7))

    def forward(self, x: TensorType((4, 3, 32, 32))):
        out = self.conv1(x)
        out = self.pool(out)
        out = self.conv2(out)
        out = self.pool(out)
        out = self.fc1(out)
        out = self.pool2(out)
        out = tp.flatten(out, 1)
        return out


def test_conv_pool_linear_adaptive_flatten_chain_types():
    traced = RewritingTracer().trace(_ConvPoolChain())
    GraphTypeChecker({}, traced).type_check()
    traced.graph.eliminate_dead_code()

    expected = [
        (4, 3, 32, 32),
        (4, 6, 28, 28),
        (4, 6, 14, 14),
        (4, 16, 10, 10),
        (4, 16, 5, 5),
        (4, 16, 5, 120),
        (4, 16, 6, 7),
        (4, 672),
        (4, 672),
    ]
    actual = [node.type for node in traced.graph.nodes if node.op != "get_attr"]
    assert actual == [TensorType(size) for size in expected]


class _FlattenRange(tp.nn.Module):
    def __init__(self, start, end):
        super().__init__()
        self.start = start
        self.end = end

    def forward(self, x):
        return tp.flatten(x, self.start, self.end)


def test_flatten_a_known_range_collapses_the_middle_dims():
    class M(tp.nn.Module):
        def forward(self, x: TensorType((1, 2, 3, 5, Dyn))):
            return tp.flatten(x, 1, 2)

    graph = _check(symbolic_trace(M()))
    assert graph.output_node.type == TensorType((1, 6, 5, Dyn))


def test_flatten_an_unknown_dim_stays_unknown():
    class M(tp.nn.Module):
        def forward(self, x: TensorType((1, Dyn, 3, 5, Dyn))):
            return tp.flatten(x, 1, 2)

    graph = _check(symbolic_trace(M()))
    assert graph.output_node.type == TensorType((1, Dyn, 5, Dyn))


def test_flatten_to_the_last_dim_yields_one_equality():
    class M(tp.nn.Module):
        def forward(self, x: TensorType((2, 3, 4, 5))):
            return tp.flatten(x, 1, 3)

    traced = symbolic_trace(M())
    GraphTypeChecker({}, traced).type_check()
    assert traced.graph.output_node.type == TensorType((2, 60))

    refinement = Refine(traced)
    refinement.refine()
    assert refinement.constraints == [Equality(2, 2)]


def test_flatten_fully_static_annotations_agree_with_the_eager_output():
    annotations = [
        Dyn,
        TensorType((2, 5, 6, 9)),
        TensorType((10, 15, 13, 14)),
        TensorType((10, Dyn, 13, 14)),
        TensorType((Dyn, Dyn, Dyn, 10)),
    ]
    samples = [(1, 2, 3, 5), (2, 5, 6, 9), (10, 15, 13, 14), (10, 15, 13, 14), (2, 2, 10, 10)]
    starts = [1, 2, 1, 2, 0]
    ends = [1, 3, 3, 3, -2]

    for annotation, sample, start, end in zip(annotations, samples, starts, ends):
        module = _FlattenRange(start, end)
        traced = RewritingTracer().trace(module)
        for node in traced.graph.nodes:
            if node.op == "placeholder":
                node.type = annotation
        eager = module(tp.rand(*sample))
        GraphTypeChecker({}, traced).type_check()
        assert is_consistent(
            traced.graph.output_node.type, TensorType(tuple(eager.shape))
        ), (annotation, start, end)


def _node_by_target(graph, fragment):
    for node in graph.nodes:
        if fragment in str(node.target):
            return node
    raise AssertionError(f"no node targeting {fragment}")


def test_maxpool_accepts_a_three_dimensional_input():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = tp.nn.MaxPool2d(5, 8)

        def forward(self, x: TensorType((64, 8, 8))):
            return self.pool(x)

    graph = _check(RewritingTracer().trace(M()))
    assert graph.output_node.type == TensorType((64, 1, 1))


def test_maxpool_fully_static_annotations_agree_with_the_eager_output():
    annotations = [
        TensorType((1, 2, 3, 5)),
        TensorType((2, 5, 6, 9)),
        TensorType((10, 15, 13, 14)),
        TensorType((10, Dyn, 13, 14)),
        TensorType((Dyn, Dyn, Dyn, 10)),
    ]
    samples = [(1, 2, 3, 5), (2, 5, 6, 9), (10, 15, 13, 14), (10, 15, 13, 14), (2, 2, 10, 10)]
    strides = [1, 2, 3, 2, 1]
    dilations = [1, 2, 3, 3, 2]
    paddings = [1, 2, 3, 3, 1]
    kernels = [2, 4, 6, 6, 3]
    intermediates = [
        (1, 2, Dyn, Dyn),
        (2, Dyn, 2, 4),
        (10, 15, Dyn, 2),
        (10, 15, 2, 3),
        (2, Dyn, Dyn, Dyn),
    ]
    outputs = [
        (1, 2, 4, 6),
        (2, 5, 2, 4),
        (10, 15, 2, 2),
        (10, 15, 2, 3),
        (2, Dyn, Dyn, 8),
    ]

    for index in range(5):
        def build(kernel=kernels[index], stride=strides[index], padding=paddings[index], dilation=dilations[index]):
            class M(tp.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.pool = tp.nn.MaxPool2d(
                        kernel,
                        stride=stride,
                        padding=padding,
                        dilation=dilation,
                        return_indices=False,
                        ceil_mode=False,
                    )

                def forward(self, x):
                    return self.pool(x)

            return M()

        module = build()
        traced = RewritingTracer().trace(module)
        for node in traced.graph.nodes:
            if node.op == "placeholder":
                node.type = annotations[index]
        eager = module(tp.rand(*samples[index]))
        GraphTypeChecker({}, traced).type_check()
        assert is_consistent(
            traced.graph.output_node.type, TensorType(tuple(eager.shape))
        ), index

        module = build()
        traced = RewritingTracer().trace(module)
        for node in traced.graph.nodes:
            if node.op == "placeholder":
                node.type = annotations[index]
            if node.op == "call_function":
                node.type = TensorType(intermediates[index])
        GraphTypeChecker({}, traced).type_check()
        assert traced.graph.output_node.type == TensorType(outputs[index]), index


class _BatchNormSymbolic(tp.nn.Module):
    def __init__(self, planes):
        super().__init__()
        self.bn1 = tp.nn.BatchNorm2d(planes)

    def forward(self, x: Dyn):
        identity = x
        out: TensorType((2, 2, Dyn, 4)) = self.bn1(x)
        out += identity
        return out


def test_batch_norm_propagates_a_symbolic_spatial_dim():
    traced = RewritingTracer().trace(_BatchNormSymbolic(2))
    GraphTypeChecker({}, traced).type_check()
    infer_symbolic_types(traced)

    placeholder = [node for node in traced.graph.nodes if node.op == "placeholder"][0]
    assert placeholder.type.dims[:2] == (2, 2)
    assert isinstance(placeholder.type.dims[2], sympy.Symbol)
    assert placeholder.type.dims[3] == 4

    normalization = _node_by_target(traced.graph, "batch_norm")
    assert normalization.type == placeholder.type
    assert traced.graph.output_node.type == placeholder.type


def test_symbolic_add_broadcasts_an_unknown_trailing_dim():
    class M(tp.nn.Module):
        def forward(self, x: TensorType((1, 2, 3, Dyn)), y: TensorType((2, 3, 4))):
            return tp.add(x, y)

    traced = symbolic_trace(M())
    GraphTypeChecker({}, traced).type_check()
    infer_symbolic_types(traced)

    refinement = Refine(traced)
    refinement.refine()
    # The unknown dim could still be 4 or 1, so no equality is claimed for it.
    assert refinement.constraints == [Equality(1, 1), Equality(2, 2), Equality(3, 3)]

    infer_symbolic_types(traced)
    first = sympy.symbols("~0")
    second = sympy.symbols("~1")
    assert [node.type for node in traced.graph.nodes] == [
        TensorType((1, 2, 3, first)),
        TensorType((2, 3, 4)),
        TensorType((1, 2, 3, second)),
        TensorType((1, 2, 3, second)),
    ]


def test_symbolic_add_keeps_the_unknown_operand_dim():
    class M(tp.nn.Module):
        def forward(self, x: TensorType((1, 2)), y: TensorType((Dyn, 2))):
            return tp.add(x, y)

    traced = symbolic_trace(M())
    GraphTypeChecker({}, traced).type_check()
    infer_symbolic_types(traced)

    unknown = sympy.symbols("~1")
    assert [node.type for node in traced.graph.nodes] == [
        TensorType((1, 2)),
        TensorType((unknown, 2)),
        TensorType((unknown, 2)),
        TensorType((unknown, 2)),
    ]


def test_conv2d_symbolic_spatial_dims_are_floored():
    traced = RewritingTracer().trace(_ConvBlock(2, 2))
    GraphTypeChecker({}, traced).type_check()
    infer_symbolic_types(traced)

    conv = _node_by_target(traced.graph, "conv2d")
    assert isinstance(conv.type.dims[2], sympy.floor)
    assert isinstance(conv.type.dims[3], sympy.floor)


def test_symbolic_inference_keeps_conv_spatial_relations():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = tp.nn.Conv2d(3, 6, 5)
            self.pool = tp.nn.MaxPool2d(2, 2)
            self.conv2 = tp.nn.Conv2d(6, 16, 5)
            self.fc1 = tp.nn.Linear(5, 120)
            self.pool2 = tp.nn.AdaptiveAvgPool2d((6, 7))

        def forward(self, x: TensorType((4, 3, Dyn, Dyn))):
            out = self.conv1(x)
            out = self.pool(out)
            out = self.conv2(out)
            out = self.pool(out)
            out = self.fc1(out)
            out = self.pool2(out)
            out = tp.flatten(out, 1)
            return out

    traced = RewritingTracer().trace(M())
    GraphTypeChecker({}, traced).type_check()
    infer_symbolic_types(traced)

    convs = [
        node
        for node in traced.graph.nodes
        if getattr(node.target, "__name__", "") == "conv2d"
    ]
    assert len(convs) == 2
    first, second = convs
    assert first.type == TensorType(
        (4, 6, sympy.floor(sympy.symbols("~0") - 4), sympy.floor(sympy.symbols("~1") - 4))
    )
    assert second.type == TensorType(
        (4, 16, sympy.floor(sympy.symbols("~4") - 4), sympy.floor(sympy.symbols("~5") - 4))
    )
