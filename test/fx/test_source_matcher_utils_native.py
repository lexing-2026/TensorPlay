"""Partitioning a graph by the module or function each node came from.

Nodes carry the provenance recorded at trace time; partitions group them per
source and per module scope, and expose what crosses their boundary.
"""

import pytest

import tensorplay as tp
from tensorplay.graph import symbolic_trace
from tensorplay.graph.passes.utils.source_matcher_utils import (
    SourcePartition,
    check_subgraphs_connected,
    get_source_partitions,
)


def _call_nodes(graph):
    return [node for node in graph.nodes if node.op == "call_function"]


def _tag(graph, sources, scope_prefix=""):
    """Attach provenance to the functional nodes of a graph, in call order."""

    nodes = _call_nodes(graph)
    assert len(nodes) == len(sources), (len(nodes), len(sources))
    for index, (node, source) in enumerate(zip(nodes, sources)):
        node.meta["source_fn_stack"] = [(f"{scope_prefix}{index}", source)]
    return graph


def _connected(partitions, source1, index1, source2, index2):
    return check_subgraphs_connected(
        partitions[source1][index1], partitions[source2][index2]
    )


def test_module_partitioner_linear_relu_linear():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear1 = tp.nn.Linear(3, 3)
            self.relu = tp.nn.ReLU()
            self.linear2 = tp.nn.Linear(3, 5)

        def forward(self, x):
            x = self.linear1(x)
            x = self.linear1(x)
            x = self.relu(x)
            x = self.linear2(x)
            return x

    graph = symbolic_trace(M()).graph
    # The two calls of ``linear1`` share a scope, the second linear has its own.
    _tag(
        graph,
        [tp.nn.Linear, tp.nn.Linear, tp.nn.ReLU, tp.nn.Linear],
        scope_prefix="L",
    )

    partitions = get_source_partitions(graph, [tp.nn.Linear, tp.nn.ReLU])

    assert set(partitions) == {tp.nn.Linear, tp.nn.ReLU}
    assert [len(p.nodes) for p in partitions[tp.nn.Linear]] == [1, 1, 1]
    assert len(partitions[tp.nn.ReLU]) == 1
    # Only the last linear feeds the relu, and the relu never feeds back.
    relu_partition = partitions[tp.nn.ReLU][0]
    assert sum(
        check_subgraphs_connected(partition, relu_partition)
        for partition in partitions[tp.nn.Linear]
    ) == 1
    assert not check_subgraphs_connected(relu_partition, partitions[tp.nn.Linear][0])


def test_repeated_calls_of_one_module_form_a_single_partition():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear1 = tp.nn.Linear(3, 3)

        def forward(self, x):
            return self.linear1(self.linear1(x))

    graph = symbolic_trace(M()).graph
    for node in _call_nodes(graph):
        node.meta["source_fn_stack"] = [("linear1", tp.nn.Linear)]

    partitions = get_source_partitions(graph, [tp.nn.Linear])

    assert len(partitions[tp.nn.Linear]) == 1
    assert len(partitions[tp.nn.Linear][0].nodes) == 2


def test_module_partitioner_conv_relu_maxpool():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = tp.nn.Conv2d(3, 16, kernel_size=3, padding=1)
            self.conv2 = tp.nn.Conv2d(16, 16, kernel_size=3, padding=1)
            self.conv3 = tp.nn.Conv2d(16, 16, kernel_size=3, padding=1)
            self.relu = tp.nn.ReLU()
            self.maxpool = tp.nn.MaxPool2d(kernel_size=3)

        def forward(self, x):
            a = self.conv1(x)
            b = self.conv2(a)
            c = a + 1
            z = self.conv3(b + c)
            return self.maxpool(self.relu(z))

    graph = symbolic_trace(M()).graph
    sources = []
    for node in _call_nodes(graph):
        name = str(getattr(node.target, "__name__", ""))
        sources.append(
            {
                "conv2d": tp.nn.Conv2d,
                "relu": tp.nn.ReLU,
                "max_pool2d": tp.nn.MaxPool2d,
            }.get(name, tp.neg)
        )
    for index, (node, source) in enumerate(zip(_call_nodes(graph), sources)):
        node.meta["source_fn_stack"] = [(f"m{index}", source)]

    partitions = get_source_partitions(
        graph, [tp.nn.Conv2d, tp.nn.ReLU, tp.nn.MaxPool2d]
    )

    assert len(partitions[tp.nn.Conv2d]) == 3
    assert len(partitions[tp.nn.ReLU]) == 1
    assert len(partitions[tp.nn.MaxPool2d]) == 1
    relu_partition = partitions[tp.nn.ReLU][0]
    pool_partition = partitions[tp.nn.MaxPool2d][0]
    assert sum(
        check_subgraphs_connected(partition, relu_partition)
        for partition in partitions[tp.nn.Conv2d]
    ) == 1
    assert check_subgraphs_connected(relu_partition, pool_partition)
    assert not check_subgraphs_connected(pool_partition, relu_partition)


def test_module_partitioner_functional_conv_relu_conv():
    class FunctionalConv2d(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.stride = (1, 1)
            self.padding = (0, 0)
            self.dilation = (1, 1)
            self.groups = 1

        def forward(self, x, weight, bias):
            return tp.nn.functional.conv2d(
                x, weight, bias, self.stride, self.padding, self.dilation, self.groups
            )

    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = FunctionalConv2d()
            self.conv2 = FunctionalConv2d()

        def forward(self, x, weight, bias):
            x = self.conv1(x, weight, bias)
            x = tp.nn.functional.relu(x)
            x = self.conv2(x, weight, bias)
            return x

    graph = symbolic_trace(M()).graph
    _tag(
        graph,
        [tp.nn.functional.conv2d, tp.nn.functional.relu, tp.nn.functional.conv2d],
        scope_prefix="F",
    )

    partitions = get_source_partitions(graph, [tp.nn.functional.conv2d])

    assert set(partitions) == {tp.nn.functional.conv2d}
    assert len(partitions[tp.nn.functional.conv2d]) == 2


def test_module_partitioner_functional_linear_relu_linear():
    class M(tp.nn.Module):
        def forward(self, x, weight, bias):
            x = tp.nn.functional.linear(x, weight, bias)
            x = tp.nn.functional.linear(x, weight, bias)
            x = tp.nn.functional.relu(x)
            x = tp.nn.functional.linear(x, weight, bias)
            x = tp.nn.functional.linear(x, weight, bias)
            x = tp.nn.functional.relu(x)
            return x

    graph = symbolic_trace(M()).graph
    _tag(
        graph,
        [
            tp.nn.functional.linear,
            tp.nn.functional.linear,
            tp.nn.functional.relu,
            tp.nn.functional.linear,
            tp.nn.functional.linear,
            tp.nn.functional.relu,
        ],
        scope_prefix="F",
    )

    partitions = get_source_partitions(
        graph, [tp.nn.functional.linear, tp.nn.functional.relu]
    )

    assert sum(len(p.nodes) for p in partitions[tp.nn.functional.linear]) == 4
    assert sum(len(p.nodes) for p in partitions[tp.nn.functional.relu]) == 2


def test_module_partitioner_weight_tied():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = tp.nn.Linear(10, 1)
            self.tied_weight = self.linear.weight

        def forward(self, x):
            b = self.tied_weight + 1
            return self.linear(x), b

    graph = symbolic_trace(M()).graph
    linear_node = [
        node
        for node in _call_nodes(graph)
        if getattr(node.target, "__name__", "") == "linear"
    ]
    assert len(linear_node) == 1
    linear_node[0].meta["source_fn_stack"] = [("linear", tp.nn.Linear)]
    # Parameter reads are decomposed alongside the module call, so they carry
    # the same provenance and stay inside the partition.
    for node in graph.nodes:
        if node.op == "get_attr" and str(node.target).startswith("linear."):
            node.meta["source_fn_stack"] = [("linear", tp.nn.Linear)]

    partitions = get_source_partitions(graph, [tp.nn.Linear])

    assert len(partitions[tp.nn.Linear]) == 1
    partition = partitions[tp.nn.Linear][0]
    assert len(partition.output_nodes) == 1
    assert partition.output_nodes[0] is linear_node[0]
    assert {node.name for node in partition.input_nodes} == {"x"}
    # The weight read belongs to the partition as a parameter.
    assert {str(node.target) for node in partition.params} == {
        "linear.weight",
        "linear.bias",
    }


def test_module_partitioner_falls_back_to_the_module_stack():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear1 = tp.nn.Linear(3, 3)
            self.relu = tp.nn.ReLU()
            self.linear2 = tp.nn.Linear(3, 3)

        def forward(self, x):
            return self.linear2(self.relu(self.linear1(x)))

    graph = symbolic_trace(M()).graph
    scopes = [(tp.nn.Linear, "linear1"), (tp.nn.ReLU, "relu"), (tp.nn.Linear, "linear2")]
    for node, (source, name) in zip(_call_nodes(graph), scopes):
        node.meta["nn_module_stack"] = {
            "": ("", tp.nn.Module),
            name: (name, source),
        }

    partitions = get_source_partitions(graph, [tp.nn.Linear, tp.nn.ReLU])

    assert len(partitions[tp.nn.Linear]) == 2
    assert len(partitions[tp.nn.ReLU]) == 1
    assert _connected(partitions, tp.nn.Linear, 0, tp.nn.ReLU, 0)
    assert _connected(partitions, tp.nn.ReLU, 0, tp.nn.Linear, 1)


def test_module_stack_entries_naming_the_class_also_match():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = tp.nn.Linear(3, 3)

        def forward(self, x):
            return self.linear(x)

    graph = symbolic_trace(M()).graph
    qualified = f"{tp.nn.Linear.__module__}.{tp.nn.Linear.__qualname__}"
    for node in _call_nodes(graph):
        node.meta["nn_module_stack"] = {"linear": ("linear", qualified)}

    partitions = get_source_partitions(graph, [tp.nn.Linear])

    assert len(partitions[tp.nn.Linear]) == 1


def test_placeholders_and_outputs_never_join_a_partition():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = tp.nn.Linear(3, 3)

        def forward(self, x):
            return self.linear(x)

    graph = symbolic_trace(M()).graph
    for node in graph.nodes:
        node.meta["nn_module_stack"] = {"": ("", tp.nn.Linear)}

    partitions = get_source_partitions(graph, [tp.nn.Linear])

    assert len(partitions[tp.nn.Linear]) == 1
    assert [node.op for node in partitions[tp.nn.Linear][0].nodes] == ["call_function"]


def test_filter_keeps_whole_partitions_only():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear1 = tp.nn.Linear(3, 3)
            self.linear2 = tp.nn.Linear(3, 3)

        def forward(self, x):
            return self.linear2(tp.relu(self.linear1(x)))

    graph = symbolic_trace(M()).graph
    for index, node in enumerate(_call_nodes(graph)):
        node.meta["source_fn_stack"] = [(f"L{index}", tp.nn.Linear)]

    everything = get_source_partitions(graph, [tp.nn.Linear])
    filtered = get_source_partitions(
        graph,
        [tp.nn.Linear],
        filter_fn=lambda node: node.args[0].op != "placeholder",
    )

    assert len(everything[tp.nn.Linear]) == 3
    # The partition reading the placeholder is rejected as a whole instead of
    # surviving with the offending node removed.
    assert len(filtered[tp.nn.Linear]) == 2


def test_source_partitions_are_ordered_by_graph_position():
    class M(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear1 = tp.nn.Linear(3, 3)
            self.linear2 = tp.nn.Linear(3, 3)
            self.linear3 = tp.nn.Linear(3, 3)

        def forward(self, x):
            a = self.linear1(x)
            b = self.linear2(x)
            return self.linear3(a + b)

    graph = symbolic_trace(M()).graph
    for index, node in enumerate(_call_nodes(graph)):
        node.meta["source_fn_stack"] = [(f"L{index}", tp.nn.Linear)]

    partitions = get_source_partitions(graph, [tp.nn.Linear])

    positions = {node: index for index, node in enumerate(graph.nodes)}
    for partition in partitions[tp.nn.Linear]:
        for field in (partition.input_nodes, partition.output_nodes, partition.params):
            located = [positions[node] for node in field]
            assert located == sorted(located)


def test_unwanted_sources_are_ignored():
    class M(tp.nn.Module):
        def forward(self, x):
            return tp.sigmoid(x)

    graph = symbolic_trace(M()).graph
    _tag(graph, [tp.sigmoid])

    assert get_source_partitions(graph, [tp.nn.Linear]) == {}
    partitions = get_source_partitions(graph, [tp.sigmoid])
    assert len(partitions[tp.sigmoid]) == 1
    assert isinstance(partitions[tp.sigmoid][0], SourcePartition)


def test_connectivity_follows_edges_not_partition_order():
    class M(tp.nn.Module):
        def forward(self, x):
            return tp.relu(tp.sigmoid(x))

    graph = symbolic_trace(M()).graph
    _tag(graph, [tp.sigmoid, tp.relu])

    partitions = get_source_partitions(graph, [tp.sigmoid, tp.relu])

    assert check_subgraphs_connected(partitions[tp.sigmoid][0], partitions[tp.relu][0])
    assert not check_subgraphs_connected(
        partitions[tp.relu][0], partitions[tp.sigmoid][0]
    )
