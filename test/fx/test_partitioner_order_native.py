"""Partition proposals report their nodes in the order the graph already has.

Keeping that order matters because a proposal that reorders nodes makes the
fused region run its members in a different sequence than the original program.
"""

from collections.abc import Mapping

import tensorplay as tp
from tensorplay.graph import symbolic_trace
from tensorplay.graph.passes.infra.partitioner import CapabilityBasedPartitioner
from tensorplay.graph.passes.operator_support import OperatorSupport


class _EverythingSupported(OperatorSupport):
    def is_node_supported(self, submodules: Mapping[str, tp.nn.Module], node) -> bool:
        del submodules, node
        return True


class _Partitioner(CapabilityBasedPartitioner):
    def __init__(self, graph_module):
        super().__init__(
            graph_module,
            _EverythingSupported(),
            allows_single_node_partition=True,
        )


class _AddModule(tp.nn.Module):
    def forward(self, x):
        y = tp.add(x, x)
        z = tp.add(y, x)
        return z


def _partition_names(graph_module):
    partitions = _Partitioner(graph_module).propose_partitions()
    return [[node.name for node in partition.nodes] for partition in partitions]


def test_a_single_partition_keeps_the_graph_order():
    traced = symbolic_trace(_AddModule())
    original = [node.name for node in traced.graph.nodes]
    proposals = _partition_names(traced)
    assert len(proposals) == 1
    assert proposals[0] == original


def test_repeated_proposals_agree():
    traced = symbolic_trace(_AddModule())
    first = _partition_names(traced)
    for _ in range(10):
        assert _partition_names(symbolic_trace(_AddModule())) == first

