"""Capability-based partitioning: grouping supported nodes, trimming what a
region should not own, and fusing a group back into a callable submodule.

The partitioner is what turns a support map into fusable regions, so the tests
run it on real traced graphs and check both the grouping and the fused output.
"""

import operator

import pytest

import tensorplay as tp
from tensorplay.graph import symbolic_trace
from tensorplay.graph.passes.infra.partitioner import (
    CapabilityBasedPartitioner,
    Partition,
)
from tensorplay.graph.passes.operator_support import OperatorSupportBase


class _Support(OperatorSupportBase):
    """Support map keyed by the string form of a node target."""

    def __init__(self, targets):
        self.targets = targets

    def is_node_supported(self, modules, node):
        return str(node.target) in self.targets


def _chain():
    """``(a + b) * 2.0 - 1.0`` as a graph of function calls."""
    return symbolic_trace(
        lambda a, b: operator.sub(operator.mul(operator.add(a, b), 2.0), 1.0)
    )


ALL_CHAIN = {"<built-in function add>", "<built-in function mul>", "<built-in function sub>"}


def test_partition_tracks_nodes_and_orders():
    gm = _chain()
    nodes = gm.graph.nodes[2:4]
    partition = Partition(id=0, nodes=nodes, node_orders=[0, 1])
    assert partition.size() == 2
    assert repr(partition).startswith("{")
    partition.add_node(gm.graph.nodes[4], 2)
    assert partition.size() == 3
    partition.remove_node(gm.graph.nodes[2])
    assert partition.size() == 2
    assert Partition(nodes=nodes).nodes == {node: None for node in nodes}


def test_partition_rejects_mismatched_orders():
    gm = _chain()
    with pytest.raises(AssertionError, match="same length"):
        Partition(nodes=gm.graph.nodes[2:3], node_orders=[0, 1])


def test_dependency_viewer_collects_the_full_downstream_closure():
    gm = _chain()
    partitioner = CapabilityBasedPartitioner(gm, _Support(set()))
    a = gm.graph.nodes[0]
    assert {node.name for node in partitioner.dependency_viewer.downstreams_of(a)} == {
        "add",
        "mul",
        "sub",
        "output",
    }


def test_supported_chain_becomes_one_partition():
    partitioner = CapabilityBasedPartitioner(_chain(), _Support(ALL_CHAIN))
    partitions = partitioner.propose_partitions()
    assert len(partitions) == 1
    (partition,) = partitions
    # Nodes come back in reverse topological order.
    assert [node.name for node in partition.nodes] == ["add", "mul", "sub"]
    assert sorted(partition.nodes.values()) == [1, 2, 3]


def test_fusing_replaces_the_partition_with_a_callable_submodule():
    gm = _chain()
    partitioner = CapabilityBasedPartitioner(gm, _Support(ALL_CHAIN))
    partitions = partitioner.propose_partitions()
    fused = partitioner.fuse_partitions(partitions, prefix="region_")
    assert fused is gm
    assert [node.name for node in fused.graph.nodes] == ["a", "b", "region_0", "output"]
    assert "self.region_0(a, b)" in fused.code
    assert fused(tp.ones(4), tp.ones(4)).sum().item() == pytest.approx(((1 + 1) * 2 - 1) * 4)


def test_fusing_nothing_keeps_the_graph():
    gm = _chain()
    before = [node.name for node in gm.graph.nodes]
    partitioner = CapabilityBasedPartitioner(gm, _Support(ALL_CHAIN))
    assert partitioner.fuse_partitions([]) is gm
    assert [node.name for node in gm.graph.nodes] == before


def test_partition_and_fuse_is_the_two_steps_together():
    partitioner = CapabilityBasedPartitioner(_chain(), _Support(ALL_CHAIN))
    fused = partitioner.partition_and_fuse(prefix="step_")
    assert "self.step_0(a, b)" in fused.code


def test_single_node_partitions_are_filtered_by_default():
    gm = _chain()
    support = _Support({"<built-in function add>"})
    assert CapabilityBasedPartitioner(gm, support).propose_partitions() == []
    kept = CapabilityBasedPartitioner(gm, support, allows_single_node_partition=True)
    partitions = kept.propose_partitions()
    assert [[node.name for node in partition.nodes] for partition in partitions] == [["add"]]


def test_allowed_single_node_ops_survive_the_filter():
    support = _Support({"<built-in function add>"})
    partitioner = CapabilityBasedPartitioner(
        _chain(), support, allowed_single_node_partition_ops=["_operator.add"]
    )
    partitions = partitioner.propose_partitions()
    assert [[node.name for node in partition.nodes] for partition in partitions] == [["add"]]


def test_horizontal_fusion_needs_the_opt_out_to_be_merged():
    gm = symbolic_trace(
        lambda a, b: operator.add(operator.mul(a, 2.0), operator.mul(b, 3.0))
    )
    support = _Support({"<built-in function mul>"})
    merged = CapabilityBasedPartitioner(gm, support).propose_partitions()
    assert [[node.name for node in partition.nodes] for partition in merged] == [
        ["mul", "mul_0"]
    ]
    split = CapabilityBasedPartitioner(
        gm, support, skip_horizontal_fusion=True
    ).propose_partitions()
    # Each product is alone now, and lone partitions are dropped.
    assert split == []


def test_method_calls_count_as_no_compute_ops_for_the_filter():
    partitioner = CapabilityBasedPartitioner(
        symbolic_trace(lambda x: x.exp()), _Support({"exp"})
    )
    # A lone method call has no counted compute node, so it is filtered out.
    assert partitioner.propose_partitions() == []
    kept = CapabilityBasedPartitioner(
        symbolic_trace(lambda x: x.exp()), _Support({"exp"}), allows_single_node_partition=True
    )
    assert [[node.name for node in partition.nodes] for partition in kept.propose_partitions()] == [
        ["exp"]
    ]
