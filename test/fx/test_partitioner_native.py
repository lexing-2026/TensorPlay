"""Accelerator partitioning: partition bookkeeping, dependency relations,
breadth levels, device assignment, and end-to-end partitioning of a graph.

Partitioning works on the real graph and its estimated sizes, and the result is
an executable module, so every rewrite is checked by running both sides. The
device records used in the tests describe memory budgets only, which keeps the
partition decisions deterministic while the arithmetic still runs for real.
"""

import pytest

import tensorplay as tp
from tensorplay.graph import symbolic_trace
from tensorplay.graph.experimental.accelerator_partitioner import (
    Device,
    Partitioner,
    PartitionerConfig,
    PartitionMode,
    PartitionResult,
    combine_two_partitions,
    check_dependency,
    get_bfs_level_partition,
    get_logical_id_to_device,
    get_node_to_partition_mapping,
    reorganize_partitions,
    reset_partition_device,
    set_parents_and_children,
)
from tensorplay.graph.experimental.partitioner_utils import Partition
from tensorplay.graph.passes.graph_manipulation import get_size_of_all_nodes


def _chain():
    def fn(x):
        a = x.exp()
        b = a * 2.0
        c = b.exp()
        d = c * 3.0
        return d + b

    gm = symbolic_trace(fn)
    get_size_of_all_nodes(gm)
    return gm


def _values(value):
    return [float(item) for item in value.reshape(-1)]


def _partition(id_, nodes=()):
    part = Partition(id_)
    part.nodes = set(nodes)
    return part


# --- partition bookkeeping -------------------------------------------------------


def test_add_node_pulls_in_its_inputs_and_sizes_itself():
    gm = _chain()
    placeholder, exp = gm.graph.nodes[0], gm.graph.nodes[1]
    part = Partition(0)
    part.add_node(exp)
    assert {node.name for node in part.nodes} == {"x", "exp"}
    assert part.used_mem_bytes == exp.size_bytes.total_size + placeholder.size_bytes.output_size


def test_remove_node_drops_orphaned_inputs():
    gm = _chain()
    exp = gm.graph.nodes[1]
    part = Partition(0)
    part.add_node(exp)
    part.remove_node(exp)
    assert part.nodes == set()
    assert part.used_mem_bytes == 0
    # Removing something the partition does not own is harmless.
    part.remove_node(exp)
    assert part.nodes == set()


# --- combining partitions -----------------------------------------------------------


def test_combine_two_partitions_unions_nodes_and_devices():
    gm = _chain()
    exp, mul = gm.graph.nodes[1], gm.graph.nodes[2]
    left = _partition(0, {exp})
    right = _partition(1, {mul})
    left.logical_device_ids = [0]
    right.logical_device_ids = [1, 0]
    partitions = [left, right]
    merged = combine_two_partitions(left, right, partitions)
    assert merged.nodes == {exp, mul}
    assert merged.logical_device_ids == [0, 1]
    assert partitions == [merged]
    assert merged.partition_id == 0
    assert left not in partitions and right not in partitions


def test_combine_a_partition_with_itself_is_a_no_op():
    part = _partition(0)
    assert combine_two_partitions(part, part, [part]) is part


def test_combine_rejects_partitions_outside_the_list():
    with pytest.raises(ValueError, match="must belong to the supplied list"):
        combine_two_partitions(_partition(0), _partition(1), [_partition(2)])


# --- dependency relations -------------------------------------------------------------


def test_parents_and_children_come_from_edges():
    gm = _chain()
    placeholder, exp, mul = gm.graph.nodes[0], gm.graph.nodes[1], gm.graph.nodes[2]
    first = _partition(0, {placeholder, exp})
    second = _partition(1, {mul})
    set_parents_and_children([first, second])
    assert first.children == {second}
    assert second.parents == {first}


def test_a_node_in_two_partitions_is_rejected():
    gm = _chain()
    exp = gm.graph.nodes[1]
    first = _partition(0, {exp})
    second = _partition(1, {exp})
    with pytest.raises(RuntimeError, match="belongs to multiple partitions"):
        set_parents_and_children([first, second])


def test_reorganize_renumbers_partitions():
    gm = _chain()
    exp, mul = gm.graph.nodes[1], gm.graph.nodes[2]
    first = _partition(7, {exp})
    second = _partition(9, {mul})
    reorganize_partitions([first, second])
    assert [first.partition_id, second.partition_id] == [0, 1]
    assert first.children == {second}


def test_bfs_levels_follow_the_shortest_distance():
    first, second, third = _partition(0), _partition(1), _partition(2)
    first.children = {second, third}
    second.parents = {first}
    second.children = {third}
    third.parents = {first, second}
    get_bfs_level_partition([first, second, third])
    assert [first.bfs_level, second.bfs_level, third.bfs_level] == [0, 1, 1]


def test_bfs_levels_reject_a_cycle():
    first, second = _partition(0), _partition(1)
    first.children = {second}
    second.parents = {first}
    second.children = {first}
    first.parents = {second}
    # Every partition has a predecessor, so no source exists to seed the walk.
    with pytest.raises(RuntimeError, match="cycle"):
        get_bfs_level_partition([first, second])


def test_check_dependency_reports_reachability():
    first, second = _partition(0), _partition(1)
    first.children = {second}
    assert check_dependency(first) is False
    second.children = {first}
    assert check_dependency(first) is True


def test_node_to_partition_mapping():
    gm = _chain()
    exp, mul = gm.graph.nodes[1], gm.graph.nodes[2]
    mapping = get_node_to_partition_mapping([_partition(0, {exp}), _partition(1, {mul})])
    assert mapping == {exp: 0, mul: 1}


def test_logical_device_lookup_and_duplicates():
    devices = [Device("acc0", 128, 0), Device("acc1", 256, 7)]
    mapping = get_logical_id_to_device(devices)
    assert mapping[7].name == "acc1"
    with pytest.raises(ValueError, match="duplicate logical device id 0"):
        get_logical_id_to_device([Device("a", 1, 0), Device("b", 1, 0)])


def test_reset_partition_device_clears_assignments():
    part = _partition(0)
    part.logical_device_ids = [2]
    reset_partition_device([part])
    assert part.logical_device_ids == []


# --- end-to-end partitioning ------------------------------------------------------------


def test_partition_graph_on_one_device_keeps_the_result():
    gm = _chain()
    sample = tp.ones(4)
    expected = _values(gm(sample))
    result = Partitioner().partition_graph(
        gm, gm.root, PartitionerConfig(devices=[Device("acc0", 1 << 30, 0)])
    )
    assert isinstance(result, PartitionResult)
    assert len(result.dag.nodes) == 1
    assert result.dag.nodes[0].logical_device_ids == [0]
    assert result.dag.nodes[0].size_bytes > 0
    assert _values(result.module_with_submodules(sample)) == expected


def test_partition_graph_splits_across_two_small_devices():
    gm = _chain()
    sample = tp.ones(4)
    expected = _values(gm(sample))
    partitioner = Partitioner()
    result = partitioner.partition_graph(
        gm, gm.root, PartitionerConfig(devices=[Device("acc0", 32, 0), Device("acc1", 32, 1)])
    )
    assert len(result.dag.nodes) == 2
    assert [part.logical_device_ids for part in partitioner.partitions] == [[0], [1]]
    assert len(result.dag.nodes[0].input_nodes) == 1
    assert _values(result.module_with_submodules(sample)) == expected


@pytest.mark.skipif(not tp.cuda.is_available(), reason="no accelerator available")
def test_partitioned_module_runs_on_accelerator_values():
    gm = _chain()
    sample = tp.ones(4).cuda()
    expected = _values(gm(sample))
    result = Partitioner().partition_graph(
        gm, gm.root, PartitionerConfig(devices=[Device("acc0", 1 << 30, 0)])
    )
    got = result.module_with_submodules(sample)
    assert got.device == sample.device
    assert _values(got) == expected


def test_partition_graph_rejects_non_graph_modules():
    gm = _chain()
    with pytest.raises(TypeError, match="must be a GraphModule"):
        Partitioner().partition_graph(gm.root, gm.root, PartitionerConfig(devices=[Device("a", 1, 0)]))


def test_partition_graph_needs_a_device():
    gm = _chain()
    with pytest.raises(RuntimeError, match="at least one device is required"):
        Partitioner().partition_graph(gm, gm.root, PartitionerConfig(devices=[]))


def test_partition_graph_needs_enough_memory():
    gm = _chain()
    with pytest.raises(RuntimeError, match="do not have enough memory"):
        Partitioner().partition_graph(gm, gm.root, PartitionerConfig(devices=[Device("a", 16, 0)]))


def test_partition_graph_needs_an_operation():
    gm = symbolic_trace(lambda x: x)
    with pytest.raises(RuntimeError, match="no executable operations"):
        Partitioner().partition_graph(gm, gm.root, PartitionerConfig(devices=[Device("a", 1 << 30, 0)]))


def test_partitioner_config_defaults():
    config = PartitionerConfig(devices=[Device("a", 1, 0)])
    assert config.mode is PartitionMode.size_based
    assert config.transfer_rate_bytes_per_sec == 0.0
    assert config.node_to_latency_mapping == {}
    assert config.node_to_partition_mapping == {}
    assert config.partition_to_logical_device_mapping == {}
    assert config.saturate_host is False
