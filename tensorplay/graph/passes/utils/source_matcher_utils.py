"""Group graph nodes by source metadata and expose their boundaries."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ...graph import Graph
from ...node import Node

__all__ = ["SourcePartition", "check_subgraphs_connected", "get_source_partitions"]


@dataclass
class SourcePartition:
    nodes: list[Node]
    source: Any
    input_nodes: list[Node] = field(default_factory=list)
    output_nodes: list[Node] = field(default_factory=list)
    params: list[Node] = field(default_factory=list)


def _node_source(node: Node) -> tuple[Any, str] | None:
    """Return the source and scope recorded for a node, if any.

    A source is usually the type of the leaf module a node was decomposed
    from, or a function such as a functional-op entry point.  Its scope is the
    qualified name of the module instance, which separates repeated uses of the
    same module type into independent partitions.
    """

    stack = node.meta.get("source_fn_stack")
    if stack:
        scope, source = stack[-1]
        return source, str(scope)
    value = node.meta.get("source_fn", node.meta.get("source"))
    if value is None:
        return None
    if isinstance(value, tuple):
        source = value[-1]
        scope = value[0] if len(value) > 1 else node.meta.get("source_scope", "")
        return source, str(scope)
    return value, str(node.meta.get("source_scope", ""))


def get_source_partitions(
    graph: Graph,
    wanted_sources: list[Any],
    filter_fn: Callable[[Node], bool] | None = None,
) -> dict[Any, list[SourcePartition]]:
    groups: dict[tuple[Any, str], list[Node]] = {}
    wanted = set(wanted_sources)
    for node in graph.nodes:
        if filter_fn is not None and not filter_fn(node):
            continue
        found = _node_source(node)
        if found is None:
            continue
        source, scope = found
        if source not in wanted:
            continue
        groups.setdefault((source, scope), []).append(node)
    result: dict[Any, list[SourcePartition]] = {}
    for (source, _scope), nodes in groups.items():
        inside = set(nodes)
        inputs: list[Node] = []
        outputs: list[Node] = []
        params: list[Node] = []
        for node in nodes:
            for value in (*node.args, *node.kwargs.values()):
                # A parameter read is part of the partition, not one of the
                # values the partition receives from its surroundings.
                if (
                    isinstance(value, Node)
                    and value not in inside
                    and value.op != "get_attr"
                    and value not in inputs
                ):
                    inputs.append(value)
            if node.op == "get_attr":
                params.append(node)
                continue
            if any(user not in inside for user in node.users):
                outputs.append(node)
        result.setdefault(source, []).append(
            SourcePartition(nodes, source, inputs, outputs, params)
        )
    return result


def check_subgraphs_connected(
    subgraph1: SourcePartition, subgraph2: SourcePartition
) -> bool:
    """Return whether a node of ``subgraph1`` feeds a node of ``subgraph2``.

    The relation is directional: only edges leaving the first partition count,
    so a consumer of ``subgraph2`` feeding back into ``subgraph1`` does not make
    the two connected in the sense used here.
    """

    for node in reversed(subgraph1.nodes):
        for user in node.users:
            if user in subgraph2.nodes:
                return True
    return False
