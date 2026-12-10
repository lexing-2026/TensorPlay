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


def _module_stack_source(node: Node, wanted: set[Any]) -> tuple[Any, str] | None:
    """Resolve a node to a wanted module type through its module stack.

    Flows that do not record a source function still record which nested
    modules produced a node; the innermost entry names the leaf module.
    """

    if node.op != "call_function":
        return None
    stack = node.meta.get("nn_module_stack")
    if not stack:
        return None
    scope, inner = list(stack.values())[-1]
    for source in wanted:
        if isinstance(source, type):
            if isinstance(inner, type) and issubclass(inner, source):
                return source, str(scope)
            if isinstance(inner, str) and inner == f"{source.__module__}.{source.__qualname__}":
                return source, str(scope)
        elif inner == source:
            return source, str(scope)
    return None


def get_source_partitions(
    graph: Graph,
    wanted_sources: list[Any],
    filter_fn: Callable[[Node], bool] | None = None,
) -> dict[Any, list[SourcePartition]]:
    groups: dict[tuple[Any, str], list[Node]] = {}
    wanted = set(wanted_sources)
    for node in graph.nodes:
        found = _node_source(node)
        if found is None:
            found = _module_stack_source(node, wanted)
        if found is None:
            continue
        source, scope = found
        if source not in wanted:
            continue
        groups.setdefault((source, scope), []).append(node)
    if filter_fn is not None:
        # A partition is only useful when every node in it is acceptable;
        # dropping single nodes would leave a partition that cannot run.
        groups = {
            key: nodes
            for key, nodes in groups.items()
            if all(filter_fn(node) for node in nodes)
        }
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
