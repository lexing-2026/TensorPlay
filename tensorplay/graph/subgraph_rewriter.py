"""Use-def based graph pattern matching and replacement."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

from ._compatibility import compatibility
from ._utils import _iter_nodes, _map_arg
from .graph import Graph, dead_code_elimination
from .graph_module import GraphModule
from .node import Node
from .symbolic_trace import symbolic_trace

__all__ = [
    "Match",
    "ReplacedPatterns",
    "replace_pattern",
    "replace_pattern_with_filters",
]


@compatibility(is_backward_compatible=True)
class Match(NamedTuple):
    """A pattern anchor and the node mapping that produced the match."""

    anchor: Node
    nodes_map: dict[Node, Node]


@compatibility(is_backward_compatible=False)
@dataclass
class ReplacedPatterns:
    """Details of one pattern replacement."""

    anchor: Node
    nodes_map: dict[Node, Node]
    replacements: list[Node]


def _as_graph(value: Callable[..., Any] | Graph | GraphModule) -> Graph:
    if isinstance(value, GraphModule):
        return value.graph
    if isinstance(value, Graph):
        return value
    if callable(value):
        return symbolic_trace(value).graph
    raise TypeError(f"expected a callable, Graph, or GraphModule; got {type(value)!r}")


def _same_target(left: Any, right: Any) -> bool:
    if left is right:
        return True
    try:
        result = left == right
    except Exception:
        return False
    return isinstance(result, bool) and result


def _attribute_value(node: Node) -> Any:
    """The value a ``get_attr`` node reads from its owning module."""

    module = getattr(node.graph, "owning_module", None)
    if module is None:
        raise AttributeError("graph has no owning module")
    value: Any = module
    for part in str(node.target).split("."):
        value = getattr(value, part)
    return value


def _attributes_match(pattern_node: Node, graph_node: Node) -> bool:
    """Attribute reads match by the kind of value, not by attribute name."""

    if not isinstance(pattern_node.target, str) or not isinstance(graph_node.target, str):
        return False
    try:
        left = _attribute_value(pattern_node)
        right = _attribute_value(graph_node)
    except (AttributeError, TypeError):
        return _same_target(pattern_node.target, graph_node.target)
    if type(left) is not type(right):
        return False
    # Tensor-valued attributes (parameters and buffers) match by kind; their
    # concrete contents are irrelevant to the shape of the subgraph.
    if hasattr(left, "shape") and hasattr(right, "shape"):
        return True
    return _same_literal(left, right)


def _same_literal(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    try:
        result = left == right
    except Exception:
        return left is right
    return isinstance(result, bool) and result


def _match_value(
    pattern_value: Any,
    graph_value: Any,
    mapping: dict[Node, Node],
    reverse: dict[Node, Node],
    *,
    ignore_literals: bool,
    node_name_match: str,
) -> bool:
    if isinstance(pattern_value, Node):
        if pattern_value.op == "placeholder":
            # A placeholder stands for whatever the graph supplies there --
            # which need not be a node: the pattern may be written against a
            # literal the graph happens to hold at that position.
            if pattern_value in mapping:
                existing = mapping[pattern_value]
                if isinstance(existing, Node) or isinstance(graph_value, Node):
                    return existing is graph_value
                return _same_literal(existing, graph_value)
            if isinstance(graph_value, Node):
                previous = reverse.get(graph_value)
                if previous is not None and previous is not pattern_value:
                    return False
                reverse[graph_value] = pattern_value
            mapping[pattern_value] = graph_value
            return True
        if not isinstance(graph_value, Node):
            return False
        if pattern_value in mapping:
            return mapping[pattern_value] is graph_value
        if graph_value.op != pattern_value.op:
            return False
        if pattern_value.op == "get_attr":
            if not _attributes_match(pattern_value, graph_value):
                return False
        elif not _same_target(pattern_value.target, graph_value.target):
            return False
        if node_name_match and graph_value.name != node_name_match:
            return False
        mapping[pattern_value] = graph_value
        reverse[graph_value] = pattern_value
        if not _match_value(
            pattern_value.args,
            graph_value.args,
            mapping,
            reverse,
            ignore_literals=ignore_literals,
            node_name_match=node_name_match,
        ):
            return False
        return _match_value(
            pattern_value.kwargs,
            graph_value.kwargs,
            mapping,
            reverse,
            ignore_literals=ignore_literals,
            node_name_match=node_name_match,
        )
    if isinstance(pattern_value, tuple):
        return (
            isinstance(graph_value, tuple)
            and len(pattern_value) == len(graph_value)
            and all(
                _match_value(
                    left,
                    right,
                    mapping,
                    reverse,
                    ignore_literals=ignore_literals,
                    node_name_match=node_name_match,
                )
                for left, right in zip(pattern_value, graph_value)
            )
        )
    if isinstance(pattern_value, list):
        return (
            isinstance(graph_value, list)
            and len(pattern_value) == len(graph_value)
            and all(
                _match_value(
                    left,
                    right,
                    mapping,
                    reverse,
                    ignore_literals=ignore_literals,
                    node_name_match=node_name_match,
                )
                for left, right in zip(pattern_value, graph_value)
            )
        )
    if isinstance(pattern_value, dict):
        return (
            isinstance(graph_value, dict)
            and pattern_value.keys() == graph_value.keys()
            and all(
                _match_value(
                    pattern_value[key],
                    graph_value[key],
                    mapping,
                    reverse,
                    ignore_literals=ignore_literals,
                    node_name_match=node_name_match,
                )
                for key in pattern_value
            )
        )
    return ignore_literals or _same_literal(pattern_value, graph_value)


def _is_contained(mapping: dict[Node, Node], returning: set[Node]) -> bool:
    """Require every internal matched node to consume only matched nodes."""
    lookup = {
        graph_node: pattern_node
        for pattern_node, graph_node in mapping.items()
        if pattern_node.op != "placeholder"
    }
    for graph_node, pattern_node in lookup.items():
        if pattern_node in returning:
            continue
        for user in graph_node.users:
            if user not in lookup:
                return False
    return True


def _find_matches(
    graph: Graph,
    pattern: Graph,
    *,
    ignore_literals: bool,
    node_name_match: str,
) -> list[Match]:
    output = pattern.output_node.args[0]
    returning_nodes = list(_iter_nodes(output))
    returning = set(returning_nodes)
    candidates = [node for node in graph.nodes if node.op not in {"placeholder", "output"}]
    matches: list[Match] = []
    occupied: set[Node] = set()
    for candidate in candidates:
        mapping: dict[Node, Any] = {}
        reverse: dict[Node, Node] = {}
        if not _match_value(
            returning_nodes[0],
            candidate,
            mapping,
            reverse,
            ignore_literals=ignore_literals,
            node_name_match=node_name_match,
        ):
            continue
        # A pattern with several results is anchored once per result: the
        # remaining results must agree with the nodes already pinned down,
        # which is what ties the results into one match.
        matched_all = True
        for extra in returning_nodes[1:]:
            base_mapping, base_reverse = dict(mapping), dict(reverse)
            for other in candidates:
                trial_mapping, trial_reverse = dict(base_mapping), dict(base_reverse)
                if _match_value(
                    extra,
                    other,
                    trial_mapping,
                    trial_reverse,
                    ignore_literals=ignore_literals,
                    node_name_match=node_name_match,
                ):
                    mapping, reverse = trial_mapping, trial_reverse
                    break
            else:
                matched_all = False
                break
        if not matched_all:
            continue
        if not _is_contained(mapping, returning):
            continue
        matched_nodes = {
            value
            for key, value in mapping.items()
            if key.op != "placeholder" and isinstance(value, Node)
        }
        if matched_nodes & occupied:
            continue
        occupied.update(matched_nodes)
        matches.append(Match(candidate, mapping))
    return matches


def _get_path(root: Any, target: str) -> Any:
    value = root
    for atom in target.split("."):
        value = getattr(value, atom)
    return value


def _set_path(root: Any, target: str, value: Any) -> None:
    parts = target.split(".")
    holder = root
    for atom in parts[:-1]:
        holder = getattr(holder, atom)
    setattr(holder, parts[-1], value)


def _replace_attributes(gm: GraphModule, replacement: Any) -> None:
    result_root = gm.root
    replacement_root = replacement.root if isinstance(replacement, GraphModule) else replacement
    if result_root is None or replacement_root is None:
        return
    for node in gm.graph.nodes:
        if node.op not in {"call_module", "get_attr"}:
            continue
        try:
            _get_path(result_root, node.target)
            continue
        except AttributeError:
            pass
        try:
            value = copy.deepcopy(_get_path(replacement_root, node.target))
        except AttributeError as exc:
            raise RuntimeError(
                f"replacement references missing attribute {node.target!r}"
            ) from exc
        _set_path(result_root, node.target, value)


def _replace_with_value(node: Node, value: Any) -> None:
    for user in list(node.users):
        user.args = _map_arg(user.args, lambda item: value if item is node else item)
        user.kwargs = _map_arg(user.kwargs, lambda item: value if item is node else item)
        node.users.discard(user)
    node.erase_node()


def _apply_replacement(
    gm: GraphModule,
    pattern: Graph,
    replacement: Graph | GraphModule,
    match: Match,
    changed: dict[Node, Node] | None = None,
) -> ReplacedPatterns:
    changed = {} if changed is None else changed
    if not isinstance(replacement, Graph):
        replacement = _as_graph(replacement)
    pattern_placeholders = [node for node in pattern.nodes if node.op == "placeholder"]
    replacement_placeholders = [node for node in replacement.nodes if node.op == "placeholder"]
    if len(pattern_placeholders) != len(replacement_placeholders):
        raise AssertionError(
            f"placeholder count mismatch: {len(pattern_placeholders)} vs "
            f"{len(replacement_placeholders)}"
        )
    value_map = {
        replacement_node: changed.get(
            match.nodes_map[pattern_node], match.nodes_map[pattern_node]
        )
        for replacement_node, pattern_node in zip(
            replacement_placeholders, pattern_placeholders
        )
    }
    original_nodes = set(gm.graph.nodes)
    returning_nodes = [
        match.nodes_map.get(node, node)
        for node in _iter_nodes(pattern.output_node.args[0])
    ]
    # Insert ahead of the first thing that reads any result, so the copied
    # operations are defined before every use of them.
    position = {node: index for index, node in enumerate(gm.graph.nodes)}
    readers = [user for node in returning_nodes for user in node.users]
    insert_point = (
        min(readers, key=lambda node: position.get(node, len(position)))
        if readers
        else match.anchor
    )
    with gm.graph.inserting_before(insert_point):
        result_value = gm.graph.graph_copy(replacement, value_map)
    if isinstance(result_value, Node):
        result_value = (result_value,)
    if len(returning_nodes) == 1:
        single = result_value[0] if isinstance(result_value, tuple) and len(result_value) == 1 else result_value
        if isinstance(single, Node):
            returning_nodes[0].replace_all_uses_with(single)
            returning_nodes[0].erase_node()
            changed[returning_nodes[0]] = single
        else:
            _replace_with_value(returning_nodes[0], single)
    else:
        if not isinstance(result_value, tuple) or len(result_value) != len(returning_nodes):
            raise AssertionError(
                f"returned value count mismatch: {len(returning_nodes)} results "
                f"replaced by {result_value!r}"
            )
        for old, new in zip(returning_nodes, result_value):
            if not isinstance(new, Node):
                _replace_with_value(old, new)
                continue
            old.replace_all_uses_with(new)
            changed[old] = new
    removed = dead_code_elimination(gm.graph)
    del removed
    replacements = [node for node in gm.graph.nodes if node not in original_nodes]
    return ReplacedPatterns(match.anchor, match.nodes_map, replacements)


@compatibility(is_backward_compatible=True)
def replace_pattern(
    gm: GraphModule,
    pattern: Callable[..., Any] | GraphModule,
    replacement: Callable[..., Any] | GraphModule,
) -> list[Match]:
    """Replace each non-overlapping use-def match in ``gm``."""

    pattern_graph = _as_graph(pattern)
    replacement_graph = _as_graph(replacement)
    matches = _find_matches(gm.graph, pattern_graph, ignore_literals=False, node_name_match="")
    replaced: list[Match] = []
    changed: dict[Node, Node] = {}
    for match in matches:
        result = _apply_replacement(
            gm, pattern_graph, replacement_graph, match, changed
        )
        replaced.append(Match(result.anchor, result.nodes_map))
    if matches:
        _replace_attributes(gm, replacement)
        gm.recompile()
    return replaced


@compatibility(is_backward_compatible=False)
def replace_pattern_with_filters(
    gm: GraphModule,
    pattern: Callable[..., Any] | Graph | GraphModule,
    replacement: Callable[..., Any] | Graph | GraphModule | None = None,
    match_filters: list[Callable[[Any, Graph, Graph], bool]] | None = None,
    ignore_literals: bool = False,
    replacement_callback: Callable[[Any, Graph, Graph], Graph] | None = None,
    node_name_match: str = "",
) -> list[ReplacedPatterns]:
    """Match and replace graphs with optional per-match filtering."""

    pattern_graph = _as_graph(pattern)
    matches = _find_matches(
        gm.graph,
        pattern_graph,
        ignore_literals=ignore_literals,
        node_name_match=node_name_match,
    )
    filters = match_filters or []
    selected = [
        match
        for match in matches
        if all(filter_fn(match, gm.graph, pattern_graph) for filter_fn in filters)
    ]
    common_replacement = _as_graph(replacement) if replacement is not None else None
    results: list[ReplacedPatterns] = []
    changed: dict[Node, Node] = {}
    for match in selected:
        if replacement_callback is not None:
            replacement_graph = replacement_callback(match, gm.graph, pattern_graph)
        elif common_replacement is not None:
            replacement_graph = common_replacement
        else:
            raise AssertionError("a replacement or replacement callback is required")
        results.append(
            _apply_replacement(
                gm, pattern_graph, replacement_graph, match, changed
            )
        )
    if results:
        _replace_attributes(gm, replacement)
        gm.recompile()
    return results
