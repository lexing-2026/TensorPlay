"""Observe graph changes around a transformation callback."""

from __future__ import annotations

import os
from typing import Any, Callable, TypeVar

from ..graph import Graph
from ..graph_module import GraphModule
from ..node import Node
from ..traceback import NodeSource, NodeSourceAction

__all__ = ["GraphTransformObserver"]

_T = TypeVar("_T")


class GraphTransformObserver:
    """Record which nodes a pass creates and erases.

    Besides the name sets, a node that took the place of an earlier node keeps
    its origin in ``meta["from_node"]`` so the rewriting can be followed
    backwards.  When ``log_url`` is given the graph is also written before and
    after the pass, so the change can be inspected offline.
    """

    _pass_count = 0

    def __init__(
        self,
        gm: GraphModule,
        passname: str,
        subsystem: str | None = None,
        log_url: str | None = None,
    ) -> None:
        self.gm = gm
        self.passname = passname
        self.subsystem = subsystem
        self.log_url = log_url
        self.active = True
        self.created_nodes: set[str] = set()
        self.erased_nodes: set[str] = set()
        self._before: set[str] = set()
        self._count = 0
        self._replaced: set[tuple[str, str]] = set()
        self._hooks: list[tuple[str, list[Any], Callable[..., Any]]] = []

    @classmethod
    def get_current_pass_count(cls) -> int:
        return cls._pass_count

    def __enter__(self) -> "GraphTransformObserver":
        GraphTransformObserver._pass_count += 1
        self._count = GraphTransformObserver._pass_count
        self._before = {node.name for node in self.gm.graph.nodes}
        if self.log_url:
            self._write_graph("input_graph")
        self._install_hooks()
        return self

    def __exit__(self, exc_type, value, traceback) -> None:
        after = {node.name for node in self.gm.graph.nodes}
        if exc_type is None:
            self.created_nodes = after - self._before
            self.erased_nodes = self._before - after
        else:
            self.created_nodes = set()
            self.erased_nodes = set()
        if self.log_url and exc_type is None:
            self._write_graph("output_graph")
        self._remove_hooks()

    def apply_gm_pass(self, pass_fn: Callable[[GraphModule], _T]) -> _T:
        with self:
            return pass_fn(self.gm)

    def apply_graph_pass(self, pass_fn: Callable[[Graph], _T]) -> _T:
        with self:
            return pass_fn(self.gm.graph)

    # -- observation ---------------------------------------------------------------------

    def _install_hooks(self) -> None:
        def created(node: Node) -> None:
            self.created_nodes.add(node.name)

        def erased(node: Node) -> None:
            self.erased_nodes.add(node.name)

        def replaced(old: Node, new: str, user: Node) -> None:
            self._note_replacement(old, new)

        def deepcopied(module: GraphModule) -> None:
            self._drop_copied_hooks(module)

        for attribute, hook in (
            ("_create_node_hooks", created),
            ("_erase_node_hooks", erased),
            ("_replace_hooks", replaced),
            ("_deepcopy_hooks", deepcopied),
        ):
            store = getattr(self.gm, attribute)
            store.append(hook)
            self._hooks.append((attribute, store, hook))

    def _remove_hooks(self) -> None:
        for _, store, hook in self._hooks:
            while hook in store:
                store.remove(hook)
        self._hooks.clear()

    def _drop_copied_hooks(self, module: GraphModule) -> None:
        """A deep copy starts out without the observer watching the original."""

        for attribute, _, hook in self._hooks:
            copied = getattr(module, attribute, None)
            if copied is None:
                continue
            while hook in copied:
                copied.remove(hook)

    def _note_replacement(self, old: Node, new_name: str) -> None:
        key = (old.name, new_name)
        if key in self._replaced:
            return
        self._replaced.add(key)
        target = next(
            (node for node in self.gm.graph.nodes if node.name == new_name), None
        )
        if target is None:
            return
        target.meta.setdefault("from_node", []).append(
            NodeSource(
                old,
                self.passname,
                [NodeSourceAction.REPLACE, NodeSourceAction.CREATE],
            )
        )

    def _write_graph(self, suffix: str) -> None:
        path = os.path.join(
            self.log_url, f"pass_{self._count}_{self.passname}_{suffix}.dot"
        )
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(self.gm.graph.to_dot(graph_name=self.passname))
