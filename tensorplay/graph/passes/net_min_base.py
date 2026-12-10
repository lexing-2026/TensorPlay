"""Search a graph for the nodes responsible for a wrong result.

The search works by cutting a contiguous slice of the graph out into its own
module, running that slice through two implementations and comparing the two
results.  A slice always receives the values it needs as its own inputs, so a
disagreement is attributable to the nodes inside it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

from .._utils import _map_arg
from ..graph_module import GraphModule
from ..node import Node
from .shape_prop import ShapeProp
from .split_utils import split_by_tags
from .tools_common import CALLABLE_NODE_OPS, GraphAccFusionsFinder, Names

__all__ = [
    "GraphNetMinimizerBadModuleError",
    "GraphNetMinimizerRunFuncError",
    "GraphNetMinimizerResultMismatchError",
]

_LOGGER = logging.getLogger(__name__)

NodeList = list[Node]
NodeSet = set[Node]
Tensors = tuple[Any, ...]
TensorOrTensors = Any


class GraphNetMinimizerBadModuleError(Exception):
    """Raised when the slice of the graph under test cannot be cut out."""


class GraphNetMinimizerRunFuncError(Exception):
    """Raised when running a slice of the graph fails."""


class GraphNetMinimizerResultMismatchError(Exception):
    """Raised when the two implementations disagree on a slice of the graph."""


@dataclass
class _MinimizerSettingBase:
    """Knobs shared by every traversal strategy.

    ``accumulate_error`` feeds ``run_b`` the outputs of ``run_a`` instead of the
    original inputs, so errors compound along the graph.
    ``traverse_method`` selects how slices are chosen: ``sequential``,
    ``binary``, ``block``, ``skip``, ``defined`` or ``accumulate``.
    ``find_all`` keeps searching after the first culprit is found.
    ``return_intermediate`` makes ``run_nodes`` return every visited value.
    ``all_outputs`` compares every output of a slice instead of one node.
    """

    accumulate_error: bool = False
    traverse_method: str = "sequential"
    find_all: bool = False
    return_intermediate: bool = False
    all_outputs: bool = False

    def __str__(self) -> str:
        text = "Minimizer settings:\n"
        for key, value in vars(self).items():
            text += f"\t{key}: {value}\n"
        return text


class _MinimizerBase:
    """Locate the nodes of ``module`` that make two runs disagree."""

    def __init__(
        self,
        module: GraphModule,
        sample_input: Tensors,
        compare_fn: Callable[[TensorOrTensors, TensorOrTensors, Names], tuple[float, bool]],
        settings: _MinimizerSettingBase,
        module_exporter: Callable[[Tensors, GraphModule, str], None] | None = None,
        exclusion_fn: Callable[[NodeList, int, int], None] | None = None,
    ) -> None:
        if not isinstance(module, GraphModule):
            raise AssertionError(f"Expected GraphModule, got {type(module)}")

        self.module = module
        self.sample_input = sample_input
        self.compare_fn = compare_fn
        self.module_exporter = module_exporter
        self.settings = settings
        self.exclusion_fn = exclusion_fn

        self.a_outputs: dict[str, Any] = {}
        self.b_outputs: dict[str, Any] = {}
        self.results: dict[Any, Any] = {}
        self.reports: list[list[str]] = []
        self.iteration: int = 0

        callable_nodes = {
            node for node in self.module.graph.nodes if node.op in CALLABLE_NODE_OPS
        }
        self.run_shape_prop()
        self.fusions = GraphAccFusionsFinder(self.module, callable_nodes)()

        placeholders = [
            node.name for node in self.module.graph.nodes if node.op == "placeholder"
        ]
        if len(placeholders) != len(self.sample_input):
            raise AssertionError(
                f"Placeholder count ({len(placeholders)}) does not match "
                f"sample_input count ({len(self.sample_input)})"
            )

        for index, name in enumerate(placeholders):
            self.a_outputs[name] = sample_input[index]
            self.b_outputs[name] = sample_input[index]

    def run_shape_prop(self) -> None:
        """Propagate shapes so later runs have concrete values to compare."""

        ShapeProp(self.module).propagate(*self.sample_input)

    def run_a(
        self, mod: GraphModule, inputs: Tensors, report_idx: int = -1
    ) -> TensorOrTensors:
        raise RuntimeError("run_a() is not implemented.")

    def run_b(
        self, mod: GraphModule, inputs: Tensors, report_idx: int = -1
    ) -> TensorOrTensors:
        raise RuntimeError("run_b() is not implemented.")

    def _store_outputs(
        self,
        a_result: TensorOrTensors,
        b_result: TensorOrTensors,
        submodule: GraphModule,
    ) -> None:
        """Remember a slice's results so later slices can reuse them."""

        output_node = next(node for node in submodule.graph.nodes if node.op == "output")
        if isinstance(output_node.args[0], Node):
            self.a_outputs[output_node.args[0].name] = a_result
            self.b_outputs[output_node.args[0].name] = b_result
        else:
            for index, arg in enumerate(output_node.args[0]):
                self.a_outputs[arg.name] = a_result[index]
                self.b_outputs[arg.name] = b_result[index]

    def _get_submod_inputs(
        self, main_module: GraphModule, submod_path: str
    ) -> tuple[Tensors, Tensors]:
        """Return the inputs each implementation should see for one slice."""

        a_input: Tensors = ()
        b_input: Tensors = ()
        submodule = getattr(main_module, submod_path)
        placeholders = [
            node.name for node in submodule.graph.nodes if node.op == "placeholder"
        ]

        if set(placeholders) <= self.a_outputs.keys():
            a_input = tuple(self.a_outputs[name] for name in placeholders)
            b_input = tuple(self.b_outputs[name] for name in placeholders)
        else:
            if self.settings.accumulate_error:
                print(f"Can't find previous stored outputs named {placeholders}!")

            captured: list[Tensors] = []

            def get_inputs(module: Any, inputs: Tensors) -> None:
                captured.append(inputs)

            handle = submodule.register_forward_pre_hook(get_inputs)
            main_module(*self.sample_input)
            handle.remove()
            a_input = captured[0] if captured else ()
            b_input = a_input

        if not self.settings.accumulate_error:
            return a_input, a_input
        return a_input, b_input

    def _tag_nodes(self, selected_nodes: NodeSet) -> None:
        """Group the graph into before, inside and after the selected nodes."""

        for node in self.module.graph.nodes:
            if node.op not in CALLABLE_NODE_OPS:
                continue
            if node in selected_nodes:
                node.tag = "minimize"
            elif any(
                input_node.tag in {"minimize", "main_1"}
                for input_node in node.all_input_nodes
                if input_node.op in CALLABLE_NODE_OPS
            ):
                node.tag = "main_1"
            else:
                node.tag = "main_0"

    def _build_submodule(self, nodes: NodeSet) -> tuple[GraphModule, str]:
        """Cut ``nodes`` out of the module into a module of their own."""

        self._tag_nodes(nodes)
        split_module = split_by_tags(self.module, ["main_0", "minimize", "main_1"])

        submodule_name = ""
        for child_name, _ in split_module.named_children():
            if "minimize" not in child_name:
                continue
            if submodule_name == "":
                submodule_name = child_name
            else:
                raise GraphNetMinimizerBadModuleError(
                    f"Expected only one minimize submodule with nodes {nodes}"
                )

        if submodule_name == "":
            raise GraphNetMinimizerBadModuleError(
                f"Minimize submodule was not found with nodes {nodes}"
            )
        return split_module, submodule_name

    def _run_and_compare(
        self,
        split_module: GraphModule,
        submod_name: str,
        output_names: Names | None,
        report_idx: int = -1,
    ) -> None:
        """Run one slice through both implementations and compare the results."""

        submodule = getattr(split_module, submod_name)
        a_input, b_input = self._get_submod_inputs(split_module, submod_name)

        if len(self.reports) == 0:
            self.reports.append([])
            self.iteration = 1

        report = self.reports[report_idx if report_idx >= 0 else self.iteration - 1]
        report.append("Run and compare ...")

        if output_names and not self.settings.all_outputs:
            output_nodes: NodeList = []
            for node in submodule.graph.nodes:
                if node.op == "output":
                    submodule.graph.erase_node(node)
                if node.name in output_names:
                    output_nodes.append(node)
            submodule.graph.output(
                output_nodes[0] if len(output_nodes) == 1 else tuple(output_nodes)
            )
            submodule.graph.lint()
            submodule.recompile()

        result_key: Any = None
        for node in submodule.graph.nodes:
            if node.op == "output":
                result_key = _map_arg(node.args, lambda value: value.name)

        try:
            a_result = self.run_a(submodule, a_input, report_idx)
            b_result = self.run_b(submodule, b_input, report_idx)
            self._store_outputs(a_result, b_result, submodule)
        except Exception as error:
            report.append(f"Exception raised when running {submod_name}: {error}")
            raise GraphNetMinimizerRunFuncError(
                f"Exception raised when running {submod_name}: {error}"
            ) from error

        names: Names = (
            output_names
            if output_names is not None
            else [str(value) for value in result_key]
        )
        numeric_result, bool_result = self.compare_fn(a_result, b_result, names)

        self.results[result_key] = numeric_result
        report.append(f"Numerical accuracy = {numeric_result}")
        if not bool_result:
            report.append(f"Result mismatch for {result_key}")
            if self.module_exporter:
                export_key = result_key
                if isinstance(export_key, tuple):
                    export_key = export_key[-1]
                if isinstance(export_key, tuple):
                    export_key = str(export_key[0])
                self.module_exporter(a_input, submodule, str(export_key) + "_cpu")
                self.module_exporter(b_input, submodule, str(export_key) + "_acc")
            raise GraphNetMinimizerResultMismatchError(
                f"Result mismatch for {result_key}"
            )

    def _binary_search_impl(
        self, all_nodes: NodeList, start_idx: int, end_idx: int
    ) -> NodeSet:
        """Halve the region until a single disagreeing node is isolated."""

        culprits: NodeSet = set()
        nodes: NodeList = all_nodes[start_idx:end_idx]

        report: list[str] = []
        if self.exclusion_fn is not None:
            self.exclusion_fn(nodes, start_idx, end_idx)
            if len(nodes) == 0:
                report = ["All nodes are excluded by user"]
                self.reports.append(report)
                return culprits

        first_node_name = nodes[0].name
        output_node_name = nodes[-1].name
        self.iteration += 1
        self.reports.append(report)
        report.append(f"Binary search iteration {self.iteration}")
        report.append(
            f"From node index {start_idx}:{first_node_name} to "
            f"{end_idx - 1}:{output_node_name}. "
            f"Size of the interested node list is {len(nodes)}"
        )
        cur_nodes: NodeSet = set(nodes)

        try:
            split_module, submod_name = self._build_submodule(cur_nodes)
            self._run_and_compare(split_module, submod_name, [output_node_name])
        except (GraphNetMinimizerRunFuncError, GraphNetMinimizerResultMismatchError):
            if len(nodes) == 1:
                report.append(
                    "This is the last node in the sub-module. "
                    "Search in the current branch is successful with "
                    f"culprit = {cur_nodes}."
                )
                self.print_report(report)
                return cur_nodes

            report.append(
                "Proceed to split and lower the halves of the current sub-module "
                "individually."
            )
            self.print_report(report)

            mid = len(nodes) // 2
            culprits = self._binary_search_impl(all_nodes, start_idx, start_idx + mid)
            if len(culprits) != 0 and not self.settings.find_all:
                return culprits

            culprits = self._binary_search_impl(all_nodes, start_idx + mid, end_idx)
            if len(culprits) == 0:
                report.append(
                    "Further split and lowering found no errors. "
                    f"Unable to minimize the submodule with list of nodes: {nodes}"
                )
                self.print_report(report)
            return culprits
        else:
            report.append("No discrepancy found.")
            self.print_report(report)
            return set()

    def _binary_traverse(self, nodes: NodeList) -> NodeSet:
        return self._binary_search_impl(nodes, 0, len(nodes))

    def _sequential_traverse(self, nodes: NodeList) -> NodeSet:
        """Check the nodes one at a time, stopping at the first culprit."""

        culprits: NodeSet = set()

        for node in nodes:
            report: list[str] = []
            self.reports.append(report)
            self.iteration += 1
            report.append(f"Sequential traverse iteration {self.iteration}.")
            report.append(f"Visit node: {node.name}")

            _LOGGER.info("Visit node: %s", node.name)
            node_list: NodeList = [node]
            if self.exclusion_fn is not None:
                self.exclusion_fn(node_list, -1, -1)
                if len(node_list) == 0:
                    report.append(f"User exclusion : {node.name}")
                    self.print_report(report)
                    if not self.settings.find_all:
                        return culprits
                    continue

            cur_nodes: NodeSet = {node}
            if node in self.fusions:
                cur_nodes = self.fusions[node]

            try:
                split_module, submod_name = self._build_submodule(cur_nodes)
                self._run_and_compare(split_module, submod_name, [node.name])
                self.print_report(report)
            except GraphNetMinimizerResultMismatchError:
                culprits.add(node)
                report.append(f"Found culprit from numeric error: {node}")
                self.print_report(report)
                if not self.settings.find_all:
                    return culprits
            except GraphNetMinimizerRunFuncError:
                culprits.update(cur_nodes)
                report.append(f"Found culprit from run error: {node}")
                self.print_report(report)
                if not self.settings.find_all:
                    return culprits

        return culprits

    def _block_traverse_impl(
        self, nodes: NodeList, start_idx: int, end_idx: int, find_last_node: bool
    ) -> int | None:
        """Narrow ``[start_idx, end_idx]`` down to one edge of the bad block."""

        report: list[str] = []

        mid = (start_idx + end_idx) // 2
        cur_nodes_list: NodeList = nodes[: mid + 1] if find_last_node else nodes[mid:]

        if self.exclusion_fn:
            self.exclusion_fn(cur_nodes_list, -1, -1)

        cur_nodes = set(cur_nodes_list)

        first_node_name = cur_nodes_list[0].name
        last_node_name = cur_nodes_list[-1].name
        target_node_name = last_node_name if find_last_node else first_node_name

        self.iteration += 1
        self.reports.append(report)
        report.extend(["=" * 30, f"Block search iteration {self.iteration}"])
        report.extend(
            [
                f"Search for {'last' if find_last_node else 'first'} node in culprits",
                f"From node index {start_idx}:{nodes[start_idx].name} to "
                f"{end_idx}:{nodes[end_idx].name}. ",
                f"Subgraph constructed by {first_node_name} to {last_node_name}",
                f"Targeting node: {target_node_name}",
                f"Size of the interested node list is {end_idx - start_idx + 1}",
            ]
        )
        report_idx = len(self.reports) - 1

        try:
            split_module, submod_name = self._build_submodule(cur_nodes)
            self._run_and_compare(
                split_module, submod_name, [last_node_name], report_idx
            )
        except (GraphNetMinimizerResultMismatchError, GraphNetMinimizerRunFuncError):
            report.append(
                f"Culprits found from node {first_node_name} to {last_node_name}."
            )

            if start_idx == mid == end_idx:
                report.extend(
                    [
                        "This is the last node in the sub-module. ",
                        "Search in the current branch is successful with node :",
                        f"{start_idx}, node name: {nodes[start_idx].name}.",
                    ]
                )
                self.print_report(report)
                return start_idx

            report.append(
                "Proceed to split and lower the halves of the current sub-module "
                "individually."
            )
            self.print_report(report)

            if find_last_node:
                return self._block_traverse_impl(nodes, start_idx, mid, find_last_node)
            return self._block_traverse_impl(nodes, mid + 1, end_idx, find_last_node)
        else:
            report.append(
                f"Culprits not found from node start to {mid}:{nodes[mid].name}."
            )

            if start_idx == mid == end_idx:
                if (start_idx == 0 and not find_last_node) or (
                    start_idx == len(nodes) - 1 and find_last_node
                ):
                    report.append(
                        f"At {'last' if find_last_node else 'first'} node, "
                        "no culprits found."
                    )
                    self.print_report(report)
                    return None
                return start_idx + (1 if find_last_node else -1)

            report.append(
                "Proceed to split and lower the halves of the current sub-module "
                "individually."
            )
            self.print_report(report)

            if find_last_node:
                return self._block_traverse_impl(nodes, mid + 1, end_idx, find_last_node)
            return self._block_traverse_impl(nodes, start_idx, mid, find_last_node)

    def _block_traverse(self, nodes: NodeList, find_last_node: bool | None) -> NodeSet:
        """Find the smallest contiguous block that reproduces the mismatch.

        The end of the block is located first, then its start, so the result is
        one contiguous range rather than a scattering of individually bad nodes.
        """

        culprits: NodeSet = set()
        first_node_name = nodes[0].name
        last_node_name = nodes[-1].name
        last_node_report = [f"Block search from {first_node_name} to {last_node_name}"]
        last_node_report.append("*" * 50)
        self.reports.append(last_node_report)

        start_idx = 0
        end_idx = len(nodes) - 1

        final_start_idx: int | None = start_idx
        final_end_idx: int | None = end_idx

        run_both = find_last_node is None

        if run_both or find_last_node:
            last_node_report.append("Start searching for last node in culprit")
            self.print_report(last_node_report)
            final_end_idx = self._block_traverse_impl(nodes, start_idx, end_idx, True)
            if final_end_idx is None:
                last_node_report.append("No culprits found")
                self.print_report(last_node_report)
                return culprits

            last_node_report.extend(
                [
                    "Finish pass 1",
                    f"Find end_idx = {final_end_idx}:{nodes[final_end_idx].name}",
                ]
            )
            self.print_report(last_node_report)

        if run_both or not find_last_node:
            first_node_report = ["Start searching for first node in culprit"]
            self.print_report(first_node_report)
            final_start_idx = self._block_traverse_impl(
                nodes[0 : end_idx + 1], start_idx, final_end_idx or end_idx, False
            )
            if final_start_idx is None:
                last_node_report.append("No culprits found")
                self.print_report(last_node_report)
                return culprits

            first_node_report.append("*" * 50)
            self.reports.append(first_node_report)
            first_node_report.extend(
                [
                    "Finish pass 2",
                    f"Find start_idx = {final_start_idx}:{nodes[final_start_idx].name}",
                ]
            )
            self.print_report(first_node_report)

        range_start, range_end = cast(int, final_start_idx), cast(int, final_end_idx)
        culprits.update(nodes[range_start : range_end + 1])
        result_report = [
            "Finish searching, found minimum block "
            f"({nodes[range_start]},{nodes[range_end]})"
        ]
        self.reports.append(result_report)
        self.print_report(result_report)
        return culprits

    def _defined_traverse(self, nodes: NodeList) -> NodeSet:
        """Treat the given nodes as one slice and report whether it disagrees."""

        culprits: NodeSet = set()
        if self.exclusion_fn is not None:
            self.exclusion_fn(nodes, -1, -1)
        if len(nodes) == 0:
            self.reports.append(["All nodes are excluded by user"])
            return culprits

        first_node_name = nodes[0].name
        output_node_name = nodes[-1].name
        report = [f"Defined graph from {first_node_name} to {output_node_name}"]
        cur_nodes: NodeSet = set(nodes)
        try:
            split_module, submod_name = self._build_submodule(cur_nodes)
            self._run_and_compare(split_module, submod_name, [output_node_name])
            self.print_report(report)
        except (GraphNetMinimizerResultMismatchError, GraphNetMinimizerRunFuncError):
            report.append(f"Found culprit {cur_nodes}")
            self.print_report(report)
            return culprits

        return culprits

    def _accumulate_traverse(self, nodes: NodeList) -> NodeSet:
        """Grow the slice one node at a time until the results diverge."""

        culprits: NodeSet = set()
        nodes_to_run: NodeSet = set()

        if self.settings.find_all:
            print("'Find All' mode is not supported in accumulate traversal.")
            return culprits

        for node in nodes:
            report: list[str] = []
            self.reports.append(report)
            self.iteration += 1
            report.append(f"Accumulate traverse iteration {self.iteration}.")

            nodes_to_run.add(node)

            node_name = node.name
            if node_name is not None and isinstance(node_name, tuple):
                node_name = node_name[0]
            if node_name is None or not isinstance(node_name, str):
                raise AssertionError(f"minimize: node_name: {node_name}")

            report.append(f"Add node: {node_name}")

            try:
                split_module, submod_name = self._build_submodule(nodes_to_run)
                self._run_and_compare(split_module, submod_name, [node_name])
                self.print_report(report)
            except (GraphNetMinimizerResultMismatchError, GraphNetMinimizerRunFuncError):
                culprits.add(node)
                report.append(f"Found culprit {node}")
                self.print_report(report)
                return culprits

        return culprits

    def _skip_traverse_impl(
        self, all_nodes: NodeList, start_idx: int, end_idx: int
    ) -> NodeSet:
        """Check one run of consecutive nodes that avoids the skipped ones."""

        culprits: NodeSet = set()
        nodes: NodeList = all_nodes[start_idx:end_idx]
        cur_nodes: NodeSet = set(nodes)
        if self.exclusion_fn is not None:
            self.exclusion_fn(nodes, start_idx, end_idx)
            cur_nodes = set(nodes)
        else:
            for node in nodes:
                if node in self.fusions:
                    cur_nodes.update(self.fusions[node])

        report: list[str] = []
        self.reports.append(report)
        self.iteration += 1
        report.append(f" Nodes block {self.iteration}.")
        report.append(
            f"From node index {start_idx} to {end_idx - 1}. "
            f"Size of the interested node list is {len(nodes)}"
        )

        try:
            split_module, submod_name = self._build_submodule(cur_nodes)
            self._run_and_compare(split_module, submod_name, [])
        except GraphNetMinimizerResultMismatchError:
            culprits.update(cur_nodes)
            report.append(f"Found culprit from numeric error: {cur_nodes}")
            self.print_report(report)
            return culprits
        except GraphNetMinimizerRunFuncError:
            culprits.update(cur_nodes)
            report.append(f"Found culprit from run error: {cur_nodes}")
            self.print_report(report)
            return culprits
        else:
            report.append("No discrepancy found.")
            self.print_report(report)
            return set()

    def _skip_traverse(self, all_nodes: NodeList, skip_nodes: list[str]) -> NodeSet:
        """Check each run of consecutive nodes that avoids ``skip_nodes``."""

        start_idx = 0
        num_nodes = len(all_nodes)
        idx = 0
        culprits: NodeSet = set()
        while idx < num_nodes:
            node = all_nodes[idx]
            if node.name in skip_nodes:
                if idx > start_idx:
                    culprits = self._skip_traverse_impl(all_nodes, start_idx, idx)
                start_idx = idx + 1
            elif idx == num_nodes - 1 and start_idx <= idx:
                culprits = self._skip_traverse_impl(all_nodes, start_idx, idx + 1)
            idx += 1

        return culprits

    def _collect_nodes(self, start: str | None, end: str | None) -> NodeList:
        """Return the callable nodes from ``start`` through ``end``."""

        nodes: NodeList = []
        add_node = start is None

        for node in self.module.graph.nodes:
            if node.op not in CALLABLE_NODE_OPS:
                continue
            if node.name == start:
                add_node = True
            if add_node:
                nodes.append(node)
            if node.name == end:
                break

        return nodes

    def run_nodes(self, start: str | None = None, end: str | None = None) -> None:
        """Run the model from ``start`` to ``end`` as a single slice."""

        nodes = self._collect_nodes(start, end)
        cur_nodes = set(nodes)

        for node in nodes:
            if node in self.fusions:
                cur_nodes.update(self.fusions[node])

        output_names: list[str] = []
        if self.settings.return_intermediate:
            output_names = [node.name for node in nodes]

        try:
            split_module, submod_name = self._build_submodule(cur_nodes)
            self._run_and_compare(split_module, submod_name, output_names)
        except (
            GraphNetMinimizerRunFuncError,
            GraphNetMinimizerResultMismatchError,
        ) as error:
            print(error)

    def print_report(self, report: list[str]) -> None:
        for index in range(len(report)):
            if index > 0:
                print(" . " + report[index])
            else:
                print(report[index])

    def print_reports(self) -> None:
        for report in self.reports:
            self.print_report(report)

    def minimize(
        self,
        start: str | None = None,
        end: str | None = None,
        skip_nodes: list[str] | None = None,
        find_last_node: bool | None = None,
    ) -> NodeSet:
        """Return the nodes of ``module`` that make the two runs disagree.

        ``start`` and ``end`` bound the region of interest, ``skip_nodes`` names
        nodes to leave out in ``skip`` mode and ``find_last_node`` restricts the
        ``block`` mode to one edge of the bad block.
        """

        print(self.settings)
        print(self.module.graph)

        nodes = self._collect_nodes(start, end)

        if self.settings.traverse_method == "sequential":
            return self._sequential_traverse(nodes)
        if self.settings.traverse_method == "binary":
            return self._binary_traverse(nodes)
        if self.settings.traverse_method == "accumulate":
            return self._accumulate_traverse(nodes)
        if self.settings.traverse_method == "skip":
            if skip_nodes is None:
                raise RuntimeError(
                    "'skip_nodes' can't be None when 'traverse_method' is 'skip'."
                )
            return self._skip_traverse(nodes, skip_nodes)
        if self.settings.traverse_method == "defined":
            return self._defined_traverse(nodes)
        if self.settings.traverse_method == "block":
            return self._block_traverse(nodes, find_last_node)

        raise RuntimeError(f"Unknown traverse method {self.settings.traverse_method}!")
