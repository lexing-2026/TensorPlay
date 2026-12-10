"""Scheduling for a device whose kernels are written as tile programmes.

This sits where the device's other writer sits: the region is fused and grouped
by the same legality rules, a group is handed here to be written, and what comes
back is a launch the wrapper calls like any other.  What differs is the writing.

A group is written here when every body in it is something the tile language
has a form for: a pointwise body over a statically known space, whose reads and
writes are named by the loop variables the region wrote.  Anything else -- a
reduction, a scan, a sort, a body that reads through an index it computed, an
operation with no spelling -- is handed to the other writer instead, which is
what keeps this backend usable while it covers part of the language.  A run
that needs every group written here asks for it with ``TP_TILELANG_STRICT=1``,
and then a group that cannot be is a failed compile naming the group rather
than a quiet fallback.
"""

from __future__ import annotations

import logging
import warnings

import sympy

from ...loops import V
from ...scheduler import SchedulerNode
from ...utils import OrderedSet
from ..common import BackendFeature
from ..simd import SIMDScheduling
from . import driver
from .kernel import TileLangKernel, UnsupportedTileLangKernel, is_dense
from .overrides import supported_ops

__all__ = ["TileLangScheduling"]

log = logging.getLogger(__name__)

#: Operations a body records while it is traced that are gone by the time it is
#: written: the graph's own edges, and checks that belong to the region rather
#: than to any one kernel.  They are counted with the body and say nothing about
#: what writing it will need.
_FOLDS = {"reduction", "store_reduction", "scan"}

_NOT_WRITTEN = frozenset({"output", "placeholder", "check_bounds"})


class TileLangScheduling(SIMDScheduling):
    """The device's work, written as tile programmes where there is a form for it."""

    kernel_type = TileLangKernel
    supports_sub_parent_epilogue = False

    #: What this writer can express.  Buffers written in place are one of them,
    #: because the arguments are handed over the same way, and a walk along an
    #: axis is another: the language has a running combination for it, and the
    #: tile a fold fills is what it walks.  The rest -- sorts, tuple reductions,
    #: templates -- are not written here at all, and saying so keeps the
    #: grouping of those away from this writer.
    backend_features = OrderedSet(
        [BackendFeature.INPLACE_BUFFERS, BackendFeature.SCAN]
    )

    def __init__(self, scheduler=None) -> None:
        super().__init__(scheduler)
        driver.require_tilelang()
        self._fallback = None
        self._device = None

    # -- what belongs to this writer ---------------------------------------

    @property
    def fallback(self):
        """The writer that takes everything this one has no form for."""

        if self._fallback is None:
            from ..triton import TritonScheduling

            self._fallback = TritonScheduling(self.scheduler)
        return self._fallback

    def can_write(self, node) -> bool:
        """Whether a group can be written here, decided before writing it."""

        return self.refusal(node) is None

    def refusal(self, node) -> str | None:
        """Why a group is not written here, or nothing when it is.

        The question is asked of the bodies rather than of the printed result,
        because a body that turns out to have no spelling halfway through
        writing has already made decisions the rest of the compile can see.  The
        answer is a reason rather than a flag so that a run asking for this
        writer strictly is told what about the group it could not take.
        """

        parts = node.get_nodes() if hasattr(node, "get_nodes") else [node]
        if not parts:
            return "the group is empty"
        for part in parts:
            if not isinstance(part, SchedulerNode):
                return f"{type(part).__name__} is not a body this writer knows"
            if part.is_reduction():
                refusal = self._fold_refusal(part)
                if refusal is not None:
                    return refusal
            if part.is_template():
                return "a template is a device library call, not a tile programme"
            body = getattr(part, "_body", None)
            if body is None:
                return "the body is not available before it is walked"
            counts = getattr(body, "op_counts", None)
            if not counts:
                # A body with nothing counted is one whose operations are not
                # known before it is walked, and walking it to find out would
                # be the writing this is trying not to start.
                return "the body's operations are not known before it is walked"
            # A fold is not a spelling of an element: it is a shape the kernel
            # is written in, so the two operations that describe it are taken
            # here rather than looked up among the spellings.
            taking = set(counts) - _FOLDS if part.is_reduction() else set(counts)
            unsupported = taking - supported_ops - _NOT_WRITTEN
            if unsupported:
                return f"{', '.join(sorted(unsupported))} has no form in the tile language"
            if getattr(body, "indirect_vars", None):
                return "a read through a computed index is not written by this writer"
            if not self._is_static(self._numel_of(part)):
                return "the tile language needs a statically known number of elements"
            refusal = self._layout_refusal(part)
            if refusal is not None:
                return refusal
        return None

    @staticmethod
    def _fold_refusal(part) -> str | None:
        """Why a fold is not written here, or nothing when it is.

        A fold is written as a tile of outputs by the folded axis that is filled,
        folded and then written out, so what has to hold is that there is one
        folded extent, that it is known before the kernel is written, and that
        the body is a fold and its write rather than a fold plus something that
        only exists inside the tile.
        """

        _, (_numel, rnumel) = part.group
        folded = V.graph.sizevars.simplify(rnumel)
        if not TileLangScheduling._is_static(folded):
            return f"the folded axis is not known before the kernel is written ({folded})"
        body = getattr(part, "_body", None)
        counts = getattr(body, "op_counts", None) or {}
        if counts.get("scan", 0):
            # A walk answers every point of the axis it walks, so the tile has
            # to survive it and only one of them is written here.
            if counts.get("scan", 0) != 1 or counts.get("store_reduction", 0):
                return "the body walks the axis more than once"
            return None
        if counts.get("store_reduction", 0) != 1 or counts.get("reduction", 0) != 1:
            return "the body folds more than one axis at once"
        if not TileLangScheduling._is_static(
            V.graph.sizevars.simplify(_numel)
        ):
            return "the outputs of a fold are not known before the kernel is written"
        try:
            ranges = part.get_ranges()
        except Exception:  # noqa: BLE001 - a body without ranges is not written
            return "the folded body has no ranges"
        if len(ranges) != 2 or len(ranges[1]) != 1:
            return "the tile language writes a fold over one folded extent"
        return None

    @staticmethod
    def _is_static(size) -> bool:
        return isinstance(size, (int, sympy.Integer))

    @staticmethod
    def _layout_refusal(part) -> str | None:
        """Why a buffer the body touches cannot be handed over, if it cannot."""

        try:
            access = part.read_writes
        except Exception:  # noqa: BLE001 - a body whose access is unknown is not written
            return "the body's reads and writes are not known"
        for dep in [*access.reads, *access.writes]:
            try:
                buffer = V.graph.get_buffer(dep.name)
            except Exception:  # noqa: BLE001 - a name with no buffer is not written
                return f"{dep.name} is not a buffer"
            if not is_dense(buffer.get_layout()):
                return f"{dep.name} is not packed the way its shape says"
        return None

    @staticmethod
    def _numel_of(node):
        """The number of points one group covers, taken the way every writer takes it."""

        _, (numel, _rnumel) = node.group
        return V.graph.sizevars.simplify(numel)

    # -- writing ------------------------------------------------------------

    def codegen_node(self, node) -> None:
        """Write one group, here or by the other writer."""

        refusal = self.refusal(node)
        if refusal is None:
            try:
                self._codegen_tilelang(node)
                return
            except (UnsupportedTileLangKernel, NotImplementedError) as exc:
                refusal = f"{type(exc).__name__}: {exc}"
        if driver.strict():
            raise RuntimeError(
                "strict TileLang compilation: a group this backend cannot write "
                f"was reached ({refusal})"
            )
        if refusal is not None and self.can_write(node):
            # A group that looked writable and was not is worth saying out loud:
            # the check before writing is what the boundary is built on, and a
            # body that slips past it is a case the check does not cover.
            warnings.warn(
                "Stax TileLang backend could not write this group; handing it to "
                f"the Triton writer ({refusal})",
                stacklevel=2,
            )
        log.debug("TileLang declines a group: %s", refusal)
        self.fallback.codegen_node(node)

    def _codegen_tilelang(self, node) -> None:
        """Write one group as one launch."""

        device = V.graph.get_current_device_or_throw()
        folded = None
        parts = node.get_nodes()
        if any(part.is_reduction() for part in parts):
            _, (_numel, rnumel) = node.group
            folded = V.graph.sizevars.simplify(rnumel)
        kernel = TileLangKernel(self._numel_of(node), device, rnumel=folded)
        with kernel:
            for part in node.get_nodes():
                part.decide_inplace_update()
                index_vars = kernel.split_and_set_ranges(part.get_ranges())
                part.codegen(index_vars)
        source = kernel.codegen_kernel()
        name = self.define_kernel(source, node.get_nodes(), kernel)
        kernel.kernel_name = name
        with V.set_kernel_handler(kernel):
            for part in node.get_nodes():
                part.mark_run()
        V.graph.removed_buffers |= kernel.removed_buffers
        V.graph.inplaced_to_remove |= kernel.inplaced_to_remove
        kernel.call_kernel(name)

    def define_kernel(self, src_code, node_schedule, kernel) -> str:
        """The name a kernel written from this source is known by.

        The same source is the same kernel, so a kernel already written under a
        name keeps it; the source is what names it, because the source is what
        the artefact is made of.
        """

        wrapper = V.graph.wrapper_code
        existing = wrapper.src_to_kernel.get(src_code)
        if existing is not None:
            return existing
        name = f"tilelang_{wrapper.next_kernel_suffix()}"
        wrapper.src_to_kernel[src_code] = name
        body = (
            f"async_compile.tilelang({name!r}, '''\n{src_code}''', "
            f"device_str={V.graph.get_current_device_or_throw().type!r})"
        )
        if driver.debug():
            import sys

            print(f"\n# --- {name} ---\n{src_code}", file=sys.stderr)
        wrapper.define_kernel(name, body, None)
        log.debug("Generated TileLang kernel %s", name)
        return name

    # -- what the scheduler asks a device's writer ------------------------

    def choose_node_backend(self, node):
        """Which writer a group will be written by, asked before it is written."""

        return self if self.can_write(node) else self.fallback

    def can_fuse_vertical(self, node1, node2) -> bool:
        return self.fallback.can_fuse_vertical(node1, node2)

    def can_fuse_horizontal(self, node1, node2) -> bool:
        return self.fallback.can_fuse_horizontal(node1, node2)

    def can_fuse_reduction_epilogue(self, node1, node2) -> bool:
        return False

    def codegen_template(self, template_node, epilogue_nodes, prologue_nodes) -> None:
        """A template is a device library call, and its form is not written here."""

        return self.fallback.codegen_template(
            template_node, epilogue_nodes, prologue_nodes
        )

    def codegen_mix_order_reduction(self, node) -> None:
        return self.fallback.codegen_mix_order_reduction(node)

    def codegen_staged_reduction(self, node) -> None:
        return self.fallback.codegen_staged_reduction(node)

    def codegen_sync(self) -> None:
        return self.fallback.codegen_sync()

    def flush(self) -> None:
        return self.fallback.flush()

    def codegen_combo_kernel(self, *args, **kwargs) -> None:
        return self.fallback.codegen_combo_kernel(*args, **kwargs)

    def benchmark_fused_nodes(self, nodes):
        return self.fallback.benchmark_fused_nodes(nodes)

    def benchmark_codegened_module(self, module):
        return self.fallback.benchmark_codegened_module(module)
