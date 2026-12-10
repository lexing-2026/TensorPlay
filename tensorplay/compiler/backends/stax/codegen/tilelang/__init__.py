"""The TileLang writer for this compiler's device kernels.

The language this writes is a tile language: a kernel names a block of work and
the body over that block, and the language decides how the block becomes the
accelerator's threads.  That is a different shape from a flat pointer kernel,
which is why this is a writer of its own rather than a switch inside the
existing one.

What lives here:

``driver``
    What the machine allows: whether the language is installed, which target a
    device maps to, how a region's flat space is cut into blocks.

``overrides``
    The spelling of each element-wise operation, and therefore the boundary of
    what can be written: an operation with no spelling here is a body this
    backend does not write.

``kernel``
    One launch: the flat point of the space, the coordinates a body's loop
    variables decompose into it, the reads and writes at that point, and the
    programme they add up to.

``scheduling``
    Where the region's groups are handed over, and where a group this writer has
    no form for is handed on to the flat pointer writer instead.
"""

from __future__ import annotations

from .driver import has_tilelang, target_for_device
from .kernel import TileLangKernel, UnsupportedTileLangKernel
from .scheduling import TileLangScheduling

__all__ = [
    "TileLangKernel",
    "TileLangScheduling",
    "UnsupportedTileLangKernel",
    "has_tilelang",
    "target_for_device",
]
