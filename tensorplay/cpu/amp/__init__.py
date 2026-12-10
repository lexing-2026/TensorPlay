# mypy: allow-untyped-defs
"""Host mixed-precision helpers.

The entry points here are thin, deprecated shims over the device-generic ones;
they exist so that code written against a CPU-specific spelling keeps working.
"""

from .autocast_mode import autocast
from .grad_scaler import GradScaler

__all__ = ["autocast", "GradScaler"]
