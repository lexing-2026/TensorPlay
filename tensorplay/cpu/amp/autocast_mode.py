# mypy: allow-untyped-defs
import sys
from typing import Any

from typing_extensions import deprecated

import tensorplay
from tensorplay.amp.autocast_mode import autocast as _DeviceAgnosticAutocast


__all__ = ["autocast"]


@deprecated(
    "`tensorplay.cpu.amp.autocast(args...)` is deprecated. "
    "Please use `tensorplay.amp.autocast('cpu', args...)` instead.",
    category=FutureWarning,
)
class autocast(_DeviceAgnosticAutocast):
    r"""Host-side mixed-precision context manager.

    ``tensorplay.cpu.amp.autocast(args...)`` is deprecated. Please use
    ``tensorplay.amp.autocast("cpu", args...)`` instead.
    """

    # Below 3.13, the descriptor that emits the deprecation warning hides the
    # class signature from inspect; spelling __new__ out keeps it visible.
    if sys.version_info < (3, 13):

        def __new__(
            cls,
            enabled: bool = True,
            dtype: Any = tensorplay.bfloat16,
            cache_enabled: bool = True,
        ):
            return super().__new__(cls)

        def __init_subclass__(cls):
            pass

    def __init__(
        self,
        enabled: bool = True,
        dtype: Any = tensorplay.bfloat16,
        cache_enabled: bool = True,
    ):
        super().__init__(
            "cpu", enabled=enabled, dtype=dtype, cache_enabled=cache_enabled
        )
