from typing_extensions import deprecated

import tensorplay


__all__ = ["GradScaler"]


class GradScaler(tensorplay.amp.GradScaler):
    r"""Host-side gradient scaler.

    ``tensorplay.cpu.amp.GradScaler(args...)`` is deprecated. Please use
    ``tensorplay.amp.GradScaler("cpu", args...)`` instead.
    """

    @deprecated(
        "`tensorplay.cpu.amp.GradScaler(args...)` is deprecated. "
        "Please use `tensorplay.amp.GradScaler('cpu', args...)` instead.",
        category=FutureWarning,
    )
    def __init__(
        self,
        init_scale: float = 2.0**16,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
        enabled: bool = True,
    ) -> None:
        super().__init__(
            "cpu",
            init_scale=init_scale,
            growth_factor=growth_factor,
            backoff_factor=backoff_factor,
            growth_interval=growth_interval,
            enabled=enabled,
        )
