"""Optimizer-in-backward communication hooks."""

import pytest

import tensorplay as tp
from tensorplay.distributed.algorithms.ddp_comm_hooks import optimizer_overlap_hooks as hooks


class FunctionalOptimizer:
    def __init__(self):
        self.steps = []

    def step_param(self, param, grad):
        self.steps.append((param, grad))


class InBackwardOptimizer:
    def __init__(self):
        self.steps = []

    def step_param(self, param, grad):
        self.steps.append((param, grad))


class Bucket:
    def __init__(self, parameters):
        self._parameters = parameters

    def parameters(self):
        return self._parameters


# --- hook state ------------------------------------------------------------

def test_state_requires_the_step_param_method():
    with pytest.raises(ValueError, match="must implement method step_param"):
        hooks._OptimizerHookState(object())


def test_state_accepts_a_functional_optimizer():
    optimizer = FunctionalOptimizer()
    state = hooks._OptimizerHookState(optimizer)

    assert state.functional_optimizer is optimizer
    assert not hasattr(state, "params_to_optimize")


def test_state_keeps_the_requested_parameters_as_a_set():
    first, second = tp.zeros(1), tp.zeros(1)

    state = hooks._OptimizerHookState(
        FunctionalOptimizer(), params=[first, second, first]
    )

    assert state.params_to_optimize == {first, second}


def test_state_only_has_the_documented_slots():
    state = hooks._OptimizerHookState(FunctionalOptimizer())

    assert hooks._OptimizerHookState.__slots__ == [
        "functional_optimizer",
        "params_to_optimize",
    ]
    assert not hasattr(state, "__dict__")


def test_the_in_backward_state_starts_unflagged():
    assert hooks._OptimInBackwardHookState().wait_for_optim_stream_enqueued is False


# --- hook execution --------------------------------------------------------

def test_the_hook_runs_in_backward_optimizers_for_their_parameters():
    first, second = tp.zeros(1), tp.zeros(1)
    first._in_backward_optimizers = [InBackwardOptimizer()]
    bucket = Bucket([first, second])
    functional = FunctionalOptimizer()
    state = hooks._OptimizerHookState(functional)

    hooks._run_optim_in_backward_hook(
        state,
        bucket,
        optim_in_bwd_state=hooks._OptimInBackwardHookState(),
        gradient_is_bucket_view=False,
    )

    assert first._in_backward_optimizers[0].steps == [(first, None)]
    # Only the parameters without an in-backward optimizer are handed to the
    # functional optimizer, and only the first one is used.
    assert functional.steps == [(second, None)]


def test_parameters_with_in_backward_optimizers_are_not_reoptimized():
    first = tp.zeros(1)
    first._in_backward_optimizers = [InBackwardOptimizer()]
    functional = FunctionalOptimizer()

    hooks._run_optim_in_backward_hook(
        hooks._OptimizerHookState(functional),
        Bucket([first]),
        optim_in_bwd_state=hooks._OptimInBackwardHookState(),
        gradient_is_bucket_view=False,
    )

    assert functional.steps == []


def test_an_empty_bucket_runs_nothing():
    functional = FunctionalOptimizer()

    hooks._run_optim_in_backward_hook(
        hooks._OptimizerHookState(functional),
        Bucket([]),
        optim_in_bwd_state=hooks._OptimInBackwardHookState(),
        gradient_is_bucket_view=False,
    )

    assert functional.steps == []


def test_the_factory_hook_delegates_to_the_runner(monkeypatch):
    captured = {}

    def fake_runner(state, bucket, optim_in_bwd_state, gradient_is_bucket_view):
        captured.update(
            state=state,
            bucket=bucket,
            optim_in_bwd_state=optim_in_bwd_state,
            gradient_is_bucket_view=gradient_is_bucket_view,
        )
        return "result"

    monkeypatch.setattr(hooks, "_run_optim_in_backward_hook", fake_runner)
    functional = FunctionalOptimizer()
    state = hooks._OptimizerHookState(functional)
    bucket = Bucket([])

    hook = hooks._apply_optim_in_backward_hook(gradient_is_bucket_view=True)
    result = hook(state, bucket)

    assert result == "result"
    assert captured["bucket"] is bucket
    assert captured["gradient_is_bucket_view"] is True
    assert captured["optim_in_bwd_state"].wait_for_optim_stream_enqueued is False


def test_the_factory_keeps_one_state_per_hook(monkeypatch):
    seen = []
    monkeypatch.setattr(
        hooks,
        "_run_optim_in_backward_hook",
        lambda state, bucket, optim_in_bwd_state, gradient_is_bucket_view: seen.append(
            optim_in_bwd_state
        ),
    )
    state = hooks._OptimizerHookState(FunctionalOptimizer())

    first = hooks._apply_optim_in_backward_hook(False)
    second = hooks._apply_optim_in_backward_hook(False)
    first(state, Bucket([]))
    first(state, Bucket([]))
    second(state, Bucket([]))

    assert seen[0] is seen[1]
    assert seen[2] is not seen[0]
