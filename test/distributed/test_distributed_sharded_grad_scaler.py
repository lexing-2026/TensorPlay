"""Gradient scaling for sharded optimizers.

The scaler tracks unscaling state per optimizer and replicates the scale
tensor across the devices it encounters.
"""

import pytest

import tensorplay as tp
from tensorplay.amp.grad_scaler import OptState
from tensorplay.distributed.fsdp.sharded_grad_scaler import (
    ShardedGradScaler,
    _GeneralMultiDeviceReplicator,
    _is_supported_device,
    _refresh_per_optimizer_state,
)


def scaler(**overrides):
    values = {"device": "cpu"}
    values.update(overrides)
    return ShardedGradScaler(**values)


def linear():
    return tp.nn.Linear(2, 2)


def optimizer(module):
    return tp.optim.SGD(module.parameters(), lr=0.1)


# --- small helpers ---------------------------------------------------------

def test_a_fresh_optimizer_state_is_ready():
    state = _refresh_per_optimizer_state()

    assert state["stage"] is OptState.READY
    assert state["found_inf_per_device"] == {}


def test_tensors_are_supported_devices():
    assert _is_supported_device(tp.zeros(1)) is True
    assert _is_supported_device(3) is False


def test_the_replicator_caches_one_copy_per_device():
    master = tp.tensor([3.0])
    replicator = _GeneralMultiDeviceReplicator(master)

    first = replicator.get("cpu")
    second = replicator.get("cpu")

    assert first is second
    assert first.tolist() == [3.0]
    assert first is not master


# --- scaling outputs -------------------------------------------------------

def test_a_disabled_scaler_returns_its_input():
    value = tp.tensor([1.0])

    assert scaler(enabled=False).scale(value) is value


def test_a_single_tensor_is_scaled_in_its_dtype():
    value = tp.ones((2,), dtype=tp.float32)

    result = scaler(init_scale=4.0).scale(value)

    assert result.tolist() == [4.0, 4.0]
    assert result.dtype == tp.float32


def test_a_list_of_tensors_is_scaled():
    values = [tp.ones(1), tp.full((1,), 2.0)]

    result = scaler(init_scale=2.0).scale(values)

    assert isinstance(result, list)
    assert [item.tolist() for item in result] == [[2.0], [4.0]]


def test_a_tuple_of_tensors_is_scaled():
    result = scaler(init_scale=2.0).scale((tp.ones(1),))

    assert isinstance(result, tuple)
    assert result[0].tolist() == [2.0]


def test_a_nested_sequence_is_scaled_elementwise():
    result = scaler(init_scale=3.0).scale([[tp.ones(1)]])

    assert result[0][0].tolist() == [3.0]


def test_a_scalar_is_rejected():
    with pytest.raises(ValueError, match="tensor or an iterable"):
        scaler().scale(3)


def test_a_non_tensor_element_is_rejected():
    with pytest.raises(ValueError, match="tensor or an iterable"):
        scaler().scale([tp.ones(1), 3])


def test_a_private_scale_pass_supports_nested_sequences():
    result = scaler(init_scale=2.0)._apply_scale([tp.ones(1)])

    assert result[0].tolist() == [2.0]


def test_a_private_scale_pass_rejects_non_tensors():
    with pytest.raises(TypeError, match="must contain tensors"):
        scaler()._apply_scale(3)


# --- unscaling -------------------------------------------------------------

def test_a_disabled_scaler_skips_unscaling():
    module = linear()
    optimized = optimizer(module)
    value = scaler(enabled=False)

    value.unscale_(optimized)

    assert not hasattr(value, "_per_optimizer_states")


def test_unscaling_records_the_state_and_finite_flags():
    module = linear()
    optimized = optimizer(module)
    value = scaler(init_scale=2.0)
    loss = value.scale(module(tp.ones((1, 2))).sum())
    loss.backward()

    value.unscale_(optimized)

    state = value._per_optimizer_states[id(optimized)]
    assert state["stage"] is OptState.UNSCALED
    assert state["found_inf_per_device"]
    assert all(float(item) == 0.0 for item in state["found_inf_per_device"].values())
    assert all(
        tp.allclose(parameter.grad, tp.ones_like(parameter.grad))
        for parameter in module.parameters()
    )


def test_unscaling_twice_is_rejected():
    module = linear()
    optimized = optimizer(module)
    value = scaler()
    value.scale(module(tp.ones((1, 2))).sum()).backward()
    value.unscale_(optimized)

    with pytest.raises(RuntimeError, match="already been called"):
        value.unscale_(optimized)


def test_unscaling_after_a_step_is_rejected():
    module = linear()
    optimized = optimizer(module)
    value = scaler()
    value.scale(module(tp.ones((1, 2))).sum()).backward()
    value.unscale_(optimized)
    value.step(optimized)

    with pytest.raises(RuntimeError, match="after step"):
        value.unscale_(optimized)


def test_fp16_gradients_are_rejected_when_disallowed():
    module = linear().to(tp.float16)
    optimized = optimizer(module)
    value = scaler()
    value.scale(module(tp.ones((1, 2), dtype=tp.float16)).sum()).backward()

    with pytest.raises(ValueError, match="FP16"):
        value._unscale_grads_(
            optimized,
            tp.tensor(1.0),
            tp.tensor(0.0),
            allow_fp16=False,
        )


def test_sparse_gradients_are_not_supported():
    class _Grad:
        device = "cpu"
        dtype = tp.float32
        is_sparse = True

    class _Param:
        grad = _Grad()

    class _Optimizer:
        param_groups = [{"params": [_Param()]}]

    with pytest.raises(NotImplementedError, match="sparse"):
        scaler()._unscale_grads_(_Optimizer(), tp.tensor(1.0), tp.tensor(0.0))


# --- scale updates ---------------------------------------------------------

def test_updating_a_float_sets_the_scale():
    value = scaler()
    value._lazy_init_scale_growth_tracker(tp.device("cpu"))

    value.update(4.0)

    assert float(value._scale) == 4.0


def test_updating_from_a_tensor_copies_the_scale():
    value = scaler()
    value._lazy_init_scale_growth_tracker(tp.device("cpu"))

    value.update(tp.tensor(8.0))

    assert float(value._scale) == 8.0


def test_updating_without_inf_checks_is_rejected():
    value = scaler()
    value._lazy_init_scale_growth_tracker(tp.device("cpu"))

    with pytest.raises(AssertionError, match="No inf checks"):
        value.update()


def test_a_found_inf_backs_the_scale_off():
    value = scaler(init_scale=8.0, backoff_factor=0.5)
    value._lazy_init_scale_growth_tracker(tp.device("cpu"))
    value._growth_tracker.fill_(7)

    value._amp_update_scale_cpu_(tp.tensor(1.0))

    assert float(value._scale) == 4.0
    assert int(value._growth_tracker) == 0


def test_growth_waits_for_the_growth_interval():
    value = scaler(init_scale=8.0, growth_factor=2.0, growth_interval=3)
    value._lazy_init_scale_growth_tracker(tp.device("cpu"))

    value._amp_update_scale_cpu_(tp.tensor(0.0))
    assert float(value._scale) == 8.0
    assert int(value._growth_tracker) == 1

    value._amp_update_scale_cpu_(tp.tensor(0.0))
    value._amp_update_scale_cpu_(tp.tensor(0.0))

    assert float(value._scale) == 16.0
    assert int(value._growth_tracker) == 0


def test_updating_combines_recorded_inf_flags():
    value = scaler(init_scale=8.0, backoff_factor=0.25)
    value._lazy_init_scale_growth_tracker(tp.device("cpu"))
    value._per_optimizer_states[1]["found_inf_per_device"]["cpu"] = tp.tensor(1.0)

    value.update()

    assert float(value._scale) == 2.0


def test_updating_resets_the_per_optimizer_state():
    value = scaler()
    value._lazy_init_scale_growth_tracker(tp.device("cpu"))
    value._per_optimizer_states[1]["found_inf_per_device"]["cpu"] = tp.tensor(0.0)

    value.update()

    assert value._per_optimizer_states == {}
