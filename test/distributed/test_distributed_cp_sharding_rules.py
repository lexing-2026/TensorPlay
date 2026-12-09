"""Context-parallel sharding rules and custom all-gather ops."""

import pytest

import tensorplay as tp
from tensorplay.distributed.tensor._api import DTensor
from tensorplay.distributed.tensor._dtensor_spec import TensorMeta
from tensorplay.distributed.tensor._ops.single_dim_strategy import (
    _ShardingPlaceholder,
)
from tensorplay.distributed.tensor.experimental._context_parallel import (
    _cp_custom_ops,
    _sharding_rules,
)
from tensorplay.distributed.tensor.placement_types import Replicate, Shard


def meta(shape=(2, 3)):
    return TensorMeta(shape, tuple(range(len(shape), 0, -1)), tp.float32)


def is_cp(value):
    return isinstance(value, _ShardingPlaceholder) and value.dim == 2


# --- strategy shapes -------------------------------------------------------

def test_the_context_parallel_placeholder_targets_the_sequence_dimension():
    assert is_cp(_sharding_rules._cp_sharding())


def test_flash_attention_replicates_the_debug_mask_by_default():
    strategy = _sharding_rules._scaled_dot_product_flash_attention_cp_single_dim_strategy(
        None, (meta(),) * 5, {}
    )[0]

    assert len(strategy) == 12
    assert is_cp(strategy[0]) and is_cp(strategy[1])
    assert strategy[2:6] == [None] * 4
    assert strategy[6] is not None
    assert strategy[7] is None
    assert strategy[8] == Replicate()
    assert all(is_cp(item) for item in strategy[9:])


def test_flash_attention_shards_the_debug_mask_when_requested():
    strategy = _sharding_rules._scaled_dot_product_flash_attention_cp_single_dim_strategy(
        None, (meta(),) * 5 + (True,), {}
    )[0]

    assert is_cp(strategy[8])


def test_flash_attention_backward_shards_the_tensor_inputs():
    args = (meta(),) * 7

    strategy = _sharding_rules._scaled_dot_product_flash_attention_backward_cp_single_dim_strategy(
        None, args, {}
    )[0]

    assert len(strategy) == 10
    assert all(is_cp(item) for item in strategy[:9])
    assert strategy[9] == Replicate()


def test_efficient_attention_appends_the_bias_placement():
    without_bias = _sharding_rules._scaled_dot_product_efficient_attention_cp_single_dim_strategy(
        None, (meta(), meta(), meta(), None, meta()), {}
    )[0]
    with_bias = _sharding_rules._scaled_dot_product_efficient_attention_cp_single_dim_strategy(
        None, (meta(), meta(), meta(), meta(), meta()), {}
    )[0]

    assert len(without_bias) == 7
    assert is_cp(without_bias[0]) and is_cp(without_bias[1])
    assert without_bias[2:4] == [None, None]
    assert all(is_cp(item) for item in without_bias[4:])
    assert len(with_bias) == 8
    assert with_bias[-1] == Replicate()


def test_efficient_attention_backward_adds_bias_placeholders():
    without_bias = _sharding_rules._scaled_dot_product_efficient_attention_backward_cp_single_dim_strategy(
        None, (meta(),) * 4 + (None,) + (meta(),) * 5, {}
    )[0]
    with_bias = _sharding_rules._scaled_dot_product_efficient_attention_backward_cp_single_dim_strategy(
        None, (meta(),) * 5 + (meta(),) * 5, {}
    )[0]

    assert without_bias[-2:] == [Replicate(), Replicate()]
    assert not any(isinstance(item, _ShardingPlaceholder) and item.dim == 1 for item in without_bias)
    assert any(isinstance(item, _ShardingPlaceholder) and item.dim == 1 for item in with_bias)


def test_cudnn_attention_uses_the_computed_log_sumexp():
    plain = _sharding_rules._scaled_dot_product_cudnn_attention_cp_single_dim_strategy(
        None, (meta(), meta(), meta(), None, False, None, None, False), {}
    )[0]
    detailed = _sharding_rules._scaled_dot_product_cudnn_attention_cp_single_dim_strategy(
        None, (meta(), meta(), meta(), meta(), True, None, None, True), {}
    )[0]

    assert plain[1] == Replicate()
    assert plain[8] is None
    assert len(plain) == 12
    assert is_cp(detailed[1])
    assert is_cp(detailed[8])
    assert detailed[-1] == Replicate()


def test_cudnn_attention_backward_needs_fifteen_arguments():
    with pytest.raises(AssertionError, match="at least 15"):
        _sharding_rules._scaled_dot_product_cudnn_attention_backward_cp_single_dim_strategy(
            None, (meta(),) * 14, {}
        )


def test_cudnn_attention_backward_needs_tensor_metadata_first():
    args = (meta(),) * 6 + (None,) * 9

    with pytest.raises(AssertionError, match="Expected TensorMeta"):
        _sharding_rules._scaled_dot_product_cudnn_attention_backward_cp_single_dim_strategy(
            None, args, {}
        )


def test_cudnn_attention_backward_checks_optional_arguments():
    args = (meta(),) * 6 + (meta(), meta(), None, None, None) + (None,) * 4

    with pytest.raises(AssertionError, match="Expected TensorMeta or Tensor"):
        _sharding_rules._scaled_dot_product_cudnn_attention_backward_cp_single_dim_strategy(
            None, args[:8] + (5,) + args[9:], {}
        )


def test_cudnn_attention_backward_builds_the_sequence_placements():
    args = (
        (meta(),) * 6
        + (meta(), meta(), None)
        + (meta(), meta())
        + (None,) * 4
    )

    strategy = _sharding_rules._scaled_dot_product_cudnn_attention_backward_cp_single_dim_strategy(
        None, args, {}
    )[0]

    assert len(strategy) == 13
    assert all(is_cp(item) for item in strategy[:9])
    assert strategy[9:11] == [Replicate(), Replicate()]
    assert strategy[11:] == [None, None]


def test_cudnn_attention_backward_shards_a_tensor_bias():
    args = (meta(),) * 6 + (meta(), meta(), meta(), None, None) + (None,) * 4

    strategy = _sharding_rules._scaled_dot_product_cudnn_attention_backward_cp_single_dim_strategy(
        None, args, {}
    )[0]

    assert len(strategy) == 12
    assert is_cp(strategy[11])


# --- registration lifecycle ------------------------------------------------

def test_rules_are_registered_and_removed():
    propagator = DTensor._op_dispatcher.sharding_propagator
    operations = [
        tp.functional._scaled_dot_product_flash_attention,
        tp.functional._scaled_dot_product_flash_attention_backward,
        tp.functional._scaled_dot_product_efficient_attention,
        tp.functional._scaled_dot_product_efficient_attention_backward,
        tp.functional._scaled_dot_product_cudnn_attention,
        tp.functional._scaled_dot_product_cudnn_attention_backward,
    ]
    try:
        _sharding_rules.register_cp_sharding_rules()

        assert all(
            operation in propagator.op_single_dim_strategy_funcs
            for operation in operations
        )
        assert propagator.op_to_schema_info_for_single_dim_strategy[
            operations[0]
        ].static_argnum == 5

        _sharding_rules.register_cp_sharding_rules()
        assert len(_sharding_rules._cp_strategy_contexts) == 6
    finally:
        _sharding_rules.unregister_cp_sharding_rules()

    assert _sharding_rules._cp_strategy_contexts == {}
    assert _sharding_rules._original_strategies == {}
    assert not any(
        operation in propagator.op_single_dim_strategy_funcs
        for operation in operations
    )


def test_unregistering_without_registration_is_a_no_op():
    _sharding_rules.unregister_cp_sharding_rules()

    assert _sharding_rules._cp_strategy_contexts == {}


# --- custom all-gather ops -------------------------------------------------

def test_the_allgather_fake_doubles_the_sequence_dimension(monkeypatch):
    monkeypatch.setattr(_cp_custom_ops, "_group_size", lambda pg: 2)
    k = tp.zeros((2, 4))
    v = tp.zeros((3, 4))

    full_k, full_v = _cp_custom_ops._omni_cp_allgather_fake(k, v, 0, "g")

    assert tuple(full_k.shape) == (4, 4)
    assert tuple(full_v.shape) == (6, 4)
    assert full_k.dtype == k.dtype


def test_the_allgather_backward_fake_splits_the_sequence_dimension(monkeypatch):
    monkeypatch.setattr(_cp_custom_ops, "_group_size", lambda pg: 2)
    grad_k = tp.zeros((4, 4))
    grad_v = tp.zeros((6, 4))

    part_k, part_v = _cp_custom_ops._omni_cp_allgather_backward_fake(
        grad_k, grad_v, 0, "g"
    )

    assert tuple(part_k.shape) == (2, 4)
    assert tuple(part_v.shape) == (3, 4)


def test_the_allgather_backward_autograd_forwards_context(monkeypatch):
    seen = {}

    def backward(grad_k, grad_v, seq_dim, pg_name):
        seen.update(seq_dim=seq_dim, pg_name=pg_name)
        return grad_k, grad_v

    monkeypatch.setattr(_cp_custom_ops, "omni_cp_allgather_backward", backward)
    ctx = type(
        "_Ctx", (), {"seq_dim": 1, "pg_name": "group"}
    )()

    grads = _cp_custom_ops._omni_cp_allgather_backward_autograd(
        ctx, "grad-k", "grad-v"
    )

    assert grads == ("grad-k", "grad-v", None, None)
    assert seen == {"seq_dim": 1, "pg_name": "group"}


def test_the_allgather_setup_context_reads_the_last_inputs():
    ctx = type("_Ctx", (), {})()

    _cp_custom_ops._omni_cp_allgather_setup_context(
        ctx, ("k", "v", 2, "group"), "output"
    )

    assert ctx.seq_dim == 2
    assert ctx.pg_name == "group"
