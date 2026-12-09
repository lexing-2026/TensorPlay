"""Configuration records for fully sharded execution.

Every record is a plain dataclass or enumeration, so the checks compare the
defaults, value equality and inheritance relationships directly.
"""

import dataclasses

import pytest

import tensorplay as tp
from tensorplay.distributed.fsdp import api


# --- enumerations ----------------------------------------------------------

def test_sharding_strategies_are_distinct():
    values = list(api.ShardingStrategy)

    assert [member.name for member in values] == [
        "FULL_SHARD",
        "SHARD_GRAD_OP",
        "NO_SHARD",
        "HYBRID_SHARD",
        "_HYBRID_SHARD_ZERO2",
    ]
    assert len({member.value for member in values}) == len(values)


def test_backward_prefetch_orders_are_distinct():
    assert [member.name for member in api.BackwardPrefetch] == [
        "BACKWARD_PRE",
        "BACKWARD_POST",
    ]


def test_state_dict_types_are_distinct():
    assert [member.name for member in api.StateDictType] == [
        "FULL_STATE_DICT",
        "LOCAL_STATE_DICT",
        "SHARDED_STATE_DICT",
    ]


# --- mixed precision and offloading ---------------------------------------

def test_mixed_precision_defaults_keep_full_precision():
    policy = api.MixedPrecision()

    assert policy.param_dtype is None
    assert policy.reduce_dtype is None
    assert policy.buffer_dtype is None
    assert policy.keep_low_precision_grads is False
    assert policy.cast_forward_inputs is False
    assert policy.cast_root_forward_inputs is True


def test_normalisation_layers_are_ignored_by_default():
    policy = api.MixedPrecision()

    assert tp.nn.modules.batchnorm._BatchNorm in policy._module_classes_to_ignore


def test_mixed_precision_records_every_requested_dtype():
    policy = api.MixedPrecision(
        param_dtype=tp.bfloat16,
        reduce_dtype=tp.float32,
        buffer_dtype=tp.float16,
        keep_low_precision_grads=True,
        cast_forward_inputs=True,
        cast_root_forward_inputs=False,
    )

    assert policy.param_dtype is tp.bfloat16
    assert policy.reduce_dtype is tp.float32
    assert policy.buffer_dtype is tp.float16
    assert policy.keep_low_precision_grads is True
    assert policy.cast_forward_inputs is True
    assert policy.cast_root_forward_inputs is False


def test_mixed_precision_compares_by_value():
    assert api.MixedPrecision(param_dtype=tp.float16) == api.MixedPrecision(
        param_dtype=tp.float16
    )
    assert api.MixedPrecision() != api.MixedPrecision(keep_low_precision_grads=True)


def test_cpu_offloading_is_disabled_by_default():
    assert api.CPUOffload().offload_params is False
    assert api.CPUOffload(offload_params=True).offload_params is True


def test_cpu_offloading_records_compare_by_value():
    assert api.CPUOffload() == api.CPUOffload()
    assert api.CPUOffload() != api.CPUOffload(True)


# --- state-dict configuration ---------------------------------------------

def test_base_state_dict_configuration_keeps_values_on_device():
    config = api.StateDictConfig()

    assert config.offload_to_cpu is False


def test_full_configuration_adds_a_rank_zero_option():
    config = api.FullStateDictConfig()

    assert config.offload_to_cpu is False
    assert config.rank0_only is False
    assert isinstance(config, api.StateDictConfig)


def test_full_configuration_can_offload_and_restrict():
    config = api.FullStateDictConfig(offload_to_cpu=True, rank0_only=True)

    assert config.offload_to_cpu is True
    assert config.rank0_only is True


def test_local_configuration_only_inherits_the_offload_flag():
    config = api.LocalStateDictConfig(offload_to_cpu=True)

    assert config.offload_to_cpu is True
    assert [field.name for field in dataclasses.fields(config)] == ["offload_to_cpu"]


def test_sharded_configuration_adds_a_distributed_tensor_flag():
    config = api.ShardedStateDictConfig()

    assert config.offload_to_cpu is False
    assert config._use_dtensor is False
    assert api.ShardedStateDictConfig(_use_dtensor=True)._use_dtensor is True


def test_optimizer_state_configuration_offloads_by_default():
    assert api.OptimStateDictConfig().offload_to_cpu is True


def test_full_optimizer_configuration_adds_rank_zero_only():
    config = api.FullOptimStateDictConfig()

    assert config.offload_to_cpu is True
    assert config.rank0_only is False
    assert isinstance(config, api.OptimStateDictConfig)


def test_local_optimizer_configuration_keeps_state_on_device():
    assert api.LocalOptimStateDictConfig().offload_to_cpu is False


def test_sharded_optimizer_configuration_adds_a_distributed_tensor_flag():
    config = api.ShardedOptimStateDictConfig()

    assert config.offload_to_cpu is True
    assert config._use_dtensor is False
    assert api.ShardedOptimStateDictConfig(_use_dtensor=True)._use_dtensor is True


# --- combined settings ----------------------------------------------------

def test_settings_record_both_configuration_objects():
    settings = api.StateDictSettings(
        state_dict_type=api.StateDictType.FULL_STATE_DICT,
        state_dict_config=api.FullStateDictConfig(rank0_only=True),
        optim_state_dict_config=api.FullOptimStateDictConfig(),
    )

    assert settings.state_dict_type is api.StateDictType.FULL_STATE_DICT
    assert settings.state_dict_config.rank0_only is True
    assert settings.optim_state_dict_config.offload_to_cpu is True


def test_settings_compare_by_value():
    first = api.StateDictSettings(
        api.StateDictType.LOCAL_STATE_DICT,
        api.LocalStateDictConfig(),
        api.LocalOptimStateDictConfig(),
    )
    second = api.StateDictSettings(
        api.StateDictType.LOCAL_STATE_DICT,
        api.LocalStateDictConfig(),
        api.LocalOptimStateDictConfig(),
    )

    assert first == second


def test_settings_require_every_field():
    with pytest.raises(TypeError):
        api.StateDictSettings(api.StateDictType.FULL_STATE_DICT)
