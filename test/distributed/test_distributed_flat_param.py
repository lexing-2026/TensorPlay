"""Flat parameter storage, shard metadata and the flattening handle."""

import pytest

import tensorplay as tp
from tensorplay.distributed.fsdp import _flat_param as flat
from tensorplay.distributed.fsdp._flat_param import (
    FlatParameter,
    FlatParamHandle,
    FlatParamShardMetadata,
    HandleShardingStrategy,
    ParamInfo,
    SharedParamInfo,
    _ShardParamInfo,
)


def make_linear():
    module = tp.nn.Linear(3, 2)
    return module, list(module.parameters())


# --- value objects ---------------------------------------------------------

def test_param_info_exposes_the_parameter_name():
    param = tp.zeros(1)
    info = ParamInfo(name="weight", module=None, module_name="layer")

    assert info.param_name == "weight"
    assert info.module_name == "layer"
    assert param is not None


def test_shared_param_info_alias_uses_the_parameter_name():
    info = SharedParamInfo(param_name="weight", prim_param_name="weight")

    assert info.name == "weight"
    assert info.prim_param_name == "weight"


def test_a_shard_metadata_describes_its_offsets():
    metadata = FlatParamShardMetadata(
        param_names=("a", "b"),
        param_shapes=((2,), (3,)),
        param_strides=((1,), (1,)),
        param_contiguities=(True, True),
        param_numels=(2, 3),
        param_offsets=((0, 1), (2, 4)),
    )

    assert metadata.start == 0
    assert metadata.end == 4
    assert metadata.numel == 5
    assert metadata.padding == 0


def test_an_empty_shard_metadata_is_empty():
    metadata = FlatParamShardMetadata()

    assert (metadata.start, metadata.end, metadata.numel) == (0, 0, 0)


def test_an_in_shard_parameter_reports_its_window():
    info = _ShardParamInfo(True, 2, 3, 4, 6)

    assert info.in_shard_start == 2
    assert info.in_shard_end == 5
    assert info.shard_start == 4
    assert info.shard_end == 7


def test_an_out_of_shard_parameter_reports_zeroes():
    info = _ShardParamInfo(False)

    assert info.in_shard is False
    assert info.in_shard_start == 0
    assert info.in_shard_end == 0
    assert info.shard_start == 0
    # The end is inclusive, so a missing end index still yields one element.
    assert info.shard_end == 1


# --- flat parameters -------------------------------------------------------

def test_a_flat_parameter_marks_itself():
    value = FlatParameter(tp.zeros(3))

    assert value._is_flat_param is True
    assert isinstance(value, FlatParameter)
    assert isinstance(value, tp.nn.Parameter)


def test_plain_tensors_are_not_flat_parameters():
    assert isinstance(tp.zeros(3), FlatParameter) is False


def test_flat_parameters_do_not_allow_subclasses():
    class Derived(FlatParameter):
        pass

    with pytest.raises(AssertionError, match="does not support subclasses"):
        Derived(tp.zeros(3))


def test_metadata_defaults_are_derived_from_the_shapes():
    value = FlatParameter(tp.zeros(5))
    value._init_metadata(
        [ParamInfo("a", None), ParamInfo("b", None)], [2, 3], [(2,), (3,)]
    )

    assert value._numels == [2, 3]
    assert value._shapes == [(2,), (3,)]
    assert value._strides == [(0,), (0,)]
    assert value._contiguities == [True, True]
    assert value._fqns == ["a", "b"]
    assert value._num_params == 2
    assert value._unpadded_unsharded_size == (5,)
    assert value._padded_unsharded_size == (5,)


def test_padding_entries_are_excluded_from_the_real_numels():
    value = FlatParameter(tp.zeros(6))
    value._init_metadata(
        [ParamInfo("a", None)], [4, 2], [(4,)], is_padding_mask=[False, True]
    )

    assert value._numels == [4]
    assert value._numels_with_padding == (4, 2)
    assert value._is_padding_mask == [False, True]


def test_metadata_lengths_must_agree():
    value = FlatParameter(tp.zeros(3))

    with pytest.raises(ValueError, match="inconsistent lengths"):
        value._init_metadata(
            [ParamInfo("a", None)], [2], [(2,), (1,)]
        )


def test_padding_metadata_must_match_the_values():
    value = FlatParameter(tp.zeros(3))

    with pytest.raises(ValueError, match="padding metadata"):
        value._init_metadata([ParamInfo("a", None)], [3], [(3,)], is_padding_mask=[True, True])


# --- flattening ------------------------------------------------------------

def test_flattening_an_empty_list_gives_an_empty_tensor():
    result = FlatParamHandle.flatten_tensors([])

    assert tuple(result.shape) == (0,)


def test_flattening_preserves_order():
    result = FlatParamHandle.flatten_tensors([tp.tensor([1.0, 2.0]), tp.tensor([3.0])])

    assert result.tolist() == [1.0, 2.0, 3.0]


def test_flattening_pads_to_the_alignment():
    result = FlatParamHandle.flatten_tensors([tp.ones(5)], aligned_numel=4)

    assert result.numel() == 8
    assert result.tolist()[:5] == [1.0] * 5
    assert result.tolist()[5:] == [0.0] * 3


def test_flattening_does_not_pad_an_exact_multiple():
    result = FlatParamHandle.flatten_tensors([tp.ones(4)], aligned_numel=4)

    assert result.numel() == 4


def test_flattening_a_parameter_list_builds_metadata():
    module, params = make_linear()
    handle = FlatParamHandle(params, module)

    flat_param = handle.flatten_tensors_into_flat_param(params)

    assert isinstance(flat_param, FlatParameter)
    assert flat_param._numels == [6, 2]
    assert flat_param._fqns == ["0", "1"]


# --- static shard arithmetic ----------------------------------------------

def test_an_unpadded_shard_splits_the_tensor():
    values = tp.arange(8)

    chunk, padding = FlatParamHandle._get_unpadded_shard(values, 2, 3)

    assert chunk.tolist() == [6, 7]
    assert padding == 1
    assert isinstance(values, tp.Tensor)


def test_a_shard_pads_with_zeroes_to_the_first_chunk_size():
    values = tp.arange(7)

    shard, padding = FlatParamHandle._get_shard(values, 2, 3)

    assert shard.tolist() == [6, 0, 0]
    assert padding == 2


def test_an_exact_split_has_no_padding():
    values = tp.arange(6)

    shard, padding = FlatParamHandle._get_shard(values, 1, 3)

    assert shard.tolist() == [2, 3]
    assert padding == 0
    assert isinstance(shard, tp.Tensor)


def test_the_sharded_size_includes_the_padding():
    values = tp.arange(7)

    assert FlatParamHandle._get_sharded_size(values, 0, 3) == 3
    assert FlatParamHandle._get_sharded_size(values, 2, 3) == 3


def test_invalid_ranks_and_world_sizes_are_rejected():
    values = tp.arange(4)

    with pytest.raises(ValueError, match="valid shard"):
        FlatParamHandle._get_unpadded_shard(values, 2, 2)
    with pytest.raises(ValueError, match="valid shard"):
        FlatParamHandle._get_unpadded_shard(values, -1, 2)
    with pytest.raises(ValueError, match="valid shard"):
        FlatParamHandle._get_unpadded_shard(values, 0, 0)


# --- handle construction ---------------------------------------------------

def test_a_handle_flattens_the_module_parameters():
    module, params = make_linear()

    handle = FlatParamHandle(params, module)

    assert handle.flat_param.numel() == 8
    assert handle.uses_sharded_strategy is True
    assert handle.is_sharded() is False
    assert list(handle.param_module_names()) == [("weight", ""), ("bias", "")]
    assert handle._get_flat_param_offsets() == ((0, 5), (6, 7))
    assert tuple(handle.flat_param.shape) == (8,)


def test_the_handle_reports_its_size():
    module, params = make_linear()

    handle = FlatParamHandle(params, module)

    assert repr(handle) == "FlatParamHandle(num_params=2, sharded=False)"


def test_an_empty_parameter_list_is_rejected():
    module, _ = make_linear()

    with pytest.raises(ValueError, match="non-empty parameter list"):
        FlatParamHandle([], module)


def test_unexpected_keywords_are_rejected():
    module, params = make_linear()

    with pytest.raises(TypeError, match="unexpected FlatParamHandle argument"):
        FlatParamHandle(params, module, bogus=1)


def test_non_floating_point_parameters_are_rejected():
    module = tp.nn.Module()
    module.register_parameter(
        "weight", tp.nn.Parameter(tp.zeros(3, dtype=tp.int64), requires_grad=False)
    )

    with pytest.raises(ValueError, match="non-floating point"):
        FlatParamHandle(list(module.parameters()), module)


def test_mixed_dtypes_are_rejected():
    module = tp.nn.Module()
    module.register_parameter("weight", tp.nn.Parameter(tp.zeros(2)))
    module.register_parameter("bias", tp.nn.Parameter(tp.zeros(2, dtype=tp.float64)))

    with pytest.raises(ValueError, match="one dtype"):
        FlatParamHandle(list(module.parameters()), module)


def test_mixed_requires_grad_is_rejected_without_original_parameters():
    module = tp.nn.Module()
    module.register_parameter(
        "weight", tp.nn.Parameter(tp.zeros(2), requires_grad=False)
    )
    module.register_parameter("bias", tp.nn.Parameter(tp.zeros(2), requires_grad=True))

    with pytest.raises(ValueError, match="uniform requires_grad"):
        FlatParamHandle(list(module.parameters()), module)


def test_mixed_requires_grad_is_allowed_with_original_parameters():
    module = tp.nn.Module()
    module.register_parameter("weight", tp.nn.Parameter(tp.zeros(2)))
    module.register_parameter("bias", tp.nn.Parameter(tp.zeros(2), requires_grad=True))

    handle = FlatParamHandle(list(module.parameters()), module, use_orig_params=True)

    assert handle.flat_param.requires_grad is True


def test_an_already_flattened_parameter_is_rejected():
    module, params = make_linear()
    handle = FlatParamHandle(params, module)

    with pytest.raises(ValueError, match="already flattened"):
        handle._validate_tensors_to_flatten([handle.flat_param])


def test_a_no_shard_strategy_disables_sharding():
    module, params = make_linear()

    handle = FlatParamHandle(params, module, sharding_strategy=HandleShardingStrategy.NO_SHARD)

    assert handle.uses_sharded_strategy is False


def test_mixed_precision_flags_follow_the_requested_dtypes():
    module, params = make_linear()

    handle = FlatParamHandle(params, module, mp_param_dtype=tp.float16)

    assert handle._uses_param_mixed_precision is True
    assert handle._uses_reduce_mixed_precision is True
    assert handle._fwd_bwd_param_dtype == tp.float16
    assert handle._reduce_dtype == tp.float16

    module, params = make_linear()
    reduce_only = FlatParamHandle(params, module, mp_reduce_dtype=tp.float16)

    assert reduce_only._uses_param_mixed_precision is False
    assert reduce_only._uses_reduce_mixed_precision is True


def test_a_parameter_group_tuple_takes_the_first_group():
    module, params = make_linear()

    handle = FlatParamHandle(params, module, process_group=("first", "second"))

    assert handle.process_group == "first"


# --- sharding lifecycle ----------------------------------------------------

def test_a_handle_shards_and_restores_its_parameter():
    module, params = make_linear()
    handle = FlatParamHandle(params, module)
    handle.init_flat_param_attributes()
    original = handle.flat_param.tolist()

    sharded = handle.shard(0, 1)

    assert tuple(sharded.shape) == (8,)
    assert handle.is_sharded() is True
    assert handle.shard_metadata().param_names == ("weight", "bias")
    assert handle._fqns_in_shard == ["weight", "bias"]

    restored = handle.unshard()

    assert handle.is_sharded() is False
    assert restored.tolist() == pytest.approx(original)

    again = handle.reshard()

    assert handle.is_sharded() is True
    assert tuple(again.shape) == (8,)


def test_shard_metadata_is_none_before_sharding():
    module, params = make_linear()

    handle = FlatParamHandle(params, module)

    assert handle.shard_metadata() is None
    assert handle._fqns_in_shard == []


def test_a_no_shard_handle_keeps_the_whole_parameter():
    module, params = make_linear()
    handle = FlatParamHandle(
        params, module, sharding_strategy=HandleShardingStrategy.NO_SHARD
    )
    handle.init_flat_param_attributes()
    original = handle.flat_param.tolist()

    sharded = handle.shard(0, 1)

    assert handle.is_sharded() is False
    assert sharded.tolist() == pytest.approx(original)
    assert handle.unshard().tolist() == pytest.approx(original)
    assert handle.reshard().tolist() == pytest.approx(original)


def test_unsharding_without_storage_reports_the_invalid_buffer():
    """A manually sharded handle has no all-gather buffer to fill."""
    module, params = make_linear()
    handle = FlatParamHandle(params, module)
    handle.init_flat_param_attributes()
    handle.shard(0, 2)

    with pytest.raises(ValueError, match="all-gather destination"):
        handle.unshard()


def test_sharding_skips_the_parameter_of_a_no_shard_handle():
    module, params = make_linear()
    handle = FlatParamHandle(
        params, module, sharding_strategy=HandleShardingStrategy.NO_SHARD
    )

    assert handle.needs_unshard() is False


def test_a_handle_can_move_its_parameter():
    module, params = make_linear()
    handle = FlatParamHandle(params, module)

    moved = handle.flat_param_to("cpu")

    assert moved.dtype == tp.float32
    assert handle.flat_param is moved


# --- small helpers ---------------------------------------------------------

def test_alignment_defaults_to_a_16_byte_stride():
    assert flat._get_aligned_numel(tp.float32) == 4
    assert flat._get_aligned_numel(tp.float64) == 2
    assert flat._get_aligned_numel(tp.uint8) == 16


def test_alignment_rounds_up():
    assert flat._get_aligned_numel(5, 4) == 8
    assert flat._get_aligned_numel(8, 4) == 8


def test_dtype_sizes_are_bytes_per_element():
    assert flat._get_dtype_size(tp.float32) == 4
    assert flat._get_dtype_size(tp.float64) == 8
    assert flat._get_dtype_size(tp.uint8) == 1


def test_padding_tensors_are_filled_with_a_sentinel():
    padding = flat._construct_padding_tensor(3, tp.float32)

    assert padding.tolist() == [42.0, 42.0, 42.0]
    assert padding.requires_grad is False


def test_contiguity_is_reported():
    assert flat._is_truly_contiguous(tp.zeros(3)) is True
    assert flat._is_truly_contiguous(tp.zeros((2, 3)).transpose(0, 1)) is False


def test_detaching_only_affects_tensors_that_need_gradients():
    source = tp.ones(2, requires_grad=True)

    detached = flat._detach_if_needed(source)

    assert detached.requires_grad is False
    assert source.requires_grad is True
    assert flat._detach_if_needed(tp.ones(2)).requires_grad is False


def test_storage_identity_and_size():
    value = tp.zeros(3)
    view = value.reshape(-1)

    assert flat._same_storage(value, view) is True
    assert flat._same_storage(value, tp.zeros(3)) is False
    assert flat._same_storage_size(value, 3) is True
    assert flat._same_storage_size(value, 4) is False
    assert flat._same_storage_size(value, view) is True


def test_storage_can_be_freed_and_allocated():
    value = tp.ones(3)

    assert flat._storage_size_allocated(value) is True
    assert flat._storage_size_in_numel(value) == 3

    flat._free_storage(value)

    assert flat._storage_size_allocated(value) is False
    assert value.numel() == 3

    flat._alloc_storage(value, (3,))

    assert flat._storage_size_allocated(value) is True
    assert flat._storage_size_in_numel(value) == 3


def test_allocating_a_different_size_grows_only_the_storage():
    value = tp.ones(3)

    flat._alloc_storage(value, (5,))

    # The visible shape is unchanged; only the backing storage is resized.
    assert value.numel() == 3
    assert flat._storage_size_in_numel(value) == 5


def test_buffer_conversion_replaces_the_entry_with_a_parameter():
    module = tp.nn.Module()
    module.register_buffer("weight", tp.ones(3))

    flat._convert_to_params(module, ["weight"])

    assert "weight" not in module._buffers
    assert isinstance(module._parameters["weight"], tp.nn.Parameter)
    assert module._parameters["weight"].requires_grad is False


def test_buffer_conversion_ignores_unknown_names():
    module = tp.nn.Module()

    flat._convert_to_params(module, ["missing"])

    assert module._parameters == {}


def test_a_tensor_list_is_wrapped_in_parameters():
    values = [tp.ones(2), tp.nn.Parameter(tp.zeros(2))]

    converted = flat._convert_to_params(values)

    assert all(isinstance(value, tp.nn.Parameter) for value in converted)
    assert converted[1] is values[1]


def test_setattr_moves_values_between_parameters_and_buffers():
    module = tp.nn.Module()
    module.register_parameter("value", tp.nn.Parameter(tp.zeros(2)))

    flat._safe_setattr_tensor_or_param(module, "value", tp.ones(2))

    assert "value" in module._buffers
    assert "value" not in module._parameters

    flat._safe_setattr_tensor_or_param(module, "value", tp.nn.Parameter(tp.zeros(2)))

    assert "value" in module._parameters
    assert "value" not in module._buffers


def test_unsafe_setattr_replaces_the_competing_entry():
    module = tp.nn.Module()
    module.register_buffer("value", tp.ones(2))

    flat._unsafe_setattr_param(module, "value", tp.nn.Parameter(tp.zeros(2)))

    assert "value" not in module._buffers
    assert "value" in module._parameters

    flat._unsafe_setattr_tensor(module, "value", tp.ones(2))

    assert "value" not in module._parameters
    assert "value" in module._buffers


class Recorder:
    def __init__(self):
        self.messages = []

    def warning(self, message):
        self.messages.append(message)


def test_warnings_are_only_emitted_once():
    recorder = Recorder()

    flat._warn_skip_writeback_check(recorder, "writeback-warning")
    flat._warn_skip_writeback_check(recorder, "writeback-warning")

    assert recorder.messages == ["writeback-warning"]


def test_the_other_warnings_are_cached_too():
    recorder = Recorder()

    flat._warn_use_fake_all_gather(recorder, "all-gather-warning")
    flat._warn_use_fake_all_gather(recorder, "all-gather-warning")
    flat._warn_use_fake_reduce(recorder, "reduce-warning")
    flat._warn_use_fake_reduce(recorder, "reduce-warning")

    assert recorder.messages == ["all-gather-warning", "reduce-warning"]
