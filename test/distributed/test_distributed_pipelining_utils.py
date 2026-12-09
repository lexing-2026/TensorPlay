"""Pipeline metadata, rank mappings and validation helpers.

Tensor metadata is produced from real tensors; the distributed variants use a
one-rank mesh so the local and global shapes can be compared directly.
"""

import warnings

import pytest

import tensorplay as tp
from tensorplay.distributed.device_mesh import init_device_mesh
from tensorplay.distributed.pipelining import _utils as utils
from tensorplay.distributed.tensor import DTensor
from tensorplay.distributed.tensor.placement_types import Replicate, Shard


def meta(shape=(2,), requires_grad=False, dtype=tp.float32):
    stride = []
    running = 1
    for size in reversed(shape):
        stride.append(running)
        running *= size
    return utils._TensorMeta(tuple(shape), tuple(reversed(stride)), dtype, requires_grad)


def dtensor_case():
    mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))
    tensor = DTensor.from_local(tp.ones(2, 3), mesh, [Replicate()])
    return mesh, tensor


# --- tensor metadata -------------------------------------------------------


def test_local_meta_records_shape_stride_and_dtype():
    tensor = tp.ones(2, 3)

    record = utils._TensorMeta.from_tensor(tensor)

    assert record.shape == (2, 3)
    assert record.stride == (3, 1)
    assert record.dtype == tp.float32
    assert record.requires_grad is False


def test_local_meta_rejects_a_distributed_tensor(single_rank_group):
    _, tensor = dtensor_case()

    with pytest.raises(utils.PipeliningMetadataError, match="expected a local tensor"):
        utils._TensorMeta.from_tensor(tensor)


def test_local_meta_recreates_the_tensor():
    record = meta((2, 3))

    tensor = record.to_tensor()

    assert tuple(tensor.shape) == (2, 3)
    assert tuple(tensor.stride()) == (3, 1)
    assert tensor.dtype == tp.float32


def test_floating_metadata_restores_requires_grad():
    assert meta(requires_grad=True).to_tensor().requires_grad is True


def test_integer_metadata_cannot_require_grad():
    assert meta((2,), requires_grad=True, dtype=tp.int64).to_tensor().requires_grad is False


def test_meta_differences_list_every_mismatched_field():
    first = meta((2,))
    second = utils._TensorMeta((3,), (2,), tp.float64, False)

    differences = first.get_diff(second)

    assert any("shape mismatch" in item for item in differences)
    assert any("stride mismatch" in item for item in differences)
    assert any("dtype mismatch" in item for item in differences)


def test_equal_metadata_has_no_differences():
    assert meta((2,)).get_diff(meta((2,))) == []


def test_distributed_meta_records_local_and_global_shapes(single_rank_group):
    mesh, tensor = dtensor_case()

    record = utils._DTensorMeta.from_dtensor(tensor)

    assert record.shape == (2, 3)
    assert record.global_shape == (2, 3)
    assert record.placements == (Replicate(),)
    assert record.mesh_dim_names == ("dp",)
    assert record.mesh_cache_key == (("dp",), None)


def test_distributed_meta_rebuilds_a_distributed_tensor(single_rank_group):
    mesh, tensor = dtensor_case()
    record = utils._DTensorMeta.from_dtensor(tensor)

    rebuilt = record.to_dtensor("cpu", mesh)

    assert isinstance(rebuilt, DTensor)
    assert rebuilt.shape == (2, 3)
    assert rebuilt.placements == (Replicate(),)


def test_distributed_meta_differs_from_local_meta(single_rank_group):
    _, tensor = dtensor_case()
    record = utils._DTensorMeta.from_dtensor(tensor)

    assert record.get_diff(meta((2, 3))) == ["metadata kind mismatch"]


def test_distributed_meta_differences_cover_global_fields(single_rank_group):
    _, tensor = dtensor_case()
    record = utils._DTensorMeta.from_dtensor(tensor)
    other = utils._DTensorMeta(
        (2, 3), (3, 1), tp.float32, False, (4, 3), (3, 1), (Shard(0),), ("dp",), None
    )

    differences = record.get_diff(other)

    assert any("global_shape mismatch" in item for item in differences)
    assert any("placements mismatch" in item for item in differences)


def test_tensor_creation_follows_the_requested_stride():
    tensor = utils._make_tensor_from_meta(meta((2, 3)))

    assert tuple(tensor.shape) == (2, 3)
    assert tuple(tensor.stride()) == (3, 1)


def test_gradient_metadata_only_exists_for_trainable_local_results(single_rank_group):
    _, tensor = dtensor_case()
    distributed = utils._DTensorMeta.from_dtensor(tensor)

    gradients = utils._derive_grad_metas(
        [meta((2,), requires_grad=True), meta((2,)), distributed]
    )

    assert gradients[0].requires_grad is False
    assert gradients[1] is None
    assert gradients[2] is None


# --- mesh cache ------------------------------------------------------------


def test_mesh_cache_without_a_lookup_returns_none():
    cache = utils._MeshCache()

    assert cache.get(("dp", None)) is None
    assert len(cache) == 0


def test_mesh_cache_looks_up_and_reuses_a_mesh():
    calls = []
    mesh = object()
    cache = utils._MeshCache(lambda names, layout: calls.append(names) or mesh)

    assert cache.get(("dp", None)) is mesh
    assert cache.get(("dp", None)) is mesh
    assert calls == ["dp"]


def test_mesh_cache_alias_accepts_get_mesh_cb():
    mesh = object()
    cache = utils._MeshCache(get_mesh_cb=lambda names, layout: mesh)

    assert cache.get(("dp", None)) is mesh


def test_mesh_cache_rejects_a_missing_lookup_result():
    cache = utils._MeshCache(lambda names, layout: None)

    with pytest.raises(utils.PipeliningMetadataError, match="no mesh"):
        cache.get(("dp", None))


def test_mesh_cache_get_mesh_reports_unknown_keys():
    cache = utils._MeshCache()

    with pytest.raises(utils.PipeliningMetadataError, match="is not available"):
        cache.get_mesh(("dp", None))


def test_mesh_cache_supports_put_and_membership():
    mesh = object()
    cache = utils._MeshCache()

    cache.put(("dp", None), mesh)

    assert ("dp", None) in cache
    assert cache.get(("dp", None)) is mesh
    assert len(cache) == 1


def test_mesh_cache_learns_meshes_from_distributed_tensors(single_rank_group):
    _, tensor = dtensor_case()
    cache = utils._MeshCache()

    cache.update_from_tensors((None, tensor))

    assert (("dp",), None) in cache
    assert cache.get((("dp",), None)) is tensor.device_mesh


# --- inference mode --------------------------------------------------------


def test_inference_mode_values():
    assert utils.InferenceMode.STATIC.value == "static"
    assert utils.InferenceMode.DYNAMIC.value == "dynamic"


def test_incomplete_metadata_needs_dynamic_inference():
    assert utils.InferenceMode.needs_dynamic(utils._StageMeta(), has_backward=True) is True


def test_metadata_without_distributed_tensors_is_static():
    record = utils._StageMeta(inputs=[meta()], outputs=[meta()])

    assert utils.InferenceMode.needs_dynamic(record, has_backward=True) is False


def test_distributed_backward_needs_dynamic_inference_without_gradients():
    distributed = utils._DTensorMeta((2,), (1,), tp.float32, False)
    record = utils._StageMeta(inputs=[distributed], outputs=[distributed])

    assert utils.InferenceMode.needs_dynamic(record, has_backward=True) is True
    assert utils.InferenceMode.needs_dynamic(record, has_backward=False) is False


def test_gradient_metadata_makes_distributed_inference_static():
    distributed = utils._DTensorMeta((2,), (1,), tp.float32, False)
    record = utils._StageMeta(
        inputs=[distributed],
        outputs=[distributed],
        input_grads=[None],
        output_grads=[None],
    )

    assert utils.InferenceMode.needs_dynamic(record, has_backward=True) is False


def test_inference_context_disables_gradients():
    with utils.InferenceContext(True):
        assert tp.is_grad_enabled() is False


def test_disabled_inference_context_enables_gradients():
    with utils.InferenceContext(False):
        assert tp.is_grad_enabled() is True


# --- argument flattening ---------------------------------------------------


def test_flattening_returns_the_flat_sequence():
    first, second = tp.ones(2), tp.ones(3)

    flat = utils.flatten_args([first, (second,)])

    assert isinstance(flat, list)
    assert len(flat) == 2


def test_detaching_flattening_returns_the_original_structure():
    value = tp.ones(2)
    value.requires_grad_(True)

    structure, detached = utils.flatten_args([value], detach=True)

    assert isinstance(structure, list)
    assert detached[0] is not value
    assert detached[0].requires_grad is True


def test_flattening_with_kwargs_returns_both_specs():
    flat, args_spec, kwargs_spec = utils.flatten_args([tp.ones(2)], {"k": tp.ones(3)})

    assert len(flat) == 2
    assert args_spec is not None
    assert kwargs_spec is not None


def test_flattening_detach_alias_uses_detaching_mode():
    structure, detached = utils.flatten_args_detach([tp.ones(2)])

    assert isinstance(structure, list)
    assert len(detached) == 1


# --- rank mappings ---------------------------------------------------------


def test_loop_mapping_cycles_through_ranks():
    assert utils.generate_stage_to_rank_mapping(2, 4) == {0: 0, 1: 1, 2: 0, 3: 1}


def test_v_mapping_walks_back_after_a_block():
    assert utils.generate_stage_to_rank_mapping(2, 4, "v") == {0: 0, 1: 1, 2: 1, 3: 0}


def test_group_rank_offsets_every_stage():
    assert utils.generate_stage_to_rank_mapping(2, 4, group_rank=1) == {
        0: 1,
        1: 0,
        2: 1,
        3: 0,
    }


def test_legacy_positional_style_swaps_the_counts():
    assert utils.generate_stage_to_rank_mapping(2, 4, 3) == {0: 3, 1: 0}


def test_rank_mapping_groups_stages_per_rank():
    assert utils.generate_rank_to_stage_mapping(2, 4) == {0: [0, 2], 1: [1, 3]}


def test_v_rank_mapping_groups_blocks():
    assert utils.generate_rank_to_stage_mapping(2, 4, "v") == {0: [0, 3], 1: [1, 2]}


def test_legacy_rank_mapping_keeps_every_rank():
    assert utils.generate_rank_to_stage_mapping(2, 4, 1) == {
        0: [],
        1: [0],
        2: [1],
        3: [],
    }


def test_missing_counts_are_rejected():
    with pytest.raises(TypeError, match="are required"):
        utils.generate_stage_to_rank_mapping()


def test_non_positive_counts_are_rejected():
    with pytest.raises(ValueError, match="must be positive"):
        utils.generate_stage_to_rank_mapping(0, 4)


def test_unknown_styles_are_rejected():
    with pytest.raises(ValueError, match="unsupported pipeline style"):
        utils.generate_stage_to_rank_mapping(2, 4, "zigzag")


def test_v_style_requires_equal_counts():
    with pytest.raises(ValueError, match="divisible by pp_size"):
        utils.generate_stage_to_rank_mapping(3, 4, "v")


def test_group_sizes_must_agree():
    with pytest.raises(ValueError, match="group sizes disagree"):
        utils.generate_stage_to_rank_mapping(2, 4, pp_group_size=3)


def test_boolean_counts_are_rejected():
    with pytest.raises(TypeError, match="must be integers"):
        utils.generate_stage_to_rank_mapping(True, 4)


def test_pipe_info_records_the_graph():
    info = utils.PipeInfo(graph="graph", num_stages=4, has_loss_and_backward=True)

    assert info.graph == "graph"
    assert info.num_stages == 4
    assert info.has_loss_and_backward is True
    assert info.loss_spec is None


# --- stage metadata --------------------------------------------------------


def test_forward_meta_keeps_inputs_and_outputs():
    record = utils._StageForwardMeta([meta((2,))])

    assert record.input_metas == ()
    assert len(record.output_metas) == 1
    assert record.forward_metas == record.output_metas


def test_forward_meta_accepts_named_outputs():
    record = utils._StageForwardMeta(output_metas=[meta()])

    assert len(record.output_metas) == 1


def test_forward_meta_rejects_duplicate_outputs():
    with pytest.raises(TypeError, match="provided twice"):
        utils._StageForwardMeta([meta()], output_metas=[meta()])


def test_forward_meta_setter_updates_the_outputs():
    record = utils._StageForwardMeta([meta()])

    record.forward_metas = [meta((3,))]

    assert record.output_metas[0].shape == (3,)


def test_backward_meta_keeps_defaults():
    record = utils._StageBackwardMeta([None])

    assert record.input_grad_metas == (None,)
    assert record.output_grad_metas == ()
    assert record.backward_metas == (None,)


def test_backward_meta_accepts_named_inputs():
    record = utils._StageBackwardMeta(input_grad_metas=[None])

    assert record.input_grad_metas == (None,)


def test_backward_meta_rejects_duplicate_inputs():
    with pytest.raises(TypeError, match="provided twice"):
        utils._StageBackwardMeta([None], input_grad_metas=[None])


def test_backward_meta_setter_updates_the_inputs():
    record = utils._StageBackwardMeta([None])

    record.backward_metas = [meta()]

    assert record.input_grad_metas[0].shape == (2,)


def test_stage_meta_defaults_are_empty():
    record = utils._StageMeta()

    assert record.inputs is None
    assert record.outputs is None
    assert record.input_grads is None
    assert record.output_grads is None
    assert record.has_any() is False
    assert record.is_complete_for_forward() is False


def test_stage_meta_properties_round_trip():
    record = utils._StageMeta()

    record.inputs = [meta()]
    record.outputs = [meta((3,))]
    record.input_grads = [None]
    record.output_grads = [None]

    assert record.inputs[0].shape == (2,)
    assert record.outputs[0].shape == (3,)
    assert record.input_grads == (None,)
    assert record.output_grads == (None,)
    assert record.has_any() is True
    assert record.is_complete_for_forward() is True


def test_stage_meta_can_be_built_from_forward_and_backward_records():
    forward = utils._StageForwardMeta(input_metas=[meta()], output_metas=[meta()])
    backward = utils._StageBackwardMeta(input_grad_metas=[None])

    record = utils._StageMeta(forward=forward, backward=backward)

    assert record.forward is forward
    assert record.backward is backward


def test_stage_meta_detects_distributed_metadata():
    distributed = utils._DTensorMeta((2,), (1,), tp.float32, False)
    record = utils._StageMeta(inputs=[distributed], outputs=[meta()])

    assert record.has_dtensors() is True


def test_stage_meta_without_distributed_metadata():
    record = utils._StageMeta(inputs=[meta()], outputs=[meta()])

    assert record.has_dtensors() is False


# --- tensor metadata extraction -------------------------------------------


def test_local_tensor_metadata_is_extracted():
    record = utils.extract_tensor_meta(tp.ones(2, 3))

    assert isinstance(record, utils._TensorMeta)
    assert record.shape == (2, 3)


def test_distributed_tensor_metadata_is_extracted(single_rank_group):
    _, tensor = dtensor_case()

    assert isinstance(utils.extract_tensor_meta(tensor), utils._DTensorMeta)


def test_non_tensor_values_have_no_metadata():
    assert utils.extract_tensor_meta(3) is None


def test_metadata_extraction_maps_over_containers():
    records = utils.extract_tensor_metas({"a": [tp.ones(2)]})

    assert isinstance(records["a"][0], utils._TensorMeta)


def test_metadata_extraction_rejects_non_tensors():
    with pytest.raises(utils.PipeliningMetadataError, match="expected a tensor"):
        utils.extract_tensor_metas([tp.ones(2), 3])


def test_metadata_extraction_rejects_none_by_default():
    with pytest.raises(utils.PipeliningMetadataError, match="None values"):
        utils.extract_tensor_metas([tp.ones(2), None])


def test_metadata_extraction_can_keep_none():
    records = utils.extract_tensor_metas([tp.ones(2), None], allow_none=True)

    assert records[1] is None


def test_none_input_has_no_metadata_tree():
    assert utils.extract_tensor_metas(None) is None


def test_distributed_tensors_are_localised(single_rank_group):
    _, tensor = dtensor_case()

    local = utils.to_local_if_dtensor(tensor)

    assert not isinstance(local, DTensor)
    assert local.shape == (2, 3)


def test_localisation_recurses_into_containers(single_rank_group):
    _, tensor = dtensor_case()

    values = utils.to_local_if_dtensor({"a": [tensor], "b": (tensor,)})

    assert not isinstance(values["a"][0], DTensor)
    assert not isinstance(values["b"][0], DTensor)


def test_localisation_can_detach_plain_tensors():
    value = tp.ones(2)

    detached = utils.to_local_if_dtensor(value, detach=True)

    assert detached is not value


# --- tuple normalisation and validation -----------------------------------


def test_a_tensor_is_normalised_to_a_one_tuple():
    value = tp.ones(2)

    assert utils.validate_and_normalize_to_tuple(value) == (value,)


def test_sequences_are_normalised_to_tuples():
    values = [tp.ones(2), tp.ones(3)]

    assert utils.validate_and_normalize_to_tuple(values) == tuple(values)


def test_none_stays_none():
    assert utils.validate_and_normalize_to_tuple(None) is None


def test_non_tensor_values_are_rejected():
    with pytest.raises(utils.PipeliningMetadataError, match="must be tensors"):
        utils.validate_and_normalize_to_tuple(5)


def test_non_tensor_elements_are_rejected():
    with pytest.raises(utils.PipeliningMetadataError, match="is not a tensor"):
        utils.validate_and_normalize_to_tuple([tp.ones(2), 3])


def test_none_elements_need_permission():
    with pytest.raises(utils.PipeliningMetadataError, match="is not a tensor"):
        utils.validate_and_normalize_to_tuple([tp.ones(2), None])

    result = utils.validate_and_normalize_to_tuple([tp.ones(2), None], allow_none=True)

    assert len(result) == 2
    assert result[1] is None


def test_expected_lengths_are_enforced():
    with pytest.raises(utils.PipeliningMetadataError, match="expected 2 values"):
        utils.validate_and_normalize_to_tuple([tp.ones(2)], expected_len=2)


def test_matching_metadata_has_no_differences():
    assert utils.validate_metadata(meta(), meta()) == []


def test_new_style_metadata_reports_without_raising():
    differences = utils.validate_metadata("label", meta(), meta((3,)))

    assert differences and "shape mismatch" in differences[0]


def test_old_style_metadata_raises_by_default():
    with pytest.raises(utils.PipeliningMetadataError, match="tensor: shape mismatch"):
        utils.validate_metadata(meta(), meta((3,)))


def test_old_style_metadata_can_report_instead():
    assert utils.validate_metadata(
        meta(), meta((3,)), "label", raise_on_mismatch=False
    ) == ["shape mismatch: (2,) vs (3,)"]


def test_metadata_mismatches_can_warn():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        differences = utils.validate_metadata(
            "label", meta(), meta((3,)), warn_on_mismatch=True
        )

    assert differences
    assert len(caught) == 1


def test_missing_metadata_is_reported():
    assert utils.validate_metadata(None, meta(), "label", raise_on_mismatch=False) == [
        "metadata type mismatch"
    ]


def test_two_missing_metadata_records_match():
    assert utils.validate_metadata(None, None) == []


def test_matching_tensor_lists_have_no_differences():
    assert utils.validate_tensors_metadata("x", [meta(), None], [meta(), None]) == []


def test_tensor_list_length_mismatch_raises():
    with pytest.raises(utils.PipeliningMetadataError, match="value count mismatch"):
        utils.validate_tensors_metadata("x", [meta()], [meta(), meta()])


def test_tensor_list_length_mismatch_can_be_reported():
    assert utils.validate_tensors_metadata(
        "x", [meta()], [meta(), meta()], raise_on_mismatch=False
    ) == ["value count mismatch: expected 1, got 2"]


def test_tensor_list_mismatches_are_labelled_by_index():
    differences = utils.validate_tensors_metadata(
        "x", [meta(), meta((3,))], [meta(), meta()], raise_on_mismatch=False
    )

    assert differences == ["x[1]: shape mismatch: (3,) vs (2,)"]


def test_static_arguments_match_their_requires_grad_flags():
    first, second = tp.ones(2), tp.ones(3)

    assert (
        utils.validate_static_arg_grad_correspondence([first, second], [True, False])
        is None
    )


def test_static_argument_counts_must_match():
    with pytest.raises(utils.PipeliningMetadataError, match="does not match gradients"):
        utils.validate_static_arg_grad_correspondence([tp.ones(2)], [True, False])


def test_static_correspondence_needs_two_or_four_arguments():
    with pytest.raises(TypeError, match="expected"):
        utils.validate_static_arg_grad_correspondence(1, 2, 3)


def test_stage_arguments_match_their_gradients():
    value = tp.ones(2)
    value.requires_grad_(True)

    assert (
        utils.validate_static_arg_grad_correspondence(
            0, [value], [tp.ones(2)], True
        )
        is None
    )


def test_a_frozen_argument_cannot_have_a_gradient():
    with pytest.raises(utils.PipeliningMetadataError, match="has no gradient"):
        utils.validate_static_arg_grad_correspondence(
            0, [tp.ones(2)], [tp.ones(2)], True
        )


def test_stage_arguments_and_gradients_are_required():
    with pytest.raises(utils.PipeliningMetadataError, match="sequences are required"):
        utils.validate_static_arg_grad_correspondence(0, [tp.ones(2)], None, True)
