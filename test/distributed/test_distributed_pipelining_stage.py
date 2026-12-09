"""Pipeline stage execution, metadata and local buffer handoff."""

import pytest

import tensorplay as tp
from tensorplay.distributed.pipelining._utils import PipeliningMetadataError
from tensorplay.distributed.pipelining.stage import (
    PipelineStage,
    _RecvInfo,
    _build_p2p_direction_groups,
    _normalize_model_output_as_tuple,
)


class _Scale(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = tp.nn.Parameter(tp.ones(2))

    def forward(self, value):
        return value * self.weight


def make_stage(stage_index, num_stages, has_output=True, **kwargs):
    example = tp.ones(2)
    return PipelineStage(
        _Scale(),
        stage_index,
        num_stages,
        input_args=(example,),
        output_args=(example,) if has_output else None,
        **kwargs,
    )


# --- output normalization --------------------------------------------------


def test_a_single_output_is_wrapped_in_a_tuple():
    assert _normalize_model_output_as_tuple(5) == (5,)


def test_tuples_and_lists_are_kept_as_sequences():
    assert _normalize_model_output_as_tuple((1, 2)) == (1, 2)
    assert _normalize_model_output_as_tuple([1, 2]) == (1, 2)


# --- receive descriptors ---------------------------------------------------


def test_a_receive_descriptor_reports_its_shape_and_metadata():
    info = _RecvInfo("input", 1, tp.ones(2), "meta")

    text = repr(info)

    assert "input=input" in text
    assert "source=1" in text
    assert "shape=" in text
    assert "meta=str" in text


def test_a_root_argument_is_marked_apart():
    info = _RecvInfo("input", None, None, None, True)

    assert repr(info) == "_RecvInfo(input=input, root_arg=True)"


# --- construction ----------------------------------------------------------


def test_a_stage_outside_the_pipeline_is_rejected():
    with pytest.raises(ValueError, match="outside the pipeline"):
        make_stage(-1, 2)
    with pytest.raises(ValueError, match="outside the pipeline"):
        make_stage(2, 2)


def test_a_stage_reports_its_position():
    first = make_stage(0, 3)
    middle = make_stage(1, 3)
    last = make_stage(2, 3)

    assert first.is_first is True
    assert first.is_last is False
    assert middle.is_first is False
    assert middle.is_last is False
    assert last.is_last is True
    assert first.group_rank == 0
    assert middle.group_rank == 1
    assert first.group_size == 3


def test_backward_is_off_until_enabled():
    stage = make_stage(0, 1)

    assert stage.has_backward is False

    stage.has_backward = 1
    assert stage.has_backward is True


def test_direction_groups_collapse_without_a_process_group():
    assert _build_p2p_direction_groups(None) == (None, None)
    marker = object()
    assert _build_p2p_direction_groups(marker) == (marker, marker)


# --- receive setup ---------------------------------------------------------


def test_a_first_stage_receives_root_arguments():
    stage = make_stage(0, 3)

    stage._prepare_forward_infra(1, None, {}, True)

    infos = stage.args_recv_info[0]
    assert len(infos) == 1
    assert infos[0].is_root_arg is True
    assert infos[0].source is None


def test_a_later_stage_receives_from_its_predecessor():
    stage = make_stage(1, 3)

    stage._prepare_forward_infra(1, None, {}, True)

    info = stage.args_recv_info[0][0]
    assert info.is_root_arg is False
    assert info.source == 0
    assert info.buffer is not None


def test_a_non_first_stage_needs_no_process_group_to_list_receives():
    stage = make_stage(1, 3)
    stage._prepare_forward_infra(1, None, {}, True)

    assert stage.get_fwd_recv_ops(0) == []
    assert stage.get_bwd_recv_ops(0) == []


def test_an_unknown_chunk_id_is_rejected():
    stage = make_stage(0, 1)

    with pytest.raises(RuntimeError, match="chunk id"):
        stage.forward_one_chunk(0, (tp.ones(2),), {})

    stage._prepare_forward_infra(2, None, {}, False)

    with pytest.raises(RuntimeError, match="chunk id"):
        stage.forward_one_chunk(2, (tp.ones(2),), {})
    with pytest.raises(RuntimeError, match="chunk id"):
        stage.forward_one_chunk(-1, (tp.ones(2),), {})


def test_metadata_is_required_to_validate_stage_tensors():
    stage = make_stage(0, 1)

    with pytest.raises(PipeliningMetadataError, match="metadata is unavailable"):
        stage._validate_stage_tensors("activations", None, ())


def test_a_peer_rank_wraps_within_the_group():
    stage = make_stage(0, 3)

    assert stage._resolve_peer_global_rank(1) == 1
    assert stage._resolve_peer_global_rank(2) == 2


# --- forward pass ----------------------------------------------------------


def test_forward_caches_the_output_for_backward():
    stage = make_stage(0, 1)
    stage._prepare_forward_infra(1, None, {}, True)
    value = tp.ones(2)

    output = stage.forward_one_chunk(0, (value,), {})

    assert output.tolist() == [1.0, 1.0]
    assert stage.fwd_cache[0][0] is output
    assert stage.output_chunks[0] is output


def test_a_forward_can_skip_the_output_chunk_cache():
    stage = make_stage(0, 1)
    stage._prepare_forward_infra(1, None, {}, False)

    stage.forward_one_chunk(0, (tp.ones(2),), {}, save_forward_output=False)

    assert 0 in stage.fwd_cache
    assert stage.output_chunks == []


# --- backward pass ---------------------------------------------------------


def test_backward_produces_input_gradients_without_accumulating():
    stage = make_stage(0, 1)
    stage._prepare_forward_infra(1, None, {}, True)
    value = tp.tensor([1.0, 2.0], requires_grad=True)
    output = stage.forward_one_chunk(0, (value,), {})

    grads = stage.backward_one_chunk(0, loss=output.sum())

    assert grads[0].tolist() == [1.0, 1.0]
    assert value.grad is None
    assert stage.submod.weight.grad.tolist() == [1.0, 2.0]
    assert 0 in stage.bwd_cache
    assert 0 not in stage.fwd_cache


def test_a_stage_without_backward_returns_nothing():
    stage = make_stage(0, 1)
    stage._prepare_forward_infra(1, None, {}, False)
    stage.forward_one_chunk(0, (tp.ones(2),), {})

    assert stage.backward_one_chunk(0) is None


def test_a_non_scalar_last_stage_output_needs_a_loss():
    stage = make_stage(0, 1)
    stage._prepare_forward_infra(1, None, {}, True)
    stage.forward_one_chunk(0, (tp.ones(2),), {})

    with pytest.raises(RuntimeError, match="failed to run stage backward"):
        stage.backward_one_chunk(0)


def test_a_partial_backward_defers_the_weight_step():
    stage = make_stage(0, 1)
    stage._prepare_forward_infra(1, None, {}, True)
    output = stage.forward_one_chunk(0, (tp.ones(2),), {})

    stage.backward_one_chunk(0, loss=output.sum(), full_backward=False)

    assert 0 in stage.backward_state
    assert 0 in stage.dw_runner

    stage.backward_weight_one_chunk(0)

    assert stage.backward_state == {}
    assert stage.dw_runner == {}


def test_a_weight_step_requires_an_input_backward():
    stage = make_stage(0, 1)
    stage._prepare_forward_infra(1, None, {}, True)

    with pytest.raises(AssertionError, match="without input backward"):
        stage.backward_weight_one_chunk(0)


def test_gradients_can_be_scaled_before_optimization():
    stage = make_stage(0, 1)
    stage._prepare_forward_infra(1, None, {}, True)
    output = stage.forward_one_chunk(0, (tp.ones(2),), {})
    stage.backward_one_chunk(0, loss=output.sum())

    stage.scale_grads(2.0)

    assert stage.submod.weight.grad.tolist() == [0.5, 0.5]


def test_backward_metadata_can_be_prepared_on_the_last_stage():
    stage = make_stage(0, 1)
    stage._prepare_forward_infra(1, None, {}, True)

    assert stage._prepare_backward_infra(1) is None
    assert stage._stage_meta.input_grads is not None


# --- local buffer handoff --------------------------------------------------


def test_a_later_stage_accepts_local_forward_inputs():
    stage = make_stage(1, 3)
    stage._prepare_forward_infra(2, None, {}, True)

    stage.set_local_fwd_input(tp.full((2,), 3.0), 0)

    assert stage._input_chunks[0][0].tolist() == [3.0, 3.0]
    assert stage.args_recv_info[0][0].buffer.tolist() == [3.0, 3.0]


def test_local_forward_inputs_must_match_the_receive_metadata():
    stage = make_stage(1, 3)
    stage._prepare_forward_infra(2, None, {}, True)

    with pytest.raises(PipeliningMetadataError, match="does not match"):
        stage.set_local_fwd_input((tp.ones(2), tp.ones(2)), 0)


def test_a_first_stage_has_no_local_forward_input():
    stage = make_stage(0, 3)
    stage._prepare_forward_infra(2, None, {}, True)

    with pytest.raises(AssertionError, match="non-first stage"):
        stage.set_local_fwd_input(tp.ones(2), 0)


def test_a_later_stage_accepts_local_backward_inputs():
    stage = make_stage(1, 3)
    stage._prepare_forward_infra(1, None, {}, True)
    stage._prepare_backward_infra(1)

    stage.set_local_bwd_input((tp.ones(2),), 0)

    assert stage.grad_recv_info[0][0].buffer.tolist() == [1.0, 1.0]


def test_local_backward_inputs_must_match_the_receive_metadata():
    stage = make_stage(1, 3)
    stage._prepare_forward_infra(1, None, {}, True)
    stage._prepare_backward_infra(1)

    with pytest.raises(PipeliningMetadataError, match="does not match"):
        stage.set_local_bwd_input((tp.ones(2), tp.ones(2)), 0)


def test_local_backward_inputs_must_be_a_tuple():
    stage = make_stage(1, 3)
    stage._prepare_forward_infra(1, None, {}, True)
    stage._prepare_backward_infra(1)

    with pytest.raises(AssertionError, match="expected a tuple"):
        stage.set_local_bwd_input([tp.ones(2)], 0)


def test_the_last_stage_has_no_local_backward_input():
    stage = make_stage(2, 3)
    stage._prepare_forward_infra(1, None, {}, True)
    stage._prepare_backward_infra(1)

    with pytest.raises(AssertionError, match="last stage"):
        stage.set_local_bwd_input((tp.ones(2),), 0)


def test_a_later_stage_hands_back_its_input_gradient():
    stage = make_stage(1, 3)
    stage._prepare_forward_infra(1, None, {}, True)
    stage.bwd_cache[0] = "gradient"

    assert stage.get_local_bwd_output(0) == "gradient"
    assert 0 not in stage.bwd_cache


def test_the_first_stage_has_no_local_backward_output():
    stage = make_stage(0, 3)
    stage._prepare_forward_infra(1, None, {}, True)

    with pytest.raises(AssertionError, match="first stage"):
        stage.get_local_bwd_output(0)


def test_local_backward_output_requires_a_backward_pass():
    stage = make_stage(1, 3)
    stage._prepare_forward_infra(1, None, {}, False)

    with pytest.raises(AssertionError, match="without backward enabled"):
        stage.get_local_bwd_output(0)


# --- state reset -----------------------------------------------------------


def test_runtime_state_is_cleared_between_runs():
    stage = make_stage(0, 1)
    stage._prepare_forward_infra(1, None, {}, True)
    stage.forward_one_chunk(0, (tp.ones(2),), {})
    stage._forward_inputs[0] = (tp.ones(2),)
    stage.bwd_cache[0] = tp.ones(2)
    stage.backward_state[0] = (None, None, None, None)
    stage.dw_runner[0] = lambda: None

    stage.clear_runtime_states()

    assert stage.fwd_cache == {}
    assert stage.bwd_cache == {}
    assert stage.output_chunks == []
    assert stage._input_chunks == {}
    assert stage._forward_inputs == {}
    assert stage.backward_state == {}
    assert stage.dw_runner == {}
