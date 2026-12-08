"""Schedule inspection, spacing and visualization."""

from unittest import mock

import pytest

from tensorplay.distributed.pipelining import _schedule_visualizer as visualizer
from tensorplay.distributed.pipelining.schedules import (
    Schedule1F1B,
    ScheduleGPipe,
    _Action,
    _ComputationType,
    _PipelineSchedule,
)
from tensorplay.distributed.pipelining.stage import PipelineStage


def mock_stage(index=0, group_size=2):
    stage = mock.create_autospec(PipelineStage, instance=True)
    stage.stage_index = index
    stage.group_rank = 0
    stage.group_size = group_size
    stage.num_stages = group_size
    stage.submod = None
    return stage


def forward(stage, microbatch):
    return _Action(stage, _ComputationType.FORWARD, microbatch)


# --- schedule lookup -------------------------------------------------------


def test_a_known_name_produces_one_action_list_per_rank():
    actions = visualizer.get_schedule_ops("GPipe", 2, 4)

    assert len(actions) == 2
    assert [str(action) for action in actions[0]] == [
        "0F0",
        "0F1",
        "0F2",
        "0F3",
    ]
    assert actions[1][0] is None
    assert str(actions[1][1]) == "1F0"


def test_a_schedule_class_is_accepted():
    actions = visualizer.get_schedule_ops(Schedule1F1B, 2, 4)

    assert len(actions) == 2
    assert any(action is None for action in actions[0])


def test_a_schedule_instance_is_accepted():
    instance = ScheduleGPipe(mock_stage(), 4)

    actions = visualizer.get_schedule_ops(instance, 2, 4)

    assert actions == [
        instance.pipeline_order[rank] for rank in range(2)
    ]


def test_an_unknown_value_is_rejected():
    with pytest.raises(ValueError, match="invalid schedule"):
        visualizer.get_schedule_ops(object(), 2, 4)


def test_an_unknown_name_is_rejected_by_the_registry():
    with pytest.raises(ValueError, match="unknown pipeline schedule"):
        visualizer.get_schedule_ops("not-a-schedule", 2, 4)


def test_spacing_and_communication_actions_are_exclusive():
    with pytest.raises(ValueError, match="cannot add spacing"):
        visualizer.get_schedule_ops(
            "GPipe", 2, 4, add_spacing=True, with_comms=True
        )


# --- schedule shape checks -------------------------------------------------


def test_a_single_stage_schedule_needs_one_stage_per_rank():
    with pytest.raises(AssertionError, match="num_stages_per_rank to be 1"):
        visualizer.get_schedule_ops("GPipe", 2, 4, num_stages_per_rank=2)


def test_a_multi_stage_schedule_needs_at_least_two_stages_per_rank():
    with pytest.raises(AssertionError, match="num_stages_per_rank >= 2"):
        visualizer.get_schedule_ops(
            "Interleaved1F1B", 2, 4, num_stages_per_rank=1
        )


def test_a_multi_stage_schedule_defaults_to_two_stages_per_rank():
    actions = visualizer.get_schedule_ops("Interleaved1F1B", 2, 4)

    assert len(actions) == 2
    assert len(actions[0]) > 8


def test_spacing_exposes_shared_time_steps():
    actions = visualizer.get_schedule_ops(
        "GPipe", 2, 4, add_spacing=True
    )

    assert len(actions) == 2
    assert sum(action is not None for actions in actions for action in actions) > 0


def test_communication_actions_can_be_added_for_a_multi_stage_schedule():
    actions = visualizer.get_schedule_ops(
        "Interleaved1F1B", 2, 4, with_comms=True
    )

    assert [len(rank_actions) for rank_actions in actions] == [46, 46]
    assert any(
        action is not None
        and action.computation_type is _ComputationType.SEND_F
        for action in actions[0]
    )


def test_deferred_receives_are_supported():
    actions = visualizer.get_schedule_ops(
        "Interleaved1F1B", 2, 4, with_comms=True, defer_pp_recv=True
    )

    assert len(actions) == 2


def test_a_forward_only_schedule_cannot_gain_communication_actions():
    # The generated order has no backward action for the send/recv pass.
    with pytest.raises(ValueError, match="missing a backward action"):
        visualizer.get_schedule_ops("GPipe", 2, 4, with_comms=True)


def test_a_reduce_grad_action_blocks_communication_lowering():
    # The order produced for this schedule already contains a gradient
    # reduction, which the communication pass only accepts for compute actions.
    with pytest.raises(ValueError, match="expected compute-only action"):
        visualizer.get_schedule_ops("1F1B", 2, 4, with_comms=True)


# --- spacing ---------------------------------------------------------------


def test_an_empty_schedule_stays_empty():
    assert visualizer.add_schedule_op_spacing([]) == []


def test_a_schedule_of_only_gaps_becomes_empty_ranks():
    assert visualizer.add_schedule_op_spacing([[None], [None, None]]) == [
        [],
        [],
    ]


def test_forward_actions_are_delayed_until_their_input_is_ready():
    spaced = visualizer.add_schedule_op_spacing(
        [[forward(0, 0), forward(0, 1)], [forward(1, 0), forward(1, 1)]]
    )

    assert [str(action) if action is not None else None for action in spaced[0]] == [
        "0F0",
        "0F1",
        "1F1",
    ]
    assert [str(action) if action is not None else None for action in spaced[1]] == [
        None,
        "1F0",
        None,
    ]


def test_a_reduction_has_no_dependencies():
    spaced = visualizer.add_schedule_op_spacing(
        [[_Action(0, _ComputationType.REDUCE_GRAD, None)]]
    )

    assert [str(action) for action in spaced[0]] == ["0REDUCE_GRAD"]


def test_an_unknown_action_type_is_reported():
    class _Bogus:
        stage_index = 0
        computation_type = "bogus"
        microbatch_index = 0
        sub_actions = None

    with pytest.raises(RuntimeError, match="unknown computation type"):
        visualizer.add_schedule_op_spacing([[_Bogus()]])


def test_an_overlap_action_needs_sub_actions():
    action = _Action(0, _ComputationType.OVERLAP_F_B, 0, None)

    with pytest.raises(AssertionError, match="has no sub-actions"):
        visualizer.add_schedule_op_spacing([[action]])


def test_an_overlap_sub_action_needs_a_microbatch_index():
    action = _Action(
        0,
        _ComputationType.OVERLAP_F_B,
        0,
        (_Action(0, _ComputationType.FORWARD, None),),
    )

    with pytest.raises(AssertionError, match="has no microbatch index"):
        visualizer.add_schedule_op_spacing([[action]])


def test_an_unsatisfiable_schedule_is_reported():
    action = _Action(
        0,
        _ComputationType.OVERLAP_F_B,
        0,
        (
            _Action(0, _ComputationType.FORWARD, 0),
            _Action(0, _ComputationType.FULL_BACKWARD, 0),
        ),
    )

    with pytest.raises(RuntimeError, match="made no progress"):
        visualizer.add_schedule_op_spacing([[action]])


# --- visuals ---------------------------------------------------------------


def test_every_computation_kind_has_a_visual():
    for kind in _ComputationType:
        if kind in (
            _ComputationType.UNSHARD,
            _ComputationType.RESHARD,
            _ComputationType.SEND_F,
            _ComputationType.RECV_F,
            _ComputationType.SEND_B,
            _ComputationType.RECV_B,
        ):
            continue
        visual = visualizer.action_type_to_color_mapping[kind]
        assert isinstance(visual, visualizer._ComputationTypeVisual)
        assert visual.width >= 1
        assert visual.color
        assert visual.text


def test_the_full_backward_takes_two_slots():
    visuals = visualizer.action_type_to_color_mapping

    assert visuals[_ComputationType.FULL_BACKWARD].width == 2
    assert visuals[_ComputationType.OVERLAP_F_B].width == 3


def test_op_keys_compare_by_value():
    key = visualizer.OpKey(1, _ComputationType.FORWARD, 2)

    assert key == (1, _ComputationType.FORWARD, 2)
    assert key.stage_index == 1
    assert key.microbatch_index == 2


def test_a_schedule_can_be_drawn(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg", force=True)
    target = tmp_path / "schedule.png"
    actions = visualizer.get_schedule_ops("1F1B", 2, 4)

    visualizer.visualize_schedule(actions, filename=str(target))

    assert target.exists()
    assert target.stat().st_size > 0


def test_an_empty_schedule_can_be_drawn(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg", force=True)
    target = tmp_path / "empty.png"

    visualizer.visualize_schedule([[None, None], [None]], filename=str(target))

    assert target.exists()
    assert target.stat().st_size > 0
