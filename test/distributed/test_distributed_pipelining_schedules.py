"""Microbatch schedule construction and order generation."""

from unittest import mock

import pytest

from tensorplay.distributed.pipelining.schedules import (
    PipelineScheduleMulti,
    Schedule1F1B,
    ScheduleDualPipeV,
    ScheduleGPipe,
    ScheduleInterleaved1F1B,
    ScheduleInterleavedZeroBubble,
    ScheduleLoopedBFS,
    ScheduleZBVZeroBubble,
    _Action,
    _ComputationType,
    _PipelineSchedule,
    _format_pipeline_order,
    _get_profiler_function_name,
)
from tensorplay.distributed.pipelining.stage import PipelineStage
from tensorplay.distributed.pipelining import schedules as schedules_module


def fake_stage(index, group_rank=0, group_size=2, num_stages=2, is_last=None):
    stage = mock.create_autospec(PipelineStage, instance=True)
    stage.stage_index = index
    stage.group_rank = group_rank
    stage.group_size = group_size
    stage.num_stages = num_stages
    stage.submod = None
    stage.is_first = index == 0
    stage.is_last = index == num_stages - 1 if is_last is None else is_last
    return stage


def local_stages(rank, local_count=2, group_size=2, num_stages=4):
    return [
        fake_stage(rank + local * group_size, rank, group_size, num_stages)
        for local in range(local_count)
    ]


def rendered(actions):
    return [str(action) if action is not None else None for action in actions]


# --- computation kinds -----------------------------------------------------


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("F", _ComputationType.FORWARD),
        ("I", _ComputationType.BACKWARD_INPUT),
        ("W", _ComputationType.BACKWARD_WEIGHT),
        ("B", _ComputationType.FULL_BACKWARD),
        ("REDUCE_GRAD", _ComputationType.REDUCE_GRAD),
        ("SEND_F", _ComputationType.SEND_F),
        ("RECV_B", _ComputationType.RECV_B),
    ],
)
def test_a_short_name_maps_to_its_kind(name, kind):
    assert _ComputationType.from_str(name) is kind


def test_an_unknown_kind_name_is_rejected():
    with pytest.raises(ValueError):
        _ComputationType.from_str("Z")


# --- actions ---------------------------------------------------------------


def test_an_action_exposes_its_fields():
    action = _Action(1, _ComputationType.FORWARD, 2)

    assert action.stage_index == 1
    assert action.computation_type is _ComputationType.FORWARD
    assert action.microbatch_index == 2
    assert action.sub_actions is None
    assert str(action) == "1F2"
    assert repr(action) == "1F2"


def test_a_backward_action_without_a_microbatch_renders_short():
    assert str(_Action(0, _ComputationType.REDUCE_GRAD)) == "0REDUCE_GRAD"
    assert str(_Action(0, _ComputationType.UNSHARD)) == "0UNSHARD"


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        (_ComputationType.FORWARD, True),
        (_ComputationType.BACKWARD_INPUT, True),
        (_ComputationType.BACKWARD_WEIGHT, True),
        (_ComputationType.FULL_BACKWARD, True),
        (_ComputationType.OVERLAP_F_B, True),
        (_ComputationType.SEND_F, False),
        (_ComputationType.RECV_F, False),
        (_ComputationType.UNSHARD, False),
        (_ComputationType.RESHARD, False),
        (_ComputationType.REDUCE_GRAD, False),
    ],
)
def test_only_compute_kinds_are_compute_operations(kind, expected):
    assert _Action(0, kind).is_compute_op is expected


def test_an_overlap_action_nests_its_parts():
    action = _Action(
        -1,
        _ComputationType.OVERLAP_F_B,
        None,
        (
            _Action(0, _ComputationType.FORWARD, 0),
            _Action(0, _ComputationType.FULL_BACKWARD, 1),
        ),
    )

    assert action.stage_index == -1
    assert action.sub_actions == (
        _Action(0, _ComputationType.FORWARD, 0),
        _Action(0, _ComputationType.FULL_BACKWARD, 1),
    )
    assert str(action) == "(0F0;0B1)OVERLAP_F_B"
    assert action.is_compute_op is True


def test_an_action_round_trips_through_its_short_form():
    assert _Action.from_str("2I3") == _Action(
        2, _ComputationType.BACKWARD_INPUT, 3
    )


def test_a_kind_without_a_microbatch_round_trips():
    assert _Action.from_str("0REDUCE_GRAD") == _Action(
        0, _ComputationType.REDUCE_GRAD
    )


def test_an_overlap_action_round_trips_through_its_short_form():
    restored = _Action.from_str("(0F0;0B1)OVERLAP_F_B")

    assert restored.stage_index == -1
    assert restored.computation_type is _ComputationType.OVERLAP_F_B
    assert restored.sub_actions == (
        _Action(0, _ComputationType.FORWARD, 0),
        _Action(0, _ComputationType.FULL_BACKWARD, 1),
    )


def test_an_empty_action_string_is_a_gap():
    assert _Action.from_str("") is None
    assert _Action.from_str("   ") is None


def test_a_malformed_action_string_is_rejected():
    with pytest.raises(ValueError, match="invalid pipeline action"):
        _Action.from_str("not-an-action")


# --- order formatting ------------------------------------------------------


def test_the_profiler_name_prefixes_the_action():
    assert _get_profiler_function_name(_Action(0, _ComputationType.FORWARD, 1)) == "TP:0F1"


def test_an_order_is_rendered_as_a_step_table():
    order = {
        0: [_Action(0, _ComputationType.FORWARD, 0), None],
        1: [None, _Action(1, _ComputationType.FORWARD, 0)],
    }

    text = _format_pipeline_order(order)

    assert text.splitlines() == [
        "step rank 0 rank 1",
        "0: 0F0 ",
        "1:  1F0",
    ]


def test_an_error_step_is_marked():
    order = {0: [_Action(0, _ComputationType.FORWARD, 0)]}

    assert _format_pipeline_order(order, 0).endswith("<error>")


def test_an_empty_order_still_has_a_header():
    assert _format_pipeline_order({}) == "step "


# --- base schedule ---------------------------------------------------------


def test_the_microbatch_count_must_be_positive():
    with pytest.raises(ValueError, match="n_microbatches must be positive"):
        _PipelineSchedule(0)
    with pytest.raises(ValueError, match="n_microbatches must be positive"):
        _PipelineSchedule(-2)


def test_a_backward_pass_exists_only_with_a_loss():
    without_loss = _PipelineSchedule(4)
    with_loss = _PipelineSchedule(4, loss_fn=lambda output, target: output)

    assert without_loss._has_backward is False
    assert with_loss._has_backward is True


# --- single-stage schedules ------------------------------------------------


def test_a_forward_only_schedule_has_no_backward_actions():
    schedule = ScheduleGPipe(fake_stage(0), 3)

    assert rendered(schedule.pipeline_order[0]) == ["0F0", "0F1", "0F2"]


def test_a_gpipe_schedule_with_a_loss_adds_backward_steps():
    schedule = ScheduleGPipe(
        fake_stage(0), 3, loss_fn=lambda output, target: output
    )

    assert rendered(schedule.pipeline_order[0]) == [
        "0F0",
        "0F1",
        "0F2",
        None,
        None,
        None,
        "0B0",
        "0B1",
        "0B2",
        "0REDUCE_GRAD",
    ]


def test_a_one_forward_one_backward_order_interleaves_ranks():
    schedule = Schedule1F1B(fake_stage(0), 4)

    assert len(schedule.pipeline_order[0]) == 12
    assert len(schedule.pipeline_order[1]) == 10
    assert rendered(schedule.pipeline_order[0]) == [
        "0F0",
        None,
        None,
        "0F1",
        "0B0",
        "0F2",
        "0B1",
        "0F3",
        "0B2",
        None,
        "0B3",
        "0REDUCE_GRAD",
    ]
    assert rendered(schedule.pipeline_order[1]) == [
        None,
        "1F0",
        "1B0",
        "1F1",
        "1B1",
        "1F2",
        "1B2",
        "1F3",
        "1B3",
        "1REDUCE_GRAD",
    ]


def test_one_f1b_requires_one_stage_per_rank():
    stage = fake_stage(0, group_size=3, num_stages=2)

    with pytest.raises(ValueError, match="one stage per pipeline rank"):
        Schedule1F1B(stage, 4)


# --- multi-stage schedules -------------------------------------------------


@pytest.mark.parametrize(
    ("schedule_class", "lengths"),
    [
        (ScheduleInterleaved1F1B, (22, 20)),
        (ScheduleLoopedBFS, (18, 17)),
        (ScheduleInterleavedZeroBubble, (25, 25)),
        (ScheduleZBVZeroBubble, (24, 25)),
        (ScheduleDualPipeV, (16, 15)),
    ],
)
def test_a_multi_stage_schedule_builds_an_order_per_rank(schedule_class, lengths):
    schedule = schedule_class(local_stages(0), 4)

    assert sorted(schedule.pipeline_order) == [0, 1]
    assert tuple(len(actions) for actions in schedule.pipeline_order.values()) == lengths


def flatten(actions):
    for action in actions:
        if action is None:
            continue
        if action.sub_actions is not None:
            yield from flatten(action.sub_actions)
        else:
            yield action


@pytest.mark.parametrize(
    "schedule_class",
    [
        ScheduleInterleaved1F1B,
        ScheduleLoopedBFS,
        ScheduleInterleavedZeroBubble,
        ScheduleZBVZeroBubble,
        ScheduleDualPipeV,
    ],
)
def test_every_microbatch_is_forwarded_once_per_stage(schedule_class):
    schedule = schedule_class(local_stages(0), 4)

    forwards = {}
    for action in flatten(
        action for actions in schedule.pipeline_order.values() for action in actions
    ):
        if action.computation_type != _ComputationType.FORWARD:
            continue
        forwards[action.stage_index] = forwards.get(action.stage_index, 0) + 1

    assert set(forwards) == {0, 1, 2, 3}
    assert set(forwards.values()) == {4}


@pytest.mark.parametrize(
    "schedule_class",
    [
        ScheduleInterleaved1F1B,
        ScheduleLoopedBFS,
        ScheduleInterleavedZeroBubble,
        ScheduleZBVZeroBubble,
        ScheduleDualPipeV,
    ],
)
def test_reported_stage_indices_stay_in_range(schedule_class):
    schedule = schedule_class(local_stages(0), 4)

    for action in flatten(
        action for actions in schedule.pipeline_order.values() for action in actions
    ):
        assert 0 <= action.stage_index < 4


def test_a_multi_stage_schedule_needs_at_least_one_stage():
    with pytest.raises(ValueError, match="at least one pipeline stage"):
        PipelineScheduleMulti([], 2)


def test_all_stages_must_share_the_stage_count():
    stages = [
        fake_stage(0, 0, 2, 2),
        fake_stage(1, 1, 2, 3),
    ]

    with pytest.raises(ValueError, match="same stage count"):
        PipelineScheduleMulti(stages, 2)


def test_a_stage_cannot_be_listed_twice():
    stages = [
        fake_stage(0, 0, 2, 2),
        fake_stage(0, 1, 2, 2),
    ]

    with pytest.raises(ValueError, match="cannot be listed more than once"):
        PipelineScheduleMulti(stages, 2)


def test_interleaved_rounds_must_divide_the_microbatches():
    stages = local_stages(0)

    with pytest.raises(ValueError, match="multiple of the round count"):
        ScheduleInterleaved1F1B(stages, 5)


# --- loss helpers ----------------------------------------------------------


def test_a_loss_is_only_computed_on_the_last_stage():
    schedule = ScheduleGPipe(
        fake_stage(0, is_last=False), 2, loss_fn=lambda output, target: output
    )
    schedule._losses = []

    assert schedule._maybe_compute_loss(fake_stage(0), 1, [2], 0, None) is None
    assert schedule._losses == []


def test_a_loss_needs_a_function():
    schedule = ScheduleGPipe(fake_stage(0), 2)
    schedule._losses = []

    assert schedule._maybe_compute_loss(fake_stage(0), 1, [2], 0, None) is None


def test_a_loss_needs_targets():
    schedule = ScheduleGPipe(
        fake_stage(0), 2, loss_fn=lambda output, target: output
    )
    schedule._losses = []

    assert schedule._maybe_compute_loss(fake_stage(0), 1, None, 0, None) is None


def test_a_computed_loss_is_recorded():
    last_stage = fake_stage(0, is_last=True)
    schedule = ScheduleGPipe(
        last_stage, 2, loss_fn=lambda output, target: output + target
    )
    schedule._losses = []

    assert schedule._maybe_compute_loss(last_stage, 1, [2], 0, None) == 3
    assert schedule._losses == [3]


def test_keyword_arguments_reach_the_loss():
    last_stage = fake_stage(0, is_last=True)
    schedule = ScheduleGPipe(
        last_stage,
        1,
        loss_fn=lambda output, target, scale=1: (output + target) * scale,
    )
    schedule._losses = []

    loss = schedule._maybe_compute_loss(
        last_stage, 1, [2], 0, {"scale": 10}
    )

    assert loss == 30


def test_a_recorded_loss_is_retrieved_by_index():
    last_stage = fake_stage(0, is_last=True)
    schedule = ScheduleGPipe(last_stage, 2)
    schedule._losses = [7, 8]

    assert schedule._maybe_get_loss(last_stage, 0) == 7
    assert schedule._maybe_get_loss(last_stage, 5) is None
    assert schedule._maybe_get_loss(fake_stage(0), 0) is None


def test_losses_are_exported_only_from_the_last_stage():
    last_stage = fake_stage(0, is_last=True)
    schedule = ScheduleGPipe(last_stage, 3)
    schedule._losses = [1, 2, 3]
    collected = []

    schedule._update_losses([last_stage], collected)

    assert collected == [1, 2, 3]
    assert schedule._losses == []


def test_a_missing_loss_is_reported():
    last_stage = fake_stage(0, is_last=True)
    schedule = ScheduleGPipe(last_stage, 3)
    schedule._losses = [1]

    with pytest.raises(RuntimeError, match="expected 3 losses, got 1"):
        schedule._update_losses([last_stage], [])


def test_an_intermediate_stage_does_not_export_losses():
    schedule = ScheduleGPipe(fake_stage(0), 2)
    schedule._losses = [9]
    collected = []

    schedule._update_losses([fake_stage(0)], collected)

    assert collected == []
    assert schedule._losses == []


def test_warmup_is_skipped_without_an_initialized_group_and_metadata():
    schedule = ScheduleGPipe(fake_stage(0), 2)

    # Plain objects carry no pipeline metadata and no process group runs in
    # this suite, so the warmup returns without touching the stages.
    assert schedule._warmup_p2p([object()], False, None) is None


# --- stage argument normalisation ------------------------------------------

def test_stage_arguments_are_normalised_to_tuples():
    assert schedules_module._normalize_stage_args(1) == (1,)
    assert schedules_module._normalize_stage_args([1, 2]) == (1, 2)
    assert schedules_module._normalize_stage_args((1, 2)) == (1, 2)


# --- reduction scheduling --------------------------------------------------

@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        (_ComputationType.BACKWARD_WEIGHT, True),
        (_ComputationType.FULL_BACKWARD, True),
        (_ComputationType.FORWARD, False),
        (_ComputationType.BACKWARD_INPUT, False),
        (_ComputationType.REDUCE_GRAD, False),
    ],
)
def test_requires_reduce_grad_is_read_from_the_computation_kind(kind, expected):
    assert schedules_module._requires_reduce_grad(kind) is expected


def test_add_reduce_grad_validates_the_microbatch_count():
    with pytest.raises(ValueError, match="must be positive"):
        schedules_module._add_reduce_grad([], 0)


def test_add_reduce_grad_keeps_placeholder_actions():
    assert schedules_module._add_reduce_grad([None], 2) == [None]


def test_add_reduce_grad_is_inserted_after_the_last_microbatch():
    first = _Action(3, _ComputationType.BACKWARD_WEIGHT, 0)
    second = _Action(3, _ComputationType.BACKWARD_WEIGHT, 1)

    actions = schedules_module._add_reduce_grad([first, second], 2)

    assert actions[:2] == [first, second]
    assert actions[2] == _Action(3, _ComputationType.REDUCE_GRAD, None)


def test_add_reduce_grad_reads_the_leaves_of_composite_actions():
    inner = _Action(4, _ComputationType.FULL_BACKWARD, 0)
    composite = _Action(-1, _ComputationType.OVERLAP_F_B, None, (inner,))

    actions = schedules_module._add_reduce_grad([composite], 1)

    assert actions[0] is composite
    assert actions[1] == _Action(4, _ComputationType.REDUCE_GRAD, None)


# --- point-to-point batching ----------------------------------------------

class FakePeerGroup:
    def __init__(self, name=None):
        self.group_name = name


class FakeOperation:
    def __init__(self, group, op, tensor, tag=0, peer=None, group_peer=None):
        self.group = group
        self.op = op
        self.tensor = tensor
        self.tag = tag
        self.peer = peer
        self.group_peer = group_peer


def test_batch_p2p_without_operations_returns_empty():
    assert schedules_module._batch_p2p([]) == []


def test_batch_p2p_batches_isend_operations(monkeypatch):
    calls = []

    def isend(tensor, group=None, tag=0, group_dst=None):
        calls.append((tensor, tag))
        return tensor if tensor != "skip" else None

    monkeypatch.setattr(schedules_module.dist, "isend", isend)
    group = FakePeerGroup("only")
    operations = [
        FakeOperation(group, isend, "first"),
        FakeOperation(group, isend, "skip"),
    ]

    works = schedules_module._batch_p2p(operations)

    assert works == ["first"]
    assert calls == [("first", 0), ("skip", 0)]


def test_batch_p2p_batches_irecv_operations(monkeypatch):
    def irecv(tensor, group=None, tag=0, group_src=None):
        return tensor

    monkeypatch.setattr(schedules_module.dist, "irecv", irecv)
    group = FakePeerGroup("only")
    operations = [
        FakeOperation(group, irecv, "first"),
        FakeOperation(group, irecv, "second"),
    ]

    assert schedules_module._batch_p2p(operations) == ["first", "second"]


def test_batch_p2p_delegates_mixed_operations(monkeypatch):
    def isend(tensor, **kwargs):
        return tensor

    def irecv(tensor, **kwargs):
        return tensor

    monkeypatch.setattr(schedules_module.dist, "isend", isend)
    monkeypatch.setattr(schedules_module.dist, "irecv", irecv)
    monkeypatch.setattr(
        schedules_module.dist, "batch_isend_irecv", lambda operations: ["batched"]
    )
    group = FakePeerGroup("only")
    operations = [
        FakeOperation(group, isend, "first"),
        FakeOperation(group, irecv, "second"),
    ]

    assert schedules_module._batch_p2p(operations) == ["batched"]


def test_batch_p2p_recurses_over_multiple_groups(monkeypatch):
    def isend(tensor, group=None, tag=0, group_dst=None):
        return tensor

    monkeypatch.setattr(schedules_module.dist, "isend", isend)
    operations = [
        FakeOperation(FakePeerGroup("b"), isend, "second"),
        FakeOperation(FakePeerGroup("a"), isend, "first"),
    ]

    assert schedules_module._batch_p2p(operations) == ["first", "second"]


def test_sorted_batch_p2p_groups_works_by_peer(monkeypatch):
    def isend(tensor, group=None, tag=0, group_dst=None):
        return tensor

    monkeypatch.setattr(schedules_module.dist, "isend", isend)
    group = FakePeerGroup("only")
    operations = [
        FakeOperation(group, isend, "second", peer=2),
        FakeOperation(group, isend, "first", peer=1),
    ]

    works_by_peer = schedules_module._sorted_batch_p2p(operations)

    assert sorted(works_by_peer) == [1, 2]
    assert works_by_peer[1] == ["first"]
    assert works_by_peer[2] == ["second"]


def test_wait_batch_p2p_waits_for_every_work():
    class Work:
        def __init__(self):
            self.called = False

        def wait(self):
            self.called = True

    works = [Work(), Work()]

    schedules_module._wait_batch_p2p(works)

    assert all(work.called for work in works)


def test_run_p2p_flattens_the_sorted_works(monkeypatch):
    def isend(tensor, group=None, tag=0, group_dst=None):
        return tensor

    monkeypatch.setattr(schedules_module.dist, "isend", isend)
    group = FakePeerGroup("only")
    operations = [
        FakeOperation(group, isend, "second", peer=2),
        FakeOperation(group, isend, "first", peer=1),
    ]

    assert schedules_module._run_p2p(operations) == ["first", "second"]
