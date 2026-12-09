"""Flight-recorder trace model and dump analysis helpers."""

import argparse

import pytest

from tensorplay.distributed.flight_recorder.components import types, utils
from tensorplay.distributed.flight_recorder.components.types import (
    EntryState,
    Group,
    MatchInfo,
    MatchState,
    MatchStateRecord,
    Membership,
    Op,
    _shape,
)


# --- type metadata ---------------------------------------------------------

def test_a_named_tuple_description_lists_its_fields():
    info = __import__("tensorplay.distributed.flight_recorder.components.types", fromlist=["TypeInfo"]).TypeInfo.from_type(Group)

    assert info.name == "Group"
    assert [name for name, _ in info.fields] == ["id", "desc", "size"]


def test_match_info_names_the_state_and_culprit():
    matched = MatchInfo(MatchState.FULLY_MATCHED)
    failed = MatchInfo(MatchState.SIZE_OR_SYNTAX_MISMATCH, "sizes differ")

    assert str(matched) == "Error type: FULLY_MATCHED"
    assert str(failed) == "Error type: SIZE_OR_SYNTAX_MISMATCH, sizes differ"
    assert failed.culprit == "sizes differ"


# --- shape normalization ---------------------------------------------------

def test_shapes_are_normalized_to_nested_lists():
    assert _shape(None) is None
    assert _shape((2, 3)) == [[2, 3]]
    assert _shape([2, 3]) == [[2, 3]]
    assert _shape([[2], [3]]) == [[2], [3]]
    assert _shape("bad") is None


# --- entry state -----------------------------------------------------------

def test_an_empty_entry_uses_defaults():
    state = EntryState({}, {0})

    assert state.pg_name == "default"
    assert state.desc == "undefined"
    assert state.pg_desc == "default"
    assert state.profiling_name == "tp:unknown"
    assert state.collective_seq_id == 0
    assert state.p2p_seq_id == 0
    assert state.input_sizes is None
    assert state.collective_state == "completed"
    assert state.expected_ranks == {0}


def test_a_group_description_is_joined_to_its_name():
    state = EntryState({"process_group": ("g", "world")}, {0})

    assert state.pg_name == "g"
    assert state.pg_desc == "g:world"


def test_a_bare_group_name_is_kept():
    state = EntryState({"pg": "g"}, {0})

    assert state.pg_name == "g"
    assert state.pg_desc == "g"


def test_a_collective_name_gains_its_backend_prefix():
    assert EntryState({"profiling_name": "all_reduce"}, {0}).profiling_name == "tp:all_reduce"
    assert EntryState({"profiling_name": "nccl:all_reduce"}, {0}).profiling_name == "nccl:all_reduce"


def test_sequence_and_size_fields_are_read():
    state = EntryState(
        {
            "collective_seq_id": "3",
            "p2p_seq_id": "4",
            "record_id": "5",
            "input_sizes": [2, 3],
            "state": "scheduled",
            "frames": [{"name": "f"}],
        },
        {0},
    )

    assert state.collective_seq_id == 3
    assert state.p2p_seq_id == 4
    assert state.record_id == 5
    assert state.input_sizes == [[2, 3]]
    assert state.collective_state == "scheduled"
    assert state.collective_frames == [{"name": "f"}]


def test_an_entry_log_records_its_numbers_and_frames():
    messages = []

    class _Logger:
        def info(self, template, *args):
            messages.append(template % args if args else template)

    state = EntryState(
        {
            "collective_seq_id": 2,
            "record_id": 3,
            "process_group": ("g", "world"),
            "profiling_name": "nccl:all_reduce",
            "frames": [{"name": "f"}],
        },
        {0},
    )

    state.log(
        _Logger(),
        "sequence %s",
        lambda frames: "formatted",
        total_numel=(6, 6),
        errors=[(1, MatchInfo(MatchState.SIZE_OR_SYNTAX_MISMATCH))],
        missing_ranks={2},
    )

    text = "\n".join(messages)
    assert "sequence 2" in text
    assert "record id: 3" in text
    assert "group: g:world" in text
    assert "input numel: 6; output numel: 6" in text
    assert "missing ranks: [2]" in text
    assert "frames:\nformatted" in text


def test_an_entry_becomes_a_collective():
    state = EntryState(
        {
            "collective_seq_id": 7,
            "record_id": 7,
            "process_group": ("g", "world"),
            "profiling_name": "nccl:all_reduce",
            "input_sizes": [2],
            "output_sizes": [2],
        },
        {0, 1},
    )

    collective = state.to_collective(4)

    assert collective.id == 4
    assert collective.group_id == "g"
    assert collective.pass_check is True
    assert collective.collective_seq_id == 7
    assert collective.collective_name == "nccl:all_reduce"
    assert collective.expected_ranks == {0, 1}
    assert collective.type_of_mismatch is None


def test_a_mismatched_collective_keeps_the_other_rank_view():
    entry = {"collective_seq_id": 7, "record_id": 7}
    state = EntryState(entry, {0, 1})
    error = MatchInfo(MatchState.SIZE_OR_SYNTAX_MISMATCH, "sizes differ")

    collective = state.to_collective(
        1,
        errors=[(1, error)],
        idx_map={1: 0},
        all_entries={1: [{"collective_seq_id": 7, "record_id": 8}]},
    )

    assert collective.pass_check is False
    assert set(collective.mismatch_collectives) == {1}
    other = collective.mismatch_collectives[1]
    assert other.pass_check is False
    assert other.type_of_mismatch is error
    assert other.collective_seq_id == 7


def test_nccl_calls_consume_one_entry_per_rank():
    state = EntryState(
        {"process_group": ("g", "world"), "profiling_name": "nccl:all_reduce"},
        {0, 1},
    )
    entries = {0: [{"id": 1}, {"id": 2}], 1: [{"id": 3}, {"id": 4}]}

    calls = state.to_nccl_call(
        entries, {0: 0, 1: 0}, 10, collective_id=3
    )

    assert [(call.id, call.global_rank) for call in calls] == [(10, 0), (11, 1)]
    assert all(call.collective_id == 3 for call in calls)
    assert all(call.group_id == "g" for call in calls)
    assert entries[0] == [{"id": 2}]
    assert entries[1] == [{"id": 4}]


# --- operations ------------------------------------------------------------

def make_memberships():
    return {"g": {10, 11}}


def collective(name, **fields):
    event = {"profiling_name": name}
    event.update(fields)
    return Op(event, make_memberships(), "g")


def test_an_operation_splits_its_backend_and_type():
    op = collective("nccl:all_reduce")

    assert op.backend == "nccl"
    assert op.type == "all_reduce"
    assert op.pg_size == 2
    assert op.state == "completed"


def test_an_operation_without_a_backend_is_tp():
    op = collective("all_reduce")

    assert op.backend == "tp"
    assert op.type == "all_reduce"


def test_an_unknown_name_is_kept_as_the_type():
    op = collective("some_custom_collective")

    assert op.type == "some_custom_collective"


def test_a_send_resolves_its_peers_to_global_ranks():
    op = collective("send 0->1", input_sizes=[2], output_sizes=[])

    assert op.src == 0
    assert op.dst == 1
    assert op._src_g == 10
    assert op._dst_g == 11


def test_a_recv_resolves_its_peers_to_global_ranks():
    op = collective("recv 1<-0", input_sizes=[], output_sizes=[2])

    assert op.src == 0
    assert op.dst == 1
    assert op._src_g == 10
    assert op._dst_g == 11


def test_p2p_accessors_reject_collectives():
    op = collective("nccl:all_reduce")

    with pytest.raises(AssertionError, match="only for point-to-point"):
        op.src
    with pytest.raises(AssertionError, match="only for point-to-point"):
        op.dst


def test_an_operation_renders_its_shape_and_state():
    op = collective(
        "nccl:all_reduce", input_sizes=[2], state="scheduled"
    )

    assert repr(op) == "all_reduce(input_sizes=[[2]], state=scheduled)"
    assert "s=" in repr(collective("send 0->1"))


def test_input_and_output_dtypes_are_compared():
    first = collective("nccl:all_reduce", input_dtypes=["float32"])
    same = collective("nccl:all_reduce", input_dtypes=["float32"])
    different = collective("nccl:all_reduce", input_dtypes=["float64"])

    assert first.dtype_mismatch(same) is False
    assert first.dtype_mismatch(different) is True
    assert collective("nccl:all_reduce").dtype_mismatch(different) is False
    assert first.dtype_mismatch(collective("nccl:all_reduce")) is False


def test_gathered_numel_matches_a_full_shard_product():
    op = collective("nccl:all_gather")

    assert op._gathered_numel_matches([[2, 3]], [[3]]) is True
    assert op._gathered_numel_matches([[2, 3]], [[2]]) is False
    assert op._gathered_numel_matches(None, [[2]]) is True


def test_matching_collectives_require_equal_shapes_and_state():
    left = collective("nccl:all_reduce", input_sizes=[2], output_sizes=[2])
    same = collective("nccl:all_reduce", input_sizes=[2], output_sizes=[2])
    other_type = collective("nccl:all_gather", input_sizes=[2], output_sizes=[2])
    other_input = collective("nccl:all_reduce", input_sizes=[3], output_sizes=[2])
    other_output = collective("nccl:all_reduce", input_sizes=[2], output_sizes=[3])
    other_state = collective("nccl:all_reduce", input_sizes=[2], output_sizes=[2], state="scheduled")

    assert left.match(same).state is MatchState.FULLY_MATCHED
    assert left.match(other_type).state is MatchState.COLLECTIVE_TYPE_MISMATCH
    assert left.match(other_input).state is MatchState.SIZE_OR_SYNTAX_MISMATCH
    assert left.match(other_output).state is MatchState.SIZE_OR_SYNTAX_MISMATCH
    assert left.match(other_state).state is MatchState.COLLECTIVE_STATE_MISMATCH


def test_an_uneven_collective_leaves_sizes_undecided():
    left = collective("nccl:all_to_all", input_sizes=[2])
    right = collective("nccl:all_to_all", input_sizes=[3])

    assert left.match(right).state is MatchState.UNDECIDED


def test_a_collective_dtype_mismatch_is_named():
    left = collective("nccl:all_reduce", input_dtypes=["float32"])
    right = collective("nccl:all_reduce", input_dtypes=["float64"])

    info = left.match(right)

    assert info.state is MatchState.COLLECTIVE_DTYPE_MISMATCH
    assert info.culprit == "dtypes differ"


def test_a_point_to_point_pair_matches_only_across_the_direction():
    send = collective("send 0->1", input_sizes=[2], output_sizes=[2])
    recv = collective("recv 1<-0", input_sizes=[2], output_sizes=[2])

    assert send.match(recv).state is MatchState.FULLY_MATCHED
    assert recv.match(send).state is MatchState.FULLY_MATCHED
    assert send.match(send).state is MatchState.SIZE_OR_SYNTAX_MISMATCH


# --- formatting and versioning --------------------------------------------

def test_a_frame_renders_its_location():
    assert utils.format_frame({"name": "f", "filename": "a.py", "line": 3}) == "f at a.py:3"
    assert utils.format_frame({}) == "<unknown> at <unknown>:?"


def test_frames_are_joined_line_by_line():
    frames = [{"name": "a", "filename": "x", "line": 1}, {"name": "b", "filename": "y", "line": 2}]

    assert utils.format_frames(frames) == "a at x:1\nb at y:2"


def test_a_version_needs_two_components():
    assert utils.get_version_detail("2.6.0") == (2, 6)

    with pytest.raises(AssertionError, match="invalid trace version"):
        utils.get_version_detail("2")


def test_trace_versions_must_agree():
    utils.check_version({"0": "2.6", "1": "2.6"}, "2.6")

    with pytest.raises(AssertionError, match="trace versions differ"):
        utils.check_version({"0": "2.6", "1": "2.5"}, "2.6")


def test_missing_dump_files_are_reported():
    memberships = [Membership("g", 0), Membership("g", 1)]

    utils.check_no_missing_dump_files({0: [], 1: []}, memberships)
    with pytest.raises(AssertionError, match="missing trace files"):
        utils.check_no_missing_dump_files({0: []}, memberships)


# --- trace alignment -------------------------------------------------------

def test_repeated_stacks_share_an_id():
    entries = {
        0: [{"frames": [{"name": "a"}]}, {"frames": []}, {"frames": [{"name": "a"}]}],
        1: [{"frames": [{"name": "b"}]}],
    }

    result, stack_map = utils.add_stack_id_in_entries(entries)

    assert result[0][0]["stack_id"] == 0
    assert result[0][1]["stack_id"] == -1
    assert result[0][2]["stack_id"] == 0
    assert result[1][0]["stack_id"] == 1
    assert stack_map == {"[{'name': 'a'}]": 0, "[{'name': 'b'}]": 1}


def test_traces_are_trimmed_to_the_latest_start():
    entries = {
        0: [{"record_id": 1}, {"record_id": 3}, {"record_id": 4}],
        1: [{"record_id": 3}, {"record_id": 5}],
    }

    aligned = utils.align_trace_from_beginning(entries)

    assert aligned[0] == [{"record_id": 3}, {"record_id": 4}]
    assert aligned[1] == [{"record_id": 3}, {"record_id": 5}]


def test_an_empty_trace_is_returned_unchanged():
    assert utils.align_trace_from_beginning({}) == {}


# --- coalesced groups ------------------------------------------------------

def coalesced_entry(seq, name="nccl:coalesced", rank=0):
    return {
        "collective_seq_id": seq,
        "p2p_seq_id": seq,
        "profiling_name": name,
        "process_group": ("g", "undefined"),
    }


def test_a_coalesced_run_requires_a_coalesced_suffix():
    entries = [coalesced_entry(1), coalesced_entry(1)]

    assert len(utils.find_coalesced_group("g", entries, {}, 0)) == 2
    assert utils.find_coalesced_group("g", [coalesced_entry(1, "nccl:send"), coalesced_entry(1, "nccl:send")], {}, 0) == []


def test_a_single_entry_is_not_a_group():
    assert utils.find_coalesced_group("g", [coalesced_entry(1)], {}, 0) == []


def test_a_different_sequence_stops_the_run():
    entries = [coalesced_entry(1), coalesced_entry(1), coalesced_entry(2)]

    assert len(utils.find_coalesced_group("g", entries, {}, 0)) == 2


def test_entries_from_other_groups_are_ignored():
    foreign = coalesced_entry(1)
    foreign["process_group"] = ("other", "undefined")
    entries = [coalesced_entry(1), foreign, coalesced_entry(1)]
    guids = {("other", 0): "other"}

    assert len(utils.find_coalesced_group("g", entries, guids, 0)) == 2


def test_non_p2p_groups_can_opt_out_of_the_suffix_rule():
    entries = [coalesced_entry(1, "nccl:send"), coalesced_entry(1, "nccl:send")]

    assert len(utils.find_coalesced_group_with_non_p2p("g", entries, {}, 0)) == 2


def test_a_send_recv_pair_matches_inside_a_coalesced_group():
    events = {
        0: [(0, {"profiling_name": "send 0->1", "input_sizes": [2], "process_group": ("g", "undefined")})],
        1: [(0, {"profiling_name": "recv 1<-0", "output_sizes": [2], "process_group": ("g", "undefined")})],
    }

    assert utils.match_coalesced_groups(
        {rank: list(items) for rank, items in events.items()},
        2,
        {},
        {"g": {0, 1}},
        {},
    ) is True


def test_a_non_p2p_event_breaks_the_coalesced_match():
    events = {
        0: [(0, {"profiling_name": "nccl:all_reduce", "process_group": ("g", "undefined")})],
    }

    assert utils.match_coalesced_groups(events, 1, {}, make_memberships(), {}) is False


def test_a_missing_peer_breaks_the_coalesced_match():
    events = {
        0: [(0, {"profiling_name": "send 0->1", "input_sizes": [2], "process_group": ("g", "undefined")})],
        1: [(0, {"profiling_name": "send 1->0", "input_sizes": [2], "process_group": ("g", "undefined")})],
    }

    assert utils.match_coalesced_groups(events, 2, {}, make_memberships(), {}) is False


# --- mismatch bookkeeping --------------------------------------------------

def test_alltoall_sizes_must_balance():
    balanced = [
        {"input_sizes": [[2]], "output_sizes": [[2]]},
        {"input_sizes": [[2]], "output_sizes": [[2]]},
    ]
    unbalanced = [
        {"input_sizes": [[2]], "output_sizes": [[2]]},
        {"input_sizes": [[3]], "output_sizes": [[2]]},
    ]

    assert utils.check_size_alltoall(balanced) == (False, 4, 4)
    assert utils.check_size_alltoall(unbalanced) == (True, 5, 4)
    assert utils.check_size_alltoall([{}]) == (False, 0, 0)


def make_record(expected, other=None, entry=None):
    return MatchStateRecord(
        expected_ranks=set(expected),
        other_ranks=list(other if other is not None else expected),
        entry_state=entry or EntryState({}, expected),
        candidate_ranks=set(),
        candidate_idx={},
        found_ranks=set(),
        found_idx={},
        errors=set(),
    )


def test_a_matching_entry_is_found_on_every_rank():
    record = make_record({0, 1})
    entries = {
        0: [{"collective_seq_id": 2}],
        1: [{"collective_seq_id": 2}],
    }

    utils.check_current_entry_match(
        entries, {}, ("default", "undefined"), {"collective_seq_id": 2}, make_memberships(), {}, record
    )

    assert record.found_ranks == {0, 1}
    assert record.found_idx == {0: 0, 1: 0}
    assert record.errors == set()


def test_a_disagreeing_entry_becomes_a_candidate():
    record = make_record({0})
    entries = {
        0: [
            {
                "collective_seq_id": 2,
                "profiling_name": "nccl:all_reduce",
                "input_sizes": [3],
            }
        ]
    }

    utils.check_current_entry_match(
        entries,
        {},
        ("default", "undefined"),
        {
            "collective_seq_id": 2,
            "profiling_name": "nccl:all_reduce",
            "input_sizes": [2],
        },
        make_memberships(),
        {},
        record,
    )

    assert record.found_ranks == set()
    assert record.candidate_ranks == {0}
    assert record.candidate_idx == {0: 0}
    assert len(record.errors) == 1


def test_missing_ranks_count_against_a_dumped_group():
    record = make_record({0, 1})
    record.found_ranks = {0}
    mismatch = {"default": 0}

    utils.error_analysis({}, record, {0, 1}, 0, {}, mismatch, (2, 6), "default")

    assert mismatch["default"] == 1
    assert record.entry_state.missing_ranks == {1}


def test_missing_ranks_outside_the_dump_are_ignored():
    record = make_record({0, 1})
    record.found_ranks = {0}
    mismatch = {"default": 0}

    utils.error_analysis({}, record, {0}, 0, {}, mismatch, (2, 6), "default")

    assert mismatch["default"] == 0
    assert getattr(record.entry_state, "missing_ranks", None) is None


def test_a_full_candidate_set_is_promoted():
    record = make_record({0})
    record.candidate_ranks = {0}
    record.candidate_idx = {0: 0}
    mismatch = {"default": 0}

    utils.error_analysis({}, record, {0}, 0, {}, mismatch, (2, 6), "default")

    assert record.found_ranks == {0}
    assert record.candidate_ranks == set()
    assert mismatch["default"] == 0


def test_recorded_errors_count_as_a_mismatch():
    record = make_record({0})
    record.found_ranks = {0}
    record.errors = {(0, MatchInfo(MatchState.SIZE_OR_SYNTAX_MISMATCH))}
    mismatch = {"default": 0}

    utils.error_analysis({}, record, {0}, 0, {}, mismatch, (2, 6), "default")

    assert mismatch["default"] == 1


# --- entry printing --------------------------------------------------------

def test_entries_are_printed_one_row_per_rank(monkeypatch):
    messages = []
    monkeypatch.setattr(
        utils.logger.logger, "info", lambda *args: messages.append(args)
    )
    entries = {
        0: [{"collective_seq_id": 1, "profiling_name": "nccl:all_reduce"}],
        1: [{"collective_seq_id": 1, "profiling_name": "nccl:all_reduce"}],
    }
    args = argparse.Namespace(
        selected_ranks=None, pg_filters=None, print_stack_trace=False
    )

    utils.just_print_entries(entries, {}, make_memberships(), {}, args, {})

    assert entries == {0: [], 1: []}
    assert messages
    assert "Rank 0" in str(messages[0])
