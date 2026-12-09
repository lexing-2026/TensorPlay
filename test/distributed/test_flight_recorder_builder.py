"""Flight-recorder database construction from raw dumps."""

import argparse
import hashlib

import pytest

from tensorplay.distributed.flight_recorder.components import builder
from tensorplay.distributed.flight_recorder.components.types import (
    Group,
    MatchState,
    Membership,
    Traceback,
)


def config(desc="world", ranks=(0, 1)):
    return {"desc": desc, "ranks": repr(list(ranks))}


def all_reduce(**fields):
    event = {
        "process_group": ("g", "world"),
        "profiling_name": "nccl:all_reduce",
        "input_sizes": [2],
        "output_sizes": [2],
    }
    event.update(fields)
    return event


def make_args(**overrides):
    values = {
        "just_print_entries": False,
        "allow_incomplete_ranks": False,
        "mismatch_cap": 10,
        "verbose": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def make_groups():
    return builder.build_groups_memberships(
        {
            0: {"g": config()},
            1: {"g": config()},
        }
    )


# --- parsing helpers -------------------------------------------------------

def test_a_group_value_splits_into_name_and_description():
    assert builder._pg_parts(("g", "world")) == ("g", "world")
    assert builder._pg_parts(["g"]) == ("g", "undefined")
    assert builder._pg_parts("g") == ("g", "undefined")


def test_ranks_are_parsed_from_literals_and_lists():
    assert builder._ranks([1, 2]) == [1, 2]
    assert builder._ranks("[1, 2]") == [1, 2]
    assert builder._ranks("1,2") == [1, 2]


def test_an_event_group_defaults_to_the_default_group():
    assert builder._event_group({}) == ("default", "undefined")
    assert builder._event_group({"process_group": ("g", "world")}) == ("g", "world")
    assert builder._event_group({"pg": "g"}) == ("g", "undefined")


def test_an_event_is_normalized_with_defaults():
    event = builder._normalize_entry({"collective": "all_reduce", "id": 3})

    assert event["process_group"] == ("default", "undefined")
    assert event["profiling_name"] == "tp:all_reduce"
    assert event["collective_seq_id"] == 3
    assert event["p2p_seq_id"] == 3
    assert event["record_id"] == 3
    assert event["state"] == "completed"
    assert event["input_sizes"] == []
    assert event["output_sizes"] == []
    assert event["input_dtypes"] == []


def test_explicit_event_fields_are_preserved():
    event = builder._normalize_entry(
        {
            "profiling_name": "nccl:all_reduce",
            "collective_seq_id": 1,
            "p2p_seq_id": 2,
            "record_id": 3,
            "state": "scheduled",
            "input_sizes": [2],
        }
    )

    assert event["profiling_name"] == "nccl:all_reduce"
    assert event["collective_seq_id"] == 1
    assert event["p2p_seq_id"] == 2
    assert event["record_id"] == 3
    assert event["state"] == "scheduled"
    assert event["input_sizes"] == [2]


# --- group construction ----------------------------------------------------

def test_groups_and_memberships_are_built_from_configs():
    groups, group_map, memberships, membership_map, guids = make_groups()

    digest = hashlib.sha1(b"0,1").hexdigest()[:12]
    group_id = f"g:{digest}"
    assert len(groups) == 1
    assert groups[0] == Group(group_id, "world", 2)
    assert group_map[group_id] == groups[0]
    assert memberships == [
        Membership(group_id, 0),
        Membership(group_id, 1),
    ]
    assert membership_map[group_id] == {0, 1}
    assert guids == {("g", 0): group_id, ("g", 1): group_id}


def test_a_bare_rank_list_config_is_accepted():
    groups, _, memberships, _, _ = builder.build_groups_memberships(
        {0: {"g": [0, 1]}, 1: {"g": [0, 1]}}
    )

    assert groups[0].desc == "undefined"
    assert len(memberships) == 2


def test_a_group_is_only_listed_once():
    groups, _, memberships, _, _ = builder.build_groups_memberships(
        {0: {"g": config()}, 1: {"g": config()}, 2: {"g": config(ranks=(0, 1))}}
    )

    assert len(groups) == 1
    assert len(memberships) == 2


def test_an_inconsistent_group_description_is_rejected():
    with pytest.raises(AssertionError, match="inconsistent group definition"):
        builder.build_groups_memberships(
            {0: {"g": config(desc="world")}, 1: {"g": config(desc="other")}}
        )


# --- derived configuration -------------------------------------------------

def test_group_configuration_is_derived_from_events():
    entries = {
        0: [{"process_group": ("g", "world")}, {"process_group": ("g", "world")}],
        1: [{"process_group": ("g", "world")}],
    }

    derived = builder._derive_pg_config(entries)

    assert derived[0] == {"g": {"desc": "world", "ranks": "[0, 1]"}}
    assert derived[1] == {"g": {"desc": "world", "ranks": "[0, 1]"}}


# --- collective matching ---------------------------------------------------

def build(entries, memberships=None, mismatch_cap=10):
    groups, _, _, membership_map, guids = make_groups()
    return builder.build_collectives(
        entries,
        {group.id: group for group in groups},
        membership_map if memberships is None else memberships,
        guids,
        "2.6",
        mismatch_cap,
    )


def test_matching_ranks_form_one_collective():
    tracebacks, collectives, calls = build(
        {0: [all_reduce()], 1: [all_reduce()]}
    )

    # An absent frame list is still stringified, so one traceback is stored.
    assert tracebacks == [Traceback(0, "[]")]
    assert len(collectives) == 1
    assert collectives[0].pass_check is True
    assert collectives[0].expected_ranks == {0, 1}
    assert len(calls) == 2
    assert {(call.global_rank, call.collective_id) for call in calls} == {
        (0, 0),
        (1, 0),
    }


def test_matching_collectives_are_paired_by_sequence():
    events = {
        0: [all_reduce(collective_seq_id=1), all_reduce(collective_seq_id=2)],
        1: [all_reduce(collective_seq_id=1), all_reduce(collective_seq_id=2)],
    }

    _, collectives, calls = build(events)

    assert [item.collective_seq_id for item in collectives] == [1, 2]
    assert len(calls) == 4


def test_a_shape_mismatch_is_recorded():
    _, collectives, calls = build(
        {
            0: [all_reduce()],
            1: [all_reduce(input_sizes=[3])],
        }
    )

    collective = collectives[0]
    assert collective.pass_check is False
    assert set(collective.mismatch_collectives) == {1}
    assert collective.mismatch_collectives[1].type_of_mismatch.state is MatchState.SIZE_OR_SYNTAX_MISMATCH
    assert {call.collective_id for call in calls} == {None}


def test_a_missing_rank_is_attached_to_the_collective():
    _, collectives, calls = build({0: [all_reduce()]})

    assert collectives[0].missing_ranks == {1}
    assert len(calls) == 1
    assert calls[0].global_rank == 0


def test_a_traceback_is_recorded_once():
    frames = [{"name": "f", "filename": "a.py", "line": 1}]
    events = {
        0: [all_reduce(frames=frames), all_reduce(frames=frames)],
        1: [all_reduce(frames=frames), all_reduce(frames=frames)],
    }

    tracebacks, collectives, calls = build(events)

    assert len(tracebacks) == 1
    assert len(collectives) == 2
    assert all(call.traceback_id == 0 for call in calls)


def test_the_mismatch_cap_stops_the_analysis():
    events = {
        0: [all_reduce(collective_seq_id=1), all_reduce(collective_seq_id=2)],
        1: [
            all_reduce(collective_seq_id=1, input_sizes=[3]),
            all_reduce(collective_seq_id=2, input_sizes=[3]),
        ],
    }

    _, collectives, _ = build(events, mismatch_cap=0)

    assert len(collectives) == 1


def test_an_uneven_collective_is_accepted():
    events = {
        0: [all_reduce(profiling_name="nccl:all_to_all")],
        1: [all_reduce(profiling_name="nccl:all_to_all", input_sizes=[3])],
    }

    _, collectives, _ = build(events)

    assert collectives[0].pass_check is True


# --- world-size transformation --------------------------------------------

def test_rank_groups_are_rebased_to_the_local_window():
    details = {
        "a": {
            "rank": 2,
            "pg_config": {
                "g": {"desc": "default_pg", "ranks": "[0, 1]"},
                "h": {"desc": "other", "ranks": "[0, 1]"},
            },
        }
    }
    original = details["a"]["pg_config"]["g"]["ranks"]

    result = builder.transform_ft(details, 2)

    assert result["a"]["pg_config"]["g"]["ranks"] == "[2, 3]"
    assert result["a"]["pg_config"]["h"]["ranks"] == "[0, 1]"
    assert details["a"]["pg_config"]["g"]["ranks"] == original


def test_a_non_positive_group_size_is_rejected():
    with pytest.raises(ValueError, match="must be positive"):
        builder.transform_ft({}, 0)


# --- database assembly -----------------------------------------------------

def dump(rank, **fields):
    value = {
        "rank": rank,
        "entries": [all_reduce(record_id=0)],
        "version": "2.6",
        "pg_config": {"g": config()},
    }
    value.update(fields)
    return value


def test_a_database_is_assembled_from_dumps():
    database = builder.build_db(
        {"rank0": dump(0), "rank1": dump(1)}, make_args(), "2.6"
    )

    assert len(database.groups) == 1
    assert len(database.memberships) == 2
    assert len(database.collectives) == 1
    assert len(database.ncclcalls) == 2
    assert database.tracebacks == [Traceback(0, "[]")]


def test_a_version_mismatch_is_rejected():
    with pytest.raises(AssertionError, match="trace versions differ"):
        builder.build_db(
            {"rank0": dump(0, version="2.5"), "rank1": dump(1)}, make_args(), "2.6"
        )


def test_a_missing_rank_dump_is_rejected():
    with pytest.raises(AssertionError, match="missing trace files"):
        builder.build_db({"rank0": dump(0)}, make_args(), "2.6")


def test_incomplete_ranks_can_be_allowed():
    database = builder.build_db(
        {"rank0": dump(0)}, make_args(allow_incomplete_ranks=True), "2.6"
    )

    assert len(database.collectives) == 1
    assert database.collectives[0].missing_ranks == {1}


def test_raw_entry_output_bypasses_the_analysis(monkeypatch):
    captured = []
    monkeypatch.setattr(
        builder, "just_print_entries", lambda *args: captured.append(args)
    )

    database = builder.build_db(
        {"rank0": dump(0), "rank1": dump(1)},
        make_args(just_print_entries=True),
        "2.6",
    )

    assert captured
    assert database.collectives == []
    assert database.ncclcalls == []


def test_group_configuration_is_derived_when_absent():
    entries = {
        "rank0": {"rank": 0, "entries": [all_reduce()], "version": "2.6", "pg_config": {}},
        "rank1": {"rank": 1, "entries": [all_reduce()], "version": "2.6", "pg_config": {}},
    }

    database = builder.build_db(entries, make_args(), "2.6")

    assert len(database.groups) == 1
    assert len(database.memberships) == 2
    assert len(database.collectives) == 1
