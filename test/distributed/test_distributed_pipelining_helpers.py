"""Debug formatting and the pipeline schedule registry."""

import pytest

import tensorplay as tp
from tensorplay.distributed.pipelining._debug import (
    friendly_debug_info,
    map_debug_info,
)
from tensorplay.distributed.pipelining.schedules import (
    Schedule1F1B,
    ScheduleGPipe,
    ScheduleInterleaved1F1B,
    get_schedule_class,
)


# --- debug formatting ------------------------------------------------------


def test_a_tensor_is_described_by_shape_and_dtype():
    assert friendly_debug_info(tp.ones(2, 3)) == (
        "TensorBase(shape=(2, 3), dtype=tensorplay.float32)"
    )


def test_other_values_use_their_repr():
    assert friendly_debug_info(5) == "5"
    assert friendly_debug_info("text") == "'text'"


def test_debug_mapping_walks_nested_containers():
    mapped = map_debug_info({"a": tp.ones(2), "b": 1, "l": [tp.zeros(1)]})

    assert mapped["b"] == "1"
    assert mapped["a"].startswith("TensorBase(shape=(2,),")
    assert mapped["l"][0].startswith("TensorBase(shape=(1,),")


# --- schedule registry -----------------------------------------------------


@pytest.mark.parametrize(
    ("name", "schedule"),
    [
        ("1F1B", Schedule1F1B),
        ("GPipe", ScheduleGPipe),
        ("Interleaved1F1B", ScheduleInterleaved1F1B),
    ],
)
def test_schedule_names_resolve_to_their_class(name, schedule):
    assert get_schedule_class(name) is schedule


def test_schedule_lookup_is_case_insensitive():
    assert get_schedule_class("1f1b") is Schedule1F1B
    assert get_schedule_class("gpipe") is ScheduleGPipe


def test_an_unknown_schedule_name_is_rejected():
    with pytest.raises(ValueError, match="unknown pipeline schedule"):
        get_schedule_class("not-a-schedule")
