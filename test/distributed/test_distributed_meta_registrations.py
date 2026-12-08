"""Identifier generation and stand-ins for collectives during fake tracing.

The meta functions only need to return a work handle (and sometimes the first
argument), so the table is checked entry by entry.
"""

import pytest

from tensorplay.distributed import _meta_registrations as meta


# --- identifiers -----------------------------------------------------------


def test_identifiers_are_unique_and_in_range():
    first = meta.generate_unique_id()
    second = meta.generate_unique_id()

    assert 1 <= first <= 1_000_000_000
    assert 1 <= second <= 1_000_000_000
    assert first != second


def test_an_identifier_already_used_is_skipped(monkeypatch):
    monkeypatch.setattr(meta, "_used_ids", set())
    sequence = iter([5, 5, 6])
    monkeypatch.setattr(meta.random, "randint", lambda low, high: next(sequence))

    assert meta.generate_unique_id() == 5
    assert meta.generate_unique_id() == 6


# --- work handles ----------------------------------------------------------


def test_a_fake_work_handle_is_always_complete():
    work = meta._FakeWork()

    assert work.is_completed() is True
    assert work.wait() is True
    assert work.wait(timeout=1) is True
    assert isinstance(work.seq_id, int)


def test_fake_work_handles_get_distinct_identifiers():
    first = meta._FakeWork()
    second = meta._FakeWork()

    assert first.seq_id != second.seq_id


def test_create_fakework_can_return_the_first_argument():
    work = meta.create_fakework((7,))

    assert work[0] == 7
    assert isinstance(work[1], meta._FakeWork)


def test_create_fakework_can_return_only_the_handle():
    work = meta.create_fakework((7,), return_first_arg=False)

    assert isinstance(work, meta._FakeWork)


# --- meta function table ---------------------------------------------------


RETURNING_ARGUMENT = [
    "broadcast_",
    "allreduce_",
    "allgather_",
    "_allgather_base_",
    "reduce_scatter_",
    "_reduce_scatter_base_",
    "scatter_",
    "alltoall_",
]

RETURNING_HANDLE = [
    "reduce_",
    "gather_",
    "alltoall_base_",
    "barrier",
    "send",
    "recv_",
    "recv_any_source_",
]


@pytest.mark.parametrize("name", RETURNING_ARGUMENT)
def test_a_meta_collective_returns_the_argument_and_a_handle(name):
    result = meta._META_FUNCTIONS[name](9)

    assert result[0] == 9
    assert isinstance(result[1], meta._FakeWork)


@pytest.mark.parametrize("name", RETURNING_HANDLE)
def test_a_meta_collective_returns_only_a_handle(name):
    assert isinstance(meta._META_FUNCTIONS[name](9), meta._FakeWork)


def test_the_monitored_barrier_returns_nothing():
    assert meta._META_FUNCTIONS["monitored_barrier_"](9) is None


def test_the_table_covers_every_collective_name():
    assert set(meta._META_FUNCTIONS) == set(RETURNING_ARGUMENT + RETURNING_HANDLE) | {
        "monitored_barrier_"
    }
