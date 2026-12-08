"""Collective primitives with failure propagation and RNG state checks.

A one-rank group turns every broadcast and gather into a local round trip, so
the payload, the success flag and the exception wrapping are all observable.
"""

import logging

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.distributed.collective_utils import (
    SyncPayload,
    _check_rng_sync,
    _check_rng_sync_log,
    _summarize_ranks,
    all_gather,
    all_gather_object_enforce_type,
    broadcast,
)


@pytest.fixture(autouse=True)
def _process_group(single_rank_group):
    return single_rank_group


def _raise():
    raise ValueError("boom")


# --- rank summarisation ----------------------------------------------------


@pytest.mark.parametrize(
    "ranks,expected",
    [
        ([0], "0"),
        ([5], "5"),
        ([0, 1, 2], "0:3"),
        ([3, 1, 2], "1:4"),
        ([0, 2, 4], "0:6:2"),
        ([0, 3, 6, 9], "0:12:3"),
        ([0, 1, 3, 4], "0:2,3:5"),
        ([0, 1, 2, 4, 5, 6], "0:3,4:7"),
    ],
)
def test_ranks_are_summarised_as_ranges(ranks, expected):
    assert _summarize_ranks(ranks) == expected


def test_the_summary_input_is_not_mutated():
    ranks = [3, 1, 2]

    _summarize_ranks(ranks)

    assert ranks == [3, 1, 2]


def test_a_rank_summary_rejects_invalid_ranks():
    with pytest.raises(AssertionError, match="not contain duplicates"):
        _summarize_ranks([0, 0])
    with pytest.raises(AssertionError, match="all be positive"):
        _summarize_ranks([-1, 0])


# --- payload ---------------------------------------------------------------


def test_a_payload_defaults_to_no_exception():
    payload = SyncPayload(stage_name="stage", success=True, payload=3)

    assert payload.stage_name == "stage"
    assert payload.success is True
    assert payload.payload == 3
    assert payload.exception is None


# --- broadcast -------------------------------------------------------------


def test_a_broadcast_returns_the_rank_payload():
    assert broadcast(7) == 7
    assert broadcast(lambda: 9) == 9


def test_a_broadcast_round_trips_through_the_group():
    assert broadcast(7, pg=dist.group.WORLD) == 7
    assert broadcast(lambda: 9, pg=dist.group.WORLD) == 9


def test_a_failed_broadcast_without_a_payload_names_the_rank():
    with pytest.raises(RuntimeError, match="Rank 0 failed"):
        broadcast(None, success=False)


def test_a_failed_broadcast_rejects_a_payload():
    with pytest.raises(AssertionError, match="expected to be None"):
        broadcast(3, success=False)


def test_an_exception_from_the_callable_reaches_every_rank():
    with pytest.raises(RuntimeError, match="stage setup") as caught:
        broadcast(_raise, stage_name="setup", pg=dist.group.WORLD)

    assert isinstance(caught.value.__cause__, ValueError)
    assert "boom" in str(caught.value)


def test_an_exception_is_reported_without_a_group():
    with pytest.raises(RuntimeError, match="boom"):
        broadcast(_raise)


# --- all gather ------------------------------------------------------------


def test_the_gather_returns_one_entry_for_this_rank():
    assert all_gather(4) == [4]
    assert all_gather(lambda: 5) == [5]


def test_the_gather_round_trips_through_the_group():
    assert all_gather(4, pg=dist.group.WORLD) == [4]


def test_a_failed_gather_without_a_group_keeps_the_exception():
    with pytest.raises(RuntimeError, match="all_gather failed") as caught:
        all_gather(_raise)

    assert isinstance(caught.value.__cause__, ValueError)


def test_a_failed_gather_with_a_group_misroutes_the_cause():
    # The grouped failure path builds a ``(rank, exception)`` pair and then
    # uses that pair as the exception cause, which is not a throwable object.
    with pytest.raises(TypeError, match="causes must derive"):
        all_gather(_raise, pg=dist.group.WORLD)


def test_objects_are_gathered_with_a_type_check():
    objects = [None]

    all_gather_object_enforce_type(dist.group.WORLD, objects, 4)

    assert objects == [4]


# --- RNG synchronisation ---------------------------------------------------


def test_the_global_generator_is_in_sync_with_itself():
    assert _check_rng_sync(None, dist.group.WORLD) is None
    assert _check_rng_sync(None, None) is None


def test_a_cpu_generator_is_hashed_instead_of_the_global_state():
    generator = tp.Generator()
    generator.manual_seed(1234)

    assert _check_rng_sync(generator, dist.group.WORLD) is None


def test_a_non_cpu_generator_is_rejected():
    class _Device:
        type = "cuda"

    class _Generator:
        device = _Device()

    with pytest.raises(NotImplementedError, match="Unsupported generator device"):
        _check_rng_sync(_Generator(), dist.group.WORLD)


def test_a_single_digest_produces_no_desync_report():
    assert _check_rng_sync_log({7: {0}}, "hash") is None


def test_divergent_digests_are_logged_as_a_table(caplog):
    caplog.set_level(
        logging.ERROR, logger="tensorplay.distributed.collective_utils"
    )

    report = _check_rng_sync_log({7: {0, 1}, 8: {2}}, "hash")

    assert report is not None
    assert "Generator desync detected" in report
    assert "0:2" in report
    assert "Generator desync detected" in caplog.text
