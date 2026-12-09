"""Functional collectives: eager completion, async wrapping and shape helpers.

These checks exercise the configuration-independent helpers of the functional
frontend with light-weight async stand-ins.
"""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed import _functional_collectives as fc


class FakeWork:
    def __init__(self, result=True):
        self.result = result
        self.timeout = None

    def wait(self, timeout=None):
        self.timeout = timeout
        return self.result


# --- collective capture ----------------------------------------------------

def test_capturing_short_circuits_outside_a_trace(monkeypatch):
    monkeypatch.setattr(fc, "capturing", lambda: False)

    assert fc._capture_collective("target", tp.ones(2), None) is None


def test_capturing_ignores_non_proxy_values(monkeypatch):
    monkeypatch.setattr(fc, "capturing", lambda: True)
    monkeypatch.setattr(fc, "Proxy", type("Proxy", (), {}))

    assert fc._capture_collective("target", tp.ones(2), None) is None


def test_capturing_records_a_proxy_collective(monkeypatch):
    recorded = []
    monkeypatch.setattr(fc, "capturing", lambda: True)
    monkeypatch.setattr(fc, "Proxy", type("Proxy", (), {}))
    proxy = fc.Proxy()
    monkeypatch.setattr(
        fc, "_resolve_group_or_none", lambda group: SimpleNamespace(group_name="group")
    )
    monkeypatch.setattr(
        fc,
        "capture_call",
        lambda target, inputs, meta: recorded.append((target, inputs, meta)) or "node",
    )

    result = fc._capture_collective("target", proxy, None)

    assert result == "node"
    assert recorded == [("target", (proxy,), {"group": "group"})]


def test_capturing_requires_an_initialized_group(monkeypatch):
    monkeypatch.setattr(fc, "capturing", lambda: True)
    monkeypatch.setattr(fc, "Proxy", type("Proxy", (), {}))
    monkeypatch.setattr(fc, "_resolve_group_or_none", lambda group: None)

    with pytest.raises(RuntimeError, match="no initialized process group"):
        fc._capture_collective("target", fc.Proxy(), None)


# --- eager results ---------------------------------------------------------

def test_eager_result_waits_for_completion(monkeypatch):
    tensor = object()
    monkeypatch.setattr(fc, "wait_tensor", lambda value: ("waited", value))

    assert fc._eager_result(tensor) == ("waited", tensor)


# --- asynchronous wrapping -------------------------------------------------

def test_attach_async_without_work_returns_the_tensor():
    tensor = tp.ones(2)

    assert fc._attach_async(tensor, None) is tensor


def test_attach_async_ignores_non_tensors():
    value = object()

    assert fc._attach_async(value, FakeWork()) is value


def test_attach_async_wraps_a_base_tensor():
    tensor = tp.ones(2)
    work = FakeWork()

    result = fc._attach_async(tensor, work)

    assert result is tensor
    assert type(result) is fc.AsyncCollectiveTensor
    assert result._tp_collective_work is work
    assert result._tp_collective_completed is False
    assert result.completed is False


def test_attach_async_keeps_an_existing_async_tensor():
    tensor = fc._attach_async(tp.ones(2), FakeWork())

    assert fc._attach_async(tensor, FakeWork()) is tensor


def test_work_tensors_wraps_every_tensor():
    work = FakeWork()
    tensors = [tp.ones(2), tp.zeros(3)]

    results = fc._work_tensors(tensors, work)

    assert all(type(result) is fc.AsyncCollectiveTensor for result in results)


# --- async tensor completion ----------------------------------------------

def test_trigger_wait_completes_the_work():
    work = FakeWork()
    tensor = fc._attach_async(tp.ones(2), work)

    result = tensor.wait()

    assert result is tensor
    assert tensor._tp_collective_completed is True
    assert tensor._tp_collective_work is None


def test_trigger_wait_passes_the_timeout():
    work = FakeWork()
    tensor = fc._attach_async(tp.ones(2), work)

    tensor.trigger_wait(timeout=7)

    assert work.timeout == 7


def test_trigger_wait_times_out():
    work = FakeWork(result=False)
    tensor = fc._attach_async(tp.ones(2), work)

    with pytest.raises(TimeoutError, match="timed out"):
        tensor.wait()


def test_tolist_triggers_the_wait():
    tensor = fc._attach_async(tp.ones(2), FakeWork())

    assert tensor.tolist() == [1.0, 1.0]


# --- walking and mapping ---------------------------------------------------

def test_walk_async_collects_async_values():
    async_tensor = fc._attach_async(tp.ones(2), FakeWork())
    plain = tp.zeros(2)

    found = list(fc._walk_async({"a": [async_tensor, plain], "b": async_tensor}))

    assert found == [async_tensor, async_tensor]


def test_map_tensor_result_transforms_nested_values():
    marker = tp.zeros(2)
    async_tensor = fc._attach_async(tp.ones(2), FakeWork())

    result = fc._map_tensor_result(
        (async_tensor, 1, [async_tensor]), lambda value: marker
    )

    assert result[0] is marker
    assert result[1] == 1
    assert result[2][0] is marker


def test_map_tensor_result_does_not_walk_dictionaries():
    async_tensor = fc._attach_async(tp.ones(2), FakeWork())

    # Mappings are not walked by this helper; the tensor is returned as-is.
    result = fc._map_tensor_result({"a": async_tensor}, lambda value: tp.zeros(2))

    assert result["a"] is async_tensor


# --- shape helpers ---------------------------------------------------------

def test_gather_views_split_the_leading_dimension():
    output = tp.tensor(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
            [10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0],
            [16.0, 17.0, 18.0],
        ]
    )
    input_tensor = tp.ones(2, 3)

    views = fc._gather_views(output, input_tensor, 3)

    assert [view.tolist() for view in views] == [
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
        [[13.0, 14.0, 15.0], [16.0, 17.0, 18.0]],
    ]


def test_gather_views_of_scalars_are_scalars():
    output = tp.tensor([1.0, 2.0, 3.0])

    views = fc._gather_views(output, tp.tensor(0.0), 3)

    assert [view.item() for view in views] == [1.0, 2.0, 3.0]


def test_gather_output_shape_multiplies_the_first_dimension():
    assert fc._gather_output_shape_from_shape((2, 3), 4) == [8, 3]
    assert fc._gather_output_shape_from_shape((), 4) == [4]


def test_split_gather_output_undoes_the_multiplication():
    output = tp.tensor(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
            [10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0],
            [16.0, 17.0, 18.0],
        ]
    )

    views = fc._split_gather_output(output, (2, 3), 3)

    assert [view.tolist() for view in views] == [
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
        [[13.0, 14.0, 15.0], [16.0, 17.0, 18.0]],
    ]


def test_all_gather_shape():
    assert fc._all_gather_shape((2, 3), 4) == (8, 3)
    assert fc._all_gather_shape((), 4) == (4,)


def test_reduce_scatter_shape():
    assert fc._reduce_scatter_shape((8, 3), 4) == (2, 3)


def test_split_sizes_validates_length_against_group_size():
    with pytest.raises(ValueError, match="one entry per rank"):
        fc._split_sizes([2], 2, "input_split_sizes")


def test_split_sizes_rejects_negative_entries():
    with pytest.raises(ValueError, match="non-negative"):
        fc._split_sizes([2, -1], 2, "input_split_sizes")


def test_split_sizes_accepts_none_and_positive_lists():
    assert fc._split_sizes(None, 2, "input_split_sizes") is None
    assert fc._split_sizes(["2", 3], 2, "input_split_sizes") == [2, 3]


# --- group resolution ------------------------------------------------------

def test_resolve_group_or_none_swallows_errors(monkeypatch):
    monkeypatch.setattr(fc, "_resolve_group", lambda group: (_ for _ in ()).throw(ValueError()))

    assert fc._resolve_group_or_none("group") is None


def test_resolve_group_or_none_returns_the_resolved_group(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(fc, "_resolve_group", lambda group: sentinel)

    assert fc._resolve_group_or_none("group") is sentinel


def test_p2p_and_coalesced_group_resolution_delegates(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(fc, "_resolve_group", lambda group: sentinel)

    assert fc._resolve_p2p_group("group") is sentinel
    assert fc._resolve_coalesced_group("group") is sentinel


# --- synchronous requests --------------------------------------------------

def test_require_sync_accepts_synchronous_requests():
    assert fc._require_sync(False) is None


def test_require_sync_rejects_asynchronous_requests():
    with pytest.raises(AssertionError, match="cannot return an asynchronous"):
        fc._require_sync(True)


# --- context manager -------------------------------------------------------

def test_allowing_inflight_collectives_restores_the_previous_flag():
    previous = getattr(fc._inflight_state, "allowed", False)

    with fc.allow_inflight_collective_as_graph_input_ctx(True):
        assert fc._inflight_state.allowed is True

    assert fc._inflight_state.allowed is previous