"""Small helpers of the process-group layer.

The suite covers the pieces that do not need several ranks: rank validation,
output-list checks, work handles, gradient bucketing and point-to-point
descriptor construction. Where a real group is useful the tests use the
one-rank fixture from ``conftest.py``.
"""

import datetime
import os
import warnings
from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed import distributed_core as dist

# --- stand-ins -------------------------------------------------------------


class FakeProcessGroup:
    """Duck-typed group exposing the rank queries helpers rely on."""

    def __init__(self, ranks):
        self.ranks = list(ranks)

    def size(self):
        return len(self.ranks)

    def global_rank(self, group_rank):
        return self.ranks[group_rank]

    def group_rank(self, global_rank):
        return self.ranks.index(global_rank)


class FakeEvent:
    def __init__(self, completed=False):
        self.completed = completed
        self.synchronized = 0

    def query(self):
        return self.completed

    def synchronize(self):
        self.synchronized += 1
        self.completed = True


class FakeWork:
    def __init__(self, completed=True, waited=True, source=3):
        self.completed = completed
        self.waited = waited
        self.source = source
        self.timeouts = []
        self.aborted = False

    def is_completed(self):
        return self.completed

    def wait(self, timeout=None):
        self.timeouts.append(timeout)
        return self.waited

    def source_rank(self):
        return self.source

    def abort(self):
        self.aborted = True


# --- device and reduction helpers -----------------------------------------


@pytest.mark.parametrize(
    ("device", "expected"),
    [
        ("cuda:0", "cuda"),
        ("CPU", "cpu"),
        ("xpu", "xpu"),
    ],
)
def test_device_type_uses_the_string_prefix(device, expected):
    assert dist._device_type(device) == expected


def test_device_type_prefers_the_type_attribute():
    device = type("Device", (), {"type": "cuda", "__str__": lambda self: "wrong"})()

    assert dist._device_type(device) == "cuda"


def test_device_type_splits_a_string_without_a_type_attribute():
    value = type("Device", (), {"__str__": lambda self: "CUDA:0"})()

    assert dist._device_type(value) == "cuda"


@pytest.mark.parametrize(
    "operation",
    [
        dist.ReduceOp.SUM,
        dist.ReduceOp.AVG,
        dist.ReduceOp.PREMUL_SUM,
        dist.ReduceOp.UNUSED,
    ],
)
def test_supports_complex_for_additive_integer_reductions(operation):
    assert dist.supports_complex(operation) is True


@pytest.mark.parametrize(
    "operation",
    [
        dist.ReduceOp.PRODUCT,
        dist.ReduceOp.MIN,
        dist.ReduceOp.MAX,
        dist.ReduceOp.BAND,
        dist.ReduceOp.BOR,
        dist.ReduceOp.BXOR,
    ],
)
def test_supports_complex_rejects_order_and_bitwise_reductions(operation):
    assert dist.supports_complex(operation) is False


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("sum", True),
        ("avg", True),
        ("product", False),
        ("min", False),
        ("max", False),
        ("band", False),
        ("unknown", True),
    ],
)
def test_supports_complex_reads_string_names(name, expected):
    assert dist.supports_complex(name) is expected


def test_supports_complex_calls_the_op_getter():
    operation = type("Operation", (), {"op": lambda self: dist.ReduceOp.PRODUCT})()

    assert dist.supports_complex(operation) is False


def test_supports_complex_defaults_to_true_for_unknown_values():
    assert dist.supports_complex(object()) is True


# --- process group surface -------------------------------------------------


def test_process_group_reports_its_ranks():
    group = dist.ProcessGroup([0, 1], "grp", backend="gloo")

    assert group.size() == 2
    assert group.group_size() == 2
    assert group.name() == "grp"
    assert group.ranks == [0, 1]


def test_process_group_rank_uses_the_global_rank():
    group = dist.ProcessGroup([0, 1], "grp")

    assert group.rank() == 0


def test_process_group_rank_requires_membership():
    group = dist.ProcessGroup([1, 2], "grp")

    with pytest.raises(ValueError):
        group.rank()


def test_process_group_rank_conversions():
    group = dist.ProcessGroup([2, 4, 6], "grp")

    assert group.global_rank(1) == 4
    assert group.group_rank(6) == 2


def test_process_group_repr_marks_an_uninitialized_group():
    group = dist.ProcessGroup([0, 1], "grp")

    assert repr(group).endswith("(uninitialized)")


def test_process_group_context_manager_returns_itself():
    group = dist.ProcessGroup([0], "grp")

    assert group.__enter__() is group
    assert group.__exit__(None, None, None) is False


def test_set_timeout_rejects_a_non_timedelta():
    group = dist.ProcessGroup([0], "grp")

    with pytest.raises(TypeError, match="datetime.timedelta"):
        group.set_timeout(1.0)


def test_set_timeout_rejects_negative_values():
    group = dist.ProcessGroup([0], "grp")

    with pytest.raises(ValueError, match="non-negative"):
        group.set_timeout(datetime.timedelta(seconds=-1))


def test_set_timeout_records_seconds():
    group = dist.ProcessGroup([0], "grp")

    group.set_timeout(datetime.timedelta(milliseconds=1500))

    assert group._timeout_s == 1.5


def test_retain_p2p_work_ignores_none():
    group = dist.ProcessGroup([0], "grp")

    assert group._retain_p2p_work(None) is None
    assert group._pending_p2p_works == []


def test_release_p2p_works_waits_for_incomplete_work():
    group = dist.ProcessGroup([0], "grp")
    work = FakeWork(completed=False)
    group._retain_p2p_work(work)

    group._release_p2p_works()

    assert work.timeouts == [None]
    assert group._pending_p2p_works == []


def test_release_p2p_works_skips_completed_work():
    group = dist.ProcessGroup([0], "grp")
    work = FakeWork(completed=True)
    work.wait = lambda: pytest.fail("completed work must not be waited")
    group._retain_p2p_work(work)

    group._release_p2p_works()

    assert group._pending_p2p_works == []


# --- work handles ----------------------------------------------------------


def test_work_completion_and_wait_run_done_once():
    event = FakeEvent(completed=True)
    calls = []
    work = dist.Work(event, done=lambda: calls.append(1), tensors=[1, 2])

    assert work.is_completed() is True
    assert work.wait() is True
    assert work.wait() is True
    assert calls == [1]
    assert work._result_tensors() == [1, 2]


def test_work_wait_synchronizes_the_event():
    event = FakeEvent(completed=False)
    work = dist.Work(event)

    assert work.is_completed() is False
    assert work.wait() is True
    assert event.synchronized == 1


def test_work_without_tensors_returns_an_empty_list():
    assert dist.Work(FakeEvent(completed=True))._result_tensors() == []


def test_work_source_rank_is_unknown():
    assert dist.Work(FakeEvent(completed=True))._source_rank() == -1


def test_work_abort_is_unavailable():
    with pytest.raises(RuntimeError, match="abort is unavailable"):
        dist.Work(FakeEvent(completed=True)).abort()


def test_work_get_future_completes_with_the_result_tensors():
    event = FakeEvent(completed=False)
    work = dist.Work(event, tensors=[1, 2])
    future = work.get_future()

    future.wait()

    assert future.done() is True
    assert future.value() == [1, 2]


def test_backend_work_reads_completion_and_timeout():
    backend = FakeWork(completed=True)
    work = dist._BackendWork(backend, tensors=[9])

    assert work.is_completed() is True
    assert work.wait() is True
    assert backend.timeouts == [-1]
    assert work._result_tensors() == [9]


def test_backend_work_converts_timedelta_timeouts():
    backend = FakeWork()
    work = dist._BackendWork(backend)

    work.wait(datetime.timedelta(milliseconds=250))

    assert backend.timeouts == [250]


def test_backend_work_passes_integer_timeouts_through():
    backend = FakeWork()
    work = dist._BackendWork(backend)

    work.wait(150)

    assert backend.timeouts == [150]


def test_backend_work_runs_done_only_when_completed():
    backend = FakeWork(completed=False, waited=False)
    calls = []
    work = dist._BackendWork(backend, done=lambda: calls.append(1))

    assert work.wait() is False
    assert calls == []
    backend.waited = True
    assert work.wait() is True
    assert calls == [1]


def test_backend_work_reads_the_source_rank():
    work = dist._BackendWork(FakeWork(source=4))

    assert work._source_rank() == 4


def test_backend_work_source_rank_falls_back_on_errors():
    backend = FakeWork()

    def fail():
        raise ValueError("no source")

    backend.source_rank = fail
    work = dist._BackendWork(backend)

    assert work._source_rank() == -1


def test_backend_work_without_a_source_rank():
    assert dist._BackendWork(object())._source_rank() == -1


def test_backend_work_aborts_the_underlying_work():
    backend = FakeWork()
    work = dist._BackendWork(backend)

    work.abort()

    assert backend.aborted is True


def test_backend_work_abort_falls_back_when_unsupported():
    with pytest.raises(RuntimeError, match="abort is unavailable"):
        dist._BackendWork(object()).abort()


def test_chained_work_waits_for_every_child():
    first = FakeWork(completed=True)
    second = FakeWork(completed=True)
    work = dist._ChainedWork([first, second])

    assert work.is_completed() is True
    assert work.wait(datetime.timedelta(milliseconds=500)) is True
    assert first.timeouts == [500]
    assert second.timeouts == [500]


def test_chained_work_returns_false_when_a_child_times_out():
    first = FakeWork(completed=True)
    second = FakeWork(completed=True, waited=False)
    work = dist._ChainedWork([first, second])

    assert work.wait(100) is False
    assert second.timeouts == [100]


def test_chained_work_without_a_timeout_uses_no_limit():
    backend = FakeWork(completed=True)
    work = dist._ChainedWork([backend])

    work.wait()

    assert backend.timeouts == [-1]


def test_chained_work_aborts_every_child_and_keeps_the_first_error():
    class Failing:
        def abort(self):
            raise RuntimeError("first failure")

    class Broken:
        def abort(self):
            raise RuntimeError("second failure")

    work = dist._ChainedWork([Failing(), Broken()])

    with pytest.raises(RuntimeError, match="first failure"):
        work.abort()


def test_cpu_finish_async_schedules_callbacks_on_wait():
    backend = FakeWork(completed=True)
    calls = []
    work = dist._cpu_finish(
        backend,
        restore=lambda: calls.append("restore"),
        extra=lambda: calls.append("extra"),
        async_op=True,
    )

    assert isinstance(work, dist._BackendWork)
    assert calls == []
    work.wait()
    assert calls == ["restore", "extra"]


def test_cpu_finish_sync_waits_and_runs_callbacks():
    backend = FakeWork(completed=True)
    calls = []

    result = dist._cpu_finish(
        backend,
        restore=lambda: calls.append("restore"),
        extra=lambda: calls.append("extra"),
    )

    assert result is None
    assert backend.timeouts == [-1]
    assert calls == ["restore", "extra"]


# --- finish helpers --------------------------------------------------------


def test_finish_sync_synchronizes_the_event():
    event = FakeEvent(completed=False)
    calls = []

    result = dist._finish(
        event,
        restore=lambda: calls.append("restore"),
        extra=lambda: calls.append("extra"),
    )

    assert result is None
    assert event.synchronized == 1
    assert calls == ["restore", "extra"]


def test_finish_async_runs_callbacks_from_done():
    event = FakeEvent(completed=False)
    calls = []

    work = dist._finish(
        event,
        restore=lambda: calls.append("restore"),
        extra=lambda: calls.append("extra"),
        async_op=True,
    )

    assert work.is_completed() is False
    assert calls == []
    work.wait()
    assert calls == ["restore", "extra"]


def test_finish_with_tensors_attaches_the_result():
    event = FakeEvent(completed=False)

    work = dist._finish_with_tensors(event, [1, 2], async_op=True)

    assert work.is_completed() is False
    work.wait()
    assert work._result_tensors() == [1, 2]


def test_finish_with_tensors_sync_returns_none():
    event = FakeEvent(completed=False)

    assert dist._finish_with_tensors(event, [1, 2]) is None
    assert event.synchronized == 1


# --- group helpers ---------------------------------------------------------


def test_rank_not_in_group_tracks_initialization():
    assert dist._rank_not_in_group(None) is True


def test_rank_not_in_group_special_member():
    assert dist._rank_not_in_group(dist.GroupMember.NON_GROUP_MEMBER) is True


def test_rank_not_in_group_accepts_the_world_group(single_rank_group):
    assert dist._rank_not_in_group(dist.group.WORLD) is False


def test_rank_not_in_group_rejects_unregistered_objects():
    assert dist._rank_not_in_group(object()) is True


def test_warn_not_in_group_emits_a_warning():
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")

        dist._warn_not_in_group("all_reduce")

    assert len(records) == 1
    assert "not supported" in str(records[0].message)


def test_world_group_rank_conversions_are_identities(single_rank_group):
    world = dist.group.WORLD

    assert dist.get_group_rank(world, 0) == 0
    assert dist.get_global_rank(world, 0) == 0


def test_registered_group_rank_conversions(monkeypatch):
    group = dist.ProcessGroup([2, 4, 6], "registered")
    monkeypatch.setitem(dist._groups, "registered", group)

    assert dist.get_group_rank(group, 4) == 1
    assert dist.get_global_rank(group, 2) == 6


def test_unregistered_group_rank_conversion_fails():
    group = dist.ProcessGroup([2, 4], "missing")

    with pytest.raises(ValueError, match="not registered"):
        dist.get_group_rank(group, 2)
    with pytest.raises(ValueError, match="not registered"):
        dist.get_global_rank(group, 0)


def test_group_rank_conversion_rejects_non_members(monkeypatch):
    group = dist.ProcessGroup([2, 4], "registered")
    monkeypatch.setitem(dist._groups, "registered", group)

    with pytest.raises(ValueError, match="not part of group"):
        dist.get_group_rank(group, 5)
    with pytest.raises(ValueError, match="not part of group"):
        dist.get_global_rank(group, 5)


def test_canonicalize_group_rank_defaults_to_the_first_rank():
    group = FakeProcessGroup([2, 4, 6])

    assert dist._canonicalize_group_rank(group) == (2, 0)


def test_canonicalize_group_rank_default_override():
    group = FakeProcessGroup([2, 4, 6])

    assert dist._canonicalize_group_rank(group, default=2) == (6, 2)


def test_canonicalize_group_rank_from_a_group_rank():
    group = FakeProcessGroup([2, 4, 6])

    assert dist._canonicalize_group_rank(group, group_rank=1) == (4, 1)


def test_canonicalize_group_rank_from_a_global_rank():
    group = FakeProcessGroup([2, 4, 6])

    assert dist._canonicalize_group_rank(group, global_rank=4) == (4, 1)


def test_canonicalize_group_rank_rejects_both_forms():
    group = FakeProcessGroup([2, 4, 6])

    with pytest.raises(ValueError, match="cannot specify both"):
        dist._canonicalize_group_rank(group, 2, 0)


def test_canonicalize_group_rank_rejects_out_of_range_ranks():
    group = FakeProcessGroup([2, 4, 6])

    with pytest.raises(ValueError, match="outside the process group"):
        dist._canonicalize_group_rank(group, group_rank=3)


def test_canonicalize_group_rank_rejects_bool_ranks():
    group = FakeProcessGroup([2, 4, 6])

    with pytest.raises(ValueError, match="outside the process group"):
        dist._canonicalize_group_rank(group, group_rank=True)


def test_canonicalize_group_rank_requires_an_integer_global_rank():
    group = FakeProcessGroup([2, 4, 6])

    with pytest.raises(TypeError, match="must be an integer"):
        dist._canonicalize_group_rank(group, global_rank=4.0)


def test_validate_output_list_rejects_a_negative_destination():
    with pytest.raises(ValueError, match="-1"):
        dist._validate_output_list_for_rank(0, -1, None)


def test_validate_output_list_requires_outputs_on_the_destination():
    with pytest.raises(ValueError, match="must be specified"):
        dist._validate_output_list_for_rank(0, 0, None)
    with pytest.raises(ValueError, match="must be specified"):
        dist._validate_output_list_for_rank(0, 0, [])


def test_validate_output_list_rejects_outputs_off_the_destination():
    with pytest.raises(ValueError, match="must NOT be specified"):
        dist._validate_output_list_for_rank(1, 0, [object()])


def test_validate_output_list_accepts_valid_combinations():
    dist._validate_output_list_for_rank(0, 0, [object()])
    dist._validate_output_list_for_rank(1, 0, None)


def test_process_group_name_reads_the_attribute():
    assert dist._get_process_group_name(FakeProcessGroup([0])) == ""
    assert dist._get_process_group_name(type("G", (), {"group_name": "g"})) == "g"


def test_process_group_store_requires_initialization(monkeypatch):
    monkeypatch.setattr(dist, "_store_ref", [None])

    with pytest.raises(RuntimeError, match="No store available"):
        dist._get_process_group_store(object())


def test_process_group_store_returns_the_current_store(monkeypatch):
    monkeypatch.setattr(dist, "_store_ref", ["store"])

    assert dist._get_process_group_store(object()) == "store"


def test_parse_init_method_rejects_unknown_schemes():
    with pytest.raises(ValueError, match="Unsupported init_method"):
        dist._parse_init_method("unknown://host", 0, 1, 1.0)


def test_parse_init_method_requires_environment_variables(monkeypatch):
    monkeypatch.delenv("MASTER_ADDR", raising=False)
    monkeypatch.delenv("MASTER_PORT", raising=False)

    with pytest.raises(RuntimeError, match="env://"):
        dist._parse_init_method("env://", 0, 1, 1.0)


def test_parse_init_method_creates_a_file_store(tmp_path):
    store = dist._parse_init_method(f"file://{tmp_path / 'store'}", 0, 1, 1.0)

    assert type(store).__name__ == "FileStore"


def test_global_rank_reads_the_module_state(monkeypatch):
    monkeypatch.setattr(dist, "_rank_state", [7])

    assert dist._global_rank() == 7


def test_default_gloo_device_is_cached():
    first = dist._default_gloo_device()
    second = dist._default_gloo_device()

    assert first is second


def test_record_comm_pushes_and_pops_a_name():
    with dist.record_comm("all_reduce"):
        assert dist._current_comm_name() == "all_reduce"
    assert dist._current_comm_name() is None


def test_record_comm_nests_names():
    with dist.record_comm("outer"):
        with dist.record_comm("inner"):
            assert dist._current_comm_name() == "inner"
        assert dist._current_comm_name() == "outer"


def test_record_comm_rejects_non_string_names():
    with pytest.raises(TypeError, match="must be a string"):
        with dist.record_comm(5):
            pass


# --- gradient bucketing ----------------------------------------------------


class FakeTensor:
    def __init__(self, dtype, device, numel, element_size, sparse=False):
        self.dtype = dtype
        self.device = device
        self._numel = numel
        self._element_size = element_size
        self.is_sparse = sparse

    def numel(self):
        return self._numel

    def element_size(self):
        return self._element_size


def test_bucket_assignment_groups_by_size_limit():
    tensors = [
        FakeTensor("float32", "cpu", 10, 4),
        FakeTensor("float32", "cpu", 10, 4),
        FakeTensor("float64", "cpu", 10, 8),
    ]

    indices, limits = dist._compute_bucket_assignment_by_size(tensors, [80])

    assert indices == [[0, 1], [2]]
    assert limits == [80, 80]


def test_bucket_assignment_advances_the_size_limits():
    tensors = [
        FakeTensor("float32", "cpu", 10, 4),
        FakeTensor("float32", "cpu", 10, 4),
        FakeTensor("float64", "cpu", 10, 8),
    ]

    indices, limits = dist._compute_bucket_assignment_by_size(tensors, [40, 80])

    assert indices == [[0], [1], [2]]
    assert limits == [40, 80, 40]


def test_bucket_assignment_uses_explicit_tensor_indices():
    tensors = [FakeTensor("float32", "cpu", 10, 4)] * 3

    indices, _ = dist._compute_bucket_assignment_by_size(
        tensors, [80], tensor_indices=[5, 6, 7]
    )

    assert indices == [[5, 6], [7]]


def test_bucket_assignment_places_sparse_gradients_in_their_own_bucket():
    tensors = [FakeTensor("float32", "cpu", 20, 4)] * 3

    indices, limits = dist._compute_bucket_assignment_by_size(
        tensors, [80], expect_sparse_gradient=[False, True, False]
    )

    assert indices == [[0], [1], [2]]
    assert limits == [80, 0, 80]


def test_bucket_assignment_rejects_the_wrong_gradient_count():
    tensors = [FakeTensor("float32", "cpu", 10, 4)]

    with pytest.raises(AssertionError, match="invalid length"):
        dist._compute_bucket_assignment_by_size(
            tensors, [10], expect_sparse_gradient=[False, True]
        )


def test_bucket_assignment_rejects_empty_inputs():
    with pytest.raises(ValueError, match="must not be empty"):
        dist._compute_bucket_assignment_by_size([], [10])


def test_bucket_assignment_rejects_sparse_tensors():
    tensors = [FakeTensor("float32", "cpu", 1, 4, sparse=True)]

    with pytest.raises(RuntimeError, match="sparse"):
        dist._compute_bucket_assignment_by_size(tensors, [10])


def test_bucket_assignment_requires_enough_tensor_indices():
    tensors = [FakeTensor("float32", "cpu", 10, 4)] * 2

    with pytest.raises(IndexError):
        dist._compute_bucket_assignment_by_size(
            tensors, [80], tensor_indices=[0]
        )


def test_flatten_and_unflatten_round_trip():
    a = tp.arange(6).reshape(2, 3)
    b = tp.ones((2, 2))

    flat = dist._flatten_dense_tensors([a, b])
    outputs = dist._unflatten_dense_tensors(flat, [a, b])

    assert flat.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 1.0, 1.0, 1.0, 1.0]
    assert outputs[0].tolist() == a.tolist()
    assert outputs[1].tolist() == b.tolist()
    assert outputs[0].shape == (2, 3)


# --- collective helpers ----------------------------------------------------


def test_broadcast_coalesced_without_tensors_is_a_no_op():
    dist._broadcast_coalesced(None, [], 10)


def test_broadcast_coalesced_keeps_values(single_rank_group):
    a = tp.ones(3)
    b = tp.arange(4.0)

    dist._broadcast_coalesced(single_rank_group.group.WORLD, [a, b], 10)

    assert a.tolist() == [1.0, 1.0, 1.0]
    assert b.tolist() == [0.0, 1.0, 2.0, 3.0]


def test_verify_params_without_other_ranks(single_rank_group):
    assert (
        dist._verify_params_across_processes(
            single_rank_group.group.WORLD, [tp.ones(2)]
        )
        is True
    )
    assert dist._verify_params_across_processes(
        single_rank_group.group.WORLD, []
    ) is True


# --- gradient bucket -------------------------------------------------------


def test_grad_bucket_slices_gradients():
    buffer = tp.arange(10.0)
    bucket = dist.GradBucket(
        1, buffer, [0, 4], [4, 6], [[2, 2], [3, 2]], ["p0", "p1"], 3
    )

    assert bucket.index() == 1
    assert bucket.buffer().tolist() == buffer.tolist()
    assert bucket.parameters() == ["p0", "p1"]
    assert [g.tolist() for g in bucket.gradients()] == [
        [[0.0, 1.0], [2.0, 3.0]],
        [[4.0, 5.0], [6.0, 7.0], [8.0, 9.0]],
    ]


def test_grad_bucket_can_replace_the_buffer():
    bucket = dist.GradBucket(0, tp.arange(4.0), [0], [4], [[2, 2]], [], 1)

    bucket.set_buffer(tp.ones(4))

    assert bucket.buffer().tolist() == [1.0, 1.0, 1.0, 1.0]


def test_grad_bucket_marks_the_last_bucket():
    middle = dist.GradBucket(1, tp.arange(2.0), [0], [2], [[1, 2]], [], 3)
    last = dist.GradBucket(2, tp.arange(2.0), [0], [2], [[1, 2]], [], 3)

    assert middle.is_last() is False
    assert last.is_last() is True


# --- point to point --------------------------------------------------------


def test_check_op_accepts_isend_and_irecv():
    assert dist._check_op(dist.isend) is None
    assert dist._check_op(dist.irecv) is None


def test_check_op_rejects_other_functions():
    with pytest.raises(ValueError, match="Invalid ``op``"):
        dist._check_op(dist.send)


def test_check_p2p_op_list_accepts_an_empty_list():
    assert dist._check_p2p_op_list([]) is None


def test_check_p2p_op_list_rejects_non_p2p_entries():
    with pytest.raises(ValueError, match="Invalid ``p2p_op_list``"):
        dist._check_p2p_op_list([object()])
    with pytest.raises(ValueError, match="Invalid ``p2p_op_list``"):
        dist._check_p2p_op_list("not a list")


def test_p2p_op_requires_a_peer():
    with pytest.raises(ValueError, match="Must specify peer or group_peer"):
        dist.P2POp(dist.isend, tp.ones(2))


def test_p2p_op_rejects_both_peer_forms(single_rank_group):
    with pytest.raises(ValueError, match="Can't specify both"):
        dist.P2POp(dist.isend, tp.ones(2), peer=0, group_peer=0)


def test_p2p_op_records_the_peer(single_rank_group):
    operation = dist.P2POp(dist.isend, tp.ones(2), peer=0, tag=5)

    assert operation.op is dist.isend
    assert operation.peer == 0
    assert operation.tag == 5


def test_p2p_op_accepts_a_group_rank(single_rank_group):
    operation = dist.P2POp(dist.irecv, tp.ones(2), group_peer=0)

    assert operation.peer == 0
    assert operation.group_peer == 0


def test_p2p_op_repr_names_the_operation(single_rank_group):
    operation = dist.P2POp(dist.isend, tp.ones(2), peer=0)

    assert repr(operation).startswith("P2POp(isend,")


def test_check_p2p_tensor_accepts_dense_tensors():
    assert dist._check_p2p_tensor(tp.ones(2)) is None


def test_check_p2p_tensor_rejects_other_values():
    with pytest.raises(TypeError, match="must be a tensor"):
        dist._check_p2p_tensor(5)


def test_check_p2p_tensor_rejects_sparse_tensors():
    sparse = tp.sparse_coo_tensor([[0, 1]], [1.0, 2.0], (3,))

    with pytest.raises(ValueError, match="sparse"):
        dist._check_p2p_tensor(sparse)


# --- subgroup enumeration --------------------------------------------------


def test_subgroup_enumeration_rejects_an_empty_input():
    with pytest.raises(ValueError, match="cannot be empty"):
        dist.new_subgroups_by_enumeration([])


# --- backend names and availability ---------------------------------------


def test_backend_availability_flags_are_booleans():
    assert isinstance(dist.is_nccl_available(), bool)
    assert isinstance(dist.is_gloo_available(), bool)
    assert isinstance(dist.is_mpi_available(), bool)


def test_builtin_backends_validate_against_the_build():
    for backend in ("gloo", "nccl", "mpi"):
        assert dist._validate_backend(backend) == backend


def test_an_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="Invalid backend"):
        dist._validate_backend("bogus")


def test_a_registered_plugin_backend_is_accepted(monkeypatch):
    monkeypatch.setitem(dist.Backend._plugins, "CUSTOM", object())

    assert dist._validate_backend("custom") == "custom"


def test_the_current_store_requires_initialisation(monkeypatch):
    monkeypatch.setattr(dist, "_store_ref", [None])

    with pytest.raises(RuntimeError, match="No store available"):
        dist._current_store()


def test_the_current_store_is_returned_once_available(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(dist, "_store_ref", [sentinel])

    assert dist._current_store() is sentinel


# --- device backend plumbing ----------------------------------------------


def test_device_backend_factories_must_be_callable():
    with pytest.raises(TypeError, match="must be callable"):
        dist.register_device_backend("custom", object())


def test_teardown_releases_and_destroys_a_device_backend():
    events = []

    class Impl:
        def destroy(self):
            events.append("destroy")

    pg = SimpleNamespace(device_pg=Impl())

    dist._teardown_device_pg(pg)

    assert pg.device_pg is None
    assert events == ["destroy"]


def test_teardown_without_a_device_backend_is_a_no_op():
    pg = SimpleNamespace(device_pg=None)

    dist._teardown_device_pg(pg)

    assert pg.device_pg is None


def test_the_cpu_provider_rejects_unknown_backends():
    with pytest.raises(RuntimeError, match="Unknown backend"):
        dist._cpu_pg(SimpleNamespace(backend="bogus"))


def test_a_registered_device_provider_is_created_and_cached(monkeypatch):
    class Lock:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    factory = lambda group: ("provider", group)
    monkeypatch.setitem(dist._DEVICE_PG_FACTORIES, "custom", factory)
    pg = SimpleNamespace(backend="custom", device_pg=None, _lock=Lock())

    first = dist._cpu_pg(pg)
    second = dist._cpu_pg(pg)

    assert first == ("provider", pg)
    assert second is pg.device_pg


# --- default group and communicator ---------------------------------------

def test_default_group_is_the_world_group(single_rank_group):
    assert dist._get_default_group() is dist._world_group


def test_check_default_pg_requires_initialisation(monkeypatch):
    world_group = dist._world_group
    monkeypatch.setattr(dist, "_world_group", None)

    with pytest.raises(RuntimeError, match="has not been initialized"):
        dist._check_default_pg()

    # Restore before fixture teardown so the group is released normally.
    monkeypatch.setattr(dist, "_world_group", world_group)


def test_allreduce_coalesced_options_extend_the_base_options():
    options = dist.AllreduceCoalescedOptions()

    assert isinstance(options, dist.AllreduceOptions)


def test_cpu_timeout_reads_the_group_timeout():
    pg = SimpleNamespace(_timeout_s=2)

    assert dist._cpu_timeout_ms(pg) == 2000


def test_ensure_comm_provides_the_cpu_group_for_non_nccl_backends(single_rank_group):
    assert dist._ensure_comm(dist._world_group, 1.0) is None


def test_ensure_gloo_comm_builds_and_caches(single_rank_group):
    pg = dist._world_group

    first = dist._ensure_gloo_comm(pg)
    second = dist._ensure_gloo_comm(pg)

    assert first is not None
    assert second is first


def test_nccl_autotune_fills_unset_environment_defaults(monkeypatch):
    monkeypatch.setattr(dist, "_NCCL_AUTOTUNED", False)
    monkeypatch.delenv("NCCL_MIN_NCHANNELS", raising=False)
    monkeypatch.delenv("NCCL_MAX_NCHANNELS", raising=False)

    dist._apply_nccl_autotune()

    assert os.environ["NCCL_MIN_NCHANNELS"] == "16"
    assert os.environ["NCCL_MAX_NCHANNELS"] == "16"
    assert dist._NCCL_AUTOTUNED is True


def test_nccl_autotune_keeps_explicit_environment_values(monkeypatch):
    monkeypatch.setattr(dist, "_NCCL_AUTOTUNED", False)
    monkeypatch.setenv("NCCL_MIN_NCHANNELS", "7")
    monkeypatch.setenv("NCCL_MAX_NCHANNELS", "8")

    dist._apply_nccl_autotune()

    assert os.environ["NCCL_MIN_NCHANNELS"] == "7"
    assert os.environ["NCCL_MAX_NCHANNELS"] == "8"


def test_select_nccl_device_is_a_no_op_without_cuda():
    # CUDA is not available in this build, so the device probe declines.
    assert dist._select_nccl_device(SimpleNamespace()) is None


# --- collective views ------------------------------------------------------

def test_device_index_of_reads_the_tensor_device():
    assert dist._device_index_of(tp.ones(2)) == 0


def test_contiguous_view_keeps_a_contiguous_tensor():
    tensor = tp.ones(2, 3)

    buffer, restore = dist._contiguous_view(tensor)

    assert buffer is tensor
    assert restore is None


def test_contiguous_view_copies_a_strided_tensor():
    tensor = tp.ones(2, 3).transpose(0, 1)

    buffer, restore = dist._contiguous_view(tensor)

    assert not tensor.is_contiguous()
    assert buffer.tolist() == [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]
    assert restore is not None
    restore()


def test_collective_view_keeps_a_real_tensor():
    tensor = tp.ones(2)

    assert dist._collective_view(tensor) is tensor


def test_single_gather_views_split_the_leading_dimension():
    output = tp.zeros(3)
    input_tensor = tp.ones(1)

    views = dist._single_gather_views(output, input_tensor, 3)

    assert [tuple(view.shape) for view in views] == [(1,), (1,), (1,)]


def test_single_gather_views_of_scalars_are_scalars():
    output = tp.zeros(3)
    input_tensor = tp.tensor(1.0)

    views = dist._single_gather_views(output, input_tensor, 3)

    assert [tuple(view.shape) for view in views] == [(), (), ()]


def test_single_gather_views_validate_the_output_shape():
    with pytest.raises(RuntimeError, match="concatenation shape"):
        dist._single_gather_views(tp.zeros(2), tp.ones(1), 3)


# --- object marshalling ----------------------------------------------------

def test_object_coll_device_prefers_the_cpu_for_gloo(single_rank_group):
    assert dist._get_object_coll_device() == "cpu"
    assert dist._get_object_coll_device(dist._world_group) == "cpu"


def test_object_tensor_round_trip():
    byte_tensor, local_size = dist._object_to_tensor({"a": [1, 2]}, "cpu")

    assert dist._tensor_to_object(byte_tensor, local_size) == {"a": [1, 2]}
