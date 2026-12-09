"""Collective adapters used while (un)sharding parameters."""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.fsdp._fully_shard import _fsdp_collectives as collectives
from tensorplay.distributed.fsdp._fully_shard._fsdp_param import ShardedState


# --- all-gather results ---------------------------------------------------


def test_all_gather_results_wait_for_pending_work():
    output = tp.zeros(2)

    class _Work:
        def __init__(self):
            self.waited = False

        def wait(self):
            self.waited = True

    work = _Work()
    result = collectives.AllGatherResult(output, work=work)

    assert result.wait() is output
    assert work.waited is True


def test_all_gather_results_without_work_return_directly():
    output = tp.zeros(2)

    assert collectives.AllGatherResult(output).wait() is output


# --- stream helpers -------------------------------------------------------


def test_stream_contexts_are_empty_without_a_stream():
    with collectives._stream_context(None):
        pass


def test_stream_contexts_use_the_cuda_stream(monkeypatch):
    entered = []

    class _Context:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            entered.append(self.stream)

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        collectives.tp, "cuda", SimpleNamespace(stream=_Context), raising=False
    )

    with collectives._stream_context("stream"):
        pass

    assert entered == ["stream"]


def test_events_are_recorded_when_the_stream_supports_it():
    class _Stream:
        def record_event(self):
            return "event"

    assert collectives._record_event(_Stream()) == "event"
    assert collectives._record_event(object()) is None


def test_cpu_devices_have_no_current_stream():
    assert collectives._current_stream(tp.device("cpu")) is None


def test_cuda_devices_use_the_current_stream(monkeypatch):
    monkeypatch.setattr(
        collectives.tp,
        "cuda",
        SimpleNamespace(current_stream=lambda device: "cuda-stream"),
        raising=False,
    )

    assert (
        collectives._current_stream(SimpleNamespace(type="cuda", index=0))
        == "cuda-stream"
    )


def test_failing_stream_lookups_return_none(monkeypatch):
    def fail(device):
        raise RuntimeError("no stream")

    monkeypatch.setattr(
        collectives.tp, "cuda", SimpleNamespace(current_stream=fail), raising=False
    )

    assert collectives._current_stream(SimpleNamespace(type="cuda")) is None


def test_streams_are_synchronised_with_distinct_sources():
    class _Stream:
        def __init__(self):
            self.waited = []

        def wait_stream(self, source):
            self.waited.append(source)

    destination, source = _Stream(), _Stream()

    collectives._wait_stream(destination, source)

    assert destination.waited == [source]


def test_streams_are_not_synchronised_with_themselves():
    class _Stream:
        def __init__(self):
            self.waited = []

        def wait_stream(self, source):
            self.waited.append(source)

    stream = _Stream()

    collectives._wait_stream(stream, stream)

    assert stream.waited == []


def test_events_prefer_the_stream_wait():
    class _Event:
        def wait(self):
            raise AssertionError("event wait used")

    class _Stream:
        def __init__(self):
            self.waited = []

        def wait_event(self, event):
            self.waited.append(event)

    event, stream = _Event(), _Stream()

    collectives._wait_event(event, stream)

    assert stream.waited == [event]


def test_events_fall_back_to_their_own_wait():
    class _Event:
        def __init__(self):
            self.waited = False

        def wait(self):
            self.waited = True

    event = _Event()

    collectives._wait_event(event)

    assert event.waited is True


def test_missing_events_are_ignored():
    collectives._wait_event(None)


# --- allocation -----------------------------------------------------------


def test_default_allocations_are_empty_tensors():
    value = collectives.DefaultAllocMixin().allocate(
        (2, 3), dtype=tp.float32, device="cpu"
    )

    assert value.shape == (2, 3)
    assert value.dtype == tp.float32


def test_the_process_group_backend_can_allocate(monkeypatch):
    calls = []

    class _Backend:
        def supports_tensor_alloc(self, device):
            return True

        def allocate_tensor(self, numel, dtype, device):
            calls.append((numel, dtype, device))
            return tp.zeros(numel, dtype=dtype, device=device)

    group = SimpleNamespace(_get_backend=lambda device: _Backend())

    value = collectives.ProcessGroupAllocMixin(group).allocate(
        (4,), dtype=tp.float32, device="cpu"
    )

    assert value.shape == (4,)
    assert calls == [(4, tp.float32, "cpu")]


def test_the_backend_can_be_found_by_name():
    class _Backend:
        def supports_tensor_alloc(self, device):
            return True

        def allocate_tensor(self, numel, dtype, device):
            return tp.zeros(numel, dtype=dtype, device=device)

    group = SimpleNamespace(backend="CPU", cpu_pg=_Backend())

    value = collectives.ProcessGroupAllocMixin(group).allocate(
        (3,), dtype=tp.float32, device="cpu"
    )

    assert value.shape == (3,)


def test_backends_without_allocation_fall_back_to_empty():
    class _Backend:
        def supports_tensor_alloc(self, device):
            return False

    group = SimpleNamespace(_get_backend=lambda device: _Backend())

    value = collectives.ProcessGroupAllocMixin(group).allocate(
        (3,), dtype=tp.float32, device="cpu"
    )

    assert value.shape == (3,)


def test_failing_backend_lookups_fall_back_to_empty():
    def fail(device):
        raise RuntimeError("no backend")

    group = SimpleNamespace(_get_backend=fail)

    value = collectives.ProcessGroupAllocMixin(group).allocate(
        (3,), dtype=tp.float32, device="cpu"
    )

    assert value.shape == (3,)


def test_symmetric_memory_backends_are_installed(monkeypatch):
    configured = []
    barriers = []
    fake = SimpleNamespace(
        set_backend=configured.append,
        empty=lambda size, dtype, device: tp.zeros(
            tuple(size), dtype=dtype, device=device
        ),
        rendezvous=lambda value, group: None,
    )
    monkeypatch.setattr(collectives, "symm_mem", fake)
    monkeypatch.setattr(collectives.dist, "barrier", lambda group=None: barriers.append(group))

    mixin = collectives.SymmMemAllocMixin(
        group=SimpleNamespace(size=lambda: 2), backend="NCCL"
    )

    assert configured == ["NCCL"]
    assert len(barriers) == 1
    assert mixin.allocate((2,), dtype=tp.float32, device="cpu").shape == (2,)


def test_symmetric_memory_skips_single_rank_barriers(monkeypatch):
    barriers = []
    fake = SimpleNamespace(
        set_backend=lambda backend: None,
        empty=lambda size, dtype, device: tp.zeros(
            tuple(size), dtype=dtype, device=device
        ),
        rendezvous=lambda value, group: None,
    )
    monkeypatch.setattr(collectives, "symm_mem", fake)
    monkeypatch.setattr(collectives.dist, "barrier", lambda group=None: barriers.append(group))

    collectives.SymmMemAllocMixin(group=SimpleNamespace(size=1))

    assert barriers == []


# --- comm wrappers --------------------------------------------------------


def test_default_all_gather_delegates(monkeypatch):
    calls = []
    monkeypatch.setattr(
        collectives.dist,
        "all_gather_single",
        lambda output, value, group=None, async_op=False: calls.append(
            (output, value, group, async_op)
        ),
    )

    output, value = tp.zeros(2), tp.ones(2)

    assert (
        collectives.DefaultAllGather()(output, value, "group", True)
        is None
    )
    assert calls == [(output, value, "group", True)]


def test_allocating_all_gathers_delegate(monkeypatch):
    calls = []
    monkeypatch.setattr(
        collectives.dist,
        "all_gather_single",
        lambda output, value, group=None, async_op=False: calls.append(
            (output, value, group, async_op)
        ),
    )
    comm = collectives.ProcessGroupAllocAllGather("allocator")

    output, value = tp.zeros(2), tp.ones(2)
    comm(output, value, "group", False)

    assert comm.group == "allocator"
    assert calls == [(output, value, "group", False)]


def test_symmetric_memory_all_gathers_rendezvous_first(monkeypatch):
    events = []
    fake = SimpleNamespace(
        set_backend=lambda backend: None,
        empty=lambda size, dtype, device: tp.zeros(
            tuple(size), dtype=dtype, device=device
        ),
        rendezvous=lambda value, group: events.append(("rendezvous", group)),
    )
    monkeypatch.setattr(collectives, "symm_mem", fake)
    monkeypatch.setattr(collectives.dist, "barrier", lambda group=None: None)
    monkeypatch.setattr(
        collectives.dist,
        "all_gather_single",
        lambda output, value, group=None, async_op=False: events.append(
            ("gather", group)
        ),
    )
    comm = collectives.SymmMemAllGather(group=SimpleNamespace(size=1))

    comm(tp.zeros(2), tp.ones(2), "group")

    assert events == [("rendezvous", "group"), ("gather", "group")]


def test_default_reduce_scatter_delegates(monkeypatch):
    calls = []
    monkeypatch.setattr(
        collectives.dist,
        "reduce_scatter_single",
        lambda output, value, op=None, group=None, async_op=False: calls.append(
            (output, value, op, group, async_op)
        ),
    )

    output, value = tp.zeros(2), tp.ones(4)

    collectives.DefaultReduceScatter()(output, value, "group", "sum", True)

    assert calls == [(output, value, "sum", "group", True)]


def test_allocating_reduce_scatters_delegate(monkeypatch):
    calls = []
    monkeypatch.setattr(
        collectives.dist,
        "reduce_scatter_single",
        lambda output, value, op=None, group=None, async_op=False: calls.append(
            (output, value, op, group, async_op)
        ),
    )
    comm = collectives.ProcessGroupAllocReduceScatter("allocator")

    output, value = tp.zeros(2), tp.ones(4)
    comm(output, value, "group", "sum")

    assert comm.group == "allocator"
    assert calls == [(output, value, "sum", "group", False)]


def test_symmetric_memory_reduce_scatters_rendezvous_both_buffers(monkeypatch):
    events = []
    fake = SimpleNamespace(
        set_backend=lambda backend: None,
        empty=lambda size, dtype, device: tp.zeros(
            tuple(size), dtype=dtype, device=device
        ),
        rendezvous=lambda value, group: events.append(value.shape),
    )
    monkeypatch.setattr(collectives, "symm_mem", fake)
    monkeypatch.setattr(collectives.dist, "barrier", lambda group=None: None)
    monkeypatch.setattr(
        collectives.dist,
        "reduce_scatter_single",
        lambda output, value, op=None, group=None, async_op=False: events.append(
            "scatter"
        ),
    )
    comm = collectives.SymmMemReduceScatter(group=SimpleNamespace(size=1))

    comm(tp.zeros(2), tp.ones(4), "group", "sum")

    assert len(events) == 3
    assert events[-1] == "scatter"


# --- gather copy-in -------------------------------------------------------


def test_meta_copy_in_slices_the_output_buffer():
    output = tp.arange(6)
    input_slice, full = collectives.all_gather_copy_in_meta(
        [], output, [], 3, 1
    )

    assert input_slice.tolist() == [3, 4, 5]
    assert full is output


@pytest.mark.parametrize(("numel", "rank"), [(-1, 0), (0, -1)])
def test_meta_copy_in_rejects_negative_sizes(numel, rank):
    with pytest.raises(ValueError, match="must be non-negative"):
        collectives.all_gather_copy_in_meta([], tp.zeros(2), [], numel, rank)


def test_meta_copy_in_rejects_oversized_slices():
    with pytest.raises(ValueError, match="exceeds the output buffer"):
        collectives.all_gather_copy_in_meta([], tp.zeros(2), [], 3, 1)


def test_cuda_copy_in_packs_inputs_at_the_rank_offset():
    inputs = [tp.tensor([1.0, 2.0]), tp.tensor([3.0])]
    output = tp.zeros(6)

    slice_, full = collectives.all_gather_copy_in_cuda(
        inputs, output, [2, 1], 3, 1
    )

    assert full.tolist() == [0.0, 0.0, 0.0, 1.0, 2.0, 3.0]
    assert slice_.tolist() == [1.0, 2.0, 3.0]


def test_cuda_copy_in_requires_one_size_per_input():
    with pytest.raises(ValueError, match="must match the input tensor list"):
        collectives.all_gather_copy_in_cuda(
            [tp.ones(1)], tp.zeros(2), [1, 2], 3, 0
        )


def test_cuda_copy_in_requires_consistent_sizes():
    with pytest.raises(ValueError, match="do not match the input buffer size"):
        collectives.all_gather_copy_in_cuda(
            [tp.ones(1)], tp.zeros(2), [2], 3, 0
        )


def test_cuda_copy_in_validates_each_input_size():
    with pytest.raises(ValueError, match="does not match the tensor size"):
        collectives.all_gather_copy_in_cuda(
            [tp.ones(2), tp.ones(3)], tp.zeros(6), [2, 2], 4, 0
        )


def test_split_copy_writes_each_output():
    output = tp.arange(6).reshape(2, 3)
    targets = [tp.empty(1, 3), tp.empty(1, 3)]

    result = collectives.split_with_sizes_copy(output, [1, 1], 0, targets)

    assert [value.tolist() for value in result] == [
        [[0, 1, 2]],
        [[3, 4, 5]],
    ]


def test_split_copy_requires_matching_outputs():
    output = tp.arange(6).reshape(2, 3)

    with pytest.raises(ValueError, match="output count"):
        collectives.split_with_sizes_copy(
            output, [1, 1], 0, [tp.empty(2, 3)]
        )


def test_split_copy_rejects_negative_sizes():
    output = tp.arange(6).reshape(2, 3)

    with pytest.raises(ValueError, match="must be non-negative"):
        collectives.split_with_sizes_copy(
            output, [1, -1], 0, [tp.empty(1, 3), tp.empty(1, 3)]
        )


def test_split_copy_validates_target_capacity():
    output = tp.arange(6).reshape(2, 3)

    with pytest.raises(ValueError, match="incompatible number of elements"):
        collectives.split_with_sizes_copy(
            output, [1, 1], 0, [tp.empty(1, 2), tp.empty(1, 3)]
        )


# --- chunked concatenation -----------------------------------------------


def test_chunk_cat_returns_chunks_per_rank():
    first = tp.arange(6).reshape(2, 3)
    second = tp.arange(6, 12).reshape(2, 3)

    chunks = collectives.chunk_cat([first, second], 0, 2)

    assert [chunk.tolist() for chunk in chunks] == [
        [0, 1, 2, 6, 7, 8],
        [3, 4, 5, 9, 10, 11],
    ]


def test_chunk_cat_writes_a_row_per_chunk():
    first = tp.arange(6).reshape(2, 3)
    second = tp.arange(6, 12).reshape(2, 3)
    out = tp.zeros(2, 6)

    result = collectives.chunk_cat([first, second], 0, 2, out)

    assert result is out
    assert out.tolist() == [[0, 1, 2, 6, 7, 8], [3, 4, 5, 9, 10, 11]]


def test_chunk_cat_writes_a_flat_output():
    first = tp.arange(3)
    second = tp.arange(3, 6)
    out = tp.zeros(6)

    collectives.chunk_cat([first, second], 0, 2, out)

    assert out.tolist() == [0, 1, 3, 4, 2, 5]


def test_chunk_cat_requires_tensors():
    with pytest.raises(ValueError, match="must not be empty"):
        collectives.chunk_cat([], 0, 2)


def test_chunk_cat_requires_positive_chunk_counts():
    with pytest.raises(ValueError, match="num_chunks must be positive"):
        collectives.chunk_cat([tp.arange(2)], 0, 0)


def test_chunk_cat_validates_output_size():
    first = tp.arange(2)
    second = tp.arange(2)

    with pytest.raises(ValueError, match="incompatible number of elements"):
        collectives.chunk_cat([first, second], 0, 2, tp.zeros(3))


def test_chunk_cat_validates_row_widths():
    first = tp.arange(10.0).reshape(2, 5)
    second = tp.arange(10.0).reshape(2, 5)

    with pytest.raises(ValueError, match="equal flattened sizes"):
        collectives.chunk_cat([first, second], 1, 2, tp.zeros(2, 10))


# --- gather input preparation --------------------------------------------


class _GatherParam:
    def __init__(self, data, state=ShardedState.SHARDED, **kwargs):
        self._data = data
        self.sharded_state = state
        self.param_dtype = kwargs.get("param_dtype", tp.float32)
        self.offload_to_cpu = kwargs.get("offload_to_cpu", False)
        self.device = data.device
        self.all_gather_inputs = kwargs.get("all_gather_inputs", ["fallback"])
        self._sharded_param_data = kwargs.get("sharded_data", data)
        self._sharded_post_forward_param_data = kwargs.get(
            "post_forward_data", data
        )
        self._pre_hook = kwargs.get("pre_hook")

    def _sharded_local_tensor(self):
        if self._pre_hook is not None:
            object.__setattr__(self._data, "fsdp_pre_all_gather", self._pre_hook)
        return self._data


def test_foreach_copy_inputs_are_flattened():
    first = _GatherParam(tp.tensor([1.0, 2.0]))
    second = _GatherParam(
        tp.tensor([3.0, 4.0, 5.0]), state=ShardedState.SHARDED_POST_FORWARD
    )

    inputs = collectives._get_param_all_gather_inputs([first, second])

    assert [value.tolist() for value in inputs[0]] == [[1.0, 2.0]]
    assert [value.tolist() for value in inputs[1]] == [[3.0, 4.0, 5.0]]


def test_params_without_a_dtype_use_their_gather_inputs():
    param = _GatherParam(tp.tensor([1.0]), param_dtype=None)

    assert collectives._get_param_all_gather_inputs([param]) == [["fallback"]]


def test_offloaded_params_use_their_gather_inputs():
    param = _GatherParam(tp.tensor([1.0]), offload_to_cpu=True)

    assert collectives._get_param_all_gather_inputs([param]) == [["fallback"]]


def test_pre_gather_hooks_disable_flat_copying():
    param = _GatherParam(tp.tensor([1.0]), pre_hook=lambda value: value)

    assert collectives._get_param_all_gather_inputs([param]) == [["fallback"]]


def test_missing_gather_storage_is_rejected():
    param = _GatherParam(tp.tensor([1.0]), sharded_data=None)

    with pytest.raises(RuntimeError, match="storage is unavailable"):
        collectives._get_param_all_gather_inputs([param])


def test_metadata_records_dtypes_and_sizes():
    dtypes, numels, dtype = collectives._get_all_gather_input_metadatas(
        [
            [tp.zeros(2, dtype=tp.int64), tp.ones(1, dtype=tp.int64)],
            [tp.ones(3, dtype=tp.int64)],
        ]
    )

    assert dtypes == [[tp.int64, tp.int64], [tp.int64]]
    assert numels == [[2, 1], [3]]
    assert dtype == tp.int64


def test_mixed_gather_dtypes_enable_byte_packing():
    _, _, dtype = collectives._get_all_gather_input_metadatas(
        [[tp.zeros(2), tp.ones(1, dtype=tp.int64)]]
    )

    assert dtype == tp.uint8


@pytest.mark.parametrize("inputs", [[], [[]]])
def test_metadata_needs_at_least_one_tensor(inputs):
    with pytest.raises(ValueError, match="at least one tensor"):
        collectives._get_all_gather_input_metadatas(inputs)


# --- end-to-end gathers ---------------------------------------------------


class _CopyComm:
    """Single-rank gather that copies the input slice into the output."""

    def allocate(self, size, *, dtype, device):
        return tp.zeros(tuple(size), dtype=dtype, device=device)

    def __call__(self, output_tensor, input_tensor, group, async_op=False):
        output_tensor.copy_(input_tensor)
        return None


class _OutputParam(_GatherParam):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.all_gather_outputs = []

    def init_all_gather_outputs(self, numels, dtypes, world, device):
        self.all_gather_outputs = [
            tp.empty(numel, dtype=dtype, device=device)
            for numel, dtype in zip(numels, dtypes)
        ]

    def alloc_all_gather_outputs(self):
        pass


@pytest.fixture
def single_rank(monkeypatch):
    monkeypatch.setattr(collectives.dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(collectives.dist, "get_rank", lambda group=None: 0)


def test_all_gathers_collect_inputs(single_rank):
    param = _GatherParam(
        tp.tensor([1.0, 2.0]),
        param_dtype=None,
        all_gather_inputs=[tp.tensor([1.0, 2.0])],
    )

    result = collectives.foreach_all_gather(
        [param], "group", False, None, None, "cpu", _CopyComm()
    )

    assert result.output.tolist() == [1.0, 2.0]
    assert result.all_gather_input_split_sizes == [2]
    assert result.param_all_gather_input_numels == [[2]]


def test_all_gather_results_copy_back(single_rank):
    param = _OutputParam(
        tp.tensor([1.0, 2.0]),
        param_dtype=None,
        all_gather_inputs=[tp.tensor([1.0, 2.0])],
    )
    result = collectives.foreach_all_gather(
        [param], "group", False, None, None, "cpu", _CopyComm()
    )

    collectives.foreach_all_gather_copy_out(result, [param], "group")

    assert param.all_gather_outputs[0].tolist() == [1.0, 2.0]


def test_all_gather_copy_out_requires_split_sizes(single_rank):
    param = _OutputParam(tp.tensor([1.0]), param_dtype=None)
    result = collectives.AllGatherResult(
        tp.zeros(2),
        param_all_gather_input_dtypes=[[tp.float32]],
        param_all_gather_input_numels=[[2]],
    )

    with pytest.raises(ValueError, match="missing input split sizes"):
        collectives.foreach_all_gather_copy_out(result, [param], "group")


def test_all_gather_copy_out_requires_matching_numels(single_rank):
    param = _OutputParam(tp.tensor([1.0]), param_dtype=None)
    result = collectives.AllGatherResult(
        tp.zeros(2),
        param_all_gather_input_dtypes=[[tp.float32]],
        param_all_gather_input_numels=[],
        all_gather_input_split_sizes=[2],
    )

    with pytest.raises(ValueError, match="numels|metadata does not match"):
        collectives.foreach_all_gather_copy_out(result, [param], "group")


def test_all_gather_copy_out_requires_matching_dtypes(single_rank):
    param = _OutputParam(tp.tensor([1.0]), param_dtype=None)
    result = collectives.AllGatherResult(
        tp.zeros(2),
        param_all_gather_input_dtypes=[],
        param_all_gather_input_numels=[[2]],
        all_gather_input_split_sizes=[2],
    )

    with pytest.raises(ValueError, match="dtype metadata does not match"):
        collectives.foreach_all_gather_copy_out(result, [param], "group")


def test_all_gather_copy_out_requires_enough_output(single_rank):
    param = _OutputParam(tp.tensor([1.0]), param_dtype=None)
    result = collectives.AllGatherResult(
        tp.zeros(1),
        param_all_gather_input_dtypes=[[tp.float32]],
        param_all_gather_input_numels=[[2]],
        all_gather_input_split_sizes=[2],
    )

    with pytest.raises(ValueError, match="smaller than the parameter outputs"):
        collectives.foreach_all_gather_copy_out(result, [param], "group")


def test_all_gather_copy_out_rejects_unused_elements(single_rank):
    param = _OutputParam(tp.tensor([1.0]), param_dtype=None)
    result = collectives.AllGatherResult(
        tp.zeros(3),
        param_all_gather_input_dtypes=[[tp.float32]],
        param_all_gather_input_numels=[[2]],
        all_gather_input_split_sizes=[2],
    )

    with pytest.raises(ValueError, match="unused elements"):
        collectives.foreach_all_gather_copy_out(result, [param], "group")


def test_sharded_outputs_need_shape_metadata(single_rank):
    param = _OutputParam(
        tp.tensor([1.0]),
        param_dtype=None,
        all_gather_inputs=[tp.tensor([1.0])],
    )
    param._placement = SimpleNamespace(dim=1)
    result = collectives.foreach_all_gather(
        [param], "group", False, None, None, "cpu", _CopyComm()
    )

    with pytest.raises(ValueError, match="shape metadata is missing"):
        collectives.foreach_all_gather_copy_out(result, [param], "group")


# --- reduce-scatter copy-in ----------------------------------------------


def test_reduce_scatter_inputs_are_rank_packed():
    gradients = [tp.arange(4.0).reshape(2, 2), tp.arange(2.0)]
    buffer = tp.zeros(6)

    collectives.foreach_reduce_scatter_copy_in(gradients, buffer, 2)

    assert buffer.tolist() == [0.0, 1.0, 0.0, 2.0, 3.0, 1.0]


def test_reduce_scatter_copy_in_reshapes_scalars():
    buffer = tp.zeros(3)

    collectives.foreach_reduce_scatter_copy_in(
        [tp.arange(2.0).reshape(2, 1), tp.tensor(5.0)], buffer, 1
    )

    assert buffer.tolist() == [0.0, 1.0, 5.0]


def test_reduce_scatter_copy_in_requires_a_positive_world_size():
    with pytest.raises(ValueError, match="world_size must be positive"):
        collectives.foreach_reduce_scatter_copy_in([], tp.zeros(2), 0)


def test_reduce_scatter_copy_in_requires_divisible_rows():
    with pytest.raises(ValueError, match="leading dimension"):
        collectives.foreach_reduce_scatter_copy_in([tp.arange(3.0)], tp.zeros(6), 2)


def test_reduce_scatter_copy_in_rejects_empty_ranks():
    with pytest.raises(ValueError, match="cannot be empty"):
        collectives.foreach_reduce_scatter_copy_in([], tp.zeros(0), 2)


def test_reduce_scatter_copy_in_validates_the_buffer_size():
    with pytest.raises(ValueError, match="does not match the gradients"):
        collectives.foreach_reduce_scatter_copy_in([tp.arange(4.0)], tp.zeros(3), 2)


# --- gradient division ----------------------------------------------------


def test_float_gradients_average_by_default(monkeypatch):
    monkeypatch.setattr(collectives.dist, "get_world_size", lambda group=None: 2)

    pre, post, reduce_op, all_reduce_op = collectives._get_gradient_divide_factors(
        "group", "group", tp.float32, "cpu", None, False
    )

    assert (pre, post) == (None, None)
    assert reduce_op == collectives.dist.ReduceOp.AVG
    assert all_reduce_op == collectives.dist.ReduceOp.AVG


def test_single_rank_gradients_use_sums(monkeypatch):
    monkeypatch.setattr(collectives.dist, "get_world_size", lambda group=None: 1)

    _, _, reduce_op, all_reduce_op = collectives._get_gradient_divide_factors(
        None, None, tp.float32, "cpu", None, False
    )

    assert reduce_op == collectives.dist.ReduceOp.SUM
    assert all_reduce_op == collectives.dist.ReduceOp.SUM


def test_an_explicit_factor_skips_scaling(monkeypatch):
    monkeypatch.setattr(collectives.dist, "get_world_size", lambda group=None: 2)

    pre, post, reduce_op, _ = collectives._get_gradient_divide_factors(
        "group", None, tp.float32, "cpu", 2.0, False
    )

    assert (pre, post) == (None, None)
    assert reduce_op == collectives.dist.ReduceOp.AVG


def test_an_odd_factor_becomes_a_sum(monkeypatch):
    monkeypatch.setattr(collectives.dist, "get_world_size", lambda group=None: 2)

    _, _, reduce_op, _ = collectives._get_gradient_divide_factors(
        "group", None, tp.float32, "cpu", 4.0, False
    )

    assert reduce_op == collectives.dist.ReduceOp.SUM


def test_forced_sum_reduction_divides_afterward(monkeypatch):
    monkeypatch.setattr(collectives.dist, "get_world_size", lambda group=None: 2)

    pre, post, reduce_op, _ = collectives._get_gradient_divide_factors(
        "group", "group", tp.float32, "cpu", None, True
    )

    assert (pre, post) == (None, 4.0)
    assert reduce_op == collectives.dist.ReduceOp.SUM


def test_mtia_forces_sum_reduction(monkeypatch):
    monkeypatch.setattr(collectives.dist, "get_world_size", lambda group=None: 1)

    _, post, _, _ = collectives._get_gradient_divide_factors(
        None, None, tp.float32, "mtia", None, False
    )

    assert post == 1.0


def test_low_precision_gradients_split_the_divisor(monkeypatch):
    monkeypatch.setattr(collectives.dist, "get_world_size", lambda group=None: 2)

    pre, post, _, _ = collectives._get_gradient_divide_factors(
        "group", None, tp.int8, "cpu", None, False
    )

    assert pre == 2.0
    assert post == 1.0


def test_low_precision_factors_must_be_positive(monkeypatch):
    monkeypatch.setattr(collectives.dist, "get_world_size", lambda group=None: 2)

    with pytest.raises(ValueError, match="divide factor must be positive"):
        collectives._get_gradient_divide_factors(
            "group", None, tp.int8, "cpu", -1, False
        )


def test_division_only_applies_for_other_factors():
    value = tp.arange(4.0)

    assert collectives._div_if_needed(value, None) is value
    assert collectives._div_if_needed(value, 1) is value
    assert collectives._div_if_needed(value, 2).tolist() == [0.0, 0.5, 1.0, 1.5]


# --- end-to-end reduction -------------------------------------------------


class _ReduceComm:
    def allocate(self, size, *, dtype, device):
        return tp.zeros(tuple(size), dtype=dtype, device=device)

    def __call__(self, output_tensor, input_tensor, group, op, async_op=False):
        output_tensor.copy_(input_tensor[::2])
        return "work"


class _ReduceParam:
    def __init__(self, size, stride, grad=None, offload=False, pin_memory=False):
        self.sharded_size = size
        self.contiguous_sharded_stride = stride
        self.offload_to_cpu = offload
        self.pin_memory = pin_memory
        self.grad_offload_event = None
        self._placement = SimpleNamespace(dim=0)
        self._tensor = tp.zeros(size)
        if grad is not None:
            self._tensor.grad = grad
        self.sharded_grad = None

    def _sharded_local_tensor(self):
        return self._tensor

    def _set_sharded_grad(self, value):
        self.sharded_grad = value
        self._tensor.grad = value


def _reduce(param, grad, **overrides):
    options = dict(
        reduce_scatter_group=None,
        reduce_scatter_stream=None,
        reduce_scatter_comm=None,
        orig_dtype=tp.float32,
        reduce_dtype=None,
        device="cpu",
        gradient_divide_factor=None,
        all_reduce_group=None,
        all_reduce_stream=None,
        all_reduce_grads=False,
        partial_reduce_output=None,
        all_reduce_hook=None,
        force_sum_reduction_for_comms=False,
        comm_hook=None,
        comm_hook_state=None,
    )
    options.update(overrides)
    return collectives.foreach_reduce(
        [param],
        [grad],
        options["reduce_scatter_group"],
        options["reduce_scatter_stream"],
        options["reduce_scatter_comm"],
        options["orig_dtype"],
        options["reduce_dtype"],
        options["device"],
        options["gradient_divide_factor"],
        options["all_reduce_group"],
        options["all_reduce_stream"],
        options["all_reduce_grads"],
        options["partial_reduce_output"],
        options["all_reduce_hook"],
        options["force_sum_reduction_for_comms"],
        options["comm_hook"],
        options["comm_hook_state"],
    )


def test_single_rank_reductions_copy_the_input(single_rank):
    param = _ReduceParam((2,), (1,))
    gradients = [tp.arange(2.0)]

    collectives.foreach_reduce(
        [param],
        gradients,
        None,
        None,
        _ReduceComm(),
        tp.float32,
        None,
        "cpu",
        None,
        None,
        None,
        False,
        None,
        None,
        False,
    )

    assert param.sharded_grad.tolist() == [0.0, 1.0]
    assert gradients == []


def test_reductions_reject_mismatched_lists():
    param = _ReduceParam((2,), (1,))

    with pytest.raises(ValueError, match="same length"):
        collectives.foreach_reduce(
            [param], [], None, None, None, tp.float32, None, "cpu", None,
            None, None, False, None, None, False
        )

    with pytest.raises(ValueError, match="at least one parameter"):
        collectives.foreach_reduce(
            [], [], None, None, None, tp.float32, None, "cpu", None,
            None, None, False, None, None, False
        )


def test_reductions_require_uniform_gradient_dtypes():
    first = _ReduceParam((2,), (1,))
    second = _ReduceParam((2,), (1,))

    with pytest.raises(ValueError, match="uniform gradient dtype"):
        collectives.foreach_reduce(
            [first, second],
            [tp.arange(2.0), tp.arange(2, dtype=tp.int64)],
            None, None, None, tp.float32, None, "cpu", None,
            None, None, False, None, None, False
        )


def test_reductions_accumulate_into_existing_gradients(single_rank):
    param = _ReduceParam((2,), (1,), grad=tp.tensor([10.0, 20.0]))

    _reduce(param, tp.arange(2.0))

    assert param.sharded_grad.tolist() == [10.0, 21.0]


def test_reductions_cast_back_to_the_original_dtype(single_rank):
    param = _ReduceParam((2,), (1,))

    _reduce(param, tp.arange(2.0, dtype=tp.float64))

    assert param.sharded_grad.dtype == tp.float32


def test_offloaded_gradients_stay_on_the_cpu(single_rank):
    param = _ReduceParam((2,), (1,), offload=True)

    _reduce(param, tp.arange(2.0))

    assert param.sharded_grad.device.type == "cpu"


def test_multi_rank_reductions_scatter(single_rank, monkeypatch):
    monkeypatch.setattr(collectives.dist, "get_world_size", lambda group=None: 2)
    param = _ReduceParam((2,), (1,))

    _reduce(
        param,
        tp.arange(4.0),
        reduce_scatter_group="group",
        reduce_scatter_comm=_ReduceComm(),
    )

    assert param.sharded_grad.tolist() == [0.0, 2.0]


def test_partial_reductions_return_early(single_rank):
    param = _ReduceParam((2,), (1,))

    result = _reduce(
        param,
        tp.arange(2.0),
        all_reduce_group="group",
        all_reduce_grads=False,
    )

    assert param.sharded_grad is None
    assert result[6].tolist() == [0.0, 1.0]


def test_partial_reductions_accumulate(single_rank):
    param = _ReduceParam((2,), (1,))
    partial = tp.tensor([1.0, 2.0])

    result = _reduce(
        param,
        tp.arange(2.0),
        all_reduce_group="group",
        all_reduce_grads=False,
        partial_reduce_output=partial,
    )

    assert result[6].tolist() == [1.0, 3.0]


def test_all_reduced_gradients_are_reduced(single_rank, monkeypatch):
    calls = []
    monkeypatch.setattr(
        collectives.dist,
        "all_reduce",
        lambda value, op=None, group=None, async_op=False: calls.append(group),
    )
    param = _ReduceParam((2,), (1,))

    _reduce(
        param,
        tp.arange(2.0),
        all_reduce_group="group",
        all_reduce_grads=True,
    )

    assert calls == ["group"]


def test_communication_hooks_replace_the_scatter(single_rank):
    recorded = []
    param = _ReduceParam((2,), (1,))

    _reduce(
        param,
        tp.arange(2.0),
        comm_hook=lambda state, full, output: recorded.append((state, full.shape, output.shape)),
        comm_hook_state="state",
    )

    assert recorded[0][0] == "state"
    assert recorded[0][1] == (2,)


def test_all_reduce_hooks_run_after_reduction(single_rank):
    seen = []
    param = _ReduceParam((2,), (1,))

    _reduce(
        param,
        tp.arange(2.0),
        all_reduce_hook=lambda value: seen.append(value.tolist()),
    )

    assert seen == [[0.0, 1.0]]


def test_reduction_dtype_conversion_happens_before_scatter(single_rank):
    param = _ReduceParam((2,), (1,))

    _reduce(
        param,
        tp.arange(2.0),
        reduce_dtype=tp.float64,
    )

    assert param.sharded_grad.dtype == tp.float32


def test_shard_dimensions_outside_the_gradient_are_rejected(single_rank, monkeypatch):
    monkeypatch.setattr(collectives.dist, "get_world_size", lambda group=None: 2)
    param = _ReduceParam((2,), (1,))
    param._placement = SimpleNamespace(dim=5)

    with pytest.raises(ValueError, match="outside the gradient"):
        _reduce(
            param,
            tp.arange(4.0),
            reduce_scatter_group="group",
            reduce_scatter_comm=_ReduceComm(),
        )


def test_non_zero_shard_dimensions_are_moved_first(single_rank, monkeypatch):
    monkeypatch.setattr(collectives.dist, "get_world_size", lambda group=None: 2)
    param = _ReduceParam((2,), (1,))
    param._placement = SimpleNamespace(dim=1)

    _reduce(
        param,
        tp.arange(8.0).reshape(2, 4),
        reduce_scatter_group="group",
        reduce_scatter_comm=_ReduceComm(),
    )

    assert param.sharded_grad is not None
