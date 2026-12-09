"""All-gather based gradient quantisation communication hooks."""

import pytest

import tensorplay as tp
from tensorplay.distributed.algorithms.ddp_comm_hooks import quantization_hooks as hooks


# --- per-tensor kernels ----------------------------------------------------

def test_quantisation_rounds_to_uint8():
    values = tp.tensor([0.0, 0.5, 1.0, 2.4])

    quantized = hooks._quantize_per_tensor_backend(values, 1.0, 0)

    assert quantized.dtype == tp.uint8
    assert quantized.tolist() == [0, 0, 1, 2]


def test_quantisation_applies_the_zero_point():
    quantized = hooks._quantize_per_tensor_backend(tp.tensor([1.0]), 0.5, 10)

    assert quantized.tolist() == [12]


def test_quantisation_clamps_to_the_uint8_range():
    values = tp.tensor([-100.0, 1000.0])

    quantized = hooks._quantize_per_tensor_backend(values, 1.0, 0)

    assert quantized.tolist() == [0, 255]


def test_dequantisation_inverts_the_affine_map():
    restored = hooks._dequantize_per_tensor_backend(
        tp.tensor([0, 12, 255], dtype=tp.uint8), 0.5, 10
    )

    assert restored.tolist() == [-5.0, 1.0, 122.5]


def test_a_per_tensor_round_trip_stays_within_the_step():
    values = tp.tensor([0.0, 25.0, 50.0, 255.0])
    observer = hooks._MinMaxObserver()(values)
    scale, zero_point = observer.calculate_qparams()

    quantized = hooks._quantize_per_tensor_backend(values, scale, zero_point)
    restored = hooks._dequantize_per_tensor_backend(quantized, scale, zero_point)

    assert (restored - values).abs().max().item() <= scale


# --- per-channel kernels ---------------------------------------------------

def test_per_channel_quantisation_uses_one_scale_per_row():
    values = tp.tensor([[0.0, 10.0], [100.0, 200.0]])

    quantized = hooks._quantize_per_channel_backend(
        values, tp.tensor([1.0, 10.0]), tp.tensor([0, 5])
    )

    assert quantized.tolist() == [[0, 10], [15, 25]]


def test_per_channel_clamping_is_applied():
    quantized = hooks._quantize_per_channel_backend(
        tp.tensor([[10.0]]), tp.tensor([0.1]), tp.tensor([0])
    )

    assert quantized.tolist() == [[100]]


def test_per_channel_dequantisation_uses_one_scale_per_row():
    restored = hooks._dequantize_per_channel_backend(
        tp.tensor([[10, 20]], dtype=tp.uint8), tp.tensor([0.5]), tp.tensor([5])
    )

    assert restored.tolist() == [[2.5, 7.5]]


def test_a_per_channel_round_trip_stays_within_the_step():
    values = tp.tensor([[-10.0, 10.0], [-5.0, 5.0]])
    observer = hooks._PerChannelMinMaxObserver()(values)
    scales, zero_points = observer.calculate_qparams()

    quantized = hooks._quantize_per_channel_backend(values, scales, zero_points)
    restored = hooks._dequantize_per_channel_backend(quantized, scales, zero_points)

    step = scales.max().item()
    assert (restored - values).abs().max().item() <= step


def test_a_positive_per_channel_range_loses_its_offset():
    values = tp.tensor([[0.0, 10.0], [50.0, 60.0]])
    observer = hooks._PerChannelMinMaxObserver()(values)
    scales, zero_points = observer.calculate_qparams()

    restored = hooks._dequantize_per_channel_backend(
        hooks._quantize_per_channel_backend(values, scales, zero_points),
        scales,
        zero_points,
    )

    # The offset is clamped away, so both rows collapse near the low bound.
    assert scales.tolist() == pytest.approx([10.0 / 255.0, 10.0 / 255.0])
    assert zero_points.tolist() == [0, 0]
    assert restored[1].tolist() == pytest.approx([10.0, 10.0])


# --- observers -------------------------------------------------------------

def test_the_min_max_observer_records_extremes():
    observer = hooks._MinMaxObserver()

    assert observer(tp.tensor([-2.0, 4.0, 1.0])).to("cpu") is observer
    assert (observer.min_val, observer.max_val) == (-2.0, 4.0)


def test_a_symmetric_range_uses_unit_scale():
    observer = hooks._MinMaxObserver()(tp.tensor([5.0, 5.0]))

    assert observer.calculate_qparams() == (1.0, 0)


def test_a_positive_range_is_anchored_at_zero():
    observer = hooks._MinMaxObserver()(tp.tensor([0.0, 10.0]))

    scale, zero_point = observer.calculate_qparams()

    assert scale == pytest.approx(10.0 / 255.0)
    assert zero_point == 0


def test_a_negative_range_is_clamped_at_the_top():
    observer = hooks._MinMaxObserver()(tp.tensor([-20.0, -10.0]))

    scale, zero_point = observer.calculate_qparams()

    assert scale == pytest.approx(10.0 / 255.0)
    assert zero_point == 255


def test_an_offset_range_maps_its_low_end_to_zero():
    observer = hooks._MinMaxObserver()(tp.tensor([10.0, 20.0]))

    scale, zero_point = observer.calculate_qparams()

    assert zero_point == 0
    assert scale == pytest.approx(10.0 / 255.0)


def test_the_per_channel_observer_records_each_row():
    observer = hooks._PerChannelMinMaxObserver()

    observer(tp.tensor([[0.0, 10.0], [-4.0, 4.0]]))

    assert observer.min_vals == [0.0, -4.0]
    assert observer.max_vals == [10.0, 4.0]


def test_per_channel_parameters_are_per_row():
    observer = hooks._PerChannelMinMaxObserver()(
        tp.tensor([[0.0, 10.0], [5.0, 5.0]])
    )

    scales, zero_points = observer.calculate_qparams()

    assert scales.dtype == tp.float32
    assert zero_points.dtype == tp.int64
    assert scales.tolist() == pytest.approx([10.0 / 255.0, 1.0])
    assert zero_points.tolist() == [0, 0]


# --- gathering -------------------------------------------------------------

def test_the_gather_list_holds_one_buffer_per_rank():
    source = tp.ones((2, 3))

    buffers = hooks._get_allgather_out_list(source, 4)

    assert len(buffers) == 4
    assert all(buffer.shape == source.shape for buffer in buffers)
    assert all(buffer.abs().sum().item() == 0 for buffer in buffers)


# --- hook plumbing ---------------------------------------------------------

class Future:
    def __init__(self, value):
        self.value = value

    def wait(self):
        return self.value

    def then(self, callback):
        return Future(callback(self))


class Work:
    def __init__(self, future):
        self._future = future

    def get_future(self):
        return self._future


class Group:
    def __init__(self, rank, size):
        self._rank = rank
        self._size = size

    def rank(self):
        return self._rank

    def size(self):
        return self._size


class Bucket:
    def __init__(self, buffer):
        self._buffer = buffer

    def buffer(self):
        return self._buffer


class Gather:
    """Records all-gathers and replays the same parameters from every rank."""

    def __init__(self):
        self.calls = []

    def __call__(self, out_list, tensor, group=None, async_op=False):
        self.calls.append({"group": group, "async_op": async_op, "shape": tuple(tensor.shape)})
        for index in range(len(out_list)):
            out_list[index] = tensor
        return Work(Future((out_list,)))


def install_gather(monkeypatch):
    gather = Gather()
    monkeypatch.setattr(hooks.dist, "all_gather", gather)
    return gather


def test_the_per_tensor_hook_gathers_twice(monkeypatch):
    gather = install_gather(monkeypatch)
    group = Group(rank=0, size=2)
    values = tp.tensor([1.0, 2.0, 3.0, 4.0])

    result = hooks.quantization_pertensor_hook(group, Bucket(values)).wait()

    assert len(gather.calls) == 2
    assert gather.calls[0]["group"] is group
    assert gather.calls[0]["async_op"] is True
    assert gather.calls[0]["shape"] == (2,)
    assert result.shape == values.shape


def test_the_per_tensor_hook_with_identical_ranks_restores_the_input(monkeypatch):
    install_gather(monkeypatch)
    values = tp.tensor([0.0, 50.0, 100.0, 200.0])

    result = hooks.quantization_pertensor_hook(
        Group(rank=0, size=2), Bucket(values)
    ).wait()

    step = 200.0 / 255.0
    assert (result - values).abs().max().item() <= step


def test_aggregation_averages_the_ranks(monkeypatch):
    install_gather(monkeypatch)
    values = tp.tensor([0.0, 10.0])

    result = hooks.quantization_pertensor_hook(
        Group(rank=0, size=4), Bucket(values)
    ).wait()

    step = 10.0 / 255.0
    assert (result - values).abs().max().item() <= step


def test_the_per_tensor_hook_uses_the_rank_parameters(monkeypatch):
    """Every rank quantises with its own gathered parameters."""
    gather = Gather()
    rank_parameters = {
        0: tp.tensor([1.0, 0.0]),
        1: tp.tensor([0.5, 0.0]),
    }

    def replay(out_list, tensor, group=None, async_op=False):
        gather.calls.append(tensor)
        if tensor.dtype == tp.uint8:
            for index in range(len(out_list)):
                out_list[index] = tensor
        else:
            for index, parameters in rank_parameters.items():
                out_list[index] = parameters
        return Work(Future((out_list,)))

    monkeypatch.setattr(hooks.dist, "all_gather", replay)
    result = hooks.quantization_pertensor_hook(
        Group(rank=1, size=2), Bucket(tp.tensor([0.0, 3.0]))
    ).wait()

    # The gathered parameters differ per rank: the first dequantises with a
    # unit step and the second with 0.5, and the two copies are averaged.
    assert result.tolist() == pytest.approx([0.0, 4.5])


def test_the_per_channel_hook_cannot_index_the_gather_list(monkeypatch):
    gather = install_gather(monkeypatch)
    values = tp.tensor([1.0, 2.0, 3.0, 4.0])

    with pytest.raises(TypeError, match="list indices"):
        hooks.quantization_perchannel_hook(
            Group(rank=0, size=2), Bucket(values), bucket_size=2
        )

    # The first all-gather still happens, with the stacked (scale, zero point)
    # tensor for each channel. An exact multiple still receives a full extra
    # bucket of padding, so four elements produce three channels.
    assert len(gather.calls) == 1
    assert gather.calls[0]["shape"] == (2, 3)
    assert gather.calls[0]["group"].size() == 2


def test_the_per_channel_hook_pads_partial_channels(monkeypatch):
    gather = install_gather(monkeypatch)
    values = tp.tensor([1.0, 2.0, 3.0])

    with pytest.raises(TypeError, match="list indices"):
        hooks.quantization_perchannel_hook(
            Group(rank=0, size=2), Bucket(values), bucket_size=2
        )

    # Three elements padded to four give two channels.
    assert gather.calls[0]["shape"] == (2, 2)


def test_the_per_channel_hook_uses_the_default_channel_size(monkeypatch):
    gather = install_gather(monkeypatch)
    values = tp.ones(1024)

    with pytest.raises(TypeError, match="list indices"):
        hooks.quantization_perchannel_hook(Group(rank=0, size=1), Bucket(values))

    # The default bucket is 512 elements; an exact multiple adds another one.
    assert gather.calls[0]["shape"] == (2, 3)


def test_a_default_process_group_is_required(monkeypatch):
    install_gather(monkeypatch)

    with pytest.raises(RuntimeError, match="not been initialized"):
        hooks.quantization_pertensor_hook(None, Bucket(tp.ones(2)))

    with pytest.raises(RuntimeError, match="not been initialized"):
        hooks.quantization_perchannel_hook(None, Bucket(tp.ones(2)))
