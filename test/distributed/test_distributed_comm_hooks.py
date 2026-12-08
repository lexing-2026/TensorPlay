"""Gradient buckets and DDP communication hooks on a one-rank group.

A hook receives a bucket holding a flat gradient buffer and returns a future
for the aggregated buffer.  With one rank the aggregation is the identity,
which makes the buffer plumbing and the compression paths observable without a
second process.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed import GradBucket
from tensorplay.distributed.algorithms.ddp_comm_hooks import debugging_hooks
from tensorplay.distributed.algorithms.ddp_comm_hooks import default_hooks
from tensorplay.distributed.algorithms.ddp_comm_hooks.mixed_precision_hooks import (
    _AllreduceUpcastHookState,
    _reducer_allreduce_and_upcast_hook,
)
from tensorplay.distributed.algorithms.ddp_comm_hooks.post_localSGD_hook import (
    PostLocalSGDState,
    post_localSGD_hook,
)
from tensorplay.distributed.algorithms.ddp_comm_hooks.powerSGD_hook import (
    PowerSGDState,
    _bmm_out,
    _not_none,
    _orthogonalize,
    _orthogonalize_gram_schmidt,
    _should_compress,
    powerSGD_hook,
)


def make_bucket(values, index=0, total=1, parameters=None):
    buffer = tp.tensor(values, dtype=tp.float32)
    return GradBucket(
        index,
        buffer,
        [0],
        [len(values)],
        [[len(values)]],
        parameters or [],
        num_total_buckets=total,
    )


def test_bucket_metadata():
    bucket = make_bucket([1.0, 2.0], index=0, total=2)

    assert bucket.index() == 0
    assert bucket.is_last() is False
    assert bucket.parameters() == []


def test_the_last_bucket_is_reported():
    assert make_bucket([1.0], index=1, total=2).is_last() is True
    assert make_bucket([1.0], index=0, total=1).is_last() is True


def test_bucket_gradients_are_views_of_the_buffer():
    buffer = tp.tensor([1.0, 2.0, 3.0, 4.0])
    bucket = GradBucket(
        0,
        buffer,
        [0, 3],
        [3, 1],
        [[3], [1]],
        [],
        num_total_buckets=1,
    )

    gradients = bucket.gradients()

    assert [gradient.tolist() for gradient in gradients] == [
        [1.0, 2.0, 3.0],
        [4.0],
    ]


def test_set_buffer_replaces_the_payload():
    bucket = make_bucket([1.0, 2.0])

    bucket.set_buffer(tp.tensor([5.0, 6.0]))

    assert bucket.buffer().tolist() == [5.0, 6.0]


def test_noop_hook_wraps_the_buffer_in_a_future():
    bucket = make_bucket([1.0, 2.0])

    future = debugging_hooks.noop_hook(None, bucket)

    future.wait()
    assert future.value().tolist() == [1.0, 2.0]


def test_allreduce_hook_averages_over_the_group(single_rank_group):
    bucket = make_bucket([2.0, 4.0])

    future = default_hooks.allreduce_hook(single_rank_group.group.WORLD, bucket)

    future.wait()
    assert future.value().tolist() == [2.0, 4.0]


def test_an_absent_group_defaults_to_the_world(single_rank_group):
    bucket = make_bucket([3.0])

    future = default_hooks.allreduce_hook(None, bucket)

    future.wait()
    assert future.value().tolist() == [3.0]


@pytest.mark.parametrize("hook", ["fp16_compress_hook", "bf16_compress_hook"])
def test_compress_hooks_return_the_original_precision(single_rank_group, hook):
    bucket = make_bucket([2.0, 4.0])

    future = getattr(default_hooks, hook)(single_rank_group.group.WORLD, bucket)

    future.wait()
    assert future.value().dtype == tp.float32
    assert future.value().tolist() == [2.0, 4.0]


def test_fp16_wrapper_returns_the_reduced_precision_result(single_rank_group):
    bucket = make_bucket([2.0, 4.0])
    wrapped = default_hooks.fp16_compress_wrapper(default_hooks.allreduce_hook)

    future = wrapped(single_rank_group.group.WORLD, bucket)

    future.wait()
    assert future.value().dtype == tp.float16
    assert future.value().tolist() == [2.0, 4.0]


def test_bf16_wrapper_returns_the_reduced_precision_result(single_rank_group):
    bucket = make_bucket([2.0, 4.0])
    wrapped = default_hooks.bf16_compress_wrapper(default_hooks.allreduce_hook)

    future = wrapped(single_rank_group.group.WORLD, bucket)

    future.wait()
    assert future.value().dtype == tp.bfloat16
    assert future.value().tolist() == [2.0, 4.0]


def test_post_local_state_defaults(single_rank_group):
    state = PostLocalSGDState(single_rank_group.group.WORLD, None, 5)

    assert state.process_group is single_rank_group.group.WORLD
    assert state.subgroup is None
    assert state.start_localSGD_iter == 5
    assert state.post_local_gradient_allreduce is True
    assert state.iter == 0


def test_post_local_hook_allreduces_before_the_switch(single_rank_group):
    state = PostLocalSGDState(single_rank_group.group.WORLD, None, 2)
    bucket = make_bucket([2.0, 4.0])

    future = post_localSGD_hook(state, bucket)

    future.wait()
    assert bucket.buffer().tolist() == [2.0, 4.0]


def test_post_local_iteration_counts_only_the_last_bucket(single_rank_group):
    state = PostLocalSGDState(single_rank_group.group.WORLD, None, 5)

    post_localSGD_hook(state, make_bucket([1.0], index=0, total=2)).wait()
    first = state.iter
    post_localSGD_hook(state, make_bucket([1.0], index=1, total=2)).wait()

    assert first == 0
    assert state.iter == 1


def test_post_local_hook_stops_counting_after_the_switch(single_rank_group):
    state = PostLocalSGDState(single_rank_group.group.WORLD, None, 1)
    post_localSGD_hook(state, make_bucket([1.0], index=0, total=1)).wait()

    for _ in range(3):
        post_localSGD_hook(state, make_bucket([1.0], index=0, total=1)).wait()

    assert state.iter == 1


def test_post_local_hook_can_skip_synchronisation(single_rank_group):
    state = PostLocalSGDState(
        single_rank_group.group.WORLD,
        single_rank_group.group.WORLD,
        start_localSGD_iter=0,
        post_local_gradient_allreduce=False,
    )
    bucket = make_bucket([7.0, 8.0])

    future = post_localSGD_hook(state, bucket)

    future.wait()
    assert future.value().tolist() == [7.0, 8.0]


def test_power_sgd_state_defaults(single_rank_group):
    state = PowerSGDState(process_group=single_rank_group.group.WORLD)

    assert state.matrix_approximation_rank == 1
    assert state.start_powerSGD_iter == 1000
    assert state.min_compression_rate == 2
    assert state.use_error_feedback is True
    assert state.warm_start is True
    assert state.iter == 0
    assert state.error_dict == {}
    assert state.p_memory_dict == {}
    assert state.q_memory_dict == {}


def test_power_sgd_rejects_early_compression(single_rank_group):
    with pytest.raises(ValueError, match="start_powerSGD_iter"):
        PowerSGDState(
            process_group=single_rank_group.group.WORLD, start_powerSGD_iter=1
        )


def test_power_sgd_hook_is_the_identity_for_one_rank(single_rank_group):
    state = PowerSGDState(process_group=single_rank_group.group.WORLD)
    bucket = make_bucket([2.0, 4.0, 6.0, 8.0])

    future = powerSGD_hook(state, bucket)

    future.wait()
    assert bucket.buffer().tolist() == [2.0, 4.0, 6.0, 8.0]
    assert state.iter == 1


def test_compression_stats_report_the_ratio():
    state = PowerSGDState(process_group=None)
    state.total_numel_before_compression = 100
    state.total_numel_after_compression = 25

    assert state.compression_stats() == (4.0, 100, 25)


def test_compression_stats_avoid_division_by_zero():
    state = PowerSGDState(process_group=None)

    assert state.compression_stats() == (0, 0, 0)


def test_should_compress_uses_the_compressed_size():
    assert _should_compress(100, 100, 1, 2) == (True, 10000, 200)
    assert _should_compress(4, 2, 1, 2) == (False, 8, 6)


def test_not_none_passes_values_through():
    assert _not_none(3) == 3


def test_not_none_rejects_none():
    with pytest.raises(ValueError, match="non-None"):
        _not_none(None)


def test_orthogonalize_produces_orthonormal_columns():
    matrices = tp.tensor([[[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]]])

    _orthogonalize(matrices)

    first, second = matrices[0][:, 0], matrices[0][:, 1]
    assert abs(float(tp.dot(first, first)) - 1.0) < 1e-5
    assert abs(float(tp.dot(second, second)) - 1.0) < 1e-5
    assert abs(float(tp.dot(first, second))) < 1e-5


def test_orthogonalize_rejects_unbatched_matrices():
    with pytest.raises(AssertionError):
        _orthogonalize(tp.ones(3, 2))


def test_gram_schmidt_epsilon_keeps_zero_columns_zero():
    matrices = tp.zeros(1, 3, 2)

    _orthogonalize_gram_schmidt(matrices, epsilon=1e-8)

    assert matrices.tolist() == [[[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]]


def test_batched_matrix_multiply_writes_into_the_output():
    left = tp.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    right = tp.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    output = tp.zeros(1, 2, 2)

    result = _bmm_out(left, right, output)

    assert result is output
    assert output.tolist() == [[[1.0, 2.0], [3.0, 4.0]]]


class _MixedPrecision:
    def __init__(self, param_dtype, reduce_dtype):
        self.param_dtype = param_dtype
        self.reduce_dtype = reduce_dtype


class _DDPStub:
    def __init__(self, process_group, mixed_precision):
        self.process_group = process_group
        self.mixed_precision = mixed_precision


def test_upcast_hook_state_defaults():
    def ddp():
        return None

    state = _AllreduceUpcastHookState(ddp)

    assert state.ddp_weakref is ddp
    assert state.upcast_stream is None
    assert state.wait_for_stream_enqueued is False


def test_upcast_hook_casts_down_for_the_reduction(single_rank_group):
    stub = _DDPStub(single_rank_group.group.WORLD, _MixedPrecision(tp.float32, tp.float16))
    state = _AllreduceUpcastHookState(lambda: stub)
    parameter = tp.ones(2, requires_grad=True)
    parameter.grad = tp.full((2,), 3.0, dtype=tp.float16)
    bucket = make_bucket([2.0, 4.0], parameters=[parameter])

    future = _reducer_allreduce_and_upcast_hook(state, bucket)

    future.wait()
    assert bucket.buffer().dtype == tp.float16
    assert bucket.buffer().tolist() == [2.0, 4.0]
    assert parameter.grad.dtype == tp.float32


def test_upcast_hook_keeps_the_precision_when_already_equal(single_rank_group):
    stub = _DDPStub(single_rank_group.group.WORLD, _MixedPrecision(tp.float32, tp.float32))
    state = _AllreduceUpcastHookState(lambda: stub)
    bucket = make_bucket([2.0, 4.0])

    future = _reducer_allreduce_and_upcast_hook(state, bucket)

    future.wait()
    assert bucket.buffer().dtype == tp.float32
    assert bucket.buffer().tolist() == [2.0, 4.0]
