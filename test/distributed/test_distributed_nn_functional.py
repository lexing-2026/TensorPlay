"""Differentiable collective wrappers.

On a one-rank group every forward is a local copy and every backward is a
single-rank reduction, which exposes the wrapper plumbing and the gradient
rules without a second process.
"""

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.distributed.nn import functional as dist_nn


@pytest.fixture(autouse=True)
def _process_group(single_rank_group):
    return single_rank_group


def value():
    return tp.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=tp.float32)


OPS = [
    ("broadcast", lambda tensor: dist_nn.broadcast(tensor, 0)),
    ("gather", lambda tensor: dist_nn.gather(tensor)),
    ("scatter", lambda tensor: dist_nn.scatter([tensor])),
    ("reduce", lambda tensor: dist_nn.reduce(tensor, 0)),
    (
        "reduce_scatter",
        lambda tensor: dist_nn.reduce_scatter(tp.zeros_like(tensor), [tensor]),
    ),
    ("all_gather", lambda tensor: dist_nn.all_gather(tensor)),
    (
        "all_gather_single",
        lambda tensor: dist_nn.all_gather_single(tp.zeros_like(tensor), tensor),
    ),
    ("all_to_all", lambda tensor: dist_nn.all_to_all([tp.zeros_like(tensor)], [tensor])),
    (
        "all_to_all_single",
        lambda tensor: dist_nn.all_to_all_single(tp.zeros_like(tensor), tensor),
    ),
    ("all_reduce", lambda tensor: dist_nn.all_reduce(tensor)),
]


def _outputs(result):
    return result if isinstance(result, (tuple, list)) else (result,)


@pytest.mark.parametrize(
    "operation", [entry[1] for entry in OPS], ids=[entry[0] for entry in OPS]
)
def test_the_forward_keeps_the_local_value(operation):
    outputs = _outputs(operation(value()))

    assert len(outputs) == dist.get_world_size()
    assert [output.tolist() for output in outputs] == [value().tolist()]


@pytest.mark.parametrize(
    "operation", [entry[1] for entry in OPS], ids=[entry[0] for entry in OPS]
)
def test_the_backward_returns_the_output_gradient(operation):
    source = tp.tensor(
        [[1.0, 2.0], [3.0, 4.0]], dtype=tp.float32, requires_grad=True
    )

    outputs = _outputs(operation(source))
    sum(output.sum() for output in outputs).backward()

    assert source.grad.tolist() == [[1.0, 1.0], [1.0, 1.0]]


def test_all_gather_single_returns_the_supplied_output_buffer():
    output = tp.zeros_like(value())

    result = dist_nn.all_gather_single(output, value())

    assert result is output
    assert output.tolist() == value().tolist()


def test_all_to_all_single_fills_the_supplied_output_buffer():
    output = tp.zeros_like(value())

    result = dist_nn.all_to_all_single(output, value())

    assert result is output
    assert output.tolist() == value().tolist()


def test_scatter_requires_a_sequence():
    with pytest.raises(ValueError, match="tensor sequence"):
        dist_nn.scatter(None)
    with pytest.raises(ValueError, match="at least one tensor"):
        dist_nn.scatter([])


def test_scatter_tensors_must_share_a_shape():
    with pytest.raises(ValueError, match="equal shapes"):
        dist_nn.scatter([tp.zeros(2), tp.zeros(3)])


def test_the_compile_guard_names_the_operation():
    with pytest.raises(RuntimeError, match="not available during graph compilation"):
        dist_nn._not_supported_under_compile("all_reduce")

    with pytest.raises(RuntimeError, match="use all_reduce_tensor") as caught:
        dist_nn._not_supported_under_compile("all_reduce", "all_reduce_tensor")

    assert "functional.all_reduce" in str(caught.value)
