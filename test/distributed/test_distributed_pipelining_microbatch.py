"""Microbatch splitting and merging for pipeline schedules.

Values are split along an explicit tensor dimension, scalars are replicated,
and merging reverses the split while rejecting inconsistent chunks.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed.pipelining.microbatch import (
    TensorChunkSpec,
    merge_chunks,
    split_args_kwargs_into_chunks,
)


def matrix():
    return tp.arange(12, dtype=tp.float32).reshape(4, 3)


# --- chunk specifications --------------------------------------------------


def test_a_chunk_spec_records_its_dimension():
    spec = TensorChunkSpec(1)

    assert spec.split_dim == 1
    assert str(spec) == "TensorChunkSpec(1)"
    assert repr(spec).endswith("TensorChunkSpec(1)")


def test_a_chunk_spec_rejects_a_non_integer_dimension():
    with pytest.raises(TypeError, match="must be an integer"):
        TensorChunkSpec("0")


def test_specs_can_be_built_from_containers():
    tuple_specs = TensorChunkSpec.from_tuple((0, 1))
    dict_specs = TensorChunkSpec.from_dict({"a": 0})

    assert [spec.split_dim for spec in tuple_specs] == [0, 1]
    assert dict_specs["a"].split_dim == 0


# --- splitting -------------------------------------------------------------


def test_tensors_are_split_and_scalars_replicated():
    args, kwargs = split_args_kwargs_into_chunks(
        (matrix(), 7), {"scale": 2}, 2
    )

    assert len(args) == 2
    assert len(kwargs) == 2
    assert args[0][0].tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    assert args[1][0].tolist() == [[6.0, 7.0, 8.0], [9.0, 10.0, 11.0]]
    assert [chunk[1] for chunk in args] == [7, 7]
    assert kwargs == [{"scale": 2}, {"scale": 2}]


def test_an_explicit_spec_selects_another_dimension():
    chunks, _ = split_args_kwargs_into_chunks(
        (matrix(),), {}, 3, args_chunk_spec=(TensorChunkSpec(1),)
    )

    assert [tuple(chunk[0].shape) for chunk in chunks] == [(4, 1), (4, 1), (4, 1)]
    assert chunks[0][0].tolist() == [[0.0], [3.0], [6.0], [9.0]]


def test_a_negative_dimension_counts_from_the_end():
    chunks, _ = split_args_kwargs_into_chunks(
        (matrix(),), {}, 2, args_chunk_spec=(TensorChunkSpec(-1),)
    )

    assert [tuple(chunk[0].shape) for chunk in chunks] == [(4, 2), (4, 1)]


def test_more_chunks_than_rows_yields_one_row_per_chunk():
    chunks, _ = split_args_kwargs_into_chunks((matrix(),), {}, 5)

    assert [tuple(chunk[0].shape) for chunk in chunks] == [(1, 3)] * 4


def test_nested_containers_keep_their_structure():
    chunks, _ = split_args_kwargs_into_chunks(({"a": matrix(), "b": 3},), {}, 2)

    assert [chunk[0]["a"].tolist() for chunk in chunks] == [
        [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]],
        [[6.0, 7.0, 8.0], [9.0, 10.0, 11.0]],
    ]
    assert [chunk[0]["b"] for chunk in chunks] == [3, 3]


def test_a_non_tensor_argument_is_replicated():
    chunks, _ = split_args_kwargs_into_chunks((5,), {}, 2)

    assert [chunk[0] for chunk in chunks] == [5, 5]


@pytest.mark.parametrize("count", [0, -1])
def test_the_chunk_count_must_be_positive(count):
    with pytest.raises(ValueError, match="must be positive"):
        split_args_kwargs_into_chunks((matrix(),), {}, count)


def test_a_mismatched_specification_structure_is_rejected():
    with pytest.raises(ValueError, match="structure does not match"):
        split_args_kwargs_into_chunks(
            (matrix(),), {}, 2, args_chunk_spec=(TensorChunkSpec(0), TensorChunkSpec(0))
        )


# --- merging ---------------------------------------------------------------


def test_merging_reverses_the_split():
    original = matrix()
    chunks, _ = split_args_kwargs_into_chunks((original,), {}, 2)

    merged = merge_chunks([chunk[0] for chunk in chunks], TensorChunkSpec(0))

    assert merged.tolist() == original.tolist()


def test_merging_uses_the_default_specification():
    merged, scalar = merge_chunks(
        [(tp.ones(2, 3), 7), (tp.zeros(2, 3), 7)], None
    )

    assert merged.tolist() == [
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]
    assert scalar == 7


def test_replicated_values_must_agree():
    with pytest.raises(ValueError, match="replicated values differ"):
        merge_chunks([(tp.ones(2), 1), (tp.ones(2), 2)], None)


def test_merging_an_empty_list_is_rejected():
    with pytest.raises(ValueError, match="empty chunk list"):
        merge_chunks([], None)


def test_all_chunks_must_share_one_structure():
    with pytest.raises(ValueError, match="same structure"):
        merge_chunks([(tp.ones(2),), (tp.ones(2), 1)], None)


def test_a_tensor_spec_requires_tensor_chunks():
    with pytest.raises(ValueError, match="must select a tensor leaf"):
        merge_chunks([1, 2], TensorChunkSpec(0))
