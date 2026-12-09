"""Microbatch splitting and merging for pipeline schedules.

Values are split along an explicit tensor dimension, scalars are replicated,
and merging reverses the split while rejecting inconsistent chunks.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed.pipelining import microbatch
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


# --- specification expansion ----------------------------------------------

def test_replicate_specs_are_recognised():
    assert microbatch._spec_is_replicate(None) is True
    assert microbatch._spec_is_replicate(microbatch._Replicate) is True
    assert microbatch._spec_is_replicate(microbatch._Replicate()) is True
    assert microbatch._spec_is_replicate(TensorChunkSpec(0)) is False


def test_tensor_values_include_distributed_and_local_tensors():
    assert microbatch._is_tensor_value(tp.ones(2)) is True
    assert microbatch._is_tensor_value(1) is False


def test_a_loss_reducer_exposes_its_initial_value():
    assert isinstance(microbatch.sum_reducer, microbatch._LossReducer)
    assert microbatch.sum_reducer.init_value.item() == 0.0
    assert microbatch.sum_reducer.reduce_fn(1, 2) == 3


def test_a_replicate_spec_flattens_every_value_leaf():
    pairs = microbatch._flatten_value_specs([tp.ones(2), 3], None)

    assert [type(value).__name__ for value, _ in pairs] == ["TensorBase", "int"]
    assert all(spec is None for _, spec in pairs)


def test_a_tensor_spec_selects_one_tensor_leaf():
    tensor = tp.ones(2)

    pairs = microbatch._flatten_value_specs(tensor, TensorChunkSpec(0))

    assert len(pairs) == 1
    assert pairs[0][0] is tensor
    assert pairs[0][1].split_dim == 0


def test_a_tensor_spec_rejects_a_non_tensor_leaf():
    with pytest.raises(ValueError, match="must select a tensor leaf"):
        microbatch._flatten_value_specs(3, TensorChunkSpec(0))


def test_a_specification_with_a_different_structure_is_rejected():
    with pytest.raises(ValueError, match="structure does not match"):
        microbatch._flatten_value_specs(
            (tp.ones(2),), (TensorChunkSpec(0), TensorChunkSpec(0))
        )


def test_an_unknown_specification_is_rejected():
    with pytest.raises(ValueError, match="unsupported chunk specification"):
        microbatch._flatten_value_specs(tp.ones(2), object())


# --- leaf splitting --------------------------------------------------------

def test_splitting_a_non_tensor_is_rejected():
    with pytest.raises(TypeError, match="expected a tensor"):
        microbatch._split_tensor(3, TensorChunkSpec(0), 2)


def test_splitting_outside_the_rank_is_rejected():
    with pytest.raises(ValueError, match="outside the tensor rank"):
        microbatch._split_tensor(tp.ones(2), TensorChunkSpec(2), 2)


def test_splitting_into_more_chunks_than_elements_is_rejected():
    with pytest.raises(ValueError, match="smaller than the requested chunk count"):
        microbatch._split_tensor(tp.ones(2), TensorChunkSpec(0), 3)


def test_a_replicated_leaf_is_shared_across_chunks():
    tensor = tp.ones(2)

    chunks = microbatch._leaf_chunks(tensor, None, 3)

    assert chunks == [tensor, tensor, tensor]
    assert chunks[0] is tensor


def test_a_tensor_spec_on_a_non_tensor_leaf_replicates_it():
    assert microbatch._leaf_chunks(5, TensorChunkSpec(0), 2) == [5, 5]


def test_an_unknown_value_spec_pair_is_rejected():
    with pytest.raises(ValueError, match="unsupported value/spec pair"):
        microbatch._leaf_chunks(tp.ones(2), object(), 2)


# --- block masks -----------------------------------------------------------

def test_a_block_mask_is_detected_by_its_attributes():
    assert microbatch._is_block_mask(BlockMask(2)) is True
    assert microbatch._is_block_mask(tp.ones(1)) is False
    assert microbatch._is_block_mask(1) is False


def test_a_single_batch_block_mask_is_reused_unchanged():
    mask = BlockMask(1)

    chunks = microbatch._split_block_mask(mask, 2)

    assert chunks == [mask, mask]


def test_a_block_mask_with_too_few_batches_is_rejected():
    with pytest.raises(AssertionError, match="fewer batch size"):
        microbatch._split_block_mask(BlockMask(2), 3)


def test_a_block_mask_is_split_along_the_batch_dimension():
    chunks = microbatch._split_block_mask(BlockMask(2), 2)

    assert [tuple(chunk.kv_num_blocks.shape) for chunk in chunks] == [
        (1, 2, 2),
        (1, 2, 2),
    ]


def test_a_block_mask_without_full_blocks_keeps_none_fields():
    chunks = microbatch._split_block_mask(BlockMask(2), 2)

    assert chunks[0].full_kv_num_blocks is None
    assert chunks[0].full_kv_indices is None


def test_a_block_mask_only_supports_the_batch_dimension():
    with pytest.raises(AssertionError, match="only supports split_dim=0"):
        microbatch._leaf_chunks(BlockMask(2), TensorChunkSpec(1), 2)


def test_a_block_mask_chunking_counts_its_batches():
    assert microbatch._adjust_chunk_count(
        (BlockMask(2),), (TensorChunkSpec(0),), 5
    ) == 2


def test_a_later_block_mask_cannot_have_fewer_batches():
    # A batch of one is exempt; any larger shortfall is an error.
    with pytest.raises(ValueError, match="fewer batches"):
        microbatch._adjust_chunk_count(
            (BlockMask(5), BlockMask(2)),
            (TensorChunkSpec(0), TensorChunkSpec(0)),
            3,
        )


# --- tree splitting and adjustment -----------------------------------------

def test_splitting_a_mismatched_structure_is_rejected():
    with pytest.raises(ValueError, match="structure does not match"):
        microbatch._split_tree(
            (tp.ones(2),), (TensorChunkSpec(0), TensorChunkSpec(0)), 2
        )


def test_the_chunk_count_is_capped_by_the_first_tensor():
    assert microbatch._adjust_chunk_count(
        (tp.ones(2), tp.ones(3)),
        (TensorChunkSpec(0), TensorChunkSpec(0)),
        5,
    ) == 2


def test_a_later_smaller_tensor_is_rejected():
    with pytest.raises(ValueError, match="fewer elements"):
        microbatch._adjust_chunk_count(
            (tp.ones(2), tp.ones(1)),
            (TensorChunkSpec(0), TensorChunkSpec(0)),
            5,
        )


def test_an_empty_dimension_needs_a_single_chunk():
    with pytest.raises(ValueError, match="cannot split an empty dimension"):
        microbatch._adjust_chunk_count((tp.zeros(0),), (TensorChunkSpec(0),), 2)
    assert microbatch._adjust_chunk_count((tp.zeros(0),), (TensorChunkSpec(0),), 1) == 1


def test_an_adjustment_dimension_outside_the_rank_is_rejected():
    with pytest.raises(ValueError, match="outside the tensor rank"):
        microbatch._adjust_chunk_count((tp.ones(2),), (TensorChunkSpec(3),), 2)


def test_the_effective_chunk_count_must_be_positive():
    with pytest.raises(ValueError, match="must be positive"):
        microbatch._adjust_chunk_count((5,), None, 0)


# --- leaf merging ----------------------------------------------------------

def test_a_tensor_spec_requires_tensor_values_when_merging():
    with pytest.raises(TypeError, match="requires tensor values"):
        microbatch._merge_leaf([1, 2], TensorChunkSpec(0))


def test_a_custom_reducer_folds_the_chunks():
    merged = microbatch._merge_leaf(
        [tp.tensor(1.0), tp.tensor(2.0)], microbatch.sum_reducer
    )

    assert merged.item() == 3.0


def test_an_unknown_merge_specification_is_rejected():
    with pytest.raises(ValueError, match="unsupported merge specification"):
        microbatch._merge_leaf([1], object())


def test_identical_replicated_values_are_accepted():
    assert microbatch._same_replicated_value(1, 1) is True
    assert microbatch._same_replicated_value([1], [1]) is True
    assert microbatch._same_replicated_value(1, 2) is False


def test_distinct_tensors_are_never_treated_as_equal():
    assert microbatch._same_replicated_value(tp.ones(1), tp.ones(1)) is False


def test_comparisons_that_raise_are_treated_as_different():
    class Uncomparable:
        def __eq__(self, other):
            raise ValueError("no comparison")

    assert microbatch._same_replicated_value(Uncomparable(), 1) is False


def test_a_dictionary_of_arguments_is_sharded_leaf_by_leaf():
    chunks = microbatch._shard_dict_of_args(
        {"a": tp.arange(4.0), "b": 1},
        {"a": TensorChunkSpec(0), "b": None},
        2,
    )

    assert [chunk["a"].tolist() for chunk in chunks] == [[0.0, 1.0], [2.0, 3.0]]
    assert [chunk["b"] for chunk in chunks] == [1, 1]


class BlockMask:
    """Minimal block-mask stand-in carrying the batch-split fields."""

    def __init__(self, batch):
        self.kv_num_blocks = tp.zeros(batch, 2, 2, dtype=tp.int32)
        self.kv_indices = tp.zeros(batch, 2, 1, dtype=tp.int32)
        self.full_kv_num_blocks = None
        self.full_kv_indices = None
        self.BLOCK_SIZE = 2
        self.seq_lengths = None

    def mask_mod(self, b, h, q_idx, kv_idx):
        return None

    @classmethod
    def from_kv_blocks(cls, **kwargs):
        mask = cls.__new__(cls)
        mask.kv_num_blocks = kwargs["kv_num_blocks"]
        mask.kv_indices = kwargs["kv_indices"]
        mask.full_kv_num_blocks = kwargs["full_kv_num_blocks"]
        mask.full_kv_indices = kwargs["full_kv_indices"]
        mask.BLOCK_SIZE = kwargs["BLOCK_SIZE"]
        mask.mask_mod = kwargs["mask_mod"]
        mask.seq_lengths = kwargs["seq_lengths"]
        return mask
