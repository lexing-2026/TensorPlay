"""The embedding lookup module.

``Embedding`` owns a table of rows and maps integer indices to those rows.  A
forward call gathers rows, pads the leading dimensions with the index shape and
the trailing dimensions with the table width; a backward call scatters the
incoming gradient back into the table, optionally in a sparse representation.
The module also supports a padding index that never receives gradient, a
maximum row norm applied in place, gradient scaling by index frequency and
construction from an existing table.

These tests check the gather and scatter definitions directly, then the
configuration switches around them.
"""

import pytest

import tensorplay as tp
import tensorplay.nn.functional as F


def _table(rows=4, width=3):
    values = tp.arange(rows * width, dtype=tp.float32) / 10.0
    return values.reshape(rows, width)


def _zeroed(rows=4, width=2):
    module = tp.nn.Embedding(rows, width)
    with tp.no_grad():
        module.weight.zero_()
    return module


# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------


def test_module_exposes_its_dimensions():
    module = tp.nn.Embedding(7, 5)

    assert module.num_embeddings == 7
    assert module.embedding_dim == 5
    assert tuple(module.weight.shape) == (7, 5)


def test_extra_repr_lists_the_non_default_options():
    text = repr(
        tp.nn.Embedding(
            10, 3, padding_idx=0, max_norm=1.0, scale_grad_by_freq=True, sparse=True
        )
    )

    assert "10, 3" in text
    assert "padding_idx=0" in text
    assert "max_norm=1.0" in text
    assert "scale_grad_by_freq=True" in text
    assert "sparse=True" in text


def test_default_padding_index_is_none():
    assert tp.nn.Embedding(4, 3).padding_idx is None


def test_negative_padding_indices_are_stored_relative_to_the_end():
    assert tp.nn.Embedding(4, 3, padding_idx=-2).padding_idx == 2
    assert tp.nn.Embedding(4, 3, padding_idx=2).padding_idx == 2


def test_padding_index_must_remain_inside_the_table():
    for padding_idx in (4, -5):
        with pytest.raises(AssertionError):
            tp.nn.Embedding(4, 3, padding_idx=padding_idx)


def test_padding_row_starts_at_zero():
    module = tp.nn.Embedding(4, 3, padding_idx=2)

    assert bool((module.weight[2] == 0).all())


def test_state_dict_round_trips_the_table():
    module = tp.nn.Embedding(4, 2)
    with tp.no_grad():
        module.weight.copy_(_table(4, 2))

    clone = tp.nn.Embedding(4, 2)
    clone.load_state_dict(module.state_dict())

    assert bool((clone.weight == module.weight).all())


# ---------------------------------------------------------------------------
# gather
# ---------------------------------------------------------------------------


def test_lookup_selects_the_requested_rows():
    module = tp.nn.Embedding(4, 3)
    with tp.no_grad():
        module.weight.copy_(_table())

    out = module(tp.tensor([1, 3]))

    assert bool((out[0] == module.weight[1]).all())
    assert bool((out[1] == module.weight[3]).all())


def test_output_shape_extends_the_index_shape():
    module = tp.nn.Embedding(5, 3)

    assert tuple(module(tp.tensor([[0, 1], [2, 3]])).shape) == (2, 2, 3)
    assert tuple(module(tp.tensor(2)).shape) == (3,)


def test_int32_indices_are_accepted():
    module = tp.nn.Embedding(4, 2)

    out = module(tp.tensor([1, 2], dtype=tp.int32))

    assert tuple(out.shape) == (2, 2)


def test_float_indices_are_rejected():
    module = tp.nn.Embedding(4, 2)

    with pytest.raises(TypeError):
        module(tp.tensor([1.0, 2.0]))


def test_negative_indices_address_rows_from_the_end():
    module = tp.nn.Embedding(4, 3)
    with tp.no_grad():
        module.weight.copy_(_table())

    out = module(tp.tensor([-1]))

    assert bool((out[0] == module.weight[3]).all())


def test_repeated_indices_repeat_rows():
    module = tp.nn.Embedding(4, 3)
    with tp.no_grad():
        module.weight.copy_(_table())

    out = module(tp.tensor([2, 2, 2]))

    assert bool((out[0] == out[1]).all())
    assert bool((out[1] == out[2]).all())


def test_padding_index_lookups_are_zero():
    module = tp.nn.Embedding(4, 3, padding_idx=1)

    out = module(tp.tensor([1, 2]))

    assert bool((out[0] == 0).all())


def test_matches_the_functional_form():
    module = tp.nn.Embedding(4, 3)
    with tp.no_grad():
        module.weight.copy_(_table())

    indices = tp.tensor([0, 2, 3])
    assert bool((module(indices) == F.embedding(indices, module.weight)).all())


def test_functional_form_supports_a_padding_index():
    weight = tp.ones(4, 2, requires_grad=True)

    out = F.embedding(tp.tensor([1, 2]), weight, padding_idx=2)
    out.sum().backward()

    # The lookup still returns the stored row; the padding index only keeps the
    # row out of the gradient.
    assert bool((out[1] == 1).all())
    assert bool((weight.grad[2] == 0).all())
    assert bool((weight.grad[1] == 1).all())


# ---------------------------------------------------------------------------
# scatter
# ---------------------------------------------------------------------------


def test_dense_gradient_accumulates_repeated_indices():
    module = _zeroed()

    module(tp.tensor([1, 1, 1, 2])).sum().backward()

    assert float(module.weight.grad[1, 0]) == 3.0
    assert float(module.weight.grad[2, 0]) == 1.0
    assert bool((module.weight.grad[0] == 0).all())
    assert bool((module.weight.grad[3] == 0).all())


def test_padding_index_gradient_stays_zero():
    module = tp.nn.Embedding(4, 2, padding_idx=1)

    module(tp.tensor([1, 2, 1])).sum().backward()

    assert bool((module.weight.grad[1] == 0).all())
    assert bool((module.weight.grad[2] == 1.0).all())


def test_sparse_gradient_is_sparse():
    module = tp.nn.Embedding(5, 3, sparse=True)

    module(tp.tensor([1, 3])).sum().backward()

    assert module.weight.grad.is_sparse
    assert tuple(module.weight.grad.shape) == (5, 3)


def test_sparse_and_dense_gradients_agree():
    indices = tp.tensor([0, 2, 2, 4])
    dense = tp.nn.Embedding(5, 3)
    sparse = tp.nn.Embedding(5, 3, sparse=True)

    dense(indices).sum().backward()
    sparse(indices).sum().backward()

    assert bool((sparse.weight.grad.to_dense() == dense.weight.grad).all())


def test_scale_grad_by_freq_divides_by_the_occurrence_count():
    plain = _zeroed()
    scaled = _zeroed()
    scaled.scale_grad_by_freq = True

    indices = tp.tensor([1, 1, 1, 2])
    plain(indices).sum().backward()
    scaled(indices).sum().backward()

    assert float(plain.weight.grad[1, 0]) == 3.0
    assert float(scaled.weight.grad[1, 0]) == 1.0
    assert float(scaled.weight.grad[2, 0]) == 1.0


def test_sparse_empty_tables_produce_sparse_gradients():
    empty_table = tp.nn.Embedding(0, 0, sparse=True)
    empty_indices = tp.tensor([], dtype=tp.int64)

    empty_table(empty_indices).sum().backward()
    assert empty_table.weight.grad.is_sparse
    assert tuple(empty_table.weight.grad.shape) == (0, 0)

    narrow = tp.nn.Embedding(10, 0, sparse=True)
    narrow(tp.tensor([[0, 2], [1, 3]])).sum().backward()
    assert narrow.weight.grad.is_sparse
    assert tuple(narrow.weight.grad.shape) == (10, 0)


# ---------------------------------------------------------------------------
# maximum norm
# ---------------------------------------------------------------------------


def test_max_norm_renormalizes_the_rows_it_touches():
    module = tp.nn.Embedding(4, 2, max_norm=1.0)
    with tp.no_grad():
        module.weight.fill_(5.0)

    out = module(tp.tensor([0, 1]))

    assert float(module.weight[0].norm()) <= 1.0 + 1e-6
    assert float(module.weight[1].norm()) <= 1.0 + 1e-6
    assert bool((out[0] == out[1]).all())


def test_max_norm_leaves_untouched_rows_alone():
    module = tp.nn.Embedding(4, 2, max_norm=1.0)
    with tp.no_grad():
        module.weight.fill_(5.0)

    module(tp.tensor([0]))

    assert float(module.weight[2].norm()) == pytest.approx(float(tp.tensor(50.0).sqrt()))


def test_max_norm_supports_the_infinity_norm():
    module = tp.nn.Embedding(3, 2, max_norm=1.0, norm_type=float("inf"))
    with tp.no_grad():
        module.weight.copy_(tp.tensor([[3.0, -2.0], [0.5, 0.25], [9.0, 9.0]]))

    module(tp.tensor([0]))

    assert float(module.weight[0].abs().max()) <= 1.0 + 1e-6


def test_max_norm_renormalizes_a_repeated_row_once():
    module = tp.nn.Embedding(20, 4, max_norm=1.0)

    out = module(tp.tensor([2, 8, 8, 6, 2]))

    assert bool((out[0] == out[4]).all())
    assert bool((out[1] == out[2]).all())


def test_max_norm_still_propagates_gradient():
    module = tp.nn.Embedding(3, 2, max_norm=1.0)
    with tp.no_grad():
        module.weight.fill_(5.0)

    module(tp.tensor([0, 1])).sum().backward()

    assert float(module.weight.grad.abs().sum()) > 0.0


# ---------------------------------------------------------------------------
# construction from a table
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype",
    [tp.uint8, tp.int8, tp.int16, tp.int32, tp.int64, tp.float32, tp.float64],
)
def test_from_pretrained_keeps_values_and_dtype(dtype):
    table = tp.tensor([[1, 2, 3], [4, 5, 6]], dtype=dtype)
    module = tp.nn.Embedding.from_pretrained(table)

    assert module.weight.dtype == dtype
    assert bool((module.weight == table).all())
    assert tuple(module.weight.shape) == (2, 3)


def test_from_pretrained_freezes_by_default():
    module = tp.nn.Embedding.from_pretrained(tp.ones(3, 2))

    assert module.weight.requires_grad is False


def test_from_pretrained_can_stay_trainable():
    module = tp.nn.Embedding.from_pretrained(tp.ones(3, 2), freeze=False)

    assert module.weight.requires_grad is True


def test_from_pretrained_shares_the_supplied_table():
    table = tp.ones(3, 2)
    module = tp.nn.Embedding.from_pretrained(table)

    with tp.no_grad():
        table[0].fill_(7.0)

    assert bool((module(tp.tensor([0]))[0] == 7.0).all())


def test_from_pretrained_keeps_the_padding_vector():
    table = tp.ones(4, 3)
    table[2].fill_(7.0)

    module = tp.nn.Embedding.from_pretrained(table, padding_idx=2)

    assert bool((module.weight[2] == 7.0).all())


def test_from_pretrained_honours_the_options():
    module = tp.nn.Embedding.from_pretrained(
        tp.ones(2, 3),
        max_norm=2.0,
        norm_type=0.5,
        scale_grad_by_freq=True,
        sparse=True,
    )

    assert module.max_norm == 2.0
    assert module.norm_type == 0.5
    assert module.scale_grad_by_freq is True
    assert module.sparse is True


def test_from_pretrained_renormalizes_on_first_lookup():
    table = tp.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    module = tp.nn.Embedding.from_pretrained(table, max_norm=2.0, norm_type=0.5)

    out = module(tp.tensor([0, 1]))

    assert float(out[0].norm(p=0.5)) <= 2.0 + 1e-5
    assert float(out[1].norm(p=0.5)) <= 2.0 + 1e-5


def test_from_pretrained_rejects_a_non_matrix():
    with pytest.raises(AssertionError, match="2-dimensional"):
        tp.nn.Embedding.from_pretrained(tp.zeros(3))
    with pytest.raises(AssertionError, match="2-dimensional"):
        tp.nn.Embedding.from_pretrained(tp.zeros(2, 3, 4))


def test_embeddingbag_from_pretrained_looks_up_the_table():
    table = tp.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    module = tp.nn.EmbeddingBag.from_pretrained(table)

    out = module(tp.tensor([0, 1]), tp.tensor([0, 1]))

    assert bool((out[0] == table[0]).all())
    assert bool((out[1] == table[1]).all())


def test_embeddingbag_from_pretrained_keeps_options():
    module = tp.nn.EmbeddingBag.from_pretrained(
        tp.ones(2, 3), freeze=False, mode="sum", include_last_offset=True
    )

    assert module.weight.requires_grad is True
    assert module.mode == "sum"
    assert module.include_last_offset is True


def test_embeddingbag_from_pretrained_rejects_a_non_matrix():
    with pytest.raises(AssertionError, match="2-dimensional"):
        tp.nn.EmbeddingBag.from_pretrained(tp.zeros(3))
