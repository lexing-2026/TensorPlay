"""Multi-head attention over (sequence, batch, embedding) inputs.

The module projects the query, key and value into ``num_heads`` subspaces,
scores every query against every key with a scaled dot product, normalizes the
scores with a softmax, and mixes the values with the resulting weights.  The
projection is computed once for all three roles when their dimensions agree,
and the optional bias/zero key-value rows extend the key sequence by one.

These tests compare the module against a small explicit reference, and cover
masking, the averaging of the per-head weights, the extra key-value rows, the
dropout and dtype behaviour, and the input validation.
"""

import math

import pytest

import tensorplay as tp
import tensorplay.nn as nn


def _reference(
    model,
    query,
    key,
    value,
    key_padding_mask=None,
    attn_mask=None,
    average_attn_weights=True,
    add_bias_kv=False,
    add_zero_attn=False,
):
    """Explicit head-by-head attention, independent of the module's kernel."""
    embed_dim = model.embed_dim
    num_heads = model.num_heads
    head_dim = model.head_dim
    tgt_len, bsz, _ = query.shape

    if model._qkv_same_embed_dim:
        weight = model.in_proj_weight
        bias = model.in_proj_bias
        q = query @ weight[:embed_dim].transpose(0, 1) + bias[:embed_dim]
        k = key @ weight[embed_dim : 2 * embed_dim].transpose(0, 1) + bias[
            embed_dim : 2 * embed_dim
        ]
        v = value @ weight[2 * embed_dim :].transpose(0, 1) + bias[2 * embed_dim :]
    else:
        b_q, b_k, b_v = tp.chunk(model.in_proj_bias, 3)
        q = query @ model.q_proj_weight.transpose(0, 1) + b_q
        k = key @ model.k_proj_weight.transpose(0, 1) + b_k
        v = value @ model.v_proj_weight.transpose(0, 1) + b_v

    extra = 0
    if add_bias_kv:
        k = tp.cat([k, model.bias_k.expand(1, bsz, embed_dim)], 0)
        v = tp.cat([v, model.bias_v.expand(1, bsz, embed_dim)], 0)
        extra += 1
    if add_zero_attn:
        k = tp.cat([k, tp.zeros(1, bsz, embed_dim)], 0)
        v = tp.cat([v, tp.zeros(1, bsz, embed_dim)], 0)
        extra += 1

    if extra and attn_mask is not None:
        if attn_mask.dim() == 2:
            fill = tp.zeros(attn_mask.shape[0], extra, dtype=attn_mask.dtype)
            attn_mask = tp.cat([attn_mask, fill], 1)
        else:
            fill = tp.zeros(
                attn_mask.shape[0], attn_mask.shape[1], extra, dtype=attn_mask.dtype
            )
            attn_mask = tp.cat([attn_mask, fill], 2)
    if extra and key_padding_mask is not None:
        fill = tp.zeros(key_padding_mask.shape[0], extra, dtype=tp.bool)
        key_padding_mask = tp.cat([key_padding_mask, fill], 1)

    if key_padding_mask is not None:
        padding = tp.where(
            key_padding_mask,
            tp.full(key_padding_mask.shape, float("-inf")),
            tp.zeros(key_padding_mask.shape),
        )

    outputs = []
    weights = []
    for head in range(num_heads):
        start = head * head_dim
        stop = start + head_dim
        q_h = q[..., start:stop]
        k_h = k[..., start:stop]
        v_h = v[..., start:stop]
        scores = (q_h.transpose(0, 1) @ k_h.transpose(0, 1).transpose(1, 2)) / math.sqrt(
            head_dim
        )
        if attn_mask is not None:
            if attn_mask.dim() == 2:
                scores = scores + tp.where(
                    attn_mask,
                    tp.full(attn_mask.shape, float("-inf")),
                    tp.zeros(attn_mask.shape),
                )
            else:
                scores = scores + attn_mask[head]
        if key_padding_mask is not None:
            scores = scores + padding.unsqueeze(1)
        head_weights = tp.softmax(scores, dim=-1)
        weights.append(head_weights)
        outputs.append(head_weights @ v_h.transpose(0, 1))

    output = tp.cat(outputs, 2).transpose(0, 1)
    output = output @ model.out_proj.weight.transpose(0, 1) + model.out_proj.bias

    all_weights = tp.stack(weights, 1)
    if average_attn_weights:
        all_weights = all_weights.mean(dim=1)
    return output, all_weights


def _assert_close(actual, expected, atol=2e-5):
    assert tuple(actual.shape) == tuple(expected.shape)
    assert float((actual - expected).abs().max()) <= atol


def _causal_mask(length):
    return tp.full([length, length], float("-inf")).triu(1)


# ---------------------------------------------------------------------------
# shapes and the basic computation
# ---------------------------------------------------------------------------


def test_time_first_output_shape():
    model = nn.MultiheadAttention(8, 4)

    output, weights = model(tp.randn(3, 2, 8), tp.randn(3, 2, 8), tp.randn(3, 2, 8))

    assert tuple(output.shape) == (3, 2, 8)
    assert tuple(weights.shape) == (2, 3, 3)


def test_batch_first_attention_matches_time_first():
    time_first = nn.MultiheadAttention(8, 4)
    batch_first = nn.MultiheadAttention(8, 4, batch_first=True)
    batch_first.load_state_dict(time_first.state_dict())
    queries = tp.randn(2, 3, 8)

    batched, _ = batch_first(queries, queries, queries)
    expected, _ = time_first(
        queries.transpose(0, 1), queries.transpose(0, 1), queries.transpose(0, 1)
    )

    _assert_close(batched.transpose(0, 1), expected)


def test_unbatched_input_squeezes_the_batch_dimension():
    model = nn.MultiheadAttention(8, 4)
    query = tp.randn(3, 8)

    output, weights = model(query, query, query)

    assert tuple(output.shape) == (3, 8)
    assert tuple(weights.shape) == (3, 3)


@pytest.mark.parametrize("batch_first", [True, False], ids=["batch_first", "time_first"])
@pytest.mark.parametrize(
    "average", [True, False], ids=["averaged_heads", "per_head"]
)
def test_matches_the_explicit_reference(batch_first, average):
    model = nn.MultiheadAttention(8, 4, batch_first=batch_first)
    query = tp.randn(3, 2, 8)
    key = tp.randn(4, 2, 8)
    value = tp.randn(4, 2, 8)
    if batch_first:
        query, key, value = (t.transpose(0, 1) for t in (query, key, value))

    output, weights = model(
        query, key, value, average_attn_weights=average
    )

    expected_output, expected_weights = _reference(
        model,
        query.transpose(0, 1) if batch_first else query,
        key.transpose(0, 1) if batch_first else key,
        value.transpose(0, 1) if batch_first else value,
        average_attn_weights=average,
    )
    if batch_first:
        expected_output = expected_output.transpose(0, 1)
    _assert_close(output, expected_output)
    _assert_close(weights, expected_weights)


def test_averaged_weights_are_the_mean_of_the_heads():
    model = nn.MultiheadAttention(8, 4)
    query = tp.randn(3, 2, 8)

    averaged = model(query, query, query)[1]
    per_head = model(query, query, query, average_attn_weights=False)[1]

    assert tuple(per_head.shape) == (2, 4, 3, 3)
    _assert_close(averaged, per_head.mean(dim=1))


def test_attention_weights_are_probabilities():
    model = nn.MultiheadAttention(8, 4)
    query = tp.randn(3, 2, 8)

    weights = model(query, query, query)[1]

    assert float(weights.min()) >= 0.0
    _assert_close(weights.sum(dim=-1), tp.ones(2, 3), atol=1e-6)


def test_need_weights_false_returns_none_and_matches_the_slow_path():
    model = nn.MultiheadAttention(8, 4)
    query = tp.randn(3, 2, 8)

    with_weights, weights = model(query, query, query)
    without_weights, none = model(query, query, query, need_weights=False)

    assert weights is not None
    assert none is None
    _assert_close(without_weights, with_weights)


def test_cloned_key_and_value_tensors_match_self_attention():
    model = nn.MultiheadAttention(8, 4)
    query = tp.randn(3, 2, 8)

    shared, _ = model(query, query, query)
    separate, _ = model(query, query.clone(), query.clone())

    _assert_close(shared, separate)


# ---------------------------------------------------------------------------
# masks
# ---------------------------------------------------------------------------


def test_boolean_attention_mask_excludes_the_masked_columns():
    model = nn.MultiheadAttention(8, 4)
    query = tp.randn(3, 2, 8)
    mask = tp.tensor(
        [[False, True, True], [False, True, False], [False, False, False]]
    )

    output, weights = model(query, query, query, attn_mask=mask)
    expected_output, expected_weights = _reference(model, query, query, query, attn_mask=mask)

    _assert_close(output, expected_output)
    _assert_close(weights, expected_weights)
    # Row 0 masks columns 1 and 2, row 1 masks column 1, row 2 keeps them all.
    assert float(weights[:, 0, 1].max()) == 0.0
    assert float(weights[:, 0, 2].max()) == 0.0
    assert float(weights[:, 1, 1].max()) == 0.0
    assert float(weights[:, 2].min()) >= 0.0


def test_additive_attention_mask_matches_the_boolean_mask():
    model = nn.MultiheadAttention(8, 4)
    query = tp.randn(3, 2, 8)
    boolean = tp.tensor([[False, True, False], [True, True, False], [False, False, True]])
    additive = tp.where(
        boolean,
        tp.full(boolean.shape, float("-inf")),
        tp.zeros(boolean.shape),
    )

    boolean_output, boolean_weights = model(query, query, query, attn_mask=boolean)
    additive_output, additive_weights = model(query, query, query, attn_mask=additive)

    _assert_close(boolean_output, additive_output)
    _assert_close(boolean_weights, additive_weights)


def test_three_dimensional_attention_mask_applies_per_batch_element():
    embed_dim, num_heads, batch_size, src_len, tgt_len = 8, 4, 3, 4, 2
    model = nn.MultiheadAttention(embed_dim, num_heads)
    query = tp.randn(batch_size, tgt_len, embed_dim)
    key = tp.randn(batch_size, src_len, embed_dim)
    mask = tp.zeros(batch_size, tgt_len, src_len, dtype=tp.bool)
    mask[0, 0, 1] = True
    mask[1, 1, 0] = True
    mask[1, 1, 2] = True
    mask[2, 0, 2] = True

    expanded = mask.unsqueeze(1).expand(batch_size, num_heads, tgt_len, src_len)
    output_3d, _ = model(
        query.transpose(0, 1),
        key.transpose(0, 1),
        key.transpose(0, 1),
        attn_mask=expanded.reshape(batch_size * num_heads, tgt_len, src_len),
    )

    for index in range(batch_size):
        output_2d, _ = model(
            query[index].unsqueeze(0).transpose(0, 1),
            key[index].unsqueeze(0).transpose(0, 1),
            key[index].unsqueeze(0).transpose(0, 1),
            attn_mask=mask[index],
        )
        _assert_close(
            output_3d.transpose(0, 1)[index].unsqueeze(0).transpose(0, 1),
            output_2d,
        )


def test_key_padding_mask_excludes_padded_keys():
    model = nn.MultiheadAttention(8, 4)
    query = tp.randn(3, 2, 8)
    key = tp.randn(4, 2, 8)
    key_padding_mask = tp.tensor([[False, False, True, True], [False, True, False, False]])

    output, weights = model(query, key, key, key_padding_mask=key_padding_mask)
    expected_output, expected_weights = _reference(
        model, query, key, key, key_padding_mask=key_padding_mask
    )

    _assert_close(output, expected_output)
    _assert_close(weights, expected_weights)
    # Batch 0 pads keys 2 and 3; batch 1 pads key 1.
    assert float(weights[0, :, 2:].max()) == 0.0
    assert float(weights[1, :, 1].max()) == 0.0


def test_key_padding_mask_for_unbatched_input_is_one_dimensional():
    model = nn.MultiheadAttention(8, 4)
    query = tp.randn(3, 8)
    key = tp.randn(4, 8)
    key_padding_mask = tp.tensor([False, False, True, True])

    output, weights = model(query, key, key, key_padding_mask=key_padding_mask)

    assert tuple(output.shape) == (3, 8)
    assert tuple(weights.shape) == (3, 4)
    assert float(weights[:, 2:].max()) <= 1e-6


# ---------------------------------------------------------------------------
# causal hint
# ---------------------------------------------------------------------------


def test_is_causal_requires_a_mask():
    model = nn.MultiheadAttention(8, 4)
    query = tp.randn(3, 2, 8)

    with pytest.raises(RuntimeError, match="Need attn_mask if specifying the is_causal"):
        model(query, query, query, is_causal=True)
    with pytest.raises(RuntimeError, match="Need attn_mask if specifying the is_causal"):
        model(query, query, query, is_causal=True, need_weights=False)


def test_is_causal_hint_is_ignored_once_a_mask_is_given():
    model = nn.MultiheadAttention(8, 4)
    query = tp.randn(4, 2, 8)
    mask = _causal_mask(4)

    hinted, hinted_weights = model(query, query, query, attn_mask=mask, is_causal=True)
    explicit, explicit_weights = model(query, query, query, attn_mask=mask)

    _assert_close(hinted, explicit)
    _assert_close(hinted_weights, explicit_weights)


def test_is_causal_fast_path_uses_the_hint_instead_of_the_mask():
    model = nn.MultiheadAttention(8, 4)
    query = tp.randn(4, 2, 8)
    mask = _causal_mask(4)

    hinted, _ = model(
        query, query, query, attn_mask=mask, is_causal=True, need_weights=False
    )
    explicit, _ = model(query, query, query, attn_mask=mask, need_weights=False)
    full, _ = model(query, query, query, need_weights=False)

    _assert_close(hinted, explicit)
    assert float((hinted - full).abs().max()) > 1e-4


# ---------------------------------------------------------------------------
# extra key/value rows
# ---------------------------------------------------------------------------


def test_add_bias_kv_appends_one_key_and_value():
    model = nn.MultiheadAttention(8, 4, add_bias_kv=True)
    with tp.no_grad():
        model.bias_k.normal_()
        model.bias_v.normal_()
    query = tp.randn(3, 2, 8)

    output, weights = model(query, query, query)
    expected_output, expected_weights = _reference(
        model, query, query, query, add_bias_kv=True
    )

    assert tuple(weights.shape) == (2, 3, 4)
    _assert_close(output, expected_output)
    _assert_close(weights, expected_weights)


def test_add_zero_attn_appends_a_zero_row():
    model = nn.MultiheadAttention(8, 4, add_zero_attn=True)
    query = tp.randn(3, 2, 8)

    output, weights = model(query, query, query)
    expected_output, expected_weights = _reference(
        model, query, query, query, add_zero_attn=True
    )

    assert tuple(weights.shape) == (2, 3, 4)
    _assert_close(output, expected_output)
    _assert_close(weights, expected_weights)


def test_bias_kv_and_zero_attn_combine_with_both_masks():
    model = nn.MultiheadAttention(8, 4, add_bias_kv=True, add_zero_attn=True)
    with tp.no_grad():
        model.bias_k.normal_()
        model.bias_v.normal_()
    query = tp.randn(3, 2, 8)
    key_padding_mask = tp.tensor([[False, True, False], [False, False, True]])
    attn_mask = tp.tensor(
        [[False, True, True], [False, False, True], [False, False, False]]
    )

    output, weights = model(
        query, query, query, key_padding_mask=key_padding_mask, attn_mask=attn_mask
    )
    expected_output, expected_weights = _reference(
        model,
        query,
        query,
        query,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
        add_bias_kv=True,
        add_zero_attn=True,
    )

    assert tuple(weights.shape) == (2, 3, 5)
    _assert_close(output, expected_output)
    _assert_close(weights, expected_weights)


# ---------------------------------------------------------------------------
# projections
# ---------------------------------------------------------------------------


def test_separate_key_and_value_dimensions():
    model = nn.MultiheadAttention(8, 4, kdim=5, vdim=6)
    query = tp.randn(3, 2, 8)
    key = tp.randn(4, 2, 5)
    value = tp.randn(4, 2, 6)

    output, weights = model(query, key, value)
    expected_output, expected_weights = _reference(model, query, key, value)

    _assert_close(output, expected_output)
    _assert_close(weights, expected_weights)


def test_state_dict_keys_depend_on_the_projection_layout():
    shared = nn.MultiheadAttention(8, 4)
    separate = nn.MultiheadAttention(8, 4, kdim=5)
    with_bias_rows = nn.MultiheadAttention(8, 4, add_bias_kv=True)

    assert sorted(shared.state_dict().keys()) == [
        "in_proj_bias",
        "in_proj_weight",
        "out_proj.bias",
        "out_proj.weight",
    ]
    assert sorted(separate.state_dict().keys()) == [
        "in_proj_bias",
        "k_proj_weight",
        "out_proj.bias",
        "out_proj.weight",
        "q_proj_weight",
        "v_proj_weight",
    ]
    assert "bias_k" in with_bias_rows.state_dict()
    assert "bias_v" in with_bias_rows.state_dict()


def test_no_bias_removes_both_projections_biases():
    model = nn.MultiheadAttention(8, 4, bias=False)

    assert model.in_proj_bias is None
    assert model.out_proj.bias is None
    output, _ = model(tp.randn(3, 2, 8), tp.randn(3, 2, 8), tp.randn(3, 2, 8))
    assert tuple(output.shape) == (3, 2, 8)


# ---------------------------------------------------------------------------
# dropout, dtype and gradients
# ---------------------------------------------------------------------------


def test_dropout_only_changes_the_result_in_training_mode():
    model = nn.MultiheadAttention(8, 4, dropout=0.5)
    query = tp.randn(4, 2, 8)

    model.train()
    first, _ = model(query, query, query)
    second, _ = model(query, query, query)
    assert float((first - second).abs().max()) > 0.0

    model.eval()
    third, _ = model(query, query, query)
    fourth, _ = model(query, query, query)
    _assert_close(third, fourth)


def test_float64_inputs_stay_in_double_precision():
    model = nn.MultiheadAttention(8, 4).to(tp.float64)
    query = tp.randn(3, 2, 8, dtype=tp.float64)

    output, weights = model(query, query, query)

    assert output.dtype == tp.float64
    assert weights.dtype == tp.float64


def test_backward_reaches_the_inputs_and_the_projections():
    model = nn.MultiheadAttention(8, 4)
    query = tp.randn(3, 2, 8, requires_grad=True)
    key = tp.randn(4, 2, 8, requires_grad=True)
    value = tp.randn(4, 2, 8, requires_grad=True)

    output, weights = model(query, key, value)
    (output.sum() + weights.sum()).backward()

    for tensor in (query, key, value):
        assert tensor.grad is not None
        assert float(tensor.grad.abs().sum()) > 0.0
    assert model.in_proj_weight.grad is not None
    assert float(model.in_proj_weight.grad.abs().sum()) > 0.0
    assert model.out_proj.weight.grad is not None
    assert float(model.out_proj.weight.grad.abs().sum()) > 0.0


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------


def test_embed_dim_must_be_divisible_by_num_heads():
    with pytest.raises(ValueError, match="embed_dim must be divisible by num_heads"):
        nn.MultiheadAttention(7, 4)
    with pytest.raises(ValueError, match="embed_dim must be divisible by num_heads"):
        nn.MultiheadAttention(8, 3)


def test_batched_inputs_must_all_be_three_dimensional():
    model = nn.MultiheadAttention(8, 4)

    with pytest.raises(AssertionError, match="must also be 3D"):
        model(tp.randn(3, 2, 8), tp.randn(3, 8), tp.randn(3, 2, 8))
    with pytest.raises(AssertionError, match="must also be 3D"):
        model(tp.randn(3, 2, 8), tp.randn(3, 2, 8), tp.randn(3, 8))


def test_unbatched_inputs_must_all_be_two_dimensional():
    model = nn.MultiheadAttention(8, 4)

    with pytest.raises(AssertionError, match="must also be 2D"):
        model(tp.randn(3, 8), tp.randn(3, 2, 8), tp.randn(3, 2, 8))


def test_query_key_value_must_share_the_embedding_dimension():
    model = nn.MultiheadAttention(8, 4)

    with pytest.raises(AssertionError, match="was expecting embedding dimension of 8"):
        model(tp.randn(3, 2, 5), tp.randn(3, 2, 8), tp.randn(3, 2, 8))


def test_key_and_value_must_have_the_same_shape():
    model = nn.MultiheadAttention(8, 4)

    with pytest.raises(AssertionError, match="does not match value shape"):
        model(tp.randn(3, 2, 8), tp.randn(2, 2, 8), tp.randn(3, 2, 8))


def test_attention_mask_rank_is_checked():
    model = nn.MultiheadAttention(8, 4)
    query = tp.randn(3, 2, 8)

    with pytest.raises(AssertionError, match="attn_mask must be 2D or 3D"):
        model(query, query, query, attn_mask=tp.zeros(3))


def test_two_dimensional_attention_mask_shape_is_checked():
    model = nn.MultiheadAttention(8, 4)
    query = tp.randn(3, 2, 8)

    with pytest.raises(RuntimeError, match="The shape of the 2D attn_mask"):
        model(query, query, query, attn_mask=tp.zeros(3, 2))


def test_three_dimensional_attention_mask_shape_is_checked():
    model = nn.MultiheadAttention(8, 4)
    query = tp.randn(3, 2, 8)

    with pytest.raises(RuntimeError, match="The shape of the 3D attn_mask"):
        model(query, query, query, attn_mask=tp.zeros(2, 3, 3))


def test_key_padding_mask_rank_and_shape_are_checked():
    model = nn.MultiheadAttention(8, 4)
    query = tp.randn(3, 2, 8)

    with pytest.raises(AssertionError, match="key_padding_mask must be 1D or 2D"):
        model(query, query, query, key_padding_mask=tp.zeros(1, 2, 3, dtype=tp.bool))
    with pytest.raises(AssertionError, match="Expected key_padded_mask.shape"):
        model(query, query, query, key_padding_mask=tp.zeros(3, 4, dtype=tp.bool))
