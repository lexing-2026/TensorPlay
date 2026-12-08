import numpy as np
import pytest

import tensorplay as tp
import tensorplay.nn.functional as functional


def _identity_attention():
    query = tp.tensor(
        [[[1.0, 0.0]], [[0.0, 1.0]], [[1.0, 1.0]]], dtype=tp.float32)
    identity = np.eye(2, dtype=np.float32)
    in_proj_weight = tp.tensor(np.concatenate([identity, identity, identity]))
    out_proj_weight = tp.tensor(identity)
    return query, in_proj_weight, out_proj_weight


def test_causal_hint_requires_an_explicit_mask():
    query, in_proj_weight, out_proj_weight = _identity_attention()

    with pytest.raises(RuntimeError, match="Need attn_mask if specifying the is_causal"):
        functional.multi_head_attention_forward(
            query=query,
            key=query,
            value=query,
            embed_dim_to_check=2,
            num_heads=1,
            in_proj_weight=in_proj_weight,
            out_proj_weight=out_proj_weight,
            need_weights=True,
            is_causal=True,
        )


def test_weights_are_causal_with_an_explicit_causal_mask():
    query, in_proj_weight, out_proj_weight = _identity_attention()
    causal_mask = tp.full([3, 3], float("-inf")).triu(1)

    _, weights = functional.multi_head_attention_forward(
        query=query,
        key=query,
        value=query,
        embed_dim_to_check=2,
        num_heads=1,
        in_proj_weight=in_proj_weight,
        out_proj_weight=out_proj_weight,
        need_weights=True,
        attn_mask=causal_mask,
    )

    weight_array = weights.numpy()
    np.testing.assert_allclose(np.triu(weight_array[0], k=1), 0.0)
    np.testing.assert_allclose(weight_array.sum(axis=-1), 1.0)
