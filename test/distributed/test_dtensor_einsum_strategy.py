"""Equation parsing and mesh strategy generation for contractions."""

import pytest

from tensorplay.distributed.tensor._ops import _einsum_strategy
from tensorplay.distributed.tensor.placement_types import Partial, Replicate, Shard


class _Mesh:
    def __init__(self, ndim):
        self.ndim = ndim


# --- equation parsing ------------------------------------------------------


def test_an_equation_splits_into_inputs_and_output():
    assert _einsum_strategy.EinsumDims.parse_equation("ij, jk -> ik") == (
        ["ij", "jk"],
        "ik",
    )


def test_an_equation_needs_an_output_expression():
    with pytest.raises(ValueError, match="output expression"):
        _einsum_strategy.EinsumDims.parse_equation("ij,jk")


def test_at_most_two_inputs_are_supported():
    with pytest.raises(ValueError, match="one or two inputs"):
        _einsum_strategy.EinsumDims.parse_equation("ij,jk,kl->il")


def test_parsed_dimensions_record_contracted_and_output_letters():
    dims = _einsum_strategy.EinsumDims.parse("ij,jk->ik")

    assert dims.input_dims == (("i", "j"), ("j", "k"))
    assert dims.output_dims == ("i", "k")
    assert dims.contracted_dims == ("j",)
    assert dims.contracting_dims == ("j",)


def test_batch_dimensions_appear_in_every_input():
    dims = _einsum_strategy.EinsumDims.parse("bij,bjk->bik")

    assert dims.batch_dims == ("b",)


def test_free_dimensions_are_attributed_to_one_side():
    dims = _einsum_strategy.EinsumDims.parse("bij,bjk->bik")

    assert dims.lhs_out_only_dims == ("i",)
    assert dims.rhs_out_only_dims == ("k",)


def test_a_single_input_has_no_one_sided_dimensions():
    dims = _einsum_strategy.EinsumDims.parse("ij->ji")

    assert dims.lhs_out_only_dims == ()
    assert dims.rhs_out_only_dims == ()
    assert dims.contracted_dims == ()


def test_a_pure_contraction_has_no_batch_dimensions():
    dims = _einsum_strategy.EinsumDims.parse("ij,jk->ik")

    assert dims.batch_dims == ()


# --- strategies ------------------------------------------------------------


def test_without_a_mesh_the_parsed_dimensions_are_returned():
    result = _einsum_strategy.gen_einsum_strategies("ij,jk->ik")

    assert len(result) == 1
    assert isinstance(result[0], _einsum_strategy.EinsumDims)
    assert result[0].contracted_dims == ("j",)


def test_a_one_dimensional_mesh_combines_every_placement_kind():
    strategy = _einsum_strategy.gen_einsum_strategies("ij,jk->ik", _Mesh(1))

    assert len(strategy.strategies) == 4
    placements = [entry.output_specs.placements for entry in strategy.strategies]
    assert (Replicate(),) in placements
    assert (Partial("sum"),) in placements
    assert (Shard(0),) in placements
    assert all(len(entry.input_specs) == 2 for entry in strategy.strategies)


def test_a_callable_rank_is_accepted():
    class _CallableRank:
        @staticmethod
        def ndim():
            return 1

    strategy = _einsum_strategy.gen_einsum_strategies("ij,jk->ik", _CallableRank())

    assert len(strategy.strategies) == 4


def test_two_mesh_dimensions_expand_each_combination():
    strategy = _einsum_strategy.gen_einsum_strategies("ij,jk->ik", _Mesh(2))

    assert len(strategy.strategies) == 16
    assert all(len(entry.output_specs.placements) == 2 for entry in strategy.strategies)


def test_a_batched_equation_produces_a_sharded_batch_strategy():
    strategy = _einsum_strategy.gen_einsum_strategies("bij,bjk->bik", _Mesh(1))

    placements = {entry.output_specs.placements for entry in strategy.strategies}
    assert (Shard(0),) in placements
    assert (Partial("sum"),) in placements


def test_a_batched_equation_on_two_mesh_dimensions_expands_further():
    strategy = _einsum_strategy.gen_einsum_strategies("bij,bjk->bik", _Mesh(2))

    assert len(strategy.strategies) == 25


def test_linearity_adds_a_partial_strategy():
    strategy = _einsum_strategy.gen_einsum_strategies(
        "ij,jk->ik", _Mesh(1), linearity=True
    )

    assert len(strategy.strategies) == 5
