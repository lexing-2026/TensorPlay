"""Shape maps and placement propagation for view-like operations.

The dimension maps are pure functions and the propagation helper runs on
light-weight placement tuples, so these checks need neither a device mesh nor
a tensor.
"""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from tensorplay.distributed.tensor._op_schema import OpSchema, OpSpec, OpStrategy
from tensorplay.distributed.tensor._ops import _view_ops as module
from tensorplay.distributed.tensor._ops._view_ops import (
    Broadcast,
    ClaimedDim,
    Flatten,
    InputDim,
    NewDim,
    Repeat,
    Singleton,
    Split,
    _expand_rule,
    _explicit_unbacked_hint,
    _repeat_rule,
    _split_factor_matches,
    _view_group_rule,
    _view_strategy,
    dim_atleast_3d,
    dim_flatten,
    dim_movedim,
    dim_pad_left,
    dim_reduction,
    dim_repeat,
    dim_squeeze,
    dim_tile,
    dim_transpose,
    dim_unsqueeze,
    dim_view_as_real,
    dim_maps,
    expand,
    infer_size,
    normalize_sizes,
    propagate_shape_and_sharding,
    register_view_ops,
    view_as_complex_single_dim_strategy,
    view_groups,
)
from tensorplay.distributed.tensor.placement_types import (
    Partial,
    Replicate,
    Shard,
    _StridedShard,
)

# --- fixtures -------------------------------------------------------------


class Mesh:
    def __init__(self, sizes=(2,)):
        self._sizes = tuple(sizes)

    def ndim(self):
        return len(self._sizes)

    def size(self, dimension):
        return self._sizes[dimension]

    def get_coordinate(self):
        return None

    @property
    def shape(self):
        return self._sizes


def meta(shape):
    stride = []
    running = 1
    for size in reversed(tuple(shape)):
        stride.append(running)
        running *= int(size)
    return TensorMeta(tuple(shape), tuple(reversed(stride)), tp.float32)


def spec(shape, placements, mesh):
    return DTensorSpec(mesh, tuple(placements), meta(shape))


def strategy(*specs):
    return OpStrategy([OpSpec(output_specs=value) for value in specs])


# --- dimension descriptors ------------------------------------------------


def test_claimed_dimension_holds_both_indices():
    value = ClaimedDim(1, 3)

    assert value.input_dim == 1
    assert value.output_dim == 3


def test_singleton_has_no_inputs():
    assert list(Singleton().inputs()) == []


def test_input_dimensions_compare_by_index():
    assert InputDim(0) == InputDim(0)
    assert InputDim(0) != InputDim(1)
    assert hash(InputDim(2)) == hash(InputDim(2))


def test_input_dimensions_reject_foreign_values():
    with pytest.raises(TypeError, match="cannot compare InputDim"):
        InputDim(0) == 5


def test_input_dimensions_defer_to_other_descriptors():
    assert InputDim(0) != Singleton()


def test_broadcast_new_wraps_dimensions():
    value = Broadcast.new(InputDim(1), 4)

    assert value == Broadcast(InputDim(1), 4)


def test_broadcast_input_dimension_requires_a_direct_source():
    assert Broadcast(InputDim(1), 4).input_dim == 1
    with pytest.raises(AttributeError, match="not direct"):
        Broadcast(Singleton(), 4).input_dim


def test_broadcast_inputs_expose_the_source():
    assert list(Broadcast(InputDim(1), 4).inputs()) == [InputDim(1)]


def test_new_dimension_collapses_unit_sizes():
    assert isinstance(NewDim.new(1), Singleton)
    assert NewDim.new(3) == NewDim(3)


def test_repeat_new_keeps_single_repetitions():
    source = InputDim(0)

    assert Repeat.new(source, 1) is source
    assert Repeat.new(source, 3) == Repeat(source, 3)


def test_repeat_new_broadcasts_singletons():
    assert Repeat.new(Singleton(), 4) == Broadcast(Singleton(), 4)


def test_repeat_inputs_expose_the_source():
    assert list(Repeat(InputDim(0), 2).inputs()) == [InputDim(0)]


def test_flatten_new_collapses_trivial_groups():
    source = InputDim(0)

    assert isinstance(Flatten.new(()), Singleton)
    assert Flatten.new((source,)) is source


def test_flatten_new_keeps_multiple_dimensions():
    value = Flatten.new((InputDim(0), InputDim(1)))

    assert value == Flatten((InputDim(0), InputDim(1)))
    assert list(value.inputs()) == [InputDim(0), InputDim(1)]


def test_split_new_keeps_single_dimension_groups():
    source = InputDim(0)

    assert Split.new(source, (4,), 0) is source
    with pytest.raises(IndexError, match="split index must be zero"):
        Split.new(source, (4,), 1)


def test_split_new_drops_unit_dimensions():
    assert isinstance(Split.new(InputDim(0), (2, 1, 3), 1), Singleton)


def test_split_new_remaps_remaining_dimensions():
    value = Split.new(InputDim(0), (2, 1, 3), 2)

    assert value == Split(InputDim(0), (2, 3), 1)


def test_split_inputs_expose_the_source():
    assert list(Split(InputDim(0), (2, 3), 0).inputs()) == [InputDim(0)]


# --- padding and rank lifting --------------------------------------------


def test_pad_left_adds_leading_singletons():
    assert dim_pad_left(2, 2) == (InputDim(0), InputDim(1))
    assert dim_pad_left(2, 4) == (
        Singleton(),
        Singleton(),
        InputDim(0),
        InputDim(1),
    )
    assert dim_pad_left(0, 2) == (Singleton(), Singleton())


def test_atleast_three_dimensions_for_scalars():
    assert dim_atleast_3d(0) == (Singleton(), Singleton(), Singleton())


def test_atleast_three_dimensions_for_vectors():
    assert dim_atleast_3d(1) == (Singleton(), InputDim(0), Singleton())


def test_atleast_three_dimensions_for_matrices():
    assert dim_atleast_3d(2) == (InputDim(0), InputDim(1), Singleton())


def test_atleast_three_dimensions_keeps_higher_ranks():
    assert dim_atleast_3d(4) == (
        InputDim(0),
        InputDim(1),
        InputDim(2),
        InputDim(3),
    )


# --- expansion ------------------------------------------------------------


def test_expand_pads_and_broadcasts():
    result = expand((3, 1), (2, 3, 4))

    assert result == (
        NewDim(2),
        InputDim(0),
        Broadcast(InputDim(1), 4),
    )


def test_expand_broadcasts_unit_dimensions():
    result = expand((1, 3), (2, 3))

    assert result == (Broadcast(InputDim(0), 2), InputDim(1))


def test_expand_keeps_matching_dimensions():
    assert expand((2, 3), (2, 3)) == (InputDim(0), InputDim(1))
    assert expand((2, 3), (2, -1)) == (InputDim(0), InputDim(1))
    assert expand((1,), (1,)) == (InputDim(0),)


def test_expand_rejects_rank_reduction():
    with pytest.raises(ValueError, match="fewer dimensions"):
        expand((2, 3), (3,))


def test_expand_rejects_inferred_new_dimensions():
    with pytest.raises(ValueError, match="cannot use -1"):
        expand((2, 3), (-1, 2, 3))


def test_expand_rejects_incompatible_sizes():
    with pytest.raises(ValueError, match="incompatible"):
        expand((3,), (4,))


def test_normalize_sizes_unwraps_nested_sequences():
    assert normalize_sizes((2, 3)) == (2, 3)
    assert normalize_sizes(((2, 3),)) == (2, 3)
    assert normalize_sizes([2, 3]) == (2, 3)


def test_normalize_sizes_rejects_non_integers():
    with pytest.raises(ValueError):
        normalize_sizes(("a",))


# --- flattening -----------------------------------------------------------


def test_flatten_scalar_becomes_singleton():
    assert dim_flatten(0) == (Singleton(),)


def test_flatten_full_rank():
    assert dim_flatten(3) == (Flatten((InputDim(0), InputDim(1), InputDim(2))),)


def test_flatten_partial_range():
    assert dim_flatten(4, 1, 2) == (
        InputDim(0),
        Flatten((InputDim(1), InputDim(2))),
        InputDim(3),
    )


def test_flatten_normalizes_negative_dimensions():
    assert dim_flatten(3, -2, -1) == (
        InputDim(0),
        Flatten((InputDim(1), InputDim(2))),
    )


def test_flatten_rejects_reversed_ranges():
    with pytest.raises(ValueError, match="must not exceed"):
        dim_flatten(3, 2, 1)


# --- dimension movement ---------------------------------------------------


def test_movedim_identity():
    assert dim_movedim(3, (), ()) == (InputDim(0), InputDim(1), InputDim(2))


def test_movedim_swaps_dimensions():
    assert dim_movedim(3, (0, 1), (1, 0)) == (
        InputDim(1),
        InputDim(0),
        InputDim(2),
    )


def test_movedim_accepts_negative_dimensions():
    assert dim_movedim(3, -1, 0) == (
        InputDim(2),
        InputDim(0),
        InputDim(1),
    )


def test_movedim_requires_equal_lengths():
    with pytest.raises(ValueError, match="equal length"):
        dim_movedim(3, (0,), (0, 1))


def test_movedim_requires_unique_destinations():
    with pytest.raises(ValueError, match="must be unique"):
        dim_movedim(3, (0, 1), (1, 1))


# --- repetition -----------------------------------------------------------


def test_repeat_requires_enough_sizes():
    with pytest.raises(ValueError, match="fewer dimensions"):
        dim_repeat(3, (2, 3))


def test_repeat_maps_leading_sizes_to_new_dimensions():
    assert dim_repeat(1, (2, 3)) == (
        Broadcast(Singleton(), 2),
        Repeat(InputDim(0), 3),
    )


def test_repeat_drops_unit_leading_sizes():
    assert dim_repeat(2, (1, 2, 3)) == (
        Singleton(),
        Repeat(InputDim(0), 2),
        Repeat(InputDim(1), 3),
    )


def test_repeat_normalizes_nested_sizes():
    assert dim_repeat(2, ((2, 3),)) == (
        Repeat(InputDim(0), 2),
        Repeat(InputDim(1), 3),
    )


# --- inferred sizes -------------------------------------------------------


def test_infer_size_accepts_exact_shapes():
    assert infer_size(12, (3, 4)) == (3, 4)
    assert infer_size(1, ()) == ()


def test_infer_size_resolves_one_unknown():
    assert infer_size(12, (2, -1)) == (2, 6)
    assert infer_size(12, (-1, 4)) == (3, 4)


def test_infer_size_rejects_several_unknowns():
    with pytest.raises(ValueError, match="only one dimension"):
        infer_size(12, (2, -1, -1))


def test_infer_size_rejects_non_integral_results():
    with pytest.raises(ValueError, match="not integral"):
        infer_size(10, (-1, 4))


def test_infer_size_rejects_zero_known_products():
    with pytest.raises(ValueError, match="not integral"):
        infer_size(12, (0, -1))


def test_infer_size_rejects_mismatched_products():
    with pytest.raises(ValueError, match="number of elements"):
        infer_size(12, (3, 5))


# --- grouping views -------------------------------------------------------


def test_view_groups_identity():
    assert view_groups((2, 3), (2, 3)) == (InputDim(0), InputDim(1))


def test_view_groups_flattens_dimensions():
    assert view_groups((2, 3), (6,)) == (
        Flatten((InputDim(0), InputDim(1))),
    )


def test_view_groups_splits_a_dimension():
    assert view_groups((6,), (2, 3)) == (
        Split(InputDim(0), (2, 3), 0),
        Split(InputDim(0), (2, 3), 1),
    )


def test_view_groups_can_flatten_and_split():
    assert view_groups((2, 3), (3, 2)) == (
        Split(Flatten((InputDim(0), InputDim(1))), (3, 2), 0),
        Split(Flatten((InputDim(0), InputDim(1))), (3, 2), 1),
    )


def test_view_groups_resolves_inferred_dimensions():
    assert view_groups((2, 3), (2, -1)) == (InputDim(0), InputDim(1))


def test_view_groups_keeps_zero_sized_identity_views():
    assert view_groups((0, 3), (0, 3)) == (InputDim(0), InputDim(1))


def test_view_groups_rejects_zero_sized_reshapes():
    with pytest.raises(ValueError, match="zero-sized reshape"):
        view_groups((0, 3), (0, 1, 3))


def test_view_groups_rejects_mismatched_element_counts():
    with pytest.raises(ValueError, match="number of elements"):
        view_groups((2, 3), (4,))


# --- tiling and transposition --------------------------------------------


def test_tile_repeats_each_dimension():
    assert dim_tile(2, (2, 3)) == (
        Repeat(InputDim(0), 2),
        Repeat(InputDim(1), 3),
    )


def test_tile_pads_short_size_lists():
    assert dim_tile(3, (2, 3)) == (
        InputDim(0),
        Repeat(InputDim(1), 2),
        Repeat(InputDim(2), 3),
    )


def test_transpose_swaps_dimensions():
    assert dim_transpose(3, 0, 2) == (
        InputDim(2),
        InputDim(1),
        InputDim(0),
    )
    assert dim_transpose(2, -1, 0) == (InputDim(1), InputDim(0))


# --- squeezing and unsqueezing -------------------------------------------


def test_squeeze_removes_every_unit_dimension():
    assert dim_squeeze((1, 2, 1, 3)) == (InputDim(1), InputDim(3))


def test_squeeze_removes_only_the_requested_dimension():
    assert dim_squeeze((1, 2, 1, 3), 0) == (
        InputDim(1),
        InputDim(2),
        InputDim(3),
    )


def test_squeeze_accepts_dimension_sequences():
    assert dim_squeeze((1, 2, 1, 3), (0, 2)) == (InputDim(1), InputDim(3))


def test_squeeze_keeps_non_unit_dimensions():
    assert dim_squeeze((1, 2, 3), 1) == (
        InputDim(0),
        InputDim(1),
        InputDim(2),
    )


def test_unsqueeze_inserts_a_unit_dimension():
    assert dim_unsqueeze(2, 0) == (Singleton(), InputDim(0), InputDim(1))
    assert dim_unsqueeze(2, 2) == (InputDim(0), InputDim(1), Singleton())
    assert dim_unsqueeze(2, -1) == (InputDim(0), InputDim(1), Singleton())


def test_unsqueeze_rejects_positions_outside_the_output_rank():
    with pytest.raises(IndexError, match="outside the output rank"):
        dim_unsqueeze(2, 3)
    with pytest.raises(IndexError, match="outside the output rank"):
        dim_unsqueeze(2, -4)


# --- complex views and reductions ----------------------------------------


def test_view_as_real_splits_the_last_dimension():
    assert dim_view_as_real((2, 4)) == (
        InputDim(0),
        Split(InputDim(1), (4, 2), 0),
        Split(InputDim(1), (4, 2), 1),
    )


def test_view_as_real_requires_a_dimension():
    with pytest.raises(ValueError, match="at least one dimension"):
        dim_view_as_real(())


def test_reduction_drops_reduced_dimensions():
    assert dim_reduction(3, 1, False) == (InputDim(0), InputDim(2))


def test_reduction_keeps_reduced_dimensions_as_singletons():
    assert dim_reduction(3, 1, True) == (
        InputDim(0),
        Singleton(),
        InputDim(2),
    )


def test_reduction_of_every_dimension():
    assert dim_reduction(2, None, False) == ()
    assert dim_reduction(2, None, True) == (Singleton(), Singleton())


# --- argument rules -------------------------------------------------------


def test_view_group_rule_reads_positional_sizes():
    value = SimpleNamespace(shape=(2, 3))

    assert _view_group_rule(value, 6) == (Flatten((InputDim(0), InputDim(1))),)


def test_view_group_rule_reads_keyword_shapes():
    value = SimpleNamespace(shape=(2, 3))

    assert _view_group_rule(value, shape=(6,)) == (
        Flatten((InputDim(0), InputDim(1))),
    )


def test_expand_rule_ignores_trailing_flags():
    value = SimpleNamespace(shape=(1, 3))

    assert _expand_rule(value, 2, 3, True) == (
        Broadcast(InputDim(0), 2),
        InputDim(1),
    )


def test_expand_rule_reads_keyword_shapes():
    value = SimpleNamespace(shape=(3,))

    assert _expand_rule(value, size=(2, 3)) == (
        NewDim(2),
        InputDim(0),
    )


def test_repeat_rule_uses_the_input_rank():
    value = SimpleNamespace(ndim=2, shape=(2, 3))

    assert _repeat_rule(value, 2, 2) == (
        Repeat(InputDim(0), 2),
        Repeat(InputDim(1), 2),
    )


def test_dimension_map_table_covers_shape_operations():
    for name in (
        "flatten",
        "movedim",
        "permute",
        "reshape",
        "reshape_as",
        "squeeze",
        "tile",
        "transpose",
        "unsqueeze",
        "view",
        "view_as",
        "view_as_real",
    ):
        assert name in dim_maps


# --- placement propagation -----------------------------------------------


def test_propagation_keeps_replication():
    assert propagate_shape_and_sharding(
        [Replicate()], (4,), dim_pad_left(1, 1), (2,)
    ) == ((Replicate(),), [Replicate()])


def test_propagation_keeps_matching_shards():
    assert propagate_shape_and_sharding(
        [Shard(0)], (4,), dim_pad_left(1, 1), (2,)
    ) == ((Shard(0),), [Shard(0)])


def test_propagation_keeps_flattenable_leading_shards():
    result = propagate_shape_and_sharding(
        [Shard(0)], (2, 3), view_groups((2, 3), (6,)), (2,)
    )

    assert result == ((Shard(0),), [Shard(0)])


def test_propagation_replicates_inner_flattened_shards():
    result = propagate_shape_and_sharding(
        [Shard(1)], (2, 3), view_groups((2, 3), (6,)), (2,)
    )

    assert result == ((Replicate(),), [Replicate()])


def test_propagation_marks_strict_inner_flatten_shards_as_strided():
    result = propagate_shape_and_sharding(
        [Shard(1)], (2, 3), view_groups((2, 3), (6,)), (2,), True
    )

    placement = result[1][0]
    assert isinstance(placement, _StridedShard)
    assert placement.dim == 0
    assert placement.split_factor == 2


def test_propagation_rewrites_transposed_shards():
    assert propagate_shape_and_sharding(
        [Shard(0)], (2, 3), dim_transpose(2, 0, 1), (2,)
    ) == ((Shard(0),), [Shard(1)])


def test_propagation_keeps_reductions():
    assert propagate_shape_and_sharding(
        [Partial("sum")], (2, 3), dim_transpose(2, 0, 1), (2,)
    ) == ((Partial("sum"),), [Partial("sum")])


def test_propagation_splits_across_mesh_dimensions():
    assert propagate_shape_and_sharding(
        [Shard(0), Replicate()],
        (4,),
        view_groups((4,), (2, 2)),
        (2, 2),
    ) == ((Shard(0), Replicate()), [Shard(0), Replicate()])


def test_propagation_replicates_dimensions_removed_from_the_rule():
    assert propagate_shape_and_sharding(
        [Shard(0)], (1, 3), dim_squeeze((1, 3), 0), (2,)
    ) == ((Replicate(),), [Replicate()])


def test_propagation_rejects_strict_removal_of_shards():
    with pytest.raises(RuntimeError, match="cannot be changed by this view"):
        propagate_shape_and_sharding(
            [Shard(0)], (1, 3), dim_squeeze((1, 3), 0), (2,), True
        )


def test_propagation_requires_one_placement_per_mesh_dimension():
    with pytest.raises(ValueError, match="equal length"):
        propagate_shape_and_sharding(
            [Shard(0)], (4,), view_groups((4,), (2, 2)), (2, 2)
        )


# --- strategy construction ------------------------------------------------


def test_view_strategy_builds_output_and_input_specs():
    mesh = Mesh()
    input_strategy = strategy(spec((2, 3), (Shard(1),), mesh))

    result = _view_strategy(
        mesh, OpSchema("reshape", [input_strategy, 6]), dim_maps["reshape"], False
    )

    assert len(result.strategies) == 1
    entry = result.strategies[0]
    assert entry.output_spec.placements == (Replicate(),)
    assert entry.input_specs[0].placements == (Replicate(),)
    assert entry.redistribute_cost == [[0.0]]


def test_view_strategy_keeps_shards_for_identity_views():
    mesh = Mesh()
    input_strategy = strategy(spec((2, 3), (Shard(1),), mesh))

    result = _view_strategy(
        mesh, OpSchema("view", [input_strategy, (2, 3)]), dim_maps["view"], False
    )

    entry = result.strategies[0]
    assert entry.output_spec.placements == (Shard(1),)
    assert entry.input_specs[0].placements == (Shard(1),)


def test_view_strategy_expands_every_input_choice():
    mesh = Mesh()
    input_strategy = strategy(
        spec((2, 3), (Shard(0),), mesh),
        spec((2, 3), (Shard(1),), mesh),
    )

    result = _view_strategy(
        mesh, OpSchema("reshape", [input_strategy, 6]), dim_maps["reshape"], False
    )

    assert [entry.output_spec.placements for entry in result.strategies] == [
        (Shard(0),),
        (Replicate(),),
    ]


def test_view_strategy_requires_an_operation_strategy():
    with pytest.raises(AssertionError, match="expected OpStrategy"):
        _view_strategy(
            Mesh(), OpSchema("reshape", [None, 6]), dim_maps["reshape"], False
        )


def test_view_as_complex_strategy_shards_existing_dimensions():
    strategies = view_as_complex_single_dim_strategy("op", [meta((2, 3, 4))], {})

    assert strategies[0][0].dim == 0
    assert strategies[1][0].dim == 1
    assert strategies[-2][0] == Partial("sum")
    assert strategies[-1][0] == Partial("avg")
    assert all(entry[0] == entry[1] for entry in strategies)


def test_view_as_complex_requires_a_dimension():
    with pytest.raises(ValueError, match="at least one dimension"):
        view_as_complex_single_dim_strategy("op", [meta(())], {})


def test_view_as_complex_requires_metadata():
    with pytest.raises(AssertionError, match="expected TensorMeta"):
        view_as_complex_single_dim_strategy("op", [None], {})


# --- helpers --------------------------------------------------------------


def test_unbacked_hints_convert_numeric_values():
    assert _explicit_unbacked_hint(3) == 3
    assert _explicit_unbacked_hint("4") == 4
    assert _explicit_unbacked_hint(None) is None
    assert _explicit_unbacked_hint("x") is None


def test_split_factor_matching():
    assert _split_factor_matches(None, 2) is False
    assert _split_factor_matches(2, 2) is True
    assert _split_factor_matches(2, 2.0) is True
    assert _split_factor_matches("x", "x") is True
    assert _split_factor_matches(2, 3) is False


# --- registration ---------------------------------------------------------


def test_register_view_ops_installs_the_whole_table(monkeypatch):
    calls = []
    single_dim = []
    original_ready = module._VIEW_OPS_READY
    fake_dispatcher = SimpleNamespace(
        sharding_propagator=SimpleNamespace(
            register_single_dim_op_strategy=lambda name, function: single_dim.append(
                (name, function)
            )
        )
    )

    def record(operation, local_name, schema_info=None, strict_view=False):
        calls.append((operation, local_name, schema_info, strict_view))

    monkeypatch.setattr(module, "register_op_strategy_map", record)
    monkeypatch.setattr(module, "DTensor", SimpleNamespace(_op_dispatcher=fake_dispatcher))
    module._VIEW_OPS_READY = False
    try:
        register_view_ops()

        assert len(calls) == 29
        by_name = {entry[0]: entry for entry in calls}
        assert by_name["squeeze"] == ("squeeze", "squeeze", None, True)
        assert by_name["squeeze_dims"][2].static_argnum == 1
        assert by_name["squeeze_dims"][3] is True
        assert by_name["view"] == ("view", "view", module.RuntimeSchemaInfo(1), True)
        assert by_name["view_copy"][3] is False
        assert by_name["reshape"][3] is False
        assert by_name["ravel"][2] is None
        assert by_name["transpose_copy"][1] == "transpose"
        assert by_name["view_as_real_copy"][1] == "view_as_real"
        assert single_dim == [
            ("view_as_complex", view_as_complex_single_dim_strategy)
        ]
    finally:
        module._VIEW_OPS_READY = original_ready


def test_register_view_ops_is_idempotent(monkeypatch):
    calls = []
    original_ready = module._VIEW_OPS_READY
    fake_dispatcher = SimpleNamespace(
        sharding_propagator=SimpleNamespace(
            register_single_dim_op_strategy=lambda name, function: None
        )
    )

    def record(operation, local_name, schema_info=None, strict_view=False):
        calls.append(operation)

    monkeypatch.setattr(module, "register_op_strategy_map", record)
    monkeypatch.setattr(module, "DTensor", SimpleNamespace(_op_dispatcher=fake_dispatcher))
    module._VIEW_OPS_READY = False
    try:
        register_view_ops()
        count = len(calls)
        register_view_ops()
        assert len(calls) == count
    finally:
        module._VIEW_OPS_READY = original_ready
