"""Layout planning and collective execution for distributed tensor values.

The routines here work with duck-typed meshes and placement objects, so the
tests use a small mesh stand-in and the real placement types.
"""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.tensor import _redistribute as module
from tensorplay.distributed.tensor._dtensor_spec import (
    DTensorSpec,
    ShardOrderEntry,
    TensorMeta,
    _StridedShardNotDecodableError,
)
from tensorplay.distributed.tensor._redistribute import (
    DTensorRedistributePlanner,
    NestedRedistribute,
    Redistribute,
    _FlattenedTransformInfo,
    _TransformInfo,
    _convert_placement,
    _gen_transform_infos,
    _gen_transform_infos_non_cached,
    _get_flattened_mesh_by_layout,
    _participates,
    _redistribute_backward,
    _redistribute_cost_sort_key,
    _spec_for_dtensor,
    _update_shard_order_and_placements,
    _warn_flatten_optimization_not_possible,
    clear_redistribute_planner_cache,
    disable_redistribute_transform_optimization,
    get_redistribute_planner,
    redistribute_local_tensor,
    use_min_cost_redistribution_plan,
)
from tensorplay.distributed.tensor.placement_types import (
    Partial,
    Replicate,
    Shard,
    _StridedShard,
)

# --- fixtures --------------------------------------------------------------


class Mesh:
    """Minimal mesh exposing the attributes the planner reads."""

    def __init__(self, ndim=2, sizes=None, names=None, coordinate=0):
        self.ndim = ndim
        self._sizes = tuple(sizes or (2,) * ndim)
        self.mesh_dim_names = names
        self._coordinate = coordinate
        self._axes = tuple((index,) for index in range(ndim))
        self._flatten_mapping = {}

    def size(self, dim=None):
        if dim is None:
            return 1
        return self._sizes[dim]

    def get_local_rank(self, dim):
        return 0

    def get_coordinate(self):
        return self._coordinate

    def _get_root_mesh(self):
        return self

    def _get_axis_root_dims(self):
        return self._axes


class FlatMesh:
    def __init__(self, name, size, axes):
        self.mesh_dim_names = (name,)
        self.ndim = 1
        self._size = (size,)
        self._axes = (axes,)

    def size(self, dim=None):
        if dim is None:
            return 1
        return self._size[dim]

    def _get_axis_root_dims(self):
        return self._axes


DEFAULT_MESH = Mesh()


def meta(shape=(4, 4), dtype=None):
    stride = []
    running = 1
    for size in reversed(tuple(shape)):
        stride.append(running)
        running *= int(size)
    return TensorMeta(tuple(shape), tuple(reversed(stride)), dtype or tp.float32)


def spec(placements, mesh=None, shape=(4, 4), dtype=None):
    return DTensorSpec(mesh or DEFAULT_MESH, placements, meta(shape, dtype))


def add_flattened(mesh, dims):
    name = "_".join(mesh.mesh_dim_names[dim] for dim in dims)
    axes = tuple(root for dim in dims for root in mesh._axes[dim])
    size = 1
    for dim in dims:
        size *= int(mesh.size(dim))
    flat = FlatMesh(name, size, axes)
    mesh._flatten_mapping[name] = flat
    return flat


@pytest.fixture(autouse=True)
def _reset_module_state():
    module._FORCE_MIN_COST_REDISTRIBUTION_PLAN = None
    module._DISABLE_REDISTRIBUTE_TRANSFORM_OPTIMIZATION = False
    module._warned_flatten_issues.clear()
    clear_redistribute_planner_cache()
    _gen_transform_infos.cache_clear()
    yield
    module._FORCE_MIN_COST_REDISTRIBUTION_PLAN = None
    module._DISABLE_REDISTRIBUTE_TRANSFORM_OPTIMIZATION = False
    module._warned_flatten_issues.clear()
    clear_redistribute_planner_cache()
    _gen_transform_infos.cache_clear()


@pytest.fixture
def mesh():
    return Mesh(2)


@pytest.fixture
def named_mesh():
    mesh = Mesh(2, names=("dp", "tp"))
    add_flattened(mesh, (0, 1))
    return mesh


@pytest.fixture
def planner(mesh):
    return DTensorRedistributePlanner(mesh, meta())


# --- cost ordering ---------------------------------------------------------


def test_cost_sort_key_accepts_numbers():
    assert _redistribute_cost_sort_key(3) == 3.0
    assert _redistribute_cost_sort_key(2.5) == 2.5


def test_cost_sort_key_uses_the_float_hook():
    class Cost:
        def __float__(self):
            return 7.5

    assert _redistribute_cost_sort_key(Cost()) == 7.5


def test_cost_sort_key_falls_back_for_unknown_values():
    assert _redistribute_cost_sort_key("value") == 0.0
    assert _redistribute_cost_sort_key(None) == 0.0


# --- global switches -------------------------------------------------------


def test_min_cost_plan_switch_restores_the_previous_value():
    assert module._FORCE_MIN_COST_REDISTRIBUTION_PLAN is None
    with use_min_cost_redistribution_plan(True):
        assert module._FORCE_MIN_COST_REDISTRIBUTION_PLAN is True
    assert module._FORCE_MIN_COST_REDISTRIBUTION_PLAN is None


def test_min_cost_plan_switch_restores_after_an_error():
    with pytest.raises(RuntimeError):
        with use_min_cost_redistribution_plan(False):
            assert module._FORCE_MIN_COST_REDISTRIBUTION_PLAN is False
            raise RuntimeError("boom")
    assert module._FORCE_MIN_COST_REDISTRIBUTION_PLAN is None


def test_transform_optimization_switch_restores_the_previous_value():
    assert module._DISABLE_REDISTRIBUTE_TRANSFORM_OPTIMIZATION is False
    with disable_redistribute_transform_optimization(True):
        assert module._DISABLE_REDISTRIBUTE_TRANSFORM_OPTIMIZATION is True
    assert module._DISABLE_REDISTRIBUTE_TRANSFORM_OPTIMIZATION is False


def test_switches_can_be_nested():
    with use_min_cost_redistribution_plan(True):
        with use_min_cost_redistribution_plan(False):
            assert module._FORCE_MIN_COST_REDISTRIBUTION_PLAN is False
        assert module._FORCE_MIN_COST_REDISTRIBUTION_PLAN is True


# --- transform records -----------------------------------------------------


def test_transform_rejects_negative_mesh_dimensions():
    with pytest.raises(AssertionError):
        _TransformInfo(-1, (Shard(0), Replicate()), (4, 4))


def test_transform_requires_a_placement_change():
    with pytest.raises(AssertionError, match="a transform must change"):
        _TransformInfo(0, (Shard(0), Shard(0)), (4, 4))


@pytest.mark.parametrize(
    ("source", "target", "expected"),
    [
        (Partial("sum"), Replicate(), "all_reduce"),
        (Partial("sum"), Shard(1), "reduce_scatter"),
        (Shard(0), Replicate(), "all_gather"),
        (Shard(0), Shard(1), "all_to_all"),
        (Shard(0), Partial("sum"), None),
        (Replicate(), Shard(0), None),
    ],
)
def test_communication_type_keys(source, target, expected):
    assert _TransformInfo(0, (source, target), (4, 4))._comm_type_key() == expected


def test_flattened_transform_requires_meaningful_average_scale():
    with pytest.raises(AssertionError, match="avg_scale must be greater"):
        _FlattenedTransformInfo(
            0, (Shard(0), Replicate()), (4, 4), Mesh(), (0, 1), avg_scale=1
        )


def test_flattened_transform_accepts_a_valid_average_scale():
    info = _FlattenedTransformInfo(
        0, (Shard(0), Replicate()), (4, 4), Mesh(), (0, 1), avg_scale=2
    )

    assert info.avg_scale == 2
    assert info.original_mesh_dims == (0, 1)


# --- shard order bookkeeping ----------------------------------------------


def test_shard_to_replicate_removes_the_mesh_entry():
    info = _TransformInfo(0, (Shard(1), Replicate()), (4, 4))
    placements = [Shard(1), Replicate()]
    order = {1: [0]}

    _update_shard_order_and_placements(info, placements, order)

    assert placements == [Replicate(), Replicate()]
    assert order == {1: []}


def test_replicate_to_shard_adds_the_mesh_entry():
    info = _TransformInfo(1, (Replicate(), Shard(0)), (4, 4))
    placements = [Replicate(), Replicate()]
    order = {}

    _update_shard_order_and_placements(info, placements, order)

    assert placements == [Replicate(), Shard(0)]
    assert order == {0: [1]}


def test_flattened_transform_removes_every_original_mesh_dimension():
    info = _FlattenedTransformInfo(0, (Shard(0), Replicate()), (4, 4), Mesh(), (0, 1))
    placements = [Shard(0), Shard(0)]
    order = {0: [1, 0]}

    _update_shard_order_and_placements(info, placements, order)

    assert placements == [Replicate(), Replicate()]
    assert order == {0: []}


def test_shard_order_update_rejects_a_missing_entry():
    info = _TransformInfo(0, (Shard(2), Replicate()), (4, 4))

    with pytest.raises(ValueError, match="missing entry"):
        _update_shard_order_and_placements(info, [Shard(2), Replicate()], {})


def test_shard_order_update_rejects_unexpected_mesh_dimensions():
    info = _TransformInfo(0, (Shard(1), Replicate()), (4, 4))

    with pytest.raises(ValueError, match="unexpected mesh dimensions"):
        _update_shard_order_and_placements(info, [Shard(1), Replicate()], {1: [1]})


# --- flattened mesh discovery ---------------------------------------------


def test_flattened_mesh_lookup_requires_dimension_names():
    mesh = Mesh(2, coordinate=0)

    assert _get_flattened_mesh_by_layout(mesh, (0, 1)) is None


def test_flattened_mesh_lookup_rejects_out_of_range_dimensions(named_mesh):
    assert _get_flattened_mesh_by_layout(named_mesh, (0, 5)) is None


def test_flattened_mesh_lookup_returns_the_matching_mesh(named_mesh):
    assert _get_flattened_mesh_by_layout(named_mesh, (0, 1)) is named_mesh._flatten_mapping[
        "dp_tp"
    ]


def test_flattened_mesh_lookup_requires_the_full_dimension_set(named_mesh):
    assert _get_flattened_mesh_by_layout(named_mesh, (0,)) is None


def test_flattened_mesh_lookup_rejects_a_size_mismatch(named_mesh):
    flat = FlatMesh("dp_tp", 8, (0, 1))
    named_mesh._flatten_mapping["dp_tp"] = flat

    assert _get_flattened_mesh_by_layout(named_mesh, (0, 1)) is None


def test_flattened_mesh_lookup_rejects_an_axis_mismatch(named_mesh):
    flat = FlatMesh("dp_tp", 4, (1, 0))
    named_mesh._flatten_mapping["dp_tp"] = flat

    assert _get_flattened_mesh_by_layout(named_mesh, (0, 1)) is None


# --- warning helper --------------------------------------------------------


def test_flatten_warning_is_reported_once(mesh):
    for _ in range(3):
        _warn_flatten_optimization_not_possible(
            mesh,
            (0, 1),
            (Shard(0), Shard(0)),
            (Replicate(), Replicate()),
            2,
            "all_gather",
            "no_flattened_mesh",
        )

    assert len(module._warned_flatten_issues) == 1


def test_flatten_warning_accepts_the_known_reasons(mesh):
    for reason in (
        "uneven_tensor_shape",
        "non_ascending_mesh_dims",
    ):
        _warn_flatten_optimization_not_possible(
            mesh,
            (0, 1),
            (Shard(0), Shard(0)),
            (Replicate(), Replicate()),
            2,
            "all_gather",
            reason,
        )

    assert len(module._warned_flatten_issues) == 2


def test_flatten_warning_rejects_an_unknown_reason(mesh):
    with pytest.raises(AssertionError, match="unexpected optimization reason"):
        _warn_flatten_optimization_not_possible(
            mesh,
            (0, 1),
            (Shard(0), Shard(0)),
            (Replicate(), Replicate()),
            2,
            "all_gather",
            "other",
        )


# --- transform optimization ------------------------------------------------


def transform(mesh_dim, source, target, shape=(4, 4)):
    return _TransformInfo(mesh_dim, (source, target), shape)


def test_optimization_leaves_a_single_transform_alone(mesh):
    infos = [transform(0, Shard(0), Replicate())]

    assert module._optimize_transform_infos(
        infos, mesh, (Shard(0), Shard(0)), (Replicate(), Replicate())
    ) is infos


def test_optimization_can_be_disabled(mesh):
    infos = [
        transform(0, Shard(0), Replicate()),
        transform(1, Shard(0), Replicate()),
    ]

    with disable_redistribute_transform_optimization():
        result = module._optimize_transform_infos(
            infos, mesh, (Shard(0), Shard(0)), (Replicate(), Replicate())
        )

    assert result is infos


def test_optimization_keeps_non_collective_steps(mesh):
    infos = [
        transform(0, Shard(0), Shard(1)),
        transform(1, Shard(0), Replicate()),
    ]

    result = module._optimize_transform_infos(
        infos, mesh, (Shard(0), Shard(0)), (Shard(1), Replicate())
    )

    assert result == infos


def test_optimization_merges_reductions_across_mesh_dimensions(named_mesh):
    infos = [
        transform(0, Partial("avg"), Replicate()),
        transform(1, Partial("avg"), Replicate()),
    ]

    result = module._optimize_transform_infos(
        infos,
        named_mesh,
        (Partial("avg"), Partial("avg")),
        (Replicate(), Replicate()),
    )

    assert len(result) == 1
    flattened = result[0]
    assert isinstance(flattened, _FlattenedTransformInfo)
    assert flattened.original_mesh_dims == (0, 1)
    assert flattened.src_dst_placements == (Partial("sum"), Replicate())
    assert flattened.avg_scale == 4
    assert flattened.mesh is named_mesh._flatten_mapping["dp_tp"]


def test_optimization_merges_sum_reductions_without_scaling(named_mesh):
    infos = [
        transform(0, Partial("sum"), Replicate()),
        transform(1, Partial("sum"), Replicate()),
    ]

    result = module._optimize_transform_infos(
        infos,
        named_mesh,
        (Partial("sum"), Partial("sum")),
        (Replicate(), Replicate()),
    )

    assert result[0].avg_scale is None
    assert result[0].src_dst_placements == (Partial("sum"), Replicate())


def test_optimization_merges_gathers_in_descending_order(named_mesh):
    infos = [
        transform(1, Shard(0), Replicate(), (2, 4)),
        transform(0, Shard(0), Replicate(), (4, 4)),
    ]

    result = module._optimize_transform_infos(
        infos,
        named_mesh,
        (Shard(0), Shard(0)),
        (Replicate(), Replicate()),
    )

    assert len(result) == 1
    assert result[0].original_mesh_dims == (0, 1)
    assert result[0].logical_shape == (4, 4)


def test_optimization_rejects_gathers_in_ascending_order(named_mesh):
    infos = [
        transform(0, Shard(0), Replicate()),
        transform(1, Shard(0), Replicate()),
    ]

    result = module._optimize_transform_infos(
        infos,
        named_mesh,
        (Shard(0), Shard(0)),
        (Replicate(), Replicate()),
    )

    assert result == infos
    assert any(
        reason == "non_ascending_mesh_dims"
        for _, _, reason in module._warned_flatten_issues
    )


def test_optimization_merges_reduce_scatters_in_ascending_order(named_mesh):
    infos = [
        transform(0, Partial("sum"), Shard(1), (4, 4)),
        transform(1, Partial("sum"), Shard(1), (2, 4)),
    ]

    result = module._optimize_transform_infos(
        infos,
        named_mesh,
        (Partial("sum"), Partial("sum")),
        (Shard(1), Shard(1)),
    )

    assert len(result) == 1
    assert result[0].src_dst_placements == (Partial("sum"), Shard(1))
    assert result[0].logical_shape == (4, 4)


def test_optimization_rejects_uneven_reduce_scatters(named_mesh):
    infos = [
        transform(0, Partial("sum"), Shard(1), (4, 3)),
        transform(1, Partial("sum"), Shard(1), (2, 3)),
    ]

    result = module._optimize_transform_infos(
        infos,
        named_mesh,
        (Partial("sum"), Partial("sum")),
        (Shard(1), Shard(1)),
    )

    assert result == infos
    assert any(
        reason == "uneven_tensor_shape"
        for _, _, reason in module._warned_flatten_issues
    )


def test_optimization_does_not_merge_incompatible_reductions(named_mesh):
    infos = [
        transform(0, Partial("sum"), Replicate()),
        transform(1, Partial("max"), Replicate()),
    ]

    result = module._optimize_transform_infos(
        infos,
        named_mesh,
        (Partial("sum"), Partial("max")),
        (Replicate(), Replicate()),
    )

    assert result == infos


def test_optimization_does_not_merge_different_targets(named_mesh):
    infos = [
        transform(0, Shard(0), Replicate()),
        transform(1, Shard(0), Shard(1)),
    ]

    result = module._optimize_transform_infos(
        infos,
        named_mesh,
        (Shard(0), Shard(0)),
        (Replicate(), Shard(1)),
    )

    assert result == infos


def test_optimization_merges_three_dimension_groups():
    mesh = Mesh(3, sizes=(2, 2, 2), names=("a", "b", "c"))
    add_flattened(mesh, (0, 1, 2))
    infos = [
        transform(2, Shard(0), Replicate()),
        transform(1, Shard(0), Replicate()),
        transform(0, Shard(0), Replicate()),
    ]

    result = module._optimize_transform_infos(
        infos, mesh, (Shard(0),) * 3, (Replicate(),) * 3
    )

    assert len(result) == 1
    assert result[0].original_mesh_dims == (0, 1, 2)


# --- planner cache ---------------------------------------------------------


def test_planner_cache_reuses_the_instance(mesh):
    first = get_redistribute_planner(mesh, meta())
    second = get_redistribute_planner(mesh, meta())

    assert first is second


def test_planner_cache_distinguishes_metadata(mesh):
    first = get_redistribute_planner(mesh, meta((4, 4)))
    second = get_redistribute_planner(mesh, meta((8, 8)))

    assert first is not second


def test_planner_cache_distinguishes_meshes(mesh):
    first = get_redistribute_planner(mesh, meta())
    second = get_redistribute_planner(Mesh(), meta())

    assert first is not second


def test_planner_cache_can_be_cleared(mesh):
    get_redistribute_planner(mesh, meta())
    clear_redistribute_planner_cache()

    assert module._planner_cache == {}


# --- planner state ---------------------------------------------------------


def test_planner_rejects_non_participating_meshes():
    with pytest.raises(AssertionError):
        DTensorRedistributePlanner(Mesh(1, coordinate=None), meta())


def test_planner_rejects_absent_metadata(mesh):
    with pytest.raises(AssertionError):
        DTensorRedistributePlanner(mesh, None)


def test_planner_initial_state(planner, mesh):
    assert planner.device_mesh is mesh
    assert planner.tensor_dimension == 2
    assert planner.strided_shard_placements_in_target == set()
    assert planner.partial_reduce_ops_in_target == set()


def test_dist_state_is_hashable_and_prints_its_layout():
    state = DTensorRedistributePlanner.DistState(
        (Shard(0), Shard(1)),
        (ShardOrderEntry(0, (0,)), ShardOrderEntry(1, (1,))),
    )

    assert hash(state) == hash((state.placements, state.tensor_dim_to_mesh_dim))
    assert str(state) == "S(0)S(1)"
    assert repr(state) == "S(0)S(1)"


def test_dist_state_compares_equal_by_fields():
    first = DTensorRedistributePlanner.DistState(
        (Shard(0),), (ShardOrderEntry(0, (0,)),)
    )
    second = DTensorRedistributePlanner.DistState(
        (Shard(0),), (ShardOrderEntry(0, (0,)),)
    )

    assert first == second


def test_planner_converts_nested_values_to_tuples(planner):
    assert planner._to_tuple([1, [2, (3,)]]) == (1, (2, (3,)))


def test_planner_shard_order_round_trip(planner):
    order = DTensorRedistributePlanner._dict_to_ShardOrder({0: [1, 0], 1: [], 2: [2]})

    assert order == (
        ShardOrderEntry(0, (1, 0)),
        ShardOrderEntry(2, (2,)),
    )
    assert dict(
        DTensorRedistributePlanner._ShardOrder_to_dict(order)
    ) == {0: [1, 0], 2: [2]}


def test_stringify_requires_matching_placement_count(planner, mesh):
    with pytest.raises(AssertionError, match="placement and mesh dimensions differ"):
        planner.stringify_transform_infos(
            mesh,
            [transform(0, Shard(0), Replicate())],
            (Shard(0),),
        )


def test_stringify_prints_transitions(planner, mesh):
    infos = [
        transform(0, Shard(0), Replicate(), (4, 4)),
        transform(1, Shard(1), Replicate(), (2, 4)),
    ]

    assert (
        planner.stringify_transform_infos(
            mesh, infos, (Shard(0), Shard(1))
        )
        == "S(0)S(1)->RS(1)->RR"
    )


def test_stringify_marks_flattened_steps(planner, named_mesh):
    info = _FlattenedTransformInfo(
        0, (Shard(0), Replicate()), (4, 4), named_mesh, (0, 1)
    )

    assert (
        planner.stringify_transform_infos(
            named_mesh, [info], (Shard(0), Shard(0))
        )
        == "S(0)[0]S(0)[1]-->RR"
    )


def test_stringify_decodes_strided_placements(planner, mesh):
    placements = (_StridedShard(0, split_factor=2), Shard(0))

    assert (
        planner.stringify_transform_infos(
            mesh,
            [transform(0, Shard(0), Replicate())],
            placements,
            use_strided_shard_as_shard_order=True,
        )
        == "S(0)[1]S(0)[0]->RS(0)"
    )


def test_stringify_rejects_undecodable_strided_placements(planner, mesh):
    placements = (_StridedShard(0, split_factor=3), Replicate())

    with pytest.raises(_StridedShardNotDecodableError):
        planner.stringify_transform_infos(
            mesh, [], placements, use_strided_shard_as_shard_order=True
        )


# --- neighbour enumeration -------------------------------------------------


def test_neighbours_from_a_sharded_dimension(planner):
    state = DTensorRedistributePlanner.DistState(
        (Shard(0), Replicate()), (ShardOrderEntry(0, (0,)),)
    )

    result = planner.get_next_state(state.placements, state.tensor_dim_to_mesh_dim)

    assert {str(key) for key in result} == {
        "S(1)R",
        "RR",
        "S(0)[0]S(0)[1]",
        "S(0)S(1)",
    }


def test_neighbours_replicate_costs_nothing(planner):
    state = DTensorRedistributePlanner.DistState(
        (Shard(0), Replicate()), (ShardOrderEntry(0, (0,)),)
    )

    result = planner.get_next_state(state.placements, state.tensor_dim_to_mesh_dim)

    by_name = {str(key): cost for key, cost in result.items()}
    assert by_name["S(0)S(1)"] == 0.0
    assert by_name["S(0)[0]S(0)[1]"] == 0.0
    assert by_name["RR"] > 0.0
    assert by_name["S(1)R"] > 0.0


def test_neighbours_from_a_replicated_layout(planner):
    result = planner.get_next_state((Replicate(), Replicate()), ())

    assert {str(key) for key in result} == {"S(0)R", "S(1)R", "RS(0)", "RS(1)"}
    assert all(cost == 0.0 for cost in result.values())


def test_neighbours_include_partials_when_targeted(planner):
    planner.partial_reduce_ops_in_target = {"sum"}

    result = planner.get_next_state((Replicate(), Replicate()), ())

    assert {str(key) for key in result} == {
        "S(0)R",
        "S(1)R",
        "RS(0)",
        "RS(1)",
        "P(sum)R",
        "RP(sum)",
    }


def test_neighbours_skip_incompatible_partial_reductions(planner):
    planner.partial_reduce_ops_in_target = {"max"}

    result = planner.get_next_state((Replicate(), Partial("sum")), ())

    assert not any("P(max)" in str(key) for key in result)


def test_neighbours_replace_strided_placements(planner):
    state = DTensorRedistributePlanner.DistState(
        (_StridedShard(0, split_factor=2), Shard(0)),
        (ShardOrderEntry(0, (1, 0)),),
    )

    result = planner.get_next_state(state.placements, state.tensor_dim_to_mesh_dim)

    assert {str(key) for key in result} == {"RS(0)"}


def test_neighbours_include_strided_targets(planner):
    planner.strided_shard_placements_in_target = {
        _StridedShard(1, split_factor=2)
    }

    result = planner.get_next_state((Replicate(), Replicate()), ())

    names = {str(key) for key in result}
    assert "S(0)R" in names
    assert any("_S(1, 2)" in name for name in names)


# --- shard to partial shortcut --------------------------------------------


def test_shard_to_partial_shortcut_for_sum():
    planner = DTensorRedistributePlanner(Mesh(), meta())
    current = DTensorRedistributePlanner.DistState(
        (Shard(0), Replicate()), (ShardOrderEntry(0, (0,)),)
    )
    target = DTensorRedistributePlanner.DistState(
        (Partial("sum"), Replicate()), ()
    )

    result = planner._get_shard_to_partial_target_states(current, target)

    assert len(result) == 1
    state, cost = next(iter(result.items()))
    assert state.placements == (Partial("sum"), Replicate())
    assert cost == 0.0


def test_shard_to_partial_shortcut_requires_sum():
    planner = DTensorRedistributePlanner(Mesh(), meta())
    current = DTensorRedistributePlanner.DistState(
        (Shard(0), Replicate()), (ShardOrderEntry(0, (0,)),)
    )
    target = DTensorRedistributePlanner.DistState(
        (Partial("max"), Replicate()), ()
    )

    assert planner._get_shard_to_partial_target_states(current, target) == {}


def test_shard_to_partial_shortcut_requires_a_shard():
    planner = DTensorRedistributePlanner(Mesh(), meta())
    current = DTensorRedistributePlanner.DistState(
        (Replicate(), Replicate()), ()
    )
    target = DTensorRedistributePlanner.DistState(
        (Partial("sum"), Replicate()), ()
    )

    assert planner._get_shard_to_partial_target_states(current, target) == {}


# --- path search -----------------------------------------------------------


def test_path_search_returns_the_source_for_identical_states(planner):
    state = DTensorRedistributePlanner.DistState(
        (Shard(0), Replicate()), (ShardOrderEntry(0, (0,)),)
    )

    assert planner.find_min_cost_path(state, state) == [state]


def test_path_search_finds_a_single_shortcut(planner):
    source = DTensorRedistributePlanner.DistState(
        (Shard(0), Replicate()), (ShardOrderEntry(0, (0,)),)
    )
    target = DTensorRedistributePlanner.DistState(
        (Partial("sum"), Replicate()), ()
    )

    path = planner.find_min_cost_path(source, target)

    assert path == [source, target]


def test_path_search_reports_a_missing_route(planner):
    source = DTensorRedistributePlanner.DistState((Replicate(), Replicate()), ())
    target = DTensorRedistributePlanner.DistState(
        (_StridedShard(0), Replicate()), (ShardOrderEntry(0, (0,)),)
    )

    with pytest.raises(AssertionError, match="no layout path"):
        planner.find_min_cost_path(source, target)


# --- logical shapes --------------------------------------------------------


def test_logical_shape_shrinks_other_mesh_dimensions(planner):
    state = DTensorRedistributePlanner.DistState(
        (Shard(0), Shard(1)),
        (ShardOrderEntry(0, (0,)), ShardOrderEntry(1, (1,))),
    )

    assert planner.get_logical_shape(state, 0, (4, 4)) == [4, 2]
    assert planner.get_logical_shape(state, 1, (4, 4)) == [2, 4]


def test_logical_shape_handles_strided_shards(planner):
    from tensorplay.distributed.tensor._utils import _strided_shard_indices

    state = DTensorRedistributePlanner.DistState(
        (Shard(0), _StridedShard(0, split_factor=2)),
        (ShardOrderEntry(0, (0, 1)),),
    )
    expected = len(_strided_shard_indices(8, 2, 0, 2))

    assert planner.get_logical_shape(state, 0, (8, 4)) == [expected, 4]


def test_logical_shape_rejects_an_empty_order_entry(planner):
    state = DTensorRedistributePlanner.DistState(
        (Replicate(), Replicate()), (ShardOrderEntry(0, ()),)
    )

    with pytest.raises(AssertionError):
        planner.get_logical_shape(state, 0, (4, 4))


def test_logical_shape_rejects_unsupported_placements(planner):
    state = DTensorRedistributePlanner.DistState(
        (Shard(0), Partial("sum")), (ShardOrderEntry(0, (0, 1)),)
    )

    with pytest.raises(ValueError, match="unsupported placement type"):
        planner.get_logical_shape(state, 0, (4, 4))


# --- graph based generation -----------------------------------------------


def test_graph_generation_builds_one_transform_per_change(planner, mesh):
    source = spec((Shard(0), Replicate()))
    target = spec((Replicate(), Replicate()))

    result = planner.generate_graph_based_transform_infos(
        source, target, (4, 4)
    )

    assert len(result) == 1
    assert result[0].mesh_dim == 0
    assert result[0].src_dst_placements == (Shard(0), Replicate())
    assert result[0].logical_shape == [4, 4]


def test_graph_generation_requires_a_shard_order(planner):
    source = spec((Shard(0), Replicate()))
    source.shard_order = None

    with pytest.raises(ValueError, match="missing shard order"):
        planner.generate_graph_based_transform_infos(
            source, spec((Replicate(), Replicate())), (4, 4)
        )


def test_graph_generation_records_partial_reduce_ops(planner):
    source = spec((Shard(0), Partial("sum")))
    target = spec((Replicate(), Replicate()))

    planner.generate_graph_based_transform_infos(source, target, (4, 4))

    assert planner.partial_reduce_ops_in_target == {"sum"}
    assert planner.strided_shard_placements_in_target == set()


def test_graph_generation_normalizes_strided_source(planner, mesh):
    source = spec((_StridedShard(0, split_factor=2), Shard(0)))
    target = spec((Replicate(), Replicate()))

    result = planner.generate_graph_based_transform_infos(source, target, (4, 4))

    assert [item.mesh_dim for item in result] == [0, 1]
    assert result[0].src_dst_placements == (Shard(0), Replicate())


# --- greedy generation -----------------------------------------------------


def test_greedy_generation_on_a_single_mesh_dimension():
    mesh = Mesh(1, sizes=(2,))
    planner = DTensorRedistributePlanner(mesh, meta())

    result = planner.generate_greedy_transform_infos(
        spec((Shard(0),), mesh), spec((Replicate(),), mesh)
    )

    assert len(result) == 1
    assert result[0].src_dst_placements == (Shard(0), Replicate())


def test_greedy_generation_returns_nothing_for_equal_layouts():
    mesh = Mesh(1, sizes=(2,))
    planner = DTensorRedistributePlanner(mesh, meta())

    assert (
        planner.generate_greedy_transform_infos(
            spec((Shard(0),), mesh), spec((Shard(0),), mesh)
        )
        == []
    )


def test_greedy_generation_walks_mesh_dimensions_in_reverse(mesh):
    planner = DTensorRedistributePlanner(mesh, meta())

    result = planner.generate_greedy_transform_infos(
        spec((Shard(0), Shard(1))), spec((Replicate(), Replicate()))
    )

    assert [item.mesh_dim for item in result] == [1, 0]
    assert result[0].logical_shape == [2, 4]
    assert result[1].logical_shape == [4, 4]


def test_greedy_generation_replicates_when_shard_order_changes(mesh):
    planner = DTensorRedistributePlanner(mesh, meta())

    result = planner.generate_greedy_transform_infos(
        spec((Shard(0), Shard(1))), spec((Shard(1), Shard(0)))
    )

    assert [(item.mesh_dim, item.src_dst_placements) for item in result] == [
        (1, (Shard(1), Replicate())),
        (0, (Shard(0), Shard(1))),
        (1, (Replicate(), Shard(0))),
    ]


def test_greedy_generation_keeps_strided_placements(mesh):
    planner = DTensorRedistributePlanner(mesh, meta())
    source = spec((_StridedShard(0, split_factor=2), Shard(0)))

    result = planner.generate_greedy_transform_infos(
        source, spec((Replicate(), Replicate()))
    )

    assert [item.mesh_dim for item in result] == [1, 0]
    assert result[1].src_dst_placements == (
        _StridedShard(0, split_factor=2),
        Replicate(),
    )


# --- transform selection ---------------------------------------------------


def test_default_generation_is_greedy(mesh):
    result = _gen_transform_infos_non_cached(
        spec((Shard(0), Replicate())), spec((Replicate(), Replicate()))
    )

    assert [item.mesh_dim for item in result] == [0]


def test_force_switch_selects_the_graph_planner(monkeypatch, mesh):
    calls = []
    original = DTensorRedistributePlanner.generate_graph_based_transform_infos

    def record(self, source, target, shape):
        calls.append(shape)
        return ["graph"]

    monkeypatch.setattr(
        DTensorRedistributePlanner, "generate_graph_based_transform_infos", record
    )
    try:
        with use_min_cost_redistribution_plan(True):
            result = _gen_transform_infos_non_cached(
                spec((Shard(0), Replicate())), spec((Replicate(), Replicate()))
            )
    finally:
        monkeypatch.setattr(
            DTensorRedistributePlanner,
            "generate_graph_based_transform_infos",
            original,
        )

    assert result == ["graph"]
    assert calls == [(4, 4)]


def test_force_switch_can_disable_the_graph_planner(monkeypatch, mesh):
    original = DTensorRedistributePlanner.generate_graph_based_transform_infos

    def fail(self, source, target, shape):
        raise AssertionError("graph planner should not run")

    monkeypatch.setattr(
        DTensorRedistributePlanner, "generate_graph_based_transform_infos", fail
    )
    try:
        with use_min_cost_redistribution_plan(False):
            result = _gen_transform_infos_non_cached(
                spec((Shard(0), Replicate())), spec((Replicate(), Replicate()))
            )
    finally:
        monkeypatch.setattr(
            DTensorRedistributePlanner,
            "generate_graph_based_transform_infos",
            original,
        )

    assert [item.mesh_dim for item in result] == [0]


def test_non_default_shard_order_forces_the_graph_planner(monkeypatch):
    calls = []
    original = DTensorRedistributePlanner.generate_graph_based_transform_infos

    def record(self, source, target, shape):
        calls.append(True)
        return ["graph"]

    monkeypatch.setattr(
        DTensorRedistributePlanner, "generate_graph_based_transform_infos", record
    )
    source = spec((Shard(0), Shard(0)))
    source.shard_order = (ShardOrderEntry(0, (1, 0)),)
    target = spec((Replicate(), Replicate()))
    target.shard_order = ()
    try:
        result = _gen_transform_infos_non_cached(source, target)
    finally:
        monkeypatch.setattr(
            DTensorRedistributePlanner,
            "generate_graph_based_transform_infos",
            original,
        )

    assert result == ["graph"]
    assert calls == [True]


def test_strided_layouts_force_the_graph_planner(monkeypatch):
    calls = []
    original = DTensorRedistributePlanner.generate_graph_based_transform_infos

    def record(self, source, target, shape):
        calls.append(True)
        return ["graph"]

    monkeypatch.setattr(
        DTensorRedistributePlanner, "generate_graph_based_transform_infos", record
    )
    source = spec((_StridedShard(0, split_factor=2), Shard(0)))
    target = spec((Replicate(), Replicate()))
    try:
        result = _gen_transform_infos_non_cached(source, target)
    finally:
        monkeypatch.setattr(
            DTensorRedistributePlanner,
            "generate_graph_based_transform_infos",
            original,
        )

    assert result == ["graph"]
    assert calls == [True]


def test_generation_requires_tensor_metadata(mesh):
    source = DTensorSpec(mesh, (Shard(0), Replicate()), None)

    with pytest.raises(AssertionError):
        _gen_transform_infos_non_cached(source, spec((Replicate(), Replicate())))


def test_generation_falls_back_when_strided_decoding_fails(monkeypatch):
    def fail(self, source, target, shape):
        raise _StridedShardNotDecodableError("cannot decode")

    monkeypatch.setattr(
        DTensorRedistributePlanner, "generate_graph_based_transform_infos", fail
    )
    with use_min_cost_redistribution_plan(True):
        result = _gen_transform_infos_non_cached(
            spec((Shard(0), Replicate())), spec((Replicate(), Replicate()))
        )

    assert [item.mesh_dim for item in result] == [0]


def test_generation_is_cached(mesh):
    source = spec((Shard(0), Replicate()))
    target = spec((Replicate(), Replicate()))

    first = _gen_transform_infos(source, target)
    second = _gen_transform_infos(source, target)

    assert first is second


# --- participation ---------------------------------------------------------


def test_participation_with_a_coordinate(mesh):
    assert _participates(mesh) is True


def test_participation_without_a_coordinate_method():
    assert _participates(object()) is True


def test_non_participating_meshes_are_skipped():
    assert _participates(Mesh(2, coordinate=None)) is False


# --- placement conversion --------------------------------------------------


@pytest.fixture
def tagged_placements(monkeypatch):
    def tag(name):
        return lambda self, value, *args, **kwargs: (name, value)

    for cls, attribute, name in [
        (Partial, "_reduce_value", "reduce"),
        (Partial, "_reduce_shard_value", "reduce_shard"),
        (Partial, "_partition_value", "partition"),
        (Shard, "_to_replicate_tensor", "to_replicate"),
        (Shard, "_replicate_to_shard", "replicate_to_shard"),
        (Shard, "_to_new_shard_dim", "to_new_dim"),
        (Shard, "_to_partial_tensor", "to_partial"),
        (_StridedShard, "_replicate_to_strided_shard", "replicate_to_strided"),
        (_StridedShard, "_to_replicate_tensor", "strided_to_replicate"),
    ]:
        monkeypatch.setattr(cls, attribute, tag(name))


def test_conversion_is_a_no_op_for_equal_placements(tagged_placements):
    assert _convert_placement("value", Shard(0), Shard(0), Mesh(), 0, (4, 4)) == "value"


def test_conversion_from_replicate_to_shard(tagged_placements):
    result = _convert_placement(
        "value", Replicate(), Shard(0), Mesh(), 0, (4, 4)
    )

    assert result[0] == "replicate_to_shard"


def test_conversion_from_shard_to_replicate(tagged_placements):
    result = _convert_placement(
        "value", Shard(0), Replicate(), Mesh(), 0, (4, 4)
    )

    assert result[0] == "to_replicate"


def test_conversion_from_partial_to_replicate(tagged_placements):
    result = _convert_placement(
        "value", Partial("sum"), Replicate(), Mesh(), 0, (4, 4)
    )

    assert result == ("reduce", "value")


def test_conversion_from_partial_to_shard(tagged_placements):
    result = _convert_placement(
        "value", Partial("sum"), Shard(1), Mesh(), 0, (4, 4)
    )

    assert result[0] == "reduce_shard"


def test_conversion_from_replicate_to_partial(tagged_placements):
    result = _convert_placement(
        "value", Replicate(), Partial("sum"), Mesh(), 0, (4, 4)
    )

    assert result == ("partition", "value")


def test_conversion_between_shard_dimensions(tagged_placements):
    result = _convert_placement(
        "value", Shard(0), Shard(1), Mesh(), 0, (4, 4)
    )

    assert result[0] == "to_new_dim"


def test_conversion_from_partial_to_strided(tagged_placements):
    result = _convert_placement(
        "value", Partial("sum"), _StridedShard(0), Mesh(), 0, (4, 4)
    )

    assert result[0] == "replicate_to_strided"
    assert result[1][0] == "reduce"


def test_conversion_from_replicate_to_strided(tagged_placements):
    result = _convert_placement(
        "value", Replicate(), _StridedShard(0), Mesh(), 0, (4, 4)
    )

    assert result == ("replicate_to_strided", "value")


def test_conversion_from_strided_to_replicate(tagged_placements):
    result = _convert_placement(
        "value", _StridedShard(0), Replicate(), Mesh(), 0, (4, 4)
    )

    assert result[0] == "strided_to_replicate"


def test_conversion_from_strided_to_shard(tagged_placements):
    result = _convert_placement(
        "value", _StridedShard(0), Shard(1), Mesh(), 0, (4, 4)
    )

    assert result[0] == "replicate_to_shard"
    assert result[1][0] == "strided_to_replicate"


def test_conversion_from_shard_to_strided(tagged_placements):
    result = _convert_placement(
        "value", Shard(0), _StridedShard(1), Mesh(), 0, (4, 4)
    )

    assert result[0] == "replicate_to_strided"
    assert result[1][0] == "to_replicate"


def test_conversion_waits_for_async_values(monkeypatch):
    class FakeAsync:
        def __init__(self, value):
            self.value = value

        def wait(self):
            return ("waited", self.value)

    monkeypatch.setattr(module, "AsyncCollectiveTensor", FakeAsync)
    monkeypatch.setattr(
        Shard, "_to_replicate_tensor", lambda self, value, *args: ("done", value)
    )

    result = _convert_placement(
        FakeAsync("value"), Shard(0), Replicate(), Mesh(), 0, (4, 4)
    )

    assert result == ("done", ("waited", "value"))


@pytest.mark.parametrize(
    ("source", "target", "error"),
    [
        (Replicate(), object(), ValueError),
        (object(), Replicate(), RuntimeError),
        (object(), Shard(0), ValueError),
        (object(), Partial("sum"), RuntimeError),
        (object(), _StridedShard(0), ValueError),
        (object(), object(), ValueError),
    ],
)
def test_conversion_rejects_unsupported_pairs(source, target, error):
    with pytest.raises(error):
        _convert_placement("value", source, target, Mesh(), 0, (4, 4))


# --- local redistribution --------------------------------------------------


def test_local_redistribution_rejects_cross_mesh_plans():
    with pytest.raises(NotImplementedError, match="cross-mesh"):
        redistribute_local_tensor(
            "value",
            spec((Shard(0),), Mesh(1)),
            spec((Replicate(),), Mesh(1, sizes=(2,))),
        )


def test_local_redistribution_skips_non_participating_meshes():
    mesh = Mesh(2, coordinate=None)

    assert (
        redistribute_local_tensor(
            "value",
            spec((Shard(0), Replicate()), mesh),
            spec((Replicate(), Replicate()), mesh),
        )
        == "value"
    )


def test_local_redistribution_returns_the_input_for_equal_specs():
    assert (
        redistribute_local_tensor(
            "value",
            spec((Shard(0), Replicate())),
            spec((Shard(0), Replicate())),
        )
        == "value"
    )


def test_local_redistribution_applies_generated_transforms(monkeypatch, tagged_placements):
    monkeypatch.setattr(
        module,
        "_gen_transform_infos",
        lambda current, target, forced=None: [
            transform(0, Shard(0), Replicate())
        ],
    )

    result = redistribute_local_tensor(
        "value", spec((Shard(0), Replicate())), spec((Replicate(), Replicate()))
    )

    assert result == ("to_replicate", "value")


def test_local_redistribution_skips_single_device_dimensions(monkeypatch, tagged_placements):
    mesh = Mesh(2, sizes=(1, 1))
    monkeypatch.setattr(
        module,
        "_gen_transform_infos",
        lambda current, target, forced=None: [
            transform(0, Shard(0), Replicate())
        ],
    )

    assert (
        redistribute_local_tensor(
            "value", spec((Shard(0), Replicate()), mesh), spec((Replicate(), Replicate()), mesh)
        )
        == "value"
    )


def test_local_redistribution_scales_averaged_flattened_steps(monkeypatch):
    def identity(self, value, *args, **kwargs):
        return value

    monkeypatch.setattr(Shard, "_to_replicate_tensor", identity)
    monkeypatch.setattr(
        module,
        "_gen_transform_infos",
        lambda current, target, forced=None: [
            _FlattenedTransformInfo(
                0, (Shard(0), Replicate()), (4, 4), Mesh(), (0, 1), avg_scale=4
            )
        ],
    )

    assert (
        redistribute_local_tensor(
            8.0, spec((Shard(0), Shard(0))), spec((Replicate(), Replicate()))
        )
        == 2.0
    )


def test_local_redistribution_returns_async_values_when_requested(monkeypatch):
    class FakeAsync:
        def __init__(self, value):
            self.value = value

        def wait(self):
            return ("waited", self.value)

    monkeypatch.setattr(module, "AsyncCollectiveTensor", FakeAsync)
    monkeypatch.setattr(
        Shard, "_to_replicate_tensor", lambda self, value, *args: FakeAsync(value)
    )
    monkeypatch.setattr(
        module,
        "_gen_transform_infos",
        lambda current, target, forced=None: [
            transform(0, Shard(0), Replicate())
        ],
    )

    result = redistribute_local_tensor(
        "value",
        spec((Shard(0), Replicate())),
        spec((Replicate(), Replicate())),
        async_op=True,
    )

    assert isinstance(result, FakeAsync)


def test_local_redistribution_waits_for_async_values(monkeypatch):
    class FakeAsync:
        def __init__(self, value):
            self.value = value

        def wait(self):
            return ("waited", self.value)

    monkeypatch.setattr(module, "AsyncCollectiveTensor", FakeAsync)
    monkeypatch.setattr(
        Shard, "_to_replicate_tensor", lambda self, value, *args: FakeAsync(value)
    )
    monkeypatch.setattr(
        module,
        "_gen_transform_infos",
        lambda current, target, forced=None: [
            transform(0, Shard(0), Replicate())
        ],
    )

    result = redistribute_local_tensor(
        "value", spec((Shard(0), Replicate())), spec((Replicate(), Replicate()))
    )

    assert result == ("waited", "value")


def test_local_redistribution_rejects_mixed_partial_reductions():
    with pytest.raises(ValueError, match="mixed partial reductions"):
        redistribute_local_tensor(
            "value",
            spec((Partial("sum"), Partial("max"))),
            spec((Replicate(), Replicate())),
        )


def test_local_redistribution_checks_the_target_partials_too():
    with pytest.raises(ValueError, match="mixed partial reductions"):
        redistribute_local_tensor(
            "value",
            spec((Replicate(), Replicate())),
            spec((Partial("sum"), Partial("max"))),
        )


# --- specs from values -----------------------------------------------------


class Value:
    def __init__(self, dtype=None, shape=(4, 4), stride=(4, 1), mesh=None):
        self.dtype = dtype or tp.float32
        self.shape = shape
        self._stride = stride
        self.device_mesh = mesh or Mesh()
        self.placements = (Shard(0), Replicate())

    def stride(self):
        return self._stride


def test_spec_from_value_reuses_value_metadata():
    value = Value()

    result = _spec_for_dtensor(value)

    assert result.mesh is value.device_mesh
    assert result.placements == (Shard(0), Replicate())
    assert result.shape == (4, 4)
    assert result.stride == (4, 1)
    assert result.tensor_meta.dtype == value.dtype


def test_spec_from_value_can_override_the_dtype():
    value = Value(dtype=tp.float32)

    result = _spec_for_dtensor(value, dtype=tp.float64)

    assert result.tensor_meta.dtype == tp.float64


# --- backward redistribution ----------------------------------------------


class Tensor:
    def __init__(self, dtype):
        self.dtype = dtype

    def to(self, dtype=None):
        return Tensor(dtype)


def test_backward_redistribution_without_dtype_changes(monkeypatch):
    recorded = []

    def fake(local, current, target, async_op=False):
        recorded.append((local.dtype, current.placements, target.placements))
        return Tensor(tp.float32)

    monkeypatch.setattr(module, "redistribute_local_tensor", fake)
    result, result_spec = _redistribute_backward(
        Tensor(tp.float32),
        spec((Shard(0), Partial("sum"))),
        spec((Shard(0), Partial("sum"))),
        out_dtype=tp.float32,
        op_dtype=tp.float32,
    )

    assert result.dtype == tp.float32
    assert result_spec.placements == (Shard(0), Partial("sum"))
    assert recorded == [(tp.float32, (Shard(0), Partial("sum")), (Shard(0), Partial("sum")))]


def test_backward_redistribution_casts_the_input(monkeypatch):
    recorded = []

    def fake(local, current, target, async_op=False):
        recorded.append((local.dtype, current.tensor_meta.dtype))
        return Tensor(tp.float32)

    monkeypatch.setattr(module, "redistribute_local_tensor", fake)
    _redistribute_backward(
        Tensor(tp.float64),
        spec((Shard(0), Partial("sum"))),
        spec((Shard(0), Partial("sum"))),
        out_dtype=tp.float32,
        op_dtype=tp.float32,
    )

    assert recorded == [(tp.float32, tp.float32)]


def test_backward_redistribution_replaces_shard_partials_with_replicates(monkeypatch):
    recorded = []

    def fake(local, current, target, async_op=False):
        recorded.append(target.placements)
        return Tensor(tp.float32)

    monkeypatch.setattr(module, "redistribute_local_tensor", fake)
    _, result_spec = _redistribute_backward(
        Tensor(tp.float32),
        spec((Shard(0), Replicate())),
        spec((Replicate(), Partial("max"))),
        out_dtype=tp.float32,
        op_dtype=tp.float32,
    )

    assert recorded == [(Replicate(), Replicate())]
    assert result_spec.placements == (Replicate(), Replicate())


def test_backward_redistribution_casts_the_output(monkeypatch):
    monkeypatch.setattr(
        module,
        "redistribute_local_tensor",
        lambda local, current, target, async_op=False: Tensor(tp.float64),
    )

    result, result_spec = _redistribute_backward(
        Tensor(tp.float32),
        spec((Shard(0), Replicate())),
        spec((Replicate(), Replicate())),
        out_dtype=tp.float32,
        op_dtype=tp.float32,
    )

    assert result.dtype == tp.float32
    assert result_spec.tensor_meta.dtype == tp.float32


# --- autograd wrappers -----------------------------------------------------


def test_redistribute_forward_casts_the_operation_dtype(monkeypatch):
    recorded = []

    def fake(local, current, target, async_op=False, is_explicit=False):
        recorded.append((current.tensor_meta.dtype, is_explicit))
        return Tensor(tp.float32)

    monkeypatch.setattr(module, "redistribute_local_tensor", fake)
    context = SimpleNamespace()

    result = Redistribute.forward(
        context,
        Tensor(tp.float64),
        spec((Shard(0),)),
        spec((Replicate(),)),
        False,
        tp.float32,
        tp.float32,
        tp.float32,
        tp.float32,
    )

    assert result.dtype == tp.float32
    assert recorded == [(tp.float32, True)]
    assert context.current_spec.placements == (Shard(0),)
    assert context.target_spec.placements == (Replicate(),)


def test_redistribute_forward_skips_equal_layouts(monkeypatch):
    called = []
    monkeypatch.setattr(
        module,
        "redistribute_local_tensor",
        lambda *args, **kwargs: called.append(True),
    )
    context = SimpleNamespace()

    result = Redistribute.forward(
        context,
        Tensor(tp.float32),
        spec((Shard(0),)),
        spec((Shard(0),)),
        False,
        tp.float32,
        tp.float32,
        tp.float32,
        tp.float32,
    )

    assert result.dtype == tp.float32
    assert called == []
    assert context.target_spec.placements == (Shard(0),)


def test_redistribute_forward_casts_the_output_dtype(monkeypatch):
    monkeypatch.setattr(
        module,
        "redistribute_local_tensor",
        lambda *args, **kwargs: Tensor(tp.float32),
    )
    context = SimpleNamespace()

    result = Redistribute.forward(
        context,
        Tensor(tp.float32),
        spec((Shard(0),)),
        spec((Replicate(),)),
        False,
        tp.float32,
        tp.float64,
        tp.float32,
        tp.float32,
    )

    assert result.dtype == tp.float64
    assert context.target_spec.tensor_meta.dtype == tp.float64


def test_nested_redistribute_forward_records_its_state(monkeypatch):
    previous = spec((Replicate(),))
    monkeypatch.setattr(
        module,
        "_redistribute_backward",
        lambda *args, **kwargs: (Tensor(tp.float32), previous),
    )
    context = SimpleNamespace()

    result = NestedRedistribute.forward(
        context,
        Tensor(tp.float32),
        spec((Shard(0),)),
        previous,
        True,
        tp.float32,
        tp.float32,
    )

    assert result.dtype == tp.float32
    assert context.async_op is True
    assert context.original_dtype == tp.float32
    assert context.op_dtype == tp.float32
    assert context.previous_spec is previous


def test_redistribute_backward_delegates_to_nested_redistribute(monkeypatch):
    calls = []

    class FakeNested:
        @staticmethod
        def apply(*args):
            calls.append(args)
            return "gradient"

    monkeypatch.setattr(module, "NestedRedistribute", FakeNested)
    context = SimpleNamespace(
        target_spec="target",
        current_spec="current",
        async_op=True,
        bwd_op_dtype=tp.float32,
        bwd_out_dtype=tp.float64,
    )

    result = Redistribute.backward(context, "grad")

    assert result == ("gradient", None, None, None, None, None, None, None)
    assert calls == [
        ("grad", "target", "current", True, tp.float32, tp.float64)
    ]


def test_nested_redistribute_backward_delegates_again(monkeypatch):
    calls = []

    def fake_apply(*args):
        calls.append(args)
        return "double-gradient"

    monkeypatch.setattr(NestedRedistribute, "apply", staticmethod(fake_apply))
    context = SimpleNamespace(
        previous_spec="previous",
        current_spec="current",
        async_op=False,
        op_dtype=tp.float32,
        original_dtype=tp.float64,
    )

    result = NestedRedistribute.backward(context, "grad")

    assert result == ("double-gradient", None, None, None, None, None)
    assert calls == [
        ("grad", "previous", "current", False, tp.float32, tp.float64)
    ]
