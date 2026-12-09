"""Helpers for running collectives over simulated local ranks.

The local-tensor layer re-implements process-group behaviour by running every
rank in one process.  These tests cover the pure helpers that index, combine and
reduce per-rank values, the local work handle, and the container type used to
hold one value per rank.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed import _local_tensor as local
from tensorplay.distributed._local_tensor import _core as core


@pytest.fixture(autouse=True)
def _group(single_rank_group):
    local.get_local_tensor_mode_list().clear()
    yield
    local.get_local_tensor_mode_list().clear()
    local.LocalRunnerMode._active = None


# --- index layout ----------------------------------------------------------


def test_gcd_of_an_empty_sequence_is_zero():
    assert core._gcd_list([]) == 0


def test_gcd_reduces_the_sequence():
    assert core._gcd_list([6]) == 6
    assert core._gcd_list([6, 9]) == 3


@pytest.mark.parametrize(
    "indices,expected",
    [
        ([], ((), ())),
        ([0], ((), ())),
        ([0, 2, 4], ((3,), (2,))),
        ([0, 1, 2, 3], ((4,), (1,))),
        ([0, 2], ((2,), (2,))),
        ([0, 1, 4, 5], ((2, 2), (4, 1))),
        ([0, 4, 8, 12], ((4,), (4,))),
    ],
)
def test_indices_map_to_a_regular_layout(indices, expected):
    assert core._indices_to_layout(indices) == expected


def test_repeated_indices_are_rejected():
    with pytest.raises(ValueError, match="must be unique"):
        core._indices_to_layout([0, 0])


def test_irregular_indices_are_rejected():
    with pytest.raises(ValueError, match="regular layout"):
        core._indices_to_layout([0, 2, 3])


# --- group resolution ------------------------------------------------------


def test_process_groups_pass_through(single_rank_group):
    assert (
        core._resolve_pg_or_name(single_rank_group.group.WORLD)
        is single_rank_group.group.WORLD
    )


def test_none_resolves_to_the_default_group(single_rank_group):
    assert core._resolve_pg_or_name(None) is single_rank_group.group.WORLD


def test_names_resolve_to_groups(single_rank_group):
    name = single_rank_group.group.WORLD.group_name

    assert core._resolve_pg_or_name(name) is single_rank_group.group.WORLD


def test_unknown_values_pass_through():
    value = object()

    assert core._resolve_pg_or_name(value) is value


def test_prepare_collective_groups_returns_relative_ranks():
    class Group:
        def __init__(self, ranks):
            self.ranks = ranks

    assert core._prepare_collective_groups(Group([0])) == ([0], [0], 0)
    assert core._prepare_collective_groups(Group([0, 2])) == ([0, 2], [0, 1], 0)
    assert core._prepare_collective_groups(Group([0, 1, 2, 3])) == (
        [0, 1, 2, 3],
        [0],
        0,
    )
    assert core._prepare_collective_groups(Group([0, 3, 6])) == (
        [0, 3, 6],
        [0, 1, 2],
        0,
    )


def test_prepare_collective_groups_requires_sorted_ranks():
    class Group:
        ranks = [2, 0]

    with pytest.raises(ValueError, match="sorted group ranks"):
        core._prepare_collective_groups(Group())


# --- reductions ------------------------------------------------------------


@pytest.mark.parametrize(
    "operation,expected",
    [
        (0, [4.0, 4.0]),
        (1, [2.0, 2.0]),
        (2, [3.0, 3.0]),
        (3, [1.0, 1.0]),
        (4, [3.0, 3.0]),
        ("sum", [4.0, 4.0]),
        ("avg", [2.0, 2.0]),
        ("average", [2.0, 2.0]),
        ("prod", [3.0, 3.0]),
        ("product", [3.0, 3.0]),
        ("min", [1.0, 1.0]),
        ("max", [3.0, 3.0]),
    ],
)
def test_local_reduce_implements_each_operation(operation, expected):
    first = tp.ones(2)
    second = tp.full((2,), 3.0)

    assert core._local_reduce(operation, [first, second]).tolist() == expected


def test_local_reduce_accepts_reduce_op_objects():
    first = tp.ones(2)
    second = tp.full((2,), 3.0)

    assert core._local_reduce(tp.distributed.ReduceOp.SUM, [first, second]).tolist() == [
        4.0,
        4.0,
    ]


def test_an_empty_reduction_is_rejected():
    with pytest.raises(ValueError, match="empty tensor list"):
        core._local_reduce(tp.distributed.ReduceOp.SUM, [])


def test_unknown_reductions_are_rejected():
    with pytest.raises(NotImplementedError, match="not supported"):
        core._local_reduce("median", [tp.ones(2)])


def test_uniform_rank_results_collapse_to_a_scalar():
    assert local._combine_int_rank_results({0: 1, 1: 1}) == 1


def test_differing_rank_results_become_a_local_node():
    result = local._combine_int_rank_results({0: 1, 1: 2})

    assert isinstance(result, local.LocalIntNode)
    assert result._local_ints == {0: 1, 1: 2}


def test_combine_any_rank_results_handles_tensors():
    result = local._combine_any_rank_results({0: tp.ones(2), 1: tp.ones(2)})

    assert isinstance(result, local.LocalTensor)


def test_combine_any_rank_results_unwraps_local_tensors():
    value = local.LocalTensor({0: tp.ones(2), 1: tp.ones(2)})

    result = local._combine_any_rank_results({0: value, 1: value})

    assert isinstance(result, local.LocalTensor)
    assert result.shape == (2,)


def test_combine_any_rank_results_rejects_other_values():
    with pytest.raises(AssertionError, match="must agree"):
        local._combine_any_rank_results({0: "a", 1: "b"})


def test_combine_any_rank_results_of_nothing_is_none():
    assert local._combine_any_rank_results({}) is None


def test_combine_rank_results_maps_sequences_positionally():
    result = local._combine_rank_results({0: (1, 2), 1: (1, 3)})

    assert isinstance(result, tuple)
    assert result[0] == 1
    assert isinstance(result[1], local.LocalIntNode)


def test_combine_rank_results_pads_short_sequences():
    result = local._combine_rank_results({0: [1], 1: [1]}, default=0)

    assert result == [1]


# --- small conversions -----------------------------------------------------


def test_multidim_lists_reduce_elementwise():
    assert local._reduce_multidim_lists([[1, 2], [3, 4]], sum) == [4, 6]
    assert local._reduce_multidim_lists([[[1], [2]], [[3], [4]]], sum) == [[4], [6]]


def test_multidim_lists_require_values():
    with pytest.raises(ValueError, match="cannot be empty"):
        local._reduce_multidim_lists([], sum)


def test_multidim_lists_require_equal_inner_lengths():
    with pytest.raises(ValueError, match="shapes differ"):
        local._reduce_multidim_lists([[1], [2, 3]], sum)


def test_inplace_detection_uses_the_name_suffix():
    def mutate_():
        pass

    assert local._is_inplace_op(mutate_) is True
    assert local._is_inplace_op(lambda: None) is False

    class Operation:
        name = "accumulate_"

    assert local._is_inplace_op(Operation()) is True
    assert local._is_inplace_op("add") is False


def test_zero_sized_like_truncates_one_dimension():
    value = tp.ones((2, 3))

    assert local._zero_sized_like(value, 0).shape == (0, 3)
    assert local._zero_sized_like(value, 1).shape == (2, 0)


def test_all_elements_same_except_the_first():
    assert local._all_elements_same([]) is True
    assert local._all_elements_same([1, 1, 1]) is True
    assert local._all_elements_same([1, 2]) is False


def test_lookup_does_not_see_non_tensor_attributes():
    assert local._is_local_tensor_attr("foo") is False


# --- local integer nodes ---------------------------------------------------


def test_uniform_local_ints_collapse_to_an_int():
    assert local.LocalIntNode({0: 3, 1: 3}) == 3


def test_differing_local_ints_stay_distinct():
    node = local.LocalIntNode({0: 3, 1: 4})

    assert node._local_ints == {0: 3, 1: 4}
    assert "LocalIntNode" in repr(node)


def test_local_ints_convert_to_plain_ints():
    node = local.LocalIntNode({0: 3, 1: 4})

    assert local._int_on_rank(node, 1) == 4
    assert local._int_on_rank(9, 0) == 9


def test_local_ints_map_through_containers():
    node = local.LocalIntNode({0: 3, 1: 4})

    assert local._map_to_rank_local_val(node, 0) == 3
    assert local._map_to_rank_local_val(5, 1) == 5
    assert local._map_to_rank_local_val("value", 0) == "value"


def test_local_int_arithmetic_applies_per_rank():
    node = local.LocalIntNode({0: 1, 1: 2})

    assert (node + 1)._local_ints == {0: 2, 1: 3}
    assert (node - 1)._local_ints == {0: 0, 1: 1}
    assert (node * 2)._local_ints == {0: 2, 1: 4}
    assert (node // 2)._local_ints == {0: 0, 1: 1}
    assert (node % 2)._local_ints == {0: 1, 1: 0}
    assert (-node)._local_ints == {0: -1, 1: -2}


def test_local_int_arithmetic_with_other_nodes():
    node = local.LocalIntNode({0: 1, 1: 2})
    other = local.LocalIntNode({0: 2, 1: 4})

    assert (node + other)._local_ints == {0: 3, 1: 6}


def test_local_int_extrema():
    node = local.LocalIntNode({0: 3, 1: 4})

    assert node.sym_max(5) == 5
    assert node.sym_min(1) == 1


def test_local_int_sum_accumulates_each_value():
    node = local.LocalIntNode({0: 1, 1: 2})

    assert node.sym_sum([1, 2])._local_ints == {0: 4, 1: 5}


def test_local_int_comparisons():
    node = local.LocalIntNode({0: 1, 1: 2})

    assert node.eq(node) is True
    assert node.eq(local.LocalIntNode({0: 1, 1: 2})) is True
    assert node.ne(local.LocalIntNode({0: 1, 1: 3})) is True
    assert node.ge(1) is True
    assert node.gt(1) is False
    assert node.le(2) is True
    assert node.lt(3) is True


def test_local_int_type_predicates():
    node = local.LocalIntNode({0: 1, 1: 2})

    assert node.is_int() is True
    assert node.is_float() is False
    assert node.is_bool() is False
    assert node.is_symbolic() is False
    assert node.is_constant() is False
    assert node.is_nested_int() is False
    assert node.maybe_as_int() is None
    assert node.wrap_int(5) == 5


def test_local_int_clone_matches_the_source():
    node = local.LocalIntNode({0: 1, 1: 2})

    clone = node.clone()

    assert isinstance(clone, local.LocalIntNode)
    assert clone._local_ints == node._local_ints


def test_empty_rank_maps_become_an_empty_node():
    result = local._combine_int_rank_results({})

    assert isinstance(result, local.LocalIntNode)
    assert result._local_ints == {}


# --- per-rank containers ---------------------------------------------------


def tensor(value=1.0, shape=(2, 3)):
    return tp.full(shape, value)


def make_tensor(shards, requires_grad=False):
    return local.LocalTensor(shards, requires_grad=requires_grad)


def test_local_tensor_reports_global_metadata():
    value = make_tensor({0: tensor(), 1: tensor(2.0)})

    assert value.shape == (2, 3)
    assert value.ndim == 2
    assert value.size() == (2, 3)
    assert value.size(0) == 2
    assert list(value.stride()) == [3, 1]
    assert value.stride(1) == 1
    assert value.numel() == 6
    assert value.dtype == tp.float32
    assert value.device == tp.device("cpu")
    assert value.layout == tp.strided


def test_local_tensor_exposes_each_shard():
    value = make_tensor({0: tensor(), 1: tensor(2.0)})

    assert value._local_tensor_0.shape == (2, 3)
    assert value._local_tensor_1[0, 0].item() == 2.0


def test_local_tensor_flattens_to_named_shards():
    value = make_tensor({0: tensor(), 1: tensor()})

    names, spec = value.__tensor_flatten__()

    assert sorted(names) == ["_local_tensor_0", "_local_tensor_1"]
    assert spec == ()


def test_local_tensor_unflattens_named_shards():
    value = local.LocalTensor.__tensor_unflatten__(
        {"_local_tensor_0": tensor()}, None, None, None
    )

    assert isinstance(value, local.LocalTensor)
    assert value.shape == (2, 3)


def test_local_tensor_rejects_an_empty_mapping():
    with pytest.raises(ValueError, match="cannot be empty"):
        local.LocalTensor({})


def test_local_tensor_rejects_mixed_dtypes():
    with pytest.raises(ValueError, match="one dtype"):
        local.LocalTensor({0: tp.ones(2), 1: tp.ones(2, dtype=tp.int64)})


def test_local_tensor_records_mixed_shapes():
    value = make_tensor({0: tensor(shape=(2, 3)), 1: tensor(shape=(4, 3))})

    assert isinstance(value.shape[0], local.LocalIntNode)
    assert value.shape[0]._local_ints == {0: 2, 1: 4}
    assert value.shape[1] == 3


def test_local_tensor_meta_reports_mixed_shapes():
    shape, stride, _, dtype, _, _ = local._compute_local_tensor_meta(
        {0: tensor(shape=(2, 3)), 1: tensor(shape=(4, 3))}
    )

    assert isinstance(shape[0], local.LocalIntNode)
    assert dtype == tp.float32


def test_local_tensor_meta_rejects_an_empty_mapping():
    with pytest.raises(ValueError, match="cannot be empty"):
        local._compute_local_tensor_meta({})


def test_local_tensor_clone_and_detach():
    value = make_tensor({0: tensor(), 1: tensor()}, requires_grad=True)

    clone = value.clone()
    detached = value.detach()

    assert isinstance(clone, local.LocalTensor)
    assert clone.requires_grad is True
    assert isinstance(detached, local.LocalTensor)
    assert detached.requires_grad is False


def test_local_tensor_comparisons_report_common_shape():
    equal = make_tensor({0: tensor(), 1: tensor()})
    differing = make_tensor({0: tensor(), 1: tensor(2.0)})
    mismatched = make_tensor({0: tensor(shape=(2, 3)), 1: tensor(shape=(3, 2))})

    assert isinstance(equal._equal_local_tensors(), tp.Tensor)
    assert differing._equal_local_tensors() == tp.Size([2, 3])
    assert mismatched._equal_local_tensors() is None


def test_local_tensor_resolves_equal_shards():
    value = make_tensor({0: tensor(), 1: tensor()})

    assert value.reconcile().sum().item() == 6.0
    assert value.tolist() == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    assert value.numpy().shape == (2, 3)


def test_local_tensor_rejects_unequal_reconciliation():
    value = make_tensor({0: tensor(), 1: tensor(2.0)})

    with pytest.raises(RuntimeError, match="must be equal"):
        value.reconcile()


def test_local_tensor_binary_operations():
    value = make_tensor({0: tensor(), 1: tensor(2.0)})

    assert (value + value)._local_tensors[1][0, 0].item() == 4.0
    assert (value + 1)._local_tensors[0][0, 0].item() == 2.0
    assert (1 + value)._local_tensors[0][0, 0].item() == 2.0
    assert (value - 1)._local_tensors[0][0, 0].item() == 0.0
    assert (1 - value)._local_tensors[0][0, 0].item() == 0.0
    assert (value * 2)._local_tensors[0][0, 0].item() == 2.0
    assert (value / 2)._local_tensors[0][0, 0].item() == 0.5
    assert (-value)._local_tensors[1][0, 0].item() == -2.0


def test_local_tensor_reports_contiguity():
    assert make_tensor({0: tensor(), 1: tensor()}).is_contiguous() is True


def test_local_tensor_supports_index_assignment():
    value = make_tensor({0: tp.zeros(2), 1: tp.zeros(2)})

    value.__setitem__(0, 5)

    assert value._local_tensors[0].tolist() == [5.0, 0.0]
    assert value._local_tensors[1].tolist() == [5.0, 0.0]


def test_local_tensor_maps_nested_index_values():
    class Holder:
        pass

    node = local.LocalIntNode({0: 0, 1: 1})
    value = make_tensor({0: tp.arange(4), 1: tp.arange(4)})

    assert local._map_structure(node, 1) == 1
    assert local._map_structure([node, 5], 0) == [0, 5]
    assert local._map_structure({"a": node}, 1) == {"a": 1}
    assert local._map_structure(Holder(), 0).__class__ is Holder


def test_iterating_local_tensors_finds_nested_values():
    value = make_tensor({0: tensor(), 1: tensor()})

    assert list(local._iter_local_values((value, [value]))) == [value, value]
    assert list(local._iter_local_values(tp.ones(2))) == []


# --- modes -----------------------------------------------------------------


def test_local_tensor_mode_expands_rank_counts():
    assert local.LocalTensorMode(3).ranks == frozenset({0, 1, 2})
    assert local.LocalTensorMode({1, 4}).ranks == frozenset({1, 4})


def test_local_tensor_mode_requires_a_rank():
    with pytest.raises(ValueError, match="at least one rank"):
        local.LocalTensorMode(set())


def test_local_tensor_mode_is_pushed_and_popped():
    mode = local.LocalTensorMode(2)

    assert local.local_tensor_mode() is None
    with mode:
        assert local.local_tensor_mode() is mode
        assert local.enabled_local_tensor_mode() is mode
        assert local.get_local_tensor_mode_list() == [mode]
    assert local.local_tensor_mode() is None
    assert local.get_local_tensor_mode_list() == []


def test_disabling_a_mode_hides_it():
    mode = local.LocalTensorMode(2)

    with mode:
        with mode.disable():
            assert local.local_tensor_mode() is mode
            assert local.enabled_local_tensor_mode() is None
        assert local.enabled_local_tensor_mode() is mode


def test_rank_map_builds_one_tensor_per_rank():
    mode = local.LocalTensorMode(2)

    result = mode.rank_map(lambda rank: tp.full((2,), float(rank)))

    assert isinstance(result, local.LocalTensor)
    assert result._local_tensors[0].tolist() == [0.0, 0.0]
    assert result._local_tensors[1].tolist() == [1.0, 1.0]


def test_rank_map_without_a_mode_uses_the_global_rank(single_rank_group):
    assert local.rank_map(lambda rank: rank) == 0


def test_tensor_map_transforms_each_shard():
    mode = local.LocalTensorMode(2)
    value = make_tensor({0: tensor(), 1: tensor(2.0)})

    with mode:
        result = local.tensor_map(value, lambda rank, shard: shard + 1)

    assert isinstance(result, local.LocalTensor)
    assert result._local_tensors[1][0, 0].item() == 3.0


def test_tensor_map_without_a_mode_uses_the_callback():
    value = make_tensor({0: tensor(), 1: tensor()})

    result = local.tensor_map(value, lambda rank, shard: shard + 1)

    assert isinstance(result, local.LocalTensor)
    assert result._local_tensors[0][0, 0].item() == 2.0


def test_tensor_map_rejects_a_null_callback():
    value = make_tensor({0: tensor(), 1: tensor()})

    with pytest.raises(ValueError, match="returned None"):
        local.tensor_map(value, lambda rank, shard: None)


def test_tensor_map_requires_a_local_tensor_in_a_mode():
    mode = local.LocalTensorMode(2)

    with mode, pytest.raises(TypeError, match="expects a LocalTensor"):
        local.tensor_map(tp.ones(2), lambda rank, shard: shard)


def test_a_mode_exposes_one_rng_state_per_rank():
    mode = local.LocalTensorMode(2)

    with mode:
        _cpu_state, accelerator_states = mode._any_local_rng_state()

    assert accelerator_states == {}


def test_modes_ignore_compiler_internals():
    assert local.LocalTensorMode.ignore_compile_internals() is True


def test_mode_patch_hooks_are_inert():
    mode = local.LocalTensorMode(1)

    assert mode._patch_device_mesh() is None
    assert mode._unpatch_device_mesh() is None
    assert mode._patch_random_functions() is None
    assert mode._unpatch_random_functions() is None
    assert mode._patch_dist() is None
    assert mode._unpatch_dist() is None


def test_wrapping_a_plain_function_keeps_it_usable():
    wrapped = local.maybe_run_for_local_tensor(lambda value: value + 1)

    assert wrapped(2) == 3


def test_reconcile_args_unpacks_arguments():
    assert local.reconcile_args((1, [2])) == ((1, [2]), {})
    assert local.reconcile_args((1,), {"a": 2}) == ((1,), {"a": 2})


def test_reconcile_args_resolves_local_tensors():
    value = make_tensor({0: tensor(), 1: tensor()})

    args, _ = local.reconcile_args((value,))

    assert isinstance(args[0], tp.Tensor)


def test_disabling_without_a_mode_is_a_no_op():
    with local.maybe_disable_local_tensor_mode():
        assert local.enabled_local_tensor_mode() is None


def test_random_seeds_come_from_the_global_generator():
    assert local.get_generator_seed_for_device_type("cpu") == tp.initial_seed()


def test_tracking_is_inert_without_a_mode():
    assert local.maybe_enable_local_tracker("cpu", True, None, None) is None


# --- device and rng shims --------------------------------------------------


def test_local_device_handle_forwards_to_the_real_handle():
    class Handle:
        def __init__(self):
            self.state = "initial"

        def get_rng_state(self):
            return self.state

        def set_rng_state(self, state):
            self.state = state

        def extra(self):
            return "extra"

    handle = local._LocalDeviceHandle(Handle(), "cpu")

    assert handle.get_rng_state() == "initial"
    assert handle.extra() == "extra"

    handle.set_rng_state("changed")

    assert handle._device_handle.state == "changed"


def test_local_device_handle_collects_per_rank_states():
    class Handle:
        def get_rng_state(self):
            return tp.tensor(7)

        def set_rng_state(self, state):
            self.state = state

    handle = local._LocalDeviceHandle(Handle(), "cpu")
    mode = local.LocalTensorMode(2)

    with mode:
        states = handle.get_rng_state()

    assert isinstance(states, local.LocalTensor)
    assert states._local_tensors[0].item() == 7
    assert states._local_tensors[1].item() == 7


def test_rng_tracker_exposes_its_device():
    tracker = local._LocalOffsetBasedRNGTracker("cpu")

    assert tracker._device == tp.device("cpu")
    assert tracker.distribute_region_enabled is True


def test_rng_tracker_region_is_a_no_op():
    tracker = local._LocalOffsetBasedRNGTracker("cpu")

    with tracker._distribute_region(object()):
        assert True


def test_philox_state_tracks_seed_and_offset():
    state = local._LocalPhiloxState("raw")

    assert state.state == "raw"
    assert state.offset == 0
    assert state.seed == 0

    state.offset = 5
    state.seed = 7

    assert state.offset == 5
    assert state.seed == 7
    assert state.apply_to_local_tensor_mode(None) is None


def test_local_dist_rank_uses_the_global_rank():
    assert local._LocalDist.get_rank() == 0


# --- runner mode -----------------------------------------------------------


def test_runner_mode_runs_every_rank():
    seen = []
    runner = local.LocalRunnerMode(2, concurrency=1, fn=seen.append)

    with runner:
        assert local.LocalRunnerMode.current() is runner

    assert sorted(seen) == [0, 1]
    assert local.LocalRunnerMode.current() is None


def test_runner_mode_requires_a_rank():
    with pytest.raises(ValueError, match="at least one rank"):
        local.LocalRunnerMode(0)


def test_runner_mode_requires_positive_concurrency():
    with pytest.raises(ValueError, match="concurrency must be positive"):
        local.LocalRunnerMode(2, concurrency=0)


def test_only_one_runner_mode_can_be_active():
    with local.LocalRunnerMode(1):
        with pytest.raises(RuntimeError, match="already active"):
            with local.LocalRunnerMode(1):
                pass


def test_runner_mode_rejects_unknown_destinations():
    runner = local.LocalRunnerMode(2)

    with pytest.raises(ValueError, match="destination rank"):
        runner._get_recv_object(0, 5)


def test_runner_mode_rejects_unknown_sources():
    runner = local.LocalRunnerMode(2)

    with pytest.raises(ValueError, match="source rank"):
        runner._get_recv_object(5, 0)


def test_runner_mode_receives_nothing_from_empty_queues():
    runner = local.LocalRunnerMode(2)

    assert runner._get_recv_object(0, 0) is None


def test_sending_requires_the_run_lock():
    runner = local.LocalRunnerMode(2)

    with pytest.raises(AssertionError, match="run lock"):
        runner._signal_send(0, 1, "value")


def test_releasing_an_unheld_lock_is_rejected():
    runner = local.LocalRunnerMode(2)

    with pytest.raises(RuntimeError, match="does not hold"):
        runner._release_run_lock()
