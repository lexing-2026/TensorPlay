"""ZeroRedundancyOptimizer helpers: partitioning, bucketing and overlap state.

A real one-rank group is only needed to construct the wrapper.  The
multi-rank decisions are driven by overriding ``world_size``/``rank`` and by
clearing the caches, so the pure algorithms can be checked without extra
processes.  Collectives and object broadcasts are replaced by recorders.
"""

import pickle
from types import SimpleNamespace

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.distributed.optim import zero_redundancy_optimizer as zero


@pytest.fixture(autouse=True)
def _group(single_rank_group):
    return single_rank_group


def parameter(numel, value=1.0, requires_grad=True, dtype=tp.float32):
    return tp.nn.Parameter(
        tp.full((numel,), value, dtype=dtype), requires_grad=requires_grad
    )


def make_optimizer(*params, **kwargs):
    options = {"optimizer_class": tp.optim.SGD, "lr": 0.1}
    options.update(kwargs)
    return zero.ZeroRedundancyOptimizer(list(params), **options)


def partition_sizes(optimizer, world_size):
    optimizer.world_size = world_size
    optimizer._clear_cache()
    return [
        [[p.numel() for p in group["params"]] for group in rank_groups]
        for rank_groups in optimizer._partition_parameters()
    ]


def overlap_optimizer(*params):
    optimizer = make_optimizer(*params, overlap_with_ddp=True)
    optimizer.world_size = 1
    optimizer.global_rank = 0
    optimizer._overlap_info = zero._OverlapInfo(1)
    optimizer._overlap_info.status = zero._OverlapStatus.INITIALIZED
    return optimizer


# --- small helpers ---------------------------------------------------------


def test_trainability_follows_requires_grad():
    assert zero._is_trainable(parameter(2)) is True
    assert zero._is_trainable(parameter(2, requires_grad=False)) is False


def test_recursive_copy_copies_tensors_inside_containers():
    tensor = tp.ones(2)

    copied = zero._recursive_copy_to_device(
        {"a": [tensor, (tensor,), 5]}, non_blocking=True, device="cpu"
    )

    assert isinstance(copied, dict)
    assert isinstance(copied["a"], list)
    assert isinstance(copied["a"][1], tuple)
    assert copied["a"][0].tolist() == [1.0, 1.0]
    assert copied["a"][2] == 5


def test_broadcast_object_sends_from_the_source_rank():
    result = zero._broadcast_object({"value": tp.ones(2)}, 0, group=dist.group.WORLD)

    assert isinstance(result, dict)
    assert result["value"].tolist() == [1.0, 1.0]


def test_broadcast_object_receives_on_other_ranks(monkeypatch):
    payload = pickle.dumps({"answer": 42})

    def broadcast(tensor, src=0, group=None, async_op=False):
        if tensor.dtype == tp.int64:
            tensor.fill_(len(payload))
        else:
            tensor.copy_(tp.tensor(list(payload), dtype=tp.uint8))

    monkeypatch.setattr(zero.dist, "get_rank", lambda group=None: 1)
    monkeypatch.setattr(zero.dist, "broadcast", broadcast)

    assert zero._broadcast_object("ignored", 0, group=dist.group.WORLD) == {
        "answer": 42
    }


def test_join_hook_requires_an_optimizer():
    with pytest.raises(AssertionError, match="ZeroRedundancyOptimizer instance"):
        zero._ZeROJoinHook(5)


def test_join_hook_steps_the_optimizer():
    optimizer = make_optimizer(parameter(2))
    hook = zero._ZeROJoinHook(optimizer)
    calls = []

    hook.zero = SimpleNamespace(step=lambda: calls.append("step"))
    hook.main_hook()

    assert calls == ["step"]
    assert hook.zero is not optimizer


def test_bucket_assignment_records_its_parameters():
    params = [parameter(2)]
    assignment = zero._DDPBucketAssignment(3, params, 4)

    assert assignment.bucket_index == 3
    assert assignment.parameters == params
    assert assignment.offset == 4
    assert assignment.tensor is None
    assert str(assignment.device) == "cpu"


def test_bucket_assignment_rejects_an_empty_bucket():
    with pytest.raises(ValueError, match="Empty bucket assignment"):
        zero._DDPBucketAssignment(0, [], 0)


def test_overlap_status_values():
    assert zero._OverlapStatus.UNINITIALIZED == 0
    assert zero._OverlapStatus.DDP_HAS_REBUILT_BUCKETS == 1
    assert zero._OverlapStatus.INITIALIZED == 2


def test_overlap_info_defaults():
    info = zero._OverlapInfo(3)

    assert info.status is zero._OverlapStatus.UNINITIALIZED
    assert info.shard_buckets is False
    assert info.params_per_rank == [[], [], []]
    assert info.offsets == {}
    assert info.num_bucket_assignments == 0
    assert info.total_size is None
    assert info.broadcast_handles == []


def test_overlap_info_requires_every_broadcast_handle():
    info = zero._OverlapInfo(1)
    info.num_bucket_assignments = 2

    with pytest.raises(AssertionError, match="Missing at least one broadcast"):
        info.wait_for_broadcasts()


def test_overlap_info_waits_for_and_clears_handles():
    info = zero._OverlapInfo(1)
    waited = []

    class Work:
        def wait(self):
            waited.append("wait")

    info.num_bucket_assignments = 2
    info.broadcast_handles = [Work(), Work()]

    info.wait_for_broadcasts()

    assert waited == ["wait", "wait"]
    assert info.broadcast_handles == []


def test_overlap_info_clears_per_iteration_state():
    info = zero._OverlapInfo(1)
    info.bucket_indices_seen = [1]
    info.bucket_index_to_future = {1: 2}
    info.bucket_index_to_bucket = {1: 3}

    info.clear_per_iter_info()

    assert info.bucket_indices_seen == []
    assert info.bucket_index_to_future == {}
    assert info.bucket_index_to_bucket == {}


# --- argument verification -------------------------------------------------


def test_parameter_verification_rejects_a_bare_tensor():
    optimizer = make_optimizer(parameter(2))

    with pytest.raises(TypeError, match="iterable of Tensors"):
        zero.ZeroRedundancyOptimizer._verify_and_init_params(optimizer, tp.ones(2))


def test_parameter_verification_rejects_a_non_iterable():
    optimizer = make_optimizer(parameter(2))

    with pytest.raises(TypeError, match="iterable of Tensors"):
        zero.ZeroRedundancyOptimizer._verify_and_init_params(optimizer, 5)


def test_parameter_verification_rejects_an_empty_list():
    optimizer = make_optimizer(parameter(2))

    with pytest.raises(ValueError, match="empty parameter list"):
        zero.ZeroRedundancyOptimizer._verify_and_init_params(optimizer, [])


def test_parameter_verification_rejects_mixed_entries():
    optimizer = make_optimizer(parameter(2))

    with pytest.raises(TypeError, match="iterable of Tensors or dicts"):
        zero.ZeroRedundancyOptimizer._verify_and_init_params(
            optimizer, [parameter(2), {}]
        )


def test_parameter_verification_flattens_parameter_groups():
    optimizer = make_optimizer(parameter(2))

    groups = zero.ZeroRedundancyOptimizer._verify_and_init_params(
        optimizer, [{"params": [parameter(2), parameter(3)]}]
    )

    assert isinstance(groups, list)
    assert [p.numel() for p in optimizer._all_params] == [2, 3]


def test_parameter_verification_requires_a_params_key():
    optimizer = make_optimizer(parameter(2))

    with pytest.raises(ValueError, match="'params' key"):
        zero.ZeroRedundancyOptimizer._verify_and_init_params(
            optimizer, [{"lr": 0.1}]
        )


def test_mixed_dtypes_are_rejected():
    with pytest.raises(ValueError, match="same dense type"):
        zero.ZeroRedundancyOptimizer(
            [parameter(2), parameter(2, dtype=tp.float64)],
            optimizer_class=tp.optim.SGD,
            lr=0.1,
        )


def test_trainable_mask_matches_the_parameters():
    optimizer = make_optimizer(parameter(2), parameter(2, requires_grad=False))

    assert optimizer._get_is_trainable_mask() == [True, False]


def test_constructor_accepts_one_parameter_group():
    optimizer = zero.ZeroRedundancyOptimizer(
        [{"params": [parameter(2), parameter(3)], "lr": 0.2}],
        optimizer_class=tp.optim.SGD,
        lr=0.1,
    )

    assert [group["lr"] for group in optimizer.param_groups] == [0.2]
    assert [p.numel() for p in optimizer._all_params] == [2, 3]


# --- constructor selection -------------------------------------------------


def test_plain_optimizer_is_returned_unchanged():
    optimizer = make_optimizer(parameter(2))

    assert optimizer._optim_constructor is tp.optim.SGD


def test_functional_optimizer_needs_overlap():
    optimizer = make_optimizer(parameter(2))
    functional = list(zero.functional_optim_map.values())[0]

    with pytest.raises(ValueError, match="functional optimizer"):
        optimizer._get_optimizer_constructor(functional)


def test_overlap_maps_to_the_functional_optimizer():
    optimizer = make_optimizer(parameter(2), overlap_with_ddp=True)
    functional = zero.functional_optim_map[tp.optim.SGD]

    assert optimizer._optim_constructor is functional
    assert optimizer._get_optimizer_constructor(functional) is functional


def test_overlap_rejects_unsupported_optimizers():
    optimizer = make_optimizer(parameter(2), overlap_with_ddp=True)

    with pytest.raises(ValueError, match="no supported functional"):
        optimizer._get_optimizer_constructor(object)


def test_local_optimizer_requires_a_constructor():
    with pytest.raises(AssertionError, match="has not been set"):
        zero.ZeroRedundancyOptimizer._init_local_optimizer(
            SimpleNamespace(_optim_constructor=None)
        )


# --- min index and partition selection ------------------------------------


def test_min_index_returns_the_first_smallest_value():
    optimizer = make_optimizer(parameter(2))

    assert optimizer._get_min_index([3, 1, 2]) == 1
    assert optimizer._get_min_index([3, 1, 2], {1}) == 2


def test_min_index_requires_a_candidate():
    optimizer = make_optimizer(parameter(2))

    with pytest.raises(AssertionError, match="All indices are disallowed"):
        optimizer._get_min_index([1, 2], {0, 1})


def test_check_overlap_is_a_no_op_without_overlap():
    optimizer = make_optimizer(parameter(2))

    assert optimizer._check_overlap_initialized() is None


def test_check_overlap_requires_initialisation():
    optimizer = make_optimizer(parameter(2), overlap_with_ddp=True)

    with pytest.raises(RuntimeError, match="fully initialized"):
        optimizer._check_overlap_initialized()

    optimizer._overlap_info.status = zero._OverlapStatus.INITIALIZED

    assert optimizer._check_overlap_initialized() is None


def test_assigned_rank_uses_the_bucket_index():
    optimizer = make_optimizer(parameter(2), overlap_with_ddp=True)
    optimizer.world_size = 3

    assert optimizer._get_assigned_rank(0) == 0
    assert optimizer._get_assigned_rank(4) == 1


def test_assigned_rank_is_unavailable_for_sharded_buckets():
    optimizer = make_optimizer(parameter(2), overlap_with_ddp=True)
    optimizer._overlap_info.shard_buckets = True

    with pytest.raises(AssertionError, match="global bucket information"):
        optimizer._get_assigned_rank(0)


# --- partitioning ----------------------------------------------------------


def test_partition_spreads_largest_parameters_first():
    optimizer = make_optimizer(parameter(4), parameter(3), parameter(2))

    assert partition_sizes(optimizer, 3) == [[[4]], [[3]], [[2]]]


def test_partition_breaks_ties_by_index():
    optimizer = make_optimizer(parameter(4), parameter(4))

    assert partition_sizes(optimizer, 2) == [[[4]], [[4]]]


def test_partition_greedily_balances_two_ranks():
    optimizer = make_optimizer(
        parameter(5), parameter(4), parameter(3), parameter(2), parameter(1)
    )

    assert partition_sizes(optimizer, 2) == [[[5, 2, 1]], [[4, 3]]]


def test_partition_greedily_balances_three_ranks():
    optimizer = make_optimizer(
        parameter(5), parameter(4), parameter(3), parameter(2), parameter(1)
    )

    assert partition_sizes(optimizer, 3) == [[[5]], [[4, 1]], [[3, 2]]]


def test_partition_is_cached_and_cleared():
    optimizer = make_optimizer(parameter(4), parameter(3))
    optimizer.world_size = 2

    first = optimizer._partition_parameters()

    assert optimizer._partition_parameters() is first

    optimizer._clear_cache()

    assert optimizer._partition_parameters() is not first


def test_explicit_partition_requires_one_entry_per_rank():
    optimizer = make_optimizer(parameter(2), parameter(2))
    optimizer.world_size = 2
    optimizer._clear_cache()

    with pytest.raises(ValueError, match="length equal to the world size"):
        optimizer._partition_parameters([[optimizer.param_groups[0]["params"][0]]])


def test_explicit_partition_rejects_unknown_parameters():
    optimizer = make_optimizer(parameter(2), parameter(2))
    optimizer.world_size = 2
    optimizer._clear_cache()

    with pytest.raises(ValueError, match="new parameter"):
        optimizer._partition_parameters([[parameter(2)], []])


def test_explicit_partition_requires_a_single_group():
    optimizer = make_optimizer(parameter(2), parameter(2))
    optimizer.add_param_group({"params": [parameter(2)], "lr": 0.2})
    optimizer.world_size = 2
    optimizer._clear_cache()

    with pytest.raises(RuntimeError, match="single parameter group"):
        optimizer._partition_parameters([[], []])


def test_explicit_partition_is_applied():
    first = parameter(2)
    second = parameter(3)
    optimizer = make_optimizer(first, second)
    optimizer.world_size = 2
    optimizer._clear_cache()

    partition = optimizer._partition_parameters([[first], [second]])

    assert [group["params"] for group in partition[0]] == [[first]]
    assert [group["params"] for group in partition[1]] == [[second]]
    assert all(group is not optimizer.param_groups[0] for group in partition[0])


def test_parameter_index_maps_are_consistent():
    optimizer = make_optimizer(parameter(2), parameter(3))
    optimizer.world_size = 2
    optimizer._clear_cache()

    by_rank = optimizer._param_to_rank
    by_index = optimizer._param_to_index
    indexed = optimizer._index_to_param

    assert sorted(by_rank.values()) == [0, 1]
    assert sorted(by_index.values()) == [0, 1]
    assert [p.numel() for p in indexed] == [2, 3]
    assert all(by_index[p] == index for index, p in enumerate(indexed))


def test_device_partition_requires_bucket_view():
    optimizer = make_optimizer(parameter(2))

    with pytest.raises(AssertionError, match="only be used if"):
        optimizer._device_to_params_per_rank


def test_device_partition_groups_parameters_per_rank():
    optimizer = make_optimizer(
        parameter(3), parameter(2), parameters_as_bucket_view=True
    )

    assert list(optimizer._device_to_params_per_rank) == ["cpu"]
    assert [
        [p.numel() for p in params] for params in optimizer._device_to_params_per_rank["cpu"]
    ] == [[3, 2]]


# --- bucket construction ---------------------------------------------------


def test_buckets_hold_only_trainable_parameters():
    trainable = parameter(3)
    frozen = parameter(2, value=9.0, requires_grad=False)
    optimizer = make_optimizer(
        trainable, frozen, parameters_as_bucket_view=True
    )

    bucket = optimizer._buckets[0][0]

    assert bucket.tolist() == [1.0, 1.0, 1.0]
    assert trainable.data.tolist() == [1.0, 1.0, 1.0]
    assert frozen.data.tolist() == [9.0, 9.0]
    assert trainable.data.data_ptr() == bucket.data_ptr()


def test_a_frozen_only_shard_gets_a_dummy_bucket():
    frozen = parameter(2, value=5.0, requires_grad=False)
    optimizer = make_optimizer(frozen, parameters_as_bucket_view=True)

    assert optimizer._buckets[0][0].tolist() == [0.0]
    assert frozen.data.tolist() == [5.0, 5.0]


def test_bucket_construction_is_skipped_without_bucket_view():
    optimizer = make_optimizer(parameter(2))

    assert optimizer._buckets == []


def test_bucket_construction_is_skipped_with_overlap():
    optimizer = make_optimizer(
        parameter(2), parameters_as_bucket_view=True, overlap_with_ddp=True
    )

    assert optimizer._buckets == []


def test_ddp_buckets_flatten_the_assigned_parameters():
    optimizer = overlap_optimizer(parameter(2, 1.0), parameter(3, 2.0))
    params = optimizer.param_groups[0]["params"]
    optimizer._overlap_info.params_per_bucket = [params]
    optimizer._overlap_info.params_per_rank = [[]]
    optimizer._clear_cache()

    optimizer._build_ddp_param_buckets()

    assignment = optimizer._bucket_assignments_per_rank[0][0]
    assert assignment.tensor.tolist() == [1.0, 1.0, 2.0, 2.0, 2.0]
    assert [p.data.tolist() for p in params] == [
        [1.0, 1.0],
        [2.0, 2.0, 2.0],
    ]
    assert assignment.tensor.data_ptr() == params[0].data.data_ptr()


def test_ddp_buckets_reject_frozen_parameters():
    frozen = parameter(2, requires_grad=False)
    optimizer = overlap_optimizer(frozen)
    optimizer._overlap_info.params_per_bucket = [[frozen]]
    optimizer._clear_cache()

    with pytest.raises(AssertionError, match="should require a gradient"):
        optimizer._build_ddp_param_buckets()


def test_bucket_subset_assignment_rejects_empty_subsets():
    optimizer = overlap_optimizer(parameter(2))

    with pytest.raises(ValueError, match="Empty bucket assignment"):
        optimizer._assign_bucket_subset_to_rank(0, [], 0, 0, [set()])


def test_bucket_subset_assignment_records_the_owner():
    params = [parameter(2)]
    optimizer = overlap_optimizer(*params)
    optimizer._bucket_assignments_per_rank_cache = [{}, {}]
    optimizer._overlap_info.params_per_rank = [[], []]
    optimizer.global_rank = 1

    optimizer._assign_bucket_subset_to_rank(0, params, 2, 1, [set(), set()])

    assignment = optimizer._bucket_assignments_per_rank_cache[1][0]
    assert assignment.parameters == params
    assert assignment.offset == 2
    assert optimizer._overlap_info.offsets == {0: 0}
    assert optimizer._overlap_info.params_per_rank[1] == params
    assert optimizer._overlap_info.num_bucket_assignments == 1


def test_bucket_subset_assignment_skips_other_rank_offsets():
    params = [parameter(2)]
    optimizer = overlap_optimizer(*params)
    optimizer._bucket_assignments_per_rank_cache = [{}, {}]
    optimizer._overlap_info.params_per_rank = [[], []]
    optimizer.global_rank = 0

    optimizer._assign_bucket_subset_to_rank(0, params, 0, 1, [set(), set()])

    assert optimizer._overlap_info.offsets == {}


def test_bucket_assignments_require_overlap():
    optimizer = make_optimizer(parameter(2))

    with pytest.raises(AssertionError, match="overlap_with_ddp=True"):
        optimizer._bucket_assignments_per_rank


def test_bucket_assignments_require_initialisation():
    optimizer = make_optimizer(parameter(2), overlap_with_ddp=True)

    with pytest.raises(AssertionError):
        optimizer._bucket_assignments_per_rank


def test_bucket_assignments_keep_whole_buckets_together():
    optimizer = overlap_optimizer(parameter(4), parameter(3), parameter(2))
    params = optimizer.param_groups[0]["params"]
    optimizer.world_size = 2
    optimizer.global_rank = 0
    optimizer._overlap_info = zero._OverlapInfo(2)
    optimizer._overlap_info.status = zero._OverlapStatus.INITIALIZED
    optimizer._overlap_info.params_per_bucket = [[params[0]], [params[1], params[2]]]
    optimizer._clear_cache()

    assignments = optimizer._bucket_assignments_per_rank

    assert [len(per_rank) for per_rank in assignments] == [1, 1]
    assert [len(a.parameters) for a in assignments[0].values()] == [1]
    assert [len(a.parameters) for a in assignments[1].values()] == [2]
    assert optimizer._overlap_info.num_bucket_assignments == 2


def test_bucket_assignments_can_shard_a_bucket():
    optimizer = overlap_optimizer(
        parameter(4), parameter(4), parameter(2), parameter(2)
    )
    params = optimizer.param_groups[0]["params"]
    optimizer.world_size = 2
    optimizer.global_rank = 0
    optimizer._overlap_info = zero._OverlapInfo(2)
    optimizer._overlap_info.status = zero._OverlapStatus.INITIALIZED
    optimizer._overlap_info.shard_buckets = True
    optimizer._overlap_info.total_size = 12
    optimizer._overlap_info.params_per_bucket = [
        [params[0], params[1]],
        [params[2], params[3]],
    ]
    optimizer._clear_cache()

    assignments = optimizer._bucket_assignments_per_rank

    assert [sorted(per_rank) for per_rank in assignments] == [[0, 1], [0]]
    assert optimizer._overlap_info.num_bucket_assignments == 3
    assert [p.numel() for p in assignments[1][0].parameters] == [4]
    assert assignments[1][0].offset == 0
    assert [p.numel() for p in assignments[0][0].parameters] == [4]
    assert assignments[0][0].offset == 1
    assert [p.numel() for p in assignments[0][1].parameters] == [2, 2]


def test_bucket_assignments_are_cached():
    optimizer = overlap_optimizer(parameter(2))
    params = optimizer.param_groups[0]["params"]
    optimizer._overlap_info.params_per_bucket = [params]
    optimizer._clear_cache()

    first = optimizer._bucket_assignments_per_rank

    assert optimizer._bucket_assignments_per_rank is first


def test_overlap_initialisation_requires_overlap():
    optimizer = make_optimizer(parameter(2))

    with pytest.raises(AssertionError, match="_init_zero_for_overlap"):
        optimizer._init_zero_for_overlap()


def test_overlap_initialisation_builds_the_local_optimizer():
    params = [parameter(4), parameter(3)]
    optimizer = make_optimizer(*params, overlap_with_ddp=True)
    optimizer.world_size = 1
    optimizer.global_rank = 0
    optimizer._overlap_info = zero._OverlapInfo(1)
    optimizer._overlap_info.status = zero._OverlapStatus.INITIALIZED
    optimizer._overlap_info.params_per_rank = [params]
    optimizer._clear_cache()

    optimizer._init_zero_for_overlap()

    assert optimizer._overlap_info.status is zero._OverlapStatus.INITIALIZED
    assert type(optimizer.optim).__name__ == "_FunctionalSGD"
    assert len(optimizer.optim.param_group["params"]) == 2


def test_add_param_group_is_rejected_with_overlap():
    optimizer = make_optimizer(parameter(2), overlap_with_ddp=True)

    with pytest.raises(RuntimeError, match="single parameter group"):
        optimizer.add_param_group({"params": [parameter(2)], "lr": 0.2})


# --- parameter-group synchronisation --------------------------------------


def test_param_group_sync_copies_every_attribute_but_params():
    source = [{"params": [1], "lr": 0.5, "momentum": 0.9}]
    destination = [{"params": [2], "lr": 0.1}]

    zero.ZeroRedundancyOptimizer._sync_param_groups(source, destination)

    assert destination == [{"params": [2], "lr": 0.5, "momentum": 0.9}]


def test_param_group_sync_requires_matching_lengths():
    with pytest.raises(AssertionError, match="number of source and destination"):
        zero.ZeroRedundancyOptimizer._sync_param_groups([], [{"params": []}])


# --- broadcasts and consolidation -----------------------------------------


def test_broadcast_params_from_rank_rejects_overlap():
    optimizer = make_optimizer(parameter(2), overlap_with_ddp=True)

    with pytest.raises(AssertionError, match="_broadcast_params_from_rank"):
        optimizer._broadcast_params_from_rank(0)


def test_broadcast_params_from_rank_issues_one_broadcast_per_shard(monkeypatch):
    optimizer = make_optimizer(parameter(2), parameter(3))
    optimizer.world_size = 2
    optimizer._clear_cache()
    recorded = []

    class Work:
        def wait(self):
            recorded.append("wait")

    monkeypatch.setattr(zero.dist, "get_global_rank", lambda group, rank: rank)
    monkeypatch.setattr(
        zero.dist,
        "broadcast",
        lambda **kwargs: (
            recorded.append(
                (kwargs["src"], tuple(kwargs["tensor"].shape), kwargs["async_op"])
            ),
            Work(),
        )[1],
    )

    handles = optimizer._broadcast_params_from_rank(0)

    assert len(handles) == 1
    assert recorded == [(0, (3,), True)]


def test_sync_params_broadcasts_every_rank(monkeypatch):
    optimizer = make_optimizer(parameter(2), parameter(3))
    optimizer.world_size = 2
    optimizer._clear_cache()
    recorded = []

    class Work:
        def wait(self):
            recorded.append("wait")

    monkeypatch.setattr(zero.dist, "get_global_rank", lambda group, rank: rank)
    monkeypatch.setattr(
        zero.dist,
        "broadcast",
        lambda **kwargs: (recorded.append(kwargs["src"]), Work())[1],
    )

    optimizer._sync_params()

    assert recorded == [0, 1, "wait", "wait"]


def test_consolidation_collects_the_local_state():
    optimizer = make_optimizer(parameter(2), parameter(3), momentum=0.9)
    for param in optimizer.param_groups[0]["params"]:
        param.grad = tp.ones_like(param)
    optimizer.step()

    optimizer.consolidate_state_dict()
    first = list(optimizer._all_state_dicts)
    optimizer.consolidate_state_dict()

    assert len(first) == 1
    assert sorted(first[0]["state"]) == [0, 1]
    assert len(optimizer._all_state_dicts) == 1


def test_consolidation_gathers_remote_states_on_the_target(monkeypatch):
    optimizer = make_optimizer(parameter(2, 1.0), parameter(2, 2.0), momentum=0.9)
    for param in optimizer.param_groups[0]["params"]:
        param.grad = tp.ones_like(param)
    optimizer.step()
    optimizer.world_size = 2
    optimizer.rank = 0
    optimizer.global_rank = 0
    optimizer._clear_cache()
    remote = {
        "param_groups": [{"params": [0]}],
        "state": {0: {"momentum_buffer": tp.ones(2)}},
    }

    monkeypatch.setattr(zero.dist, "get_global_rank", lambda group, rank: rank)
    monkeypatch.setattr(
        zero,
        "_broadcast_object",
        lambda obj, src_rank, group=None, device=None: remote,
    )

    optimizer.consolidate_state_dict(to=0)

    assert len(optimizer._all_state_dicts) == 2
    assert optimizer._all_state_dicts[1] == remote


def test_consolidation_sends_the_local_state_from_other_ranks(monkeypatch):
    optimizer = make_optimizer(parameter(2), parameter(2), momentum=0.9)
    for param in optimizer.param_groups[0]["params"]:
        param.grad = tp.ones_like(param)
    optimizer.step()
    optimizer.world_size = 2
    optimizer.rank = 1
    optimizer.global_rank = 1
    optimizer._clear_cache()
    calls = []

    monkeypatch.setattr(zero.dist, "get_global_rank", lambda group, rank: rank)
    monkeypatch.setattr(
        zero,
        "_broadcast_object",
        lambda obj, src_rank, group=None, device=None: calls.append(src_rank) or obj,
    )

    optimizer.consolidate_state_dict(to=0)

    assert optimizer._all_state_dicts == []
    assert calls == [1]
