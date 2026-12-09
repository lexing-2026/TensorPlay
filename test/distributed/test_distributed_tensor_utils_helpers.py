"""Distributed tensor shape, placement and redistribution helpers.

Every helper here works on plain shapes and placement objects, so a fake mesh
with a coordinate or local-rank lookup is enough for the layout math.  The
native global-info path is checked against a real one-rank mesh.
"""

import logging
from types import SimpleNamespace

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.distributed.device_mesh import init_device_mesh
from tensorplay.distributed.tensor import _utils as utils
from tensorplay.distributed.tensor._dtensor_spec import DTensorSpec
from tensorplay.distributed.tensor.placement_types import (
    Partial,
    Placement,
    Replicate,
    Shard,
    _StridedShard,
)


class FakeMesh:
    """Minimal mesh exposing a coordinate, a shape and per-dim sizes."""

    def __init__(self, shape, coordinate=None, local_rank=None, sizes=None):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.device_type = "cpu"
        self._coordinate = coordinate
        self._local_rank = local_rank
        self._sizes = sizes or self.shape

    def get_coordinate(self):
        return self._coordinate

    def get_local_rank(self, mesh_dim):
        if self._local_rank is None:
            raise AssertionError("no local rank configured")
        return self._local_rank[mesh_dim]

    def size(self, mesh_dim):
        return self._sizes[mesh_dim]


# --- shape normalisation ---------------------------------------------------


def test_integer_shapes_become_one_element_tuples():
    assert utils.normalize_to_torch_size(3) == (3,)


def test_a_single_nested_sequence_is_unwrapped():
    assert utils.normalize_to_torch_size([(2, 3)]) == (2, 3)


def test_a_tensor_shape_is_read_from_the_tensor():
    assert utils.normalize_to_torch_size(tp.ones(2, 4)) == (2, 4)


def test_sequences_are_converted_to_plain_ints():
    assert utils.normalize_to_torch_size([2, 3]) == (2, 3)


def test_tensor_size_normalisation_is_the_same_function():
    assert utils.normalize_to_tensor_size is utils.normalize_to_torch_size


# --- partial placement validation -----------------------------------------


def test_sum_and_average_partials_are_compatible():
    assert utils.assert_no_mixed_partial_types([Partial("sum"), Partial("avg")]) is None


def test_a_single_partial_reduction_is_fine():
    assert utils.assert_no_mixed_partial_types([Partial("max")]) is None


def test_non_partial_placements_are_ignored():
    assert utils.assert_no_mixed_partial_types([Replicate(), Shard(0)]) is None


def test_mixed_partial_reductions_are_rejected():
    with pytest.raises(ValueError, match="mixed partial reductions"):
        utils.assert_no_mixed_partial_types([Partial("sum"), Partial("max")])


# --- strided shard indices -------------------------------------------------


def test_strided_indices_split_the_first_chunk():
    assert utils._strided_shard_indices(8, chunks=2, rank=0, split_factor=2) == [
        0,
        1,
        4,
        5,
    ]
    assert utils._strided_shard_indices(8, chunks=2, rank=1, split_factor=2) == [
        2,
        3,
        6,
        7,
    ]


def test_strided_indices_handle_a_remainder():
    assert utils._strided_shard_indices(5, chunks=2, rank=1, split_factor=3) == [1, 3]


def test_strided_indices_stay_within_the_size():
    assert utils._strided_shard_indices(2, chunks=4, rank=3, split_factor=4) == []


# --- local shape and offset ------------------------------------------------


def test_a_shard_splits_the_dimension_and_reports_the_offset():
    mesh = FakeMesh((2,), coordinate=(1,))

    assert utils.compute_local_shape_and_global_offset(8, mesh, [Shard(0)]) == (
        (4,),
        (4,),
    )


def test_replication_keeps_the_global_shape():
    mesh = FakeMesh((2,), coordinate=(1,))

    assert utils.compute_local_shape_and_global_offset(
        (8, 4), mesh, [Replicate(), Replicate()][:1]
    ) == ((8, 4), (0, 0))


def test_an_uneven_split_keeps_the_remainder_in_the_last_shard():
    mesh = FakeMesh((2,), coordinate=(1,))

    assert utils.compute_local_shape_and_global_offset(7, mesh, [Shard(0)]) == (
        (3,),
        (4,),
    )


def test_a_shard_smaller_than_the_mesh_can_be_empty():
    mesh = FakeMesh((4,), coordinate=(3,))

    assert utils.compute_local_shape_and_global_offset(2, mesh, [Shard(0)]) == (
        (0,),
        (2,),
    )


def test_offsets_can_be_skipped():
    mesh = FakeMesh((2,), coordinate=(1,))

    assert utils.compute_local_shape_and_global_offset(
        8, mesh, [Shard(0)], skip_offset=True
    ) == ((4,), ())


def test_a_missing_coordinate_yields_an_empty_local_tensor():
    mesh = FakeMesh((2,), coordinate=None)

    assert utils.compute_local_shape_and_global_offset((8, 4), mesh, [Shard(0)]) == (
        (0,),
        (),
    )


def test_meshes_without_a_coordinate_use_the_local_rank():
    class LocalRankMesh:
        shape = (2, 2)

        def get_local_rank(self, mesh_dim):
            return 1

        def size(self, mesh_dim):
            return 2

    assert utils.compute_local_shape_and_global_offset(
        (8, 4), LocalRankMesh(), [Shard(0), Replicate()]
    ) == ((4, 4), (4, 0))


def test_sharding_the_same_dimension_twice_composes_offsets():
    mesh = FakeMesh((2, 2), coordinate=(1, 1))

    assert utils.compute_local_shape_and_global_offset(
        (8, 4), mesh, [Shard(0), Shard(0)]
    ) == ((2, 4), (6, 0))


def test_a_shard_dimension_outside_the_tensor_is_rejected():
    mesh = FakeMesh((2,), coordinate=(1,))

    with pytest.raises(AssertionError, match="outside tensor rank"):
        utils.compute_local_shape_and_global_offset((8,), mesh, [Shard(1)])


def test_a_negative_shard_dimension_is_rejected():
    mesh = FakeMesh((2,), coordinate=(0,))

    with pytest.raises(AssertionError, match="outside tensor rank"):
        utils.compute_local_shape_and_global_offset((8,), mesh, [Shard(-1)])


def test_strided_shards_produce_split_offsets():
    mesh = FakeMesh((2,), coordinate=(1,))

    assert utils.compute_local_shape_and_global_offset(
        (8,), mesh, [_StridedShard(0, split_factor=2)]
    ) == ((4,), (2,))


# --- local tensor info -----------------------------------------------------


def test_local_tensor_info_halves_the_sharded_stride():
    tensor = tp.empty(8, 4)
    mesh = FakeMesh((2,), sizes=(2,))

    assert utils.compute_local_tensor_info(tensor, mesh, [Shard(0)]) == (
        [4, 4],
        [4, 1],
    )


def test_local_tensor_info_adjusts_outer_dimension_strides():
    tensor = tp.empty(4, 8, 2)
    mesh = FakeMesh((2,), sizes=(2,))

    assert utils.compute_local_tensor_info(tensor, mesh, [Shard(1)]) == (
        [4, 4, 2],
        [8, 2, 1],
    )


def test_local_tensor_info_rejects_a_negative_dimension():
    mesh = FakeMesh((2,), sizes=(2,))

    with pytest.raises(AssertionError, match="must be normalized"):
        utils.compute_local_tensor_info(tp.empty(8, 4), mesh, [Shard(-1)])


def test_local_tensor_info_rejects_an_out_of_range_dimension():
    mesh = FakeMesh((2,), sizes=(2,))

    with pytest.raises(AssertionError, match="outside tensor rank"):
        utils.compute_local_tensor_info(tp.empty(8,), mesh, [Shard(1)])


def test_local_tensor_info_rejects_an_indivisible_dimension():
    mesh = FakeMesh((2,), sizes=(2,))

    with pytest.raises(AssertionError, match="not divisible by mesh size"):
        utils.compute_local_tensor_info(tp.empty(9, 4), mesh, [Shard(0)])


def test_local_tensor_info_rejects_an_unknown_placement():
    mesh = FakeMesh((2,), sizes=(2,))

    with pytest.raises(RuntimeError, match="not supported"):
        utils.compute_local_tensor_info(tp.empty(8, 4), mesh, [SimpleNamespace(dim=0)])


# --- global shape ----------------------------------------------------------


def test_replicated_global_shape_is_unchanged():
    mesh = FakeMesh((1,), sizes=(1,))

    assert utils.compute_global_tensor_shape((8, 4), mesh, [Replicate()]) == (8, 4)


def test_a_single_rank_shard_is_unchanged():
    mesh = FakeMesh((1,), sizes=(1,))

    assert utils.compute_global_tensor_shape((8, 4), mesh, [Shard(0)]) == (8, 4)


def test_global_shape_requires_exactly_one_placement():
    with pytest.raises(NotImplementedError, match="one placement"):
        utils.compute_global_tensor_shape(
            (8,), SimpleNamespace(ndim=1), [Shard(0), Replicate()]
        )


def test_global_shape_placement_count_must_match_the_mesh():
    mesh = FakeMesh((2, 2))

    with pytest.raises(RuntimeError, match="one placement is required"):
        utils.compute_global_tensor_shape(
            (8,), SimpleNamespace(ndim=2, size=lambda dim: 1), [Shard(0)]
        )


def test_global_shape_rejects_non_shard_placements():
    mesh = FakeMesh((1,), sizes=(1,))

    with pytest.raises(NotImplementedError, match="not supported"):
        utils.compute_global_tensor_shape((8,), mesh, [Partial("sum")])


# --- local strides ---------------------------------------------------------


def test_row_major_local_stride_is_preserved():
    assert utils.compute_local_stride((4, 1), (2, 4)) == (4, 1)


def test_column_major_global_stride_produces_a_matching_local_stride():
    assert utils.compute_local_stride((1, 4), (2, 4)) == (1, 2)


def test_local_stride_follows_the_global_dimension_order():
    assert utils.compute_local_stride((6, 3, 1), (2, 3, 2)) == (6, 2, 1)


# --- metadata checks -------------------------------------------------------


def test_matching_metadata_passes():
    assert utils.check_tensor_meta(tp.ones(2, 4), shape=(2, 4), dtype=tp.float32) is None


def test_a_shape_mismatch_is_reported():
    with pytest.raises(ValueError, match="does not match"):
        utils.check_tensor_meta(tp.ones(2, 4), shape=(4, 2))


def test_a_dtype_mismatch_is_reported():
    with pytest.raises(ValueError, match="dtype does not match"):
        utils.check_tensor_meta(tp.ones(2, 4), dtype=tp.int64)


def test_a_stride_rank_mismatch_is_reported():
    value = SimpleNamespace(
        shape=(2, 4), dtype=tp.float32, dim=lambda: 3, stride=lambda: (4, 1)
    )

    with pytest.raises(ValueError, match="stride rank"):
        utils.check_tensor_meta(value)


def test_stride_checks_can_be_disabled():
    value = SimpleNamespace(
        shape=(2, 4), dtype=tp.float32, dim=lambda: 3, stride=lambda: (4, 1)
    )

    assert utils.check_tensor_meta(value, check_shape_stride=False) is None


# --- mesh discovery --------------------------------------------------------


def test_mesh_discovery_reports_missing_meshes():
    with pytest.raises(ValueError, match="cannot find device mesh"):
        utils.try_find_mesh_from_args("op", [1, {"a": [2]}])


def test_mesh_discovery_reads_a_nested_spec(single_rank_group):
    mesh = init_device_mesh("cpu", (1,))
    spec = DTensorSpec(mesh, (Replicate(),))

    assert (
        utils.try_find_mesh_from_args("op", [1, {"a": [(spec,)]}]) is mesh
    )


# --- redistribution context ------------------------------------------------


def test_an_unknown_redistribution_mode_is_rejected():
    with pytest.raises(RuntimeError, match="invalid redistribution context mode"):
        utils.ExplicitRedistributionContext(mode="silent")


def test_redistribution_is_unobserved_without_a_context():
    assert (
        utils.ExplicitRedistributionContext.observe_redistribution("a", "b", "msg")
        is None
    )


def test_strict_contexts_reject_any_redistribution():
    context = utils.ExplicitRedistributionContext(strict=True)

    with context:
        with pytest.raises(RuntimeError, match="redistribution happened"):
            utils.ExplicitRedistributionContext.observe_redistribution(
                "a", "b", "redistribution happened"
            )


def test_strict_warning_mode_logs_instead_of_raising(caplog):
    context = utils.ExplicitRedistributionContext(strict=True, mode="warn")

    with caplog.at_level(logging.WARNING):
        with context:
            utils.ExplicitRedistributionContext.observe_redistribution(
                "a", "b", "warned"
            )

    assert "warned" in caplog.text


def test_disabled_contexts_allow_redistribution():
    context = utils.ExplicitRedistributionContext(enable=False, strict=True)

    with context:
        assert (
            utils.ExplicitRedistributionContext.observe_redistribution("a", "b", "x")
            is None
        )


def test_non_strict_contexts_consult_the_redistribution_cost(monkeypatch):
    from tensorplay.distributed.tensor import _collective_utils

    costs = iter([0.0, 1.0])
    monkeypatch.setattr(
        _collective_utils, "redistribute_cost", lambda src, dst: next(costs)
    )
    context = utils.ExplicitRedistributionContext(strict=False)

    with context:
        assert (
            utils.ExplicitRedistributionContext.observe_redistribution("a", "b", "x")
            is None
        )
        with pytest.raises(RuntimeError, match="too expensive"):
            utils.ExplicitRedistributionContext.observe_redistribution(
                "a", "b", "too expensive"
            )


def test_nested_contexts_restore_the_previous_one():
    outer = utils.ExplicitRedistributionContext(strict=True)
    inner = utils.ExplicitRedistributionContext(enable=False)

    with outer:
        with inner:
            utils.ExplicitRedistributionContext.observe_redistribution("a", "b", "x")
        with pytest.raises(RuntimeError):
            utils.ExplicitRedistributionContext.observe_redistribution("a", "b", "x")

    assert getattr(utils.ExplicitRedistributionContext._local, "_active", None) is None


# --- native global info ----------------------------------------------------


def test_global_info_of_a_replicated_tensor(single_rank_group):
    mesh = init_device_mesh("cpu", (1,))
    tensor = tp.ones(4, 3)

    shape, stride = utils.compute_global_tensor_info(tensor, mesh, [Replicate()])

    assert shape == (4, 3)
    assert stride == (3, 1)


def test_global_info_of_a_single_rank_shard(single_rank_group):
    mesh = init_device_mesh("cpu", (1,))
    tensor = tp.ones(4, 3)

    assert utils.compute_global_tensor_info(tensor, mesh, [Shard(0)]) == (
        (4, 3),
        (3, 1),
    )


# --- global tensor information --------------------------------------------

class _SizeIndexMesh:
    def size(self, dim):
        return dim


class _ShiftedSizeMesh:
    def size(self, dim):
        return dim + 2


class _FakePlacement(Placement):
    pass


def test_global_tensor_info_rejects_unsupported_placements():
    # The native information path reports an unsupported placement type as a
    # type error rather than a runtime error.
    with pytest.raises(TypeError, match="unsupported placement type"):
        utils.compute_global_tensor_info(
            tp.tensor([1]), _SizeIndexMesh(), [_FakePlacement()]
        )


def test_global_tensor_info_keeps_non_shard_layouts():
    value = tp.tensor([[1], [2]])

    size, stride = utils.compute_global_tensor_info(
        value, _SizeIndexMesh(), [Replicate(), Partial()]
    )

    assert size == tuple(value.shape)
    assert stride == tuple(value.stride())


def test_global_tensor_info_scales_every_sharded_dimension():
    value = tp.tensor([[[1], [2], [3]], [[4], [5], [6]]])

    size, stride = utils.compute_global_tensor_info(
        value, _ShiftedSizeMesh(), [Shard(0), Shard(1), Shard(2)]
    )

    assert size == tuple((dim + 2) * length for dim, length in enumerate(value.shape))
    assert stride[0] == value.stride()[0] * 3 * 4
    assert stride[1] == value.stride()[1]
    assert stride[2] == value.stride()[2] * 3


def test_global_tensor_shape_requires_one_placement():
    with pytest.raises(NotImplementedError, match="only supports one placement"):
        utils.compute_global_tensor_shape(
            (2, 2), FakeMesh((2, 2)), [Shard(0), Shard(1)]
        )


def test_global_tensor_shape_requires_a_placement_per_mesh_dim():
    with pytest.raises(RuntimeError, match="one placement is required for each mesh dimension"):
        utils.compute_global_tensor_shape((2, 2), FakeMesh((2, 2)), [Shard(0)])
