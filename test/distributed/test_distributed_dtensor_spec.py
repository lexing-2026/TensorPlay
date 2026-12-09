"""Layout metadata records for distributed tensors."""

import pytest

import tensorplay as tp
from tensorplay.distributed.tensor._dtensor_spec import (
    DTensorSpec,
    ShardOrderEntry,
    TensorMeta,
    _StridedShardNotDecodableError,
)
from tensorplay.distributed.tensor.placement_types import (
    Partial,
    Replicate,
    Shard,
    _StridedShard,
)


class Mesh:
    def __init__(self, sizes):
        self.sizes = tuple(sizes)

    def ndim(self):
        return len(self.sizes)

    def size(self, dimension):
        return self.sizes[dimension]

    def __eq__(self, other):
        return isinstance(other, Mesh) and self.sizes == other.sizes

    def __hash__(self):
        return hash((Mesh, self.sizes))

    def __repr__(self):
        return f"Mesh{self.sizes}"


def meta(shape=(4, 8), stride=(8, 1), dtype=tp.float32):
    return TensorMeta(shape, stride, dtype)


# --- tensor metadata -------------------------------------------------------

def test_tensor_meta_coerces_sequences_to_tuples():
    record = TensorMeta([4, 8], [8, 1], tp.float32)

    assert record.shape == (4, 8)
    assert record.stride == (8, 1)
    assert isinstance(record, tuple)


def test_a_shard_order_entry_keeps_both_fields():
    entry = ShardOrderEntry(1, (0, 2))

    assert entry.tensor_dim == 1
    assert entry.mesh_dims == (0, 2)
    assert tuple(entry) == (1, (0, 2))


# --- construction ----------------------------------------------------------

def test_placements_are_normalised_to_a_tuple():
    spec = DTensorSpec(Mesh([2, 4]), [Replicate(), Shard(1)])

    assert spec.placements == (Replicate(), Shard(1))


def test_a_default_shard_order_lists_tensor_dimensions_in_order():
    spec = DTensorSpec(Mesh([2, 4]), (Shard(1), Shard(0), Shard(1)))

    assert spec.shard_order == (
        ShardOrderEntry(0, (1,)),
        ShardOrderEntry(1, (0, 2)),
    )


def test_a_fully_replicated_spec_has_no_shard_order():
    assert DTensorSpec(Mesh([2]), (Replicate(),)).shard_order == ()


def test_a_negative_shard_dimension_is_rejected():
    with pytest.raises(AssertionError, match="must be normalized"):
        DTensorSpec(Mesh([2]), (Shard(-1),))


def test_a_strided_shard_switches_off_the_default_order():
    spec = DTensorSpec(Mesh([2]), (_StridedShard(0, 1),))

    assert spec.use_strided_shard_as_shard_order is True
    assert spec.shard_order is None


def test_a_strided_shard_cannot_carry_an_explicit_order():
    with pytest.raises(ValueError, match="does not allow shard_order"):
        DTensorSpec(
            Mesh([2]),
            (_StridedShard(0, 1),),
            shard_order=(ShardOrderEntry(0, (0,)),),
        )


def test_an_explicit_order_is_accepted_without_strided_shards():
    spec = DTensorSpec(
        Mesh([2]),
        (Shard(0),),
        shard_order=(ShardOrderEntry(0, (0,)),),
        use_strided_shard_as_shard_order=False,
    )

    assert spec.shard_order == (ShardOrderEntry(0, (0,)),)


# --- normalisation ---------------------------------------------------------

def test_normalisation_turns_strided_shards_into_plain_shards():
    placements, order = DTensorSpec._normalize_placements_into_shard_order(
        (_StridedShard(0, 1), Replicate()), Mesh([2, 4])
    )

    assert placements == (Shard(0), Replicate())
    assert order == (ShardOrderEntry(0, (0,)),)


def test_an_undecodable_strided_shard_is_reported():
    with pytest.raises(_StridedShardNotDecodableError, match="cannot be decoded"):
        DTensorSpec._normalize_placements_into_shard_order(
            (_StridedShard(1, 2), Shard(0)), Mesh([2, 4])
        )


def test_normalisation_can_skip_the_strided_encoding():
    placements, order = DTensorSpec._normalize_placements_into_shard_order(
        (Shard(0),), Mesh([2]), use_strided_shard_as_shard_order=False
    )

    assert placements == (Shard(0),)
    assert order == (ShardOrderEntry(0, (0,)),)


# --- shard order conversion ------------------------------------------------

def test_an_ascending_mesh_order_keeps_plain_shards():
    result = DTensorSpec._convert_shard_order_to_StridedShard(
        (ShardOrderEntry(0, (0, 1)),), (Shard(0), Shard(0)), Mesh([2, 4])
    )

    assert result == (Shard(0), Shard(0))


def test_a_descending_mesh_order_produces_a_split_factor():
    result = DTensorSpec._convert_shard_order_to_StridedShard(
        (ShardOrderEntry(0, (1, 0)),), (Shard(0), Shard(0)), Mesh([2, 4])
    )

    assert isinstance(result[0], _StridedShard)
    assert result[0].split_factor == 4
    assert result[1] == Shard(0)


def test_conversion_rejects_placements_that_are_not_plain_shards():
    with pytest.raises(ValueError, match="Only Shard placement"):
        DTensorSpec._convert_shard_order_to_StridedShard(
            (ShardOrderEntry(0, (0,)),), (Replicate(),), Mesh([2])
        )


def test_without_strided_shards_the_default_order_is_computed():
    order = DTensorSpec._maybe_convert_StridedShard_to_shard_order(
        (Replicate(), Shard(1)), Mesh([2, 4])
    )

    assert order == (ShardOrderEntry(1, (1,)),)


def test_a_single_strided_shard_decodes_to_its_mesh_position():
    order = DTensorSpec._maybe_convert_StridedShard_to_shard_order(
        (_StridedShard(0, 1), Shard(0)), Mesh([2, 4])
    )

    assert order == (ShardOrderEntry(0, (0, 1)),)


def test_a_replicated_neighbour_does_not_change_the_decoding():
    order = DTensorSpec._maybe_convert_StridedShard_to_shard_order(
        (_StridedShard(0, 1), Replicate()), Mesh([2, 4])
    )

    assert order == (ShardOrderEntry(0, (0,)),)


# --- shard order validation ------------------------------------------------

def test_an_empty_mesh_dimension_is_rejected():
    with pytest.raises(AssertionError, match="empty mesh dimension"):
        DTensorSpec(Mesh([2]), (Shard(0),), shard_order=(ShardOrderEntry(0, ()),))


def test_an_out_of_range_mesh_dimension_is_rejected():
    with pytest.raises(AssertionError, match="invalid mesh dimension"):
        DTensorSpec(Mesh([2]), (Shard(0),), shard_order=(ShardOrderEntry(0, (1,)),))


def test_a_placement_that_disagrees_with_the_order_is_rejected():
    with pytest.raises(AssertionError, match="does not match shard_order"):
        DTensorSpec(Mesh([2]), (Shard(0),), shard_order=(ShardOrderEntry(1, (0,)),))


def test_tensor_dimensions_must_be_sorted_in_the_order():
    with pytest.raises(AssertionError, match="must be sorted"):
        DTensorSpec(
            Mesh([2, 4]),
            (Shard(0), Shard(1)),
            shard_order=(ShardOrderEntry(1, (1,)), ShardOrderEntry(0, (0,))),
        )


def test_every_shard_placement_must_appear_in_the_order():
    with pytest.raises(AssertionError):
        DTensorSpec(
            Mesh([2, 4]),
            (Shard(0), Shard(0)),
            shard_order=(ShardOrderEntry(0, (0,)),),
        )


# --- tensor metadata validation --------------------------------------------

def test_an_unrelated_tensor_meta_type_is_rejected():
    spec = DTensorSpec(Mesh([2]), (Replicate(),))

    with pytest.raises(AssertionError):
        spec.tensor_meta = 5


# --- hashing ---------------------------------------------------------------

def test_equal_specs_share_a_hash():
    mesh = Mesh([2, 4])

    assert hash(DTensorSpec(mesh, (Shard(0),), meta())) == hash(
        DTensorSpec(mesh, (Shard(0),), meta())
    )


def test_the_hash_is_invalidated_by_a_tensor_meta_change():
    spec = DTensorSpec(Mesh([2, 4]), (Shard(0),), meta())
    before = hash(spec)

    spec.tensor_meta = meta((1, 1), (1, 1), tp.int64)

    assert hash(spec) != before


def test_the_stable_hash_prefers_the_mesh_digest():
    first = DTensorSpec(Mesh([2, 4]), (Shard(0),), meta())
    second = DTensorSpec(Mesh([2, 4]), (Shard(0),), meta())

    assert first._stable_hash() == second._stable_hash()
    assert len(first._stable_hash()) == 32


def test_the_stable_hash_falls_back_to_the_mesh_repr():
    class Plain:
        def __repr__(self):
            return "plain"

    spec = DTensorSpec(Plain(), (Replicate(),))

    assert isinstance(spec._stable_hash(), str)


def test_the_hash_key_depends_on_the_tensor_metadata():
    with_meta = DTensorSpec(Mesh([2, 4]), (Shard(0),), meta())
    without_meta = DTensorSpec(Mesh([2, 4]), (Shard(0),))

    assert with_meta._hash_key() != without_meta._hash_key()


# --- equality --------------------------------------------------------------

def test_a_non_spec_object_is_never_equal():
    assert DTensorSpec(Mesh([2]), (Shard(0),)) != 5


def test_meshes_placements_and_orders_must_match():
    spec = DTensorSpec(Mesh([2, 4]), (Shard(0),))

    assert spec != DTensorSpec(Mesh([4, 2]), (Shard(0),))
    assert spec != DTensorSpec(Mesh([2, 4]), (Replicate(),))


def test_missing_metadata_on_one_side_breaks_equality():
    assert DTensorSpec(Mesh([2]), (Shard(0),), meta((4,), (1,))) != DTensorSpec(
        Mesh([2]), (Shard(0),)
    )
    assert DTensorSpec(Mesh([2]), (Shard(0),)) == DTensorSpec(
        Mesh([2]), (Shard(0),)
    )


def test_the_default_comparison_checks_shape_stride_and_dtype():
    spec = DTensorSpec(Mesh([2, 4]), (Shard(0),), meta())

    assert spec != DTensorSpec(Mesh([2, 4]), (Shard(0),), meta((9, 8), (8, 1)))
    assert spec != DTensorSpec(Mesh([2, 4]), (Shard(0),), meta((4, 8), (8, 1), tp.int64))


def test_skipping_shapes_still_compares_the_dtype():
    spec = DTensorSpec(Mesh([2, 4]), (Shard(0),), meta())
    other = DTensorSpec(Mesh([2, 4]), (Shard(0),), meta((9, 9), (9, 1), tp.int64))

    assert spec._check_equals(other, skip_shapes=True) is False


def test_skipping_shapes_accepts_a_different_layout():
    spec = DTensorSpec(Mesh([2, 4]), (Shard(0),), meta())
    other = DTensorSpec(Mesh([2, 4]), (Shard(0),), meta((9, 9), (9, 1)))

    assert spec._check_equals(other, skip_shapes=True) is True


# --- rendering -------------------------------------------------------------

def test_a_spec_with_metadata_renders_its_shape_and_placements():
    assert str(DTensorSpec(Mesh([2, 4]), (Replicate(), Shard(0)), meta())) == (
        "Spec(float32(4, 8)(RS(0)))"
    )


def test_a_spec_without_metadata_reports_an_unknown_shape():
    assert str(DTensorSpec(Mesh([2]), (Replicate(),))) == "Spec(unknown shape(R))"


def test_repeated_mesh_dimensions_are_numbered():
    text = DTensorSpec.format_shard_order_str(
        (Shard(0), Shard(0)), (ShardOrderEntry(0, (0, 1)),)
    )

    assert text == "S(0)[0]S(0)[1]"


def test_without_an_order_placements_render_plainly():
    assert DTensorSpec.format_shard_order_str((Shard(0), Replicate()), None) == "S(0)R"


def test_a_placement_missing_from_the_order_is_an_error():
    with pytest.raises(AssertionError):
        DTensorSpec.format_shard_order_str((Shard(0),), (ShardOrderEntry(0, (1,)),))


# --- geometry --------------------------------------------------------------

def test_the_default_device_order_requires_ascending_mesh_dims():
    assert DTensorSpec.is_default_device_order(None) is False
    assert DTensorSpec.is_default_device_order((ShardOrderEntry(0, (0, 1)),)) is True
    assert DTensorSpec.is_default_device_order((ShardOrderEntry(0, (1, 0)),)) is False


def test_shape_stride_and_ndim_come_from_the_metadata():
    spec = DTensorSpec(Mesh([2, 4]), (Shard(0),), meta())

    assert spec.shape == (4, 8)
    assert spec.stride == (8, 1)
    assert spec.ndim == 2


def test_geometry_properties_require_metadata():
    spec = DTensorSpec(Mesh([2]), (Replicate(),))

    with pytest.raises(ValueError, match="tensor_meta is not set"):
        spec.shape
    with pytest.raises(ValueError, match="tensor_meta is not set"):
        spec.stride
    with pytest.raises(ValueError, match="tensor_meta is not set"):
        spec.ndim


def test_the_number_of_shards_multiplies_the_mesh_sizes():
    spec = DTensorSpec(Mesh([2, 4]), (Shard(0), Shard(0)))

    assert spec.num_shards == 8


def test_the_device_mesh_is_the_configured_mesh():
    mesh = Mesh([2])

    assert DTensorSpec(mesh, (Replicate(),)).device_mesh is mesh


def test_the_dimension_map_inverts_the_placements():
    spec = DTensorSpec(Mesh([2, 4]), (Shard(1), Shard(0)), meta())

    assert spec.dim_map == [1, 0]


def test_two_mesh_dimensions_cannot_shard_one_tensor_dimension():
    spec = DTensorSpec(Mesh([2, 4]), (Shard(0), Shard(0)), meta())

    with pytest.raises(ValueError, match="sharded on multiple mesh dimensions"):
        spec.dim_map


def test_the_shard_counts_per_tensor_dimension_accumulate():
    spec = DTensorSpec(Mesh([2, 4]), (Shard(0), Shard(0)), meta())

    assert spec.num_shards_map == [8, 1]


def test_partial_placements_report_their_mesh_dimensions():
    assert DTensorSpec(Mesh([2, 4]), (Partial(), Replicate())).sums == [0]


# --- construction from a dimension map ------------------------------------

def test_a_dimension_map_builds_the_matching_placements():
    spec = DTensorSpec.from_dim_map(Mesh([2, 4]), [1, -1], [0])

    assert spec.placements == (Partial(), Shard(0))


def test_a_dimension_map_carries_the_tensor_metadata():
    spec = DTensorSpec.from_dim_map(Mesh([2, 4]), [-1, -1], [], meta())

    assert spec.tensor_meta is meta() or spec.tensor_meta == meta()


def test_a_mesh_dimension_cannot_shard_two_tensor_dimensions():
    with pytest.raises(RuntimeError, match="cannot shard two tensor dimensions"):
        DTensorSpec.from_dim_map(Mesh([2, 4]), [0, 0], [])


def test_a_mesh_dimension_cannot_be_sharded_and_partial():
    with pytest.raises(RuntimeError, match="both sharded and partial"):
        DTensorSpec.from_dim_map(Mesh([2, 4]), [1], [1])


def test_a_dimension_map_accepts_a_plain_ndim_attribute():
    class AttributeMesh:
        ndim = 2

        def size(self, dimension):
            return 2

    spec = DTensorSpec.from_dim_map(AttributeMesh(), [0, 1], [])

    assert spec.placements == (Shard(0), Shard(1))


# --- predicates and copies -------------------------------------------------

def test_replication_and_sharding_are_reported_separately():
    replicated = DTensorSpec(Mesh([2]), (Replicate(),))
    sharded = DTensorSpec(Mesh([2]), (_StridedShard(0, 1),))

    assert replicated.is_replicated() is True
    assert replicated.is_sharded() is False
    assert sharded.is_replicated() is False
    assert sharded.is_sharded() is True


def test_a_shallow_copy_replaces_only_the_metadata():
    spec = DTensorSpec(Mesh([2, 4]), (Replicate(), Shard(0)), meta())
    replaced = meta((1, 1), (1, 1), tp.int64)

    copied = spec.shallow_copy_with_tensor_meta(replaced)

    assert copied is not spec
    assert copied.tensor_meta is replaced
    assert copied.placements == spec.placements
    assert copied.shard_order == spec.shard_order
    assert copied.use_strided_shard_as_shard_order is False


def test_a_shallow_copy_needs_metadata():
    spec = DTensorSpec(Mesh([2]), (Replicate(),))

    with pytest.raises(AssertionError, match="no tensor_meta"):
        spec.shallow_copy_with_tensor_meta(None)
