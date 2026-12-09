"""Distributed tensor API helpers on a one-rank mesh.

The checks focus on the configuration-independent helpers: mesh and tensor
dimension resolution, placement normalisation, size strides, scalar
extraction, participation flags and the creation factory.
"""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.device_mesh import init_device_mesh
from tensorplay.distributed.tensor import (
    DTensor,
    Partial,
    Replicate,
    Shard,
    _api,
    empty,
    full,
    linspace,
    logspace,
    ones,
    zeros,
)


@pytest.fixture(autouse=True)
def _process_group(single_rank_group):
    """Every mesh needs an initialised group, even for a single rank."""

    return single_rank_group


def cpu_mesh(shape=(1,), names=None):
    return init_device_mesh("cpu", shape, mesh_dim_names=names)


class FakeMesh:
    ndim = 2
    mesh_dim_names = ("dp", "tp")

    def __init__(self, size=1):
        self._size = size

    def size(self, dim):
        return self._size

    def get_group(self, dim):
        return ("group", dim)

    def get_coordinate(self):
        return (0, 0)


# --- mesh and tensor dimensions -------------------------------------------


def test_mesh_ndim_reads_int_and_callable_attributes():
    assert _api._mesh_ndim(SimpleNamespace(ndim=2)) == 2
    assert _api._mesh_ndim(SimpleNamespace(ndim=lambda: 3)) == 3


def test_mesh_dim_is_resolved_from_names_and_positions():
    mesh = FakeMesh()

    assert _api._mesh_dim(mesh, 0) == 0
    assert _api._mesh_dim(mesh, "tp") == 1
    assert _api._mesh_dim(mesh, -1) == 1


def test_mesh_dim_rejects_unknown_names():
    with pytest.raises(KeyError):
        _api._mesh_dim(FakeMesh(), "missing")


def test_mesh_dim_rejects_out_of_range_positions():
    with pytest.raises(ValueError, match="outside the mesh"):
        _api._mesh_dim(FakeMesh(), 2)


def test_current_mesh_reads_the_enclosing_context():
    mesh = cpu_mesh((1,), names=("tp",))

    with mesh:
        assert _api._current_mesh() is mesh
        assert _api._normalize_mesh(None) is mesh


def test_current_mesh_requires_a_context():
    with pytest.raises(RuntimeError, match="a DeviceMesh is required"):
        _api._current_mesh()


def test_contiguous_strides_read_from_the_last_dimension():
    assert _api._contiguous_strides((2, 3, 4)) == (12, 4, 1)
    assert _api._contiguous_strides((3,)) == (1,)
    assert _api._contiguous_strides(()) == ()


def test_normalize_size_args_accepts_positional_and_wrapped_sizes():
    assert _api._normalize_size_args([3]) == (3,)
    assert _api._normalize_size_args([(2, 3)]) == (2, 3)
    assert _api._normalize_size_args([2, 3]) == (2, 3)


# --- placement normalisation ----------------------------------------------


def test_normalize_placements_defaults_to_replication():
    mesh = cpu_mesh((1, 1), names=("dp", "tp"))

    assert _api._normalize_placements(None, mesh) == (Replicate(), Replicate())


def test_normalize_placements_keeps_explicit_placements():
    mesh = cpu_mesh((1, 1), names=("dp", "tp"))

    assert _api._normalize_placements((Shard(1), Shard(0)), mesh, 2) == (
        Shard(1),
        Shard(0),
    )


def test_normalize_placements_resolves_negative_shard_dimensions():
    mesh = cpu_mesh((1, 1), names=("dp", "tp"))

    assert _api._normalize_placements((Shard(-1), Shard(0)), mesh, 2) == (
        Shard(1),
        Shard(0),
    )


def test_normalize_placements_requires_one_placement_per_mesh_dim():
    mesh = cpu_mesh((1, 1), names=("dp", "tp"))

    with pytest.raises(ValueError, match="same length as device_mesh.ndim"):
        _api._normalize_placements((Shard(0),), mesh)


def test_normalize_placements_rejects_invalid_placement_types():
    mesh = cpu_mesh((1, 1), names=("dp", "tp"))

    with pytest.raises(TypeError, match="invalid placement"):
        _api._normalize_placements((Shard(0), "x"), mesh)


def test_normalize_placements_rejects_out_of_range_shard_dimensions():
    mesh = cpu_mesh((1,), names=("tp",))

    with pytest.raises(ValueError, match="outside tensor rank"):
        _api._normalize_placements((Shard(1),), mesh, 1)


def test_normalize_placements_rejects_mixed_partial_reductions():
    mesh = cpu_mesh((1, 1), names=("dp", "tp"))

    with pytest.raises(ValueError, match="mixed partial reductions"):
        _api._normalize_placements(
            (Partial(reduce_op="sum"), Partial(reduce_op="product")), mesh, 2
        )


def test_normalize_grad_placements_replaces_partial_with_replicate():
    mesh = cpu_mesh((1, 1), names=("dp", "tp"))

    assert _api._normalize_grad_placements((Shard(0), Partial()), mesh, 2) == (
        Shard(0),
        Replicate(),
    )


# --- scalar and participation helpers -------------------------------------


def test_is_meta_reads_the_flag():
    assert _api._is_meta(SimpleNamespace(is_meta=True)) is True
    assert _api._is_meta(tp.ones(2)) is False


def test_participates_requires_a_coordinate():
    assert _api._participates(SimpleNamespace()) is True
    assert _api._participates(SimpleNamespace(get_coordinate=lambda: (0, 0))) is True
    assert _api._participates(SimpleNamespace(get_coordinate=lambda: None)) is False


def test_move_to_mesh_device_keeps_matching_devices():
    mesh = cpu_mesh()

    assert _api._move_to_mesh_device(tp.ones(2), mesh) is not None


def test_move_to_mesh_device_keeps_meta_values():
    mesh = cpu_mesh()
    meta = SimpleNamespace(is_meta=True, device="meta")

    assert _api._move_to_mesh_device(meta, mesh) is meta


def test_new_empty_nonparticipant_keeps_the_gradient_flag():
    empty = _api._new_empty_nonparticipant(tp.ones(2, requires_grad=True))

    assert empty.shape == (0,)
    assert empty.requires_grad is True


def test_scalar_value_unwraps_zero_dimensional_values():
    assert _api._scalar_value(tp.tensor(3.0), "x") == 3.0
    assert _api._scalar_value(3, "x") == 3


def test_scalar_value_rejects_non_zero_dimensional_values():
    with pytest.raises(ValueError, match="zero-dimensional tensor"):
        _api._scalar_value(tp.ones(2), "x")


# --- group and source-rank validation -------------------------------------


def test_group_returns_none_for_a_single_rank_dimension():
    assert _api._group(FakeMesh(size=1), 0) is None


def test_group_reads_the_mesh_group_for_a_multi_rank_dimension():
    assert _api._group(FakeMesh(size=4), 1) == ("group", 1)


def test_validate_src_data_rank_accepts_none_and_zero():
    mesh = FakeMesh(size=4)

    assert _api._validate_src_data_rank(mesh, 0, None) is None
    assert _api._validate_src_data_rank(mesh, 0, 3) is None


@pytest.mark.parametrize("rank", [-1, 4, 1.0, True])
def test_validate_src_data_rank_rejects_invalid_ranks(rank):
    with pytest.raises(ValueError):
        _api._validate_src_data_rank(FakeMesh(size=4), 0, rank)


# --- tensor construction ---------------------------------------------------


def test_distribute_shard_is_empty_on_a_non_participating_mesh():
    value = tp.ones(2)
    mesh = cpu_mesh()

    result = _api._distribute_shard(
        value, Shard(0), SimpleNamespace(get_coordinate=lambda: None), 0, None
    )

    assert result.shape == (0,)


def test_replicate_returns_the_local_payload_on_a_single_rank():
    # On a one-rank mesh replication is the identity, so the helper hands
    # back the plain local tensor rather than a distributed wrapper.
    result = _api._replicate(tp.ones(2), cpu_mesh(), 0, 0)

    assert result.tolist() == [1.0, 1.0]
    assert getattr(result, "placements", None) is None


def test_factory_creates_an_empty_local_on_a_non_participating_mesh():
    mesh = SimpleNamespace(
        ndim=1,
        device_type="cpu",
        size=lambda dim: 1,
        get_coordinate=lambda: None,
    )

    result = _api._factory(
        tp.ones,
        (4,),
        mesh=mesh,
        placements=(Replicate(),),
        dtype=None,
        requires_grad=False,
        kind="ones",
    )

    assert result.shape == (4,)
    assert result.to_local().shape == (0,)


def test_full_dtype_reads_the_explicit_and_inferred_kinds():
    assert _api._full_dtype(1, tp.float32) is tp.float32
    assert _api._full_dtype(1, None) is tp.int64
    assert _api._full_dtype(1.0, None) is not None


def test_validate_layout_accepts_the_strided_layout():
    assert _api._validate_layout("strided") is None


def test_validate_layout_rejects_other_layouts():
    with pytest.raises(ValueError, match="only the strided layout"):
        _api._validate_layout("other")


def test_callback_arity_accepts_the_expected_count():
    assert _api._callback_arity(lambda a, b, c: None, "fn", 3) is None


def test_callback_arity_rejects_the_wrong_count():
    with pytest.raises(ValueError, match="should take 3 arguments"):
        _api._callback_arity(lambda a: None, "fn", 3)


def test_callback_arity_rejects_uninspectable_callbacks():
    with pytest.raises(TypeError, match="cannot inspect"):
        _api._callback_arity(object(), "fn", 3)


def test_replicate_module_state_distributes_parameters():
    class Module:
        def __init__(self):
            self._parameters = {"weight": SimpleNamespace(data=tp.ones(2))}
            self._buffers = {"bias": None}

    module = Module()

    _api._replicate_module_state(module, cpu_mesh())

    assert isinstance(module._parameters["weight"], DTensor)
    assert module._parameters["weight"].placements == (Replicate(),)
    assert module._buffers["bias"] is None

# --- tensor factories ------------------------------------------------------

@pytest.mark.parametrize("placement", [Replicate(), Shard(0)])
def test_ones_factory_builds_the_global_tensor(placement):
    mesh = cpu_mesh((1,), names=("tp",))

    tensor = ones(2, 3, device_mesh=mesh, placements=[placement])

    assert isinstance(tensor, DTensor)
    assert tensor.shape == (2, 3)
    assert tensor.placements == (placement,)


@pytest.mark.parametrize("placement", [Replicate(), Shard(0)])
def test_empty_factory_builds_the_global_shape(placement):
    mesh = cpu_mesh((1,), names=("tp",))

    tensor = empty(2, 3, device_mesh=mesh, placements=[placement])

    assert isinstance(tensor, DTensor)
    assert tensor.shape == (2, 3)


@pytest.mark.parametrize("placement", [Replicate(), Shard(0)])
def test_full_factory_fills_the_global_tensor(placement):
    mesh = cpu_mesh((1,), names=("tp",))

    tensor = full((2, 3), 123.4, device_mesh=mesh, placements=[placement])

    assert tensor.shape == (2, 3)
    assert tensor.to_local().tolist() == [[pytest.approx(123.4)] * 3, [pytest.approx(123.4)] * 3]


def test_linspace_factory_builds_the_expected_values():
    mesh = cpu_mesh((1,), names=("tp",))

    for placement in (Replicate(), Shard(0)):
        tensor = linspace(
            1.0, 2.0, 5, dtype=tp.float64, device_mesh=mesh, placements=[placement]
        )
        assert tensor.shape == (5,)
        assert tensor.dtype == tp.float64
        assert tensor.full_tensor().tolist() == [1.0, 1.25, 1.5, 1.75, 2.0]


def test_linspace_factory_handles_empty_and_reversed_ranges():
    mesh = cpu_mesh((1,), names=("tp",))

    empty_range = linspace(1.0, 2.0, 0, device_mesh=mesh, placements=[Replicate()])
    assert empty_range.shape == (0,)

    reversed_range = linspace(2.0, -2.0, 5, device_mesh=mesh, placements=[Replicate()])
    assert reversed_range.tolist() == [2.0, 1.0, 0.0, -1.0, -2.0]


def test_linspace_factory_rejects_non_zero_dimensional_start():
    mesh = cpu_mesh((1,), names=("tp",))

    # The factory reports a value error where implementations may raise a
    # runtime error for the same misuse.
    with pytest.raises(ValueError, match="zero-dimensional tensor"):
        linspace(
            tp.tensor([1.0, 2.0]), 2.0, 4, device_mesh=mesh, placements=[Replicate()]
        )


def test_logspace_factory_builds_the_expected_values():
    mesh = cpu_mesh((1,), names=("tp",))

    tensor = logspace(0.0, 1.0, 3, base=2.0, device_mesh=mesh, placements=[Replicate()])

    assert tensor.shape == (3,)
    assert tensor.full_tensor().tolist() == [1.0, 1.4142135381698608, 2.0]


def test_zeros_factory_builds_a_zero_filled_tensor():
    mesh = cpu_mesh((1,), names=("tp",))

    tensor = zeros(2, device_mesh=mesh, placements=[Replicate()])

    assert tensor.tolist() == [0.0, 0.0]
