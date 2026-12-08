"""Device meshes: rank layouts, dimension names and subgroup views.

A mesh is a rank array plus one process group per dimension.  The checks run
with a one-rank world, so every mesh shape contains exactly one element and
the coordinate of the only rank is a tuple of zeros.
"""

import pickle

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.distributed.device_mesh import DeviceMesh, init_device_mesh


def test_one_dimensional_mesh_metadata(single_rank_group):
    mesh = init_device_mesh("cpu", (1,))

    assert mesh.shape == (1,)
    assert int(mesh.ndim) == 1
    assert mesh.ndimension == 1
    assert mesh.size() == 1
    assert mesh.size(0) == 1
    assert mesh.numel() == 1
    assert mesh.device_type == "cpu"
    assert mesh.mesh == [0]
    assert mesh.mesh_dim_names is None


def test_one_dimensional_mesh_rank_lookup(single_rank_group):
    mesh = init_device_mesh("cpu", (1,))

    assert mesh.get_rank() == 0
    assert mesh.get_local_rank() == 0
    assert mesh.get_local_rank(0) == 0
    assert mesh.get_coordinate() == (0,)


def test_mesh_repr_without_names(single_rank_group):
    mesh = init_device_mesh("cpu", (1,))

    assert repr(mesh) == "DeviceMesh((1,), 'cpu')"


def test_named_mesh_repr(single_rank_group):
    mesh = init_device_mesh("cpu", (1, 1), mesh_dim_names=("dp", "tp"))

    assert repr(mesh) == "DeviceMesh(dp=1, tp=1, 'cpu')"


def test_mesh_equality_and_hash(single_rank_group):
    first = init_device_mesh("cpu", (1,))
    second = init_device_mesh("cpu", (1,))

    assert first == second
    assert hash(first) == hash(second)
    assert first != 3
    assert first == first


def test_mesh_survives_a_pickle_round_trip(single_rank_group):
    mesh = init_device_mesh("cpu", (1,))

    restored = pickle.loads(pickle.dumps(mesh))

    assert restored == mesh
    assert restored.shape == mesh.shape


def test_mesh_context_manager(single_rank_group):
    mesh = init_device_mesh("cpu", (1,))

    with mesh as entered:
        assert entered is mesh


def test_mesh_groups_are_created_on_demand(single_rank_group):
    mesh = init_device_mesh("cpu", (1,))

    group = mesh.get_group()
    groups = mesh.get_all_groups()

    assert group is mesh.get_group(0)
    assert groups == [group]
    assert single_rank_group.get_world_size(group) == 1


def test_named_mesh_dimension_lookup(single_rank_group):
    mesh = init_device_mesh("cpu", (1, 1), mesh_dim_names=("dp", "tp"))

    assert mesh.mesh_dim_names == ("dp", "tp")
    assert mesh.size("dp") == 1
    assert mesh.size("tp") == 1
    assert mesh.get_local_rank("dp") == 0
    assert mesh.get_local_rank("tp") == 0
    assert mesh.get_coordinate() == (0, 0)


def test_named_mesh_rejects_an_unknown_dimension(single_rank_group):
    mesh = init_device_mesh("cpu", (1, 1), mesh_dim_names=("dp", "tp"))

    with pytest.raises(ValueError):
        mesh.size("pp")
    with pytest.raises(ValueError):
        mesh.get_local_rank("pp")


def test_indexing_a_named_mesh_returns_the_sub_mesh(single_rank_group):
    mesh = init_device_mesh("cpu", (1, 1), mesh_dim_names=("dp", "tp"))

    dp = mesh["dp"]
    tp_mesh = mesh["tp"]

    assert dp.shape == (1,)
    assert tp_mesh.shape == (1,)
    assert dp.mesh_dim_names == ("dp",)
    assert dp.get_group() is not tp_mesh.get_group()


def test_indexing_all_dimensions_returns_the_same_mesh(single_rank_group):
    mesh = init_device_mesh("cpu", (1, 1), mesh_dim_names=("dp", "tp"))

    assert mesh[("dp", "tp")] is mesh


def test_indexing_without_names_is_rejected(single_rank_group):
    mesh = init_device_mesh("cpu", (1,))

    with pytest.raises(RuntimeError, match="mesh_dim_names"):
        mesh["dp"]


def test_indexing_with_bad_selections_is_rejected(single_rank_group):
    mesh = init_device_mesh("cpu", (1, 1), mesh_dim_names=("dp", "tp"))

    with pytest.raises(ValueError, match="at least one"):
        mesh[()]
    with pytest.raises(ValueError, match="unique"):
        mesh[("dp", "dp")]
    with pytest.raises(KeyError):
        mesh["pp"]


def test_flattening_a_named_mesh(single_rank_group):
    mesh = init_device_mesh("cpu", (1, 1), mesh_dim_names=("dp", "tp"))

    flattened = mesh._flatten()

    assert flattened.shape == (1,)
    assert flattened.mesh_dim_names == ("dp_tp",)
    assert flattened.mesh == [0]


def test_flattening_requires_names(single_rank_group):
    mesh = init_device_mesh("cpu", (1,))

    with pytest.raises(RuntimeError, match="without dimension names"):
        mesh._flatten()


def test_flattening_rejects_an_empty_name(single_rank_group):
    mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))

    with pytest.raises(ValueError, match="non-empty"):
        mesh._flatten("")


def test_multi_dimensional_group_requires_a_dimension(single_rank_group):
    mesh = init_device_mesh("cpu", (1, 1), mesh_dim_names=("dp", "tp"))

    with pytest.raises(RuntimeError, match="Must specify mesh_dim"):
        mesh.get_group()
    with pytest.raises(RuntimeError, match="Must specify mesh_dim"):
        mesh.get_local_rank()


def test_mesh_dimension_bounds(single_rank_group):
    mesh = init_device_mesh("cpu", (1,))

    with pytest.raises(IndexError):
        mesh.size(1)
    with pytest.raises(IndexError):
        mesh.size(-1)


def test_device_mesh_from_an_explicit_rank_list(single_rank_group):
    mesh = DeviceMesh("cpu", [0])

    assert mesh.shape == (1,)
    assert mesh.mesh == [0]
    assert mesh.get_coordinate() == (0,)


def test_device_mesh_accepts_a_tensor_rank_list(single_rank_group):
    mesh = DeviceMesh("cpu", tp.tensor([0]))

    assert mesh.shape == (1,)
    assert mesh.mesh == [0]


def test_device_mesh_from_a_group(single_rank_group):
    mesh = DeviceMesh.from_group(dist.group.WORLD, "cpu")

    assert mesh.shape == (1,)
    assert mesh.mesh == [0]
    assert dist.get_backend(mesh.get_group()) == "gloo"


def test_device_mesh_from_a_named_group(single_rank_group):
    mesh = DeviceMesh.from_group(
        dist.group.WORLD, "cpu", mesh_dim_names=("dp",)
    )

    assert mesh.shape == (1,)
    assert mesh.mesh_dim_names == ("dp",)
    assert dist.get_backend(mesh.get_group("dp")) == "gloo"


def test_device_mesh_from_several_groups_requires_a_mesh(single_rank_group):
    first = dist.new_group(ranks=[0])
    second = dist.new_group(ranks=[0])

    with pytest.raises(ValueError, match="mesh is required"):
        DeviceMesh.from_group([first, second], "cpu")


def test_device_mesh_from_group_checks_inputs(single_rank_group):
    with pytest.raises(ValueError, match="at least one"):
        DeviceMesh.from_group([])
    with pytest.raises(ValueError, match="must match"):
        DeviceMesh.from_group(
            dist.group.WORLD, "cpu", mesh_dim_names=("dp", "tp")
        )


def test_device_mesh_rejects_non_rectangular_layouts():
    with pytest.raises(ValueError, match="rectangular"):
        DeviceMesh("cpu", [[0, 1], [2]])


def test_device_mesh_rejects_duplicate_ranks():
    with pytest.raises(ValueError, match="unique"):
        DeviceMesh("cpu", [0, 0])


def test_device_mesh_rejects_negative_ranks():
    with pytest.raises(ValueError, match="non-negative"):
        DeviceMesh("cpu", [-1])


def test_device_mesh_rejects_an_empty_layout():
    with pytest.raises(ValueError, match="positive integers"):
        DeviceMesh("cpu", [])


def test_rank_absent_from_the_mesh_is_reported(single_rank_group):
    mesh = DeviceMesh("cpu", [1])

    assert mesh.get_coordinate() is None
    with pytest.raises(RuntimeError, match="not part of this DeviceMesh"):
        mesh.get_local_rank()
    with pytest.raises(RuntimeError, match="not part of this DeviceMesh"):
        mesh.get_group()


def test_init_device_mesh_checks_the_shape(single_rank_group):
    with pytest.raises(RuntimeError, match="world size"):
        init_device_mesh("cpu", (2,))
    with pytest.raises(ValueError, match="positive integers"):
        init_device_mesh("cpu", ())
    with pytest.raises(ValueError, match="positive integers"):
        init_device_mesh("cpu", (0,))
    with pytest.raises(ValueError, match="positive integers"):
        init_device_mesh("cpu", (True,))


def test_init_device_mesh_checks_the_dimension_names(single_rank_group):
    with pytest.raises(RuntimeError, match="unique"):
        init_device_mesh("cpu", (1,), mesh_dim_names=("a", "a"))
    with pytest.raises(RuntimeError, match="same length"):
        init_device_mesh("cpu", (1, 1), mesh_dim_names=("a",))


def test_init_device_mesh_rejects_a_device_with_an_index(single_rank_group):
    with pytest.raises(RuntimeError, match="Device type with index"):
        init_device_mesh("cpu:0", (1,))


def test_init_device_mesh_requires_a_process_group():
    if dist.is_initialized():
        dist.destroy_process_group()

    with pytest.raises(RuntimeError, match="requires tensorplay.distributed"):
        init_device_mesh("cpu", (1,))


def test_concatenating_complementary_meshes(single_rank_group):
    mesh = init_device_mesh("cpu", (1, 1), mesh_dim_names=("dp", "tp"))

    combined = DeviceMesh._concatenate([mesh["dp"], mesh["tp"]])

    assert combined.shape == (1, 1)
    assert combined.mesh_dim_names == ("dp", "tp")
    assert combined == mesh


def test_concatenate_checks_its_inputs(single_rank_group):
    mesh = init_device_mesh("cpu", (1, 1), mesh_dim_names=("dp", "tp"))

    with pytest.raises(ValueError, match="at least one"):
        DeviceMesh._concatenate([])
    with pytest.raises(TypeError, match="DeviceMesh"):
        DeviceMesh._concatenate([mesh, object()])
