"""Mesh slicing and rank-coordinate helpers used by distributed operators.

The helpers in this module operate on a mesh-like object: anything exposing
``mesh_dim_names``, ``ndim`` and ``__getitem__`` behaves like a device mesh for
slicing, while rank-coordinate lookup only needs nested sequences or an object
with ``tolist``.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed import distributed_core
from tensorplay.distributed._ops import device_mesh as ops


class SubMesh:
    def __init__(self, selection):
        self.selection = selection
        self.flattened = None

    def _flatten(self, name):
        self.flattened = name
        return ("flattened", self.selection, name)


class PlainSubMesh:
    def __init__(self, selection):
        self.selection = selection


class FakeMesh:
    def __init__(self, names, ndim, submesh_factory=SubMesh):
        self.mesh_dim_names = names
        self._ndim = ndim
        self._submesh_factory = submesh_factory
        self.selections = []

    @property
    def ndim(self):
        return self._ndim

    def __getitem__(self, selection):
        self.selections.append(selection)
        return self._submesh_factory(selection)


class CallableNdimMesh(FakeMesh):
    def ndim(self):
        return self._ndim


# --- fake coordinate computation ------------------------------------------

def test_fake_coordinates_are_always_zero():
    sentinel = object()

    assert ops._runtime_compute_coordinate_on_dim_fake(sentinel, 0) == 0
    assert ops._runtime_compute_coordinate_on_dim_fake(sentinel, 7) == 0
    assert ops._runtime_compute_coordinate_on_dim_fake(None, -3) == 0


# --- rank-coordinate lookup -----------------------------------------------

def test_rank_coordinate_is_found_in_a_two_dimensional_mesh():
    assert ops._find_rank_coordinate([[0, 1], [2, 3]], 3) == (1, 1)


def test_the_first_occurrence_of_a_repeated_rank_is_returned():
    assert ops._find_rank_coordinate([[0, 1], [1, 0]], 1) == (0, 1)


def test_a_rank_outside_the_mesh_has_no_coordinate():
    assert ops._find_rank_coordinate([[0, 1], [2, 3]], 9) is None


def test_a_scalar_mesh_yields_the_empty_coordinate():
    assert ops._find_rank_coordinate(5, 5) == ()
    assert ops._find_rank_coordinate(5, 4) is None


def test_nested_sequences_produce_one_coordinate_per_level():
    assert ops._find_rank_coordinate([[[0, 1]], [[2, 3]]], 3) == (1, 0, 1)


def test_tuples_are_walked_like_lists():
    assert ops._find_rank_coordinate(((0, 1), (2, 3)), 2) == (1, 0)


def test_a_tensor_mesh_is_materialised_before_the_search():
    mesh = tp.tensor([[0, 1], [2, 3]])

    assert ops._find_rank_coordinate(mesh, 2) == (1, 0)


def test_non_numeric_leaves_are_skipped():
    assert ops._find_rank_coordinate([["a"], [1]], 1) == (1, 0)
    assert ops._find_rank_coordinate("text", 1) is None


# --- implementation coordinate computation --------------------------------

def test_the_implementation_returns_the_coordinate_for_each_dimension(monkeypatch):
    monkeypatch.setattr(distributed_core, "get_rank", lambda *args, **kwargs: 3)
    mesh = [[0, 1], [2, 3]]

    assert ops._runtime_compute_coordinate_on_dim_impl(mesh, 0) == 1
    assert ops._runtime_compute_coordinate_on_dim_impl(mesh, 1) == 1


def test_a_rank_absent_from_the_mesh_is_rejected(monkeypatch):
    monkeypatch.setattr(distributed_core, "get_rank", lambda *args, **kwargs: 3)

    with pytest.raises(ValueError, match="rank is not present in the mesh"):
        ops._runtime_compute_coordinate_on_dim_impl([[5, 6]], 0)


def test_an_out_of_range_dimension_is_rejected(monkeypatch):
    monkeypatch.setattr(distributed_core, "get_rank", lambda *args, **kwargs: 0)
    mesh = [[0, 1]]

    with pytest.raises(IndexError, match="mesh dimension is out of range"):
        ops._runtime_compute_coordinate_on_dim_impl(mesh, 2)

    with pytest.raises(IndexError, match="mesh dimension is out of range"):
        ops._runtime_compute_coordinate_on_dim_impl(mesh, -1)


# --- submesh selection -----------------------------------------------------

def test_a_single_dimension_selects_its_name():
    mesh = FakeMesh(("dp", "tp"), 2)

    result = ops._get_submesh_impl(mesh, [1])

    assert mesh.selections == ["tp"]
    assert result.selection == "tp"


def test_several_dimensions_select_a_name_tuple():
    mesh = FakeMesh(("dp", "tp"), 2)

    result = ops._get_submesh_impl(mesh, [0, 1])

    assert mesh.selections == [("dp", "tp")]
    assert result.selection == ("dp", "tp")


def test_dimension_indices_are_converted_to_integers():
    mesh = FakeMesh(("dp", "tp"), 2)

    assert ops._get_submesh_impl(mesh, [1.0]).selection == "tp"


def test_a_callable_ndim_is_supported():
    mesh = CallableNdimMesh(("dp", "tp"), 2)

    assert ops._get_submesh_impl(mesh, [0]).selection == "dp"


def test_an_empty_dimension_list_is_rejected():
    with pytest.raises(ValueError, match="mesh_dims cannot be empty"):
        ops._get_submesh_impl(FakeMesh(("dp",), 1), [])


def test_unnamed_meshes_cannot_be_sliced():
    with pytest.raises(ValueError, match="mesh dimension names are required"):
        ops._get_submesh_impl(FakeMesh(None, 1), [0])


def test_repeated_dimensions_are_rejected():
    with pytest.raises(ValueError, match="mesh dimensions must be unique"):
        ops._get_submesh_impl(FakeMesh(("dp", "tp"), 2), [0, 0])


@pytest.mark.parametrize("dimension", [2, -1])
def test_out_of_range_dimensions_are_rejected(dimension):
    with pytest.raises(IndexError, match="mesh dimension is out of range"):
        ops._get_submesh_impl(FakeMesh(("dp", "tp"), 2), [dimension])


# --- flattened submeshes ---------------------------------------------------

def test_flattening_a_single_dimension_uses_its_name():
    mesh = FakeMesh(("dp", "tp"), 2)

    result = ops._get_flattened_submesh_impl(mesh, [1])

    assert result == ("flattened", "tp", "tp")


def test_flattening_several_dimensions_joins_their_names():
    mesh = FakeMesh(("dp", "tp", "pp"), 3)

    result = ops._get_flattened_submesh_impl(mesh, [0, 2])

    assert result == ("flattened", ("dp", "pp"), "dp_pp")


def test_a_submesh_without_flattening_is_rejected():
    mesh = FakeMesh(("dp", "tp"), 2, submesh_factory=PlainSubMesh)

    with pytest.raises(ValueError, match="mesh cannot flatten dimensions"):
        ops._get_flattened_submesh_impl(mesh, [0])


def test_flattening_validates_its_dimensions_like_slicing():
    mesh = FakeMesh(("dp",), 1)

    with pytest.raises(ValueError, match="mesh_dims cannot be empty"):
        ops._get_flattened_submesh_impl(mesh, [])

    with pytest.raises(IndexError, match="mesh dimension is out of range"):
        ops._get_flattened_submesh_impl(mesh, [1])


# --- public wrappers -------------------------------------------------------

def test_the_wrappers_delegate_to_the_shared_implementation():
    for wrapper in (ops._get_submesh, ops._get_submesh_fake):
        mesh = FakeMesh(("dp", "tp"), 2)

        assert wrapper(mesh, [0]).selection == "dp"

    for wrapper in (ops._get_flattened_submesh, ops._get_flattened_submesh_fake):
        mesh = FakeMesh(("dp", "tp"), 2)

        assert wrapper(mesh, [0, 1]) == ("flattened", ("dp", "tp"), "dp_tp")


def test_the_wrappers_are_distinct_functions():
    assert ops._get_submesh is not ops._get_submesh_impl
    assert ops._get_submesh_fake is not ops._get_submesh_impl
    assert ops._get_flattened_submesh is not ops._get_flattened_submesh_impl
    assert ops._get_flattened_submesh_fake is not ops._get_flattened_submesh_impl