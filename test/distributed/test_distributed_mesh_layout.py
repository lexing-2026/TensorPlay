"""Device-mesh layouts expressed as flat shapes and strides.

These layouts are pure integer arithmetic: they describe how a global rank
space maps onto a grid of devices and are checked without a process group.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed._mesh_layout import _FlatLayout, _MeshLayout


# --- flat layouts ----------------------------------------------------------


def test_a_mesh_shape_gets_suffix_product_strides():
    layout = _FlatLayout((2, 3))

    assert layout.shape == (6,)
    assert layout.stride == (1,)
    assert layout.numel() == 6


def test_an_integer_shape_is_accepted():
    layout = _FlatLayout(5)

    assert layout.shape == (5,)
    assert layout.stride == (1,)


def test_a_trivial_layout_has_no_axes():
    assert _FlatLayout((1,)).shape == ()
    assert _FlatLayout(()).shape == ()


def test_the_shape_and_stride_types_are_checked():
    with pytest.raises(TypeError, match="shape must be"):
        _FlatLayout("2")
    with pytest.raises(TypeError, match="stride must be"):
        _FlatLayout((2,), "1")


def test_the_shape_and_stride_structures_must_match():
    with pytest.raises(ValueError, match="don't match"):
        _FlatLayout((2, 3), (1,))


def test_the_flat_layout_is_not_a_sequence():
    layout = _FlatLayout((2, 3))

    with pytest.raises(RuntimeError, match="sequence length"):
        len(layout)
    with pytest.raises(RuntimeError, match="indexed elements"):
        layout[0]


def test_the_pycute_layout_round_trips():
    layout = _FlatLayout((2, 3))

    assert str(layout.to_pycute()) == "(6,):(1,)"


def test_the_sizes_and_strides_iterator_pairs_the_axes():
    assert list(_FlatLayout((2, 3)).sizes_and_strides) == [(6, 1)]


def test_ranks_are_enumerated_from_zero():
    assert _FlatLayout((2, 3)).all_ranks_from_zero() == [0, 1, 2, 3, 4, 5]


def test_a_complement_fills_the_missing_rank_space():
    complement = _FlatLayout((2,)).complement(6)

    assert complement.shape == (3,)
    assert complement.stride == (2,)
    assert complement.all_ranks_from_zero() == [0, 2, 4]


def test_global_ranks_apply_every_complement_offset():
    assert _FlatLayout((2,)).global_ranks(6) == [[0, 1], [2, 3], [4, 5]]


def test_sorted_layouts_have_descending_strides():
    assert _FlatLayout((2, 3), (3, 1)).check_sorted() is True
    assert _FlatLayout((2, 3), (1, 3)).check_sorted() is False


def test_orthogonality_requires_divisible_strides():
    assert _FlatLayout((2, 3), (3, 1)).check_orthogonal() is True
    assert _FlatLayout((2, 2), (1, 3)).check_orthogonal() is False


def test_a_single_axis_is_always_orthogonal():
    assert _FlatLayout((6,)).check_orthogonal() is True


def test_composition_reproduces_the_mesh_axes():
    mesh = _MeshLayout.from_sizes_strides((2, 3))

    composed = _FlatLayout((6,)).composition(mesh)

    assert [(axis.shape, axis.stride) for axis in composed.axes] == [
        ((2,), (3,)),
        ((3,), (1,)),
    ]


# --- mesh layouts ----------------------------------------------------------


def test_a_mesh_is_built_from_sizes_and_strides():
    mesh = _MeshLayout.from_sizes_strides((2, 3))

    assert len(mesh) == 2
    assert [(axis.shape, axis.stride) for axis in mesh] == [
        ((2,), (3,)),
        ((3,), (1,)),
    ]
    assert mesh.top_level_sizes == (2, 3)
    assert mesh.numel() == 6
    assert mesh.cosize() == 6


def test_the_sizes_and_strides_must_align():
    with pytest.raises(ValueError, match="same length"):
        _MeshLayout.from_sizes_strides((2, 3), (1,))


def test_a_mesh_can_be_indexed_and_sliced():
    mesh = _MeshLayout.from_sizes_strides((2, 3))

    assert mesh[0].shape == (2,)
    assert isinstance(mesh[:1], _MeshLayout)
    assert [axis.numel() for axis in mesh] == [2, 3]


def test_the_collapsed_mesh_is_a_single_flat_layout():
    mesh = _MeshLayout.from_sizes_strides((2, 3))

    collapsed = mesh.collapse()

    assert collapsed.shape == (6,)
    assert collapsed.stride == (1,)


def test_a_mesh_can_be_spliced():
    mesh = _MeshLayout.from_sizes_strides((2, 3))

    spliced = mesh.splice(1, 1, _MeshLayout([_FlatLayout((4,))]))

    assert [(axis.shape, axis.stride) for axis in spliced] == [
        ((2,), (3,)),
        ((4,), (1,)),
        ((3,), (1,)),
    ]


def test_an_empty_mesh_is_trivial():
    mesh = _MeshLayout([])

    assert len(mesh) == 0
    assert mesh.numel() == 1
    assert mesh.cosize() == 1
    assert str(mesh.to_pycute()) == "1:0"


def test_remapping_defines_the_leading_axis():
    mesh = _MeshLayout.from_sizes_strides((2, 3))

    result = mesh.remap_to_tensor(tp.arange(12))

    assert tuple(result.shape) == (2, 2, 3)
    assert result.tolist() == [[[0, 1, 2], [3, 4, 5]], [[6, 7, 8], [9, 10, 11]]]


def test_remapping_requires_a_contiguous_vector():
    mesh = _MeshLayout.from_sizes_strides((2, 3))

    with pytest.raises(AssertionError):
        mesh.remap_to_tensor(tp.arange(6).reshape(2, 3))
    with pytest.raises(AssertionError):
        mesh.remap_to_tensor(tp.arange(12).reshape(3, 4)[:, 0])


def test_remapping_requires_enough_ranks():
    mesh = _MeshLayout.from_sizes_strides((2, 3))

    with pytest.raises(AssertionError):
        mesh.remap_to_tensor(tp.arange(4))
