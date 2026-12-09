"""Placement rule for operations whose backward layout is fully replicated."""

from types import SimpleNamespace

from tensorplay.distributed.tensor._op_schema import OpSchema
from tensorplay.distributed.tensor._ops._experimental_ops import slice_backward_rules
from tensorplay.distributed.tensor.placement_types import Replicate


class Mesh:
    # The rule reads the mesh rank as a plain attribute.
    def __init__(self, ndim=2):
        self.ndim = ndim

    def size(self, dimension):
        return 2

    @property
    def shape(self):
        return (2,) * self.ndim


def test_slice_backward_returns_a_single_replicated_strategy():
    result = slice_backward_rules(Mesh(2), OpSchema("slice_backward", [1, 0, 2, 1]))

    assert len(result.strategies) == 1
    entry = result.strategies[0]
    assert entry.output_specs.placements == (Replicate(), Replicate())
    assert entry.output_specs.tensor_meta is None


def test_slice_backward_replicates_every_mesh_dimension():
    result = slice_backward_rules(Mesh(3), OpSchema("slice_backward", []))

    assert result.strategies[0].output_specs.placements == (
        Replicate(),
        Replicate(),
        Replicate(),
    )


def test_slice_backward_on_a_single_mesh_dimension():
    result = slice_backward_rules(Mesh(1), OpSchema("slice_backward", []))

    assert result.strategies[0].output_specs.placements == (Replicate(),)
    assert result.strategies[0].output_specs.mesh is not None


def test_slice_backward_ignores_its_schema():
    mesh = Mesh(2)
    result = slice_backward_rules(mesh, SimpleNamespace())

    spec = result.strategies[0].output_specs
    assert spec.placements == (Replicate(), Replicate())
    assert spec.mesh is mesh
