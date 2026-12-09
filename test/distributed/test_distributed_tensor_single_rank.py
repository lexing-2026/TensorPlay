"""Distributed tensor layouts on a one-rank mesh.

With a single rank every collective is the identity, so the checks focus on
the layout algebra: how placements describe a shard, how construction derives
local and global shapes, how operations move placements, and how
redistribution rewrites the local payload.
"""

import copy
import itertools
import pickle

import pytest

import tensorplay as tp
import tensorplay.distributed.tensor as dtensor
from tensorplay.distributed.device_mesh import init_device_mesh
from tensorplay.distributed.tensor import (
    DTensor,
    Partial,
    Placement,
    Replicate,
    Shard,
    distribute_module,
    distribute_tensor,
    from_local,
)
from tensorplay.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from tensorplay.distributed.tensor.placement_types import _StridedShard

VALUES = tp.arange(12, dtype=tp.float32).reshape(3, 4)


@pytest.fixture(autouse=True)
def _process_group(single_rank_group):
    """Every mesh needs an initialised group, even for a single rank."""

    return single_rank_group


def cpu_mesh(shape=(1,), names=None):
    return init_device_mesh("cpu", shape, mesh_dim_names=names)


def make_dtensor(values=VALUES, placement=None):
    return distribute_tensor(values, cpu_mesh(), [placement or Shard(0)])


# --- placement descriptions ------------------------------------------------


def test_shard_reports_its_dimension():
    shard = Shard(1)

    assert shard.dim == 1
    assert shard.is_shard() is True
    assert shard.is_replicate() is False
    assert shard.is_partial() is False
    assert repr(shard) == "Shard(dim=1)"


def test_shard_equality_and_hash_follow_the_dimension():
    assert Shard(0) == Shard(0)
    assert Shard(0) != Shard(1)
    assert hash(Shard(0)) == hash(Shard(0))
    assert hash(Shard(0)) != hash(Shard(1))


def test_placement_base_requires_a_concrete_kind():
    placement = Placement()

    with pytest.raises(RuntimeError, match="concrete placement"):
        placement == placement
    with pytest.raises(RuntimeError, match="concrete placement"):
        hash(placement)
    with pytest.raises(RuntimeError, match="concrete placement"):
        placement.__fx_repr__()


def test_replicate_has_no_extra_state():
    replicate = Replicate()

    assert replicate.is_replicate() is True
    assert replicate == Replicate()
    assert repr(replicate) == "Replicate()"
    assert hash(replicate) == hash(Replicate())


def test_partial_records_the_reduction():
    partial = Partial()

    assert partial.reduce_op == "sum"
    assert partial.is_partial() is True
    assert repr(partial) == "Partial('sum')"
    assert Partial("avg") != partial


def test_partial_rejects_an_unknown_reduction():
    with pytest.raises(ValueError, match="unsupported reduction"):
        Partial("bogus")


@pytest.mark.parametrize("op", ["sum", "avg", "min", "max", "product"])
def test_partial_accepts_every_reduction(op):
    assert Partial(op).reduce_op == op


def test_splitting_pads_the_trailing_shard():
    values = tp.arange(10, dtype=tp.float32)

    shards, pads = Shard(0)._split_tensor(values, 3)

    assert [shard.tolist() for shard in shards] == [
        [0.0, 1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0, 7.0],
        [8.0, 9.0, 0.0, 0.0],
    ]
    assert pads == [0, 0, 2]


def test_splitting_can_keep_the_trailing_shard_unpadded():
    values = tp.arange(10, dtype=tp.float32)

    shards, pads = Shard(0)._split_tensor(values, 3, with_padding=False)

    assert [shard.tolist() for shard in shards] == [
        [0.0, 1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0, 7.0],
        [8.0, 9.0],
    ]
    assert pads == [0, 0, 2]


def test_shard_bounds_describe_an_uneven_split():
    bounds = [Shard(0).local_shard_size_and_offset(10, 3, rank) for rank in range(3)]

    assert bounds == [(4, 0), (4, 4), (2, 8)]


def test_shard_bounds_describe_an_even_split():
    bounds = [Shard(0).local_shard_size_and_offset(9, 3, rank) for rank in range(3)]

    assert bounds == [(3, 0), (3, 3), (3, 6)]


def test_strided_shard_is_distinct_from_shard():
    strided = _StridedShard(0, split_factor=2)

    assert isinstance(strided, Shard)
    assert strided.split_factor == 2
    assert strided != Shard(0)
    assert repr(strided) == "_StridedShard(dim=0, sf=2)"


# --- layout metadata -------------------------------------------------------


def test_spec_exposes_the_global_metadata():
    mesh = cpu_mesh()
    spec = DTensorSpec(
        mesh, (Shard(0),), TensorMeta(shape=(6, 4), stride=(4, 1), dtype=tp.float32)
    )

    assert spec.shape == (6, 4)
    assert spec.stride == (4, 1)
    assert spec.ndim == 2
    assert spec.dim_map == [0, -1]


def test_spec_requires_tensor_meta_for_shapes():
    spec = DTensorSpec(cpu_mesh(), (Replicate(),))

    with pytest.raises(ValueError, match="tensor_meta is not set"):
        spec.shape
    with pytest.raises(ValueError, match="tensor_meta is not set"):
        spec.stride


def test_spec_equality_covers_placements_and_metadata():
    mesh = cpu_mesh()
    first = DTensorSpec(
        mesh, (Replicate(),), TensorMeta((3, 4), (4, 1), tp.float32)
    )

    assert first == DTensorSpec(
        mesh, (Replicate(),), TensorMeta((3, 4), (4, 1), tp.float32)
    )
    assert first != DTensorSpec(
        mesh, (Replicate(),), TensorMeta((5, 4), (4, 1), tp.float32)
    )
    assert first != DTensorSpec(
        mesh, (Shard(0),), TensorMeta((3, 4), (4, 1), tp.float32)
    )


def test_spec_shard_order_lists_the_sharded_dimensions():
    mesh = cpu_mesh((1, 1))
    spec = DTensorSpec(
        mesh, (Shard(0), Shard(1)), TensorMeta((4, 3), (3, 1), tp.float32)
    )

    entries = [(entry.tensor_dim, entry.mesh_dims) for entry in spec.shard_order]

    assert entries == [(0, (0,)), (1, (1,))]
    assert spec.use_strided_shard_as_shard_order is False


def test_tensor_meta_keeps_symbolic_sizes():
    meta = TensorMeta((-1, 3), (3, 1), tp.float32)

    assert meta.shape == (-1, 3)
    assert meta.stride == (3, 1)


# --- construction ----------------------------------------------------------


@pytest.mark.parametrize(
    "placement",
    [Shard(0), Shard(1), Replicate(), Partial(), Partial("avg")],
)
def test_distribution_keeps_the_global_shape(placement):
    tensor = distribute_tensor(VALUES, cpu_mesh(), [placement])

    assert tensor.shape == (3, 4)
    assert tensor.placements == (placement,)
    assert tensor.to_local().numel() <= VALUES.numel()


def test_distribution_rejects_a_shard_outside_the_rank():
    with pytest.raises(ValueError, match="outside tensor rank"):
        distribute_tensor(VALUES, cpu_mesh(), [Shard(2)])


def test_distribution_requires_one_placement_per_mesh_dim():
    with pytest.raises(ValueError, match="same length as device_mesh.ndim"):
        distribute_tensor(VALUES, cpu_mesh((1, 1)), [Shard(0)])


def test_distributing_the_same_layout_returns_the_value():
    tensor = make_dtensor()

    assert distribute_tensor(tensor, cpu_mesh(), [Shard(0)]) is tensor


def test_distributing_to_other_placements_is_rejected():
    tensor = make_dtensor()

    with pytest.raises(ValueError, match="use redistribute"):
        distribute_tensor(tensor, cpu_mesh(), [Replicate()])


def test_distribution_rejects_a_non_leaf_tensor():
    non_leaf = tp.ones(3, requires_grad=True) * 2

    with pytest.raises(RuntimeError, match="leaf"):
        distribute_tensor(non_leaf, cpu_mesh(), [Replicate()])


def test_from_local_defaults_to_replication():
    tensor = from_local(VALUES, cpu_mesh(), None)

    assert tensor.placements == (Replicate(),)
    assert tensor.shape == (3, 4)


def test_from_local_accepts_explicit_metadata():
    local = tp.ones(3, 4)

    tensor = from_local(local, cpu_mesh(), [Shard(0)], shape=(6, 4), stride=(4, 1))

    assert tensor.shape == (6, 4)
    assert tensor.stride() == (4, 1)


def test_from_local_requires_shape_and_stride_together():
    with pytest.raises(RuntimeError, match="shape and stride"):
        from_local(VALUES, cpu_mesh(), [Shard(0)], shape=(3, 4))


def test_from_local_rejects_a_distributed_value():
    tensor = make_dtensor()

    with pytest.raises(TypeError, match="plain local tensor"):
        from_local(tensor, cpu_mesh(), [Shard(0)])


def test_constructor_rejects_a_distributed_payload():
    tensor = make_dtensor()

    with pytest.raises(TypeError, match="plain tensor"):
        DTensor(tensor, cpu_mesh(), [Shard(0)])


def test_constructor_rejects_a_shape_rank_mismatch():
    with pytest.raises(ValueError, match="global tensor rank"):
        DTensor(VALUES, cpu_mesh(), [Shard(0)], shape=(3, 4, 1))


def test_constructor_rejects_a_stride_rank_mismatch():
    with pytest.raises(ValueError, match="tensor stride rank"):
        DTensor(VALUES, cpu_mesh(), [Shard(0)], stride=(1,))


def test_constructor_rejects_a_non_placement():
    with pytest.raises(AttributeError):
        DTensor(VALUES, cpu_mesh(), [object()])


def test_constructor_rejects_an_out_of_range_shard():
    with pytest.raises(IndexError, match="outside tensor rank"):
        DTensor(VALUES, cpu_mesh(), [Shard(7)])


def test_a_multi_dimensional_mesh_maps_each_dimension():
    tensor = distribute_tensor(
        VALUES, cpu_mesh((1, 1)), [Shard(0), Replicate()]
    )

    assert tensor.placements == (Shard(0), Replicate())
    assert tensor.to_local().tolist() == VALUES.tolist()


# --- queries ---------------------------------------------------------------


def test_metadata_accessors_describe_the_global_tensor():
    tensor = make_dtensor()

    assert tensor.dim() == 2
    assert tensor.ndim == 2
    assert tensor.numel() == 12
    assert tensor.size() == (3, 4)
    assert tensor.size(0) == 3
    assert tensor.size(-1) == 4


def test_size_checks_its_dimension():
    tensor = make_dtensor()

    with pytest.raises(IndexError, match="outside tensor rank"):
        tensor.size(2)


def test_device_and_dtype_accessors_follow_the_local_tensor():
    tensor = make_dtensor()

    assert tensor.dtype == tp.float32
    assert tensor.device.type == "cpu"
    assert tensor.is_cpu is True
    assert tensor.is_cuda is False


def test_repr_mentions_the_payload_and_the_layout():
    text = repr(make_dtensor())

    assert text.startswith("DTensor(local_tensor=")
    assert "placements=(Shard(dim=0),)" in text


def test_to_local_exposes_the_local_shard():
    local = make_dtensor().to_local()

    assert isinstance(local, tp.Tensor)
    assert local.tolist() == VALUES.tolist()


def test_full_tensor_returns_the_global_view():
    sharded = make_dtensor(VALUES, Shard(1))
    replicated = make_dtensor(VALUES, Replicate())

    assert sharded.full_tensor().tolist() == VALUES.tolist()
    assert replicated.full_tensor() is replicated.to_local()


def test_pickle_round_trip_preserves_the_layout():
    tensor = make_dtensor()

    restored = pickle.loads(pickle.dumps(tensor))

    assert restored.placements == tensor.placements
    assert restored.shape == tensor.shape
    assert restored.to_local().tolist() == tensor.to_local().tolist()


def test_chunk_list_describes_the_local_chunk():
    chunk = make_dtensor().__create_chunk_list__()[0]

    assert chunk.offsets == (0, 0)
    assert chunk.sizes == (3, 4)


def test_item_reads_a_zero_dimensional_value():
    scalar = distribute_tensor(tp.tensor(3.0), cpu_mesh(), [Replicate()])

    assert scalar.item() == 3.0


# --- operations ------------------------------------------------------------


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        (lambda value: value + 1, [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]]),
        (lambda value: value - 1, [[-1.0, 0.0, 1.0, 2.0], [3.0, 4.0, 5.0, 6.0], [7.0, 8.0, 9.0, 10.0]]),
        (lambda value: value * 2, [[0.0, 2.0, 4.0, 6.0], [8.0, 10.0, 12.0, 14.0], [16.0, 18.0, 20.0, 22.0]]),
        (lambda value: value / 2, [[0.0, 0.5, 1.0, 1.5], [2.0, 2.5, 3.0, 3.5], [4.0, 4.5, 5.0, 5.5]]),
    ],
)
def test_elementwise_arithmetic_keeps_the_layout(operation, expected):
    result = operation(make_dtensor())

    assert isinstance(result, DTensor)
    assert result.placements == (Shard(0),)
    assert result.to_local().tolist() == expected


def test_reflected_arithmetic_accepts_plain_tensors():
    tensor = make_dtensor()

    assert (tp.ones(3, 4) - tensor).to_local().tolist() == [
        [1.0, 0.0, -1.0, -2.0],
        [-3.0, -4.0, -5.0, -6.0],
        [-7.0, -8.0, -9.0, -10.0],
    ]
    assert (2 * tensor).to_local().tolist() == (VALUES * 2).tolist()


def test_arithmetic_requires_identical_layouts():
    replicated = make_dtensor(VALUES, Replicate())

    with pytest.raises(ValueError, match="identical layouts"):
        make_dtensor() + replicated


def test_integer_indexing_replicates_the_row():
    row = make_dtensor()[1]

    assert row.placements == (Replicate(),)
    assert row.shape == (4,)
    assert row.to_local().tolist() == [4.0, 5.0, 6.0, 7.0]


def test_slice_indexing_keeps_the_shard():
    sliced = make_dtensor()[:, 1:3]

    assert sliced.placements == (Shard(0),)
    assert sliced.shape == (3, 2)
    assert sliced.to_local().tolist() == [
        [1.0, 2.0],
        [5.0, 6.0],
        [9.0, 10.0],
    ]


def test_transpose_moves_the_shard_dimension():
    tensor = make_dtensor()

    assert tensor.transpose(0, 1).placements == (Shard(1),)
    assert tensor.t().placements == (Shard(1),)
    assert tensor.t().shape == (4, 3)
    assert tensor.t().to_local().tolist() == [
        [0.0, 4.0, 8.0],
        [1.0, 5.0, 9.0],
        [2.0, 6.0, 10.0],
        [3.0, 7.0, 11.0],
    ]


def test_shape_operations_adjust_placements():
    tensor = make_dtensor()

    assert tensor.unsqueeze(0).shape == (1, 3, 4)
    assert tensor.unsqueeze(0).placements == (Shard(1),)
    assert tensor.unsqueeze(0).squeeze(0).shape == (3, 4)
    assert tensor.flatten().shape == (12,)
    assert tensor.flatten().placements == (Shard(0),)


def test_full_reductions_return_zero_dimensional_values():
    tensor = make_dtensor()

    assert tensor.sum().shape == ()
    assert tensor.sum().to_local().item() == 66.0
    assert tensor.mean().to_local().item() == 5.5


def test_dimension_reductions_map_the_placement():
    tensor = make_dtensor()

    assert tensor.sum(dim=0).placements == (Partial("sum"),)
    assert tensor.sum(dim=0).to_local().tolist() == [12.0, 15.0, 18.0, 21.0]
    assert tensor.sum(dim=1).placements == (Shard(0),)
    assert tensor.sum(dim=1).to_local().tolist() == [6.0, 22.0, 38.0]


def test_cat_and_stack_combine_layouts():
    tensor = make_dtensor()
    widened = tp.cat([tensor, tensor], dim=1)
    stacked = tp.stack([tensor, tensor])

    assert widened.shape == (3, 8)
    assert widened.placements == (Shard(0),)
    assert widened.to_local().tolist() == [
        [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0, 7.0, 4.0, 5.0, 6.0, 7.0],
        [8.0, 9.0, 10.0, 11.0, 8.0, 9.0, 10.0, 11.0],
    ]
    assert stacked.shape == (2, 3, 4)
    assert stacked.placements == (Shard(1),)


def test_relu_preserves_the_layout():
    values = tp.tensor([[-1.0, 2.0]], dtype=tp.float32)
    tensor = distribute_tensor(values, cpu_mesh(), [Shard(0)])

    result = tp.nn.functional.relu(tensor)

    assert isinstance(result, DTensor)
    assert result.placements == (Shard(0),)
    assert result.to_local().tolist() == [[0.0, 2.0]]


# --- redistribution --------------------------------------------------------


def test_redistributing_to_the_same_layout_returns_the_value():
    tensor = make_dtensor()

    assert tensor.redistribute(placements=[Shard(0)]) is tensor


def test_shard_to_replicate_restores_the_global_values():
    tensor = make_dtensor().redistribute(placements=[Replicate()])

    assert tensor.placements == (Replicate(),)
    assert tensor.to_local().tolist() == VALUES.tolist()


def test_replicate_to_shard_slices_the_payload():
    tensor = make_dtensor(VALUES, Replicate()).redistribute(
        placements=[Shard(1)]
    )

    assert tensor.placements == (Shard(1),)
    assert tensor.to_local().tolist() == VALUES.tolist()


def test_shard_to_another_dimension_keeps_the_values():
    tensor = make_dtensor().redistribute(placements=[Shard(1)])

    assert tensor.placements == (Shard(1),)
    assert tensor.full_tensor().tolist() == VALUES.tolist()


def test_partial_to_replicate_reduces_the_value():
    partial = make_dtensor(VALUES, Partial())

    assert partial.full_tensor().tolist() == VALUES.tolist()
    assert partial.redistribute(placements=[Replicate()]).placements == (
        Replicate(),
    )


def test_redistribute_requires_placements():
    with pytest.raises(RuntimeError, match="placements is needed"):
        make_dtensor().redistribute()


def test_redistribute_rejects_another_mesh():
    with pytest.raises(ValueError, match="current device mesh"):
        make_dtensor().redistribute(
            device_mesh=cpu_mesh((1, 1)),
            placements=[Replicate(), Replicate()],
        )


def test_to_local_validates_grad_placements():
    tensor = make_dtensor()

    assert tensor.to_local(grad_placements=[Shard(0)]) is tensor.to_local()
    with pytest.raises(ValueError, match="same length as device_mesh.ndim"):
        tensor.to_local(grad_placements=[Shard(0), Shard(0)])


# --- factories -------------------------------------------------------------


@pytest.mark.parametrize(
    ("factory", "fill"),
    [("zeros", 0.0), ("ones", 1.0), ("full", 7.0)],
)
def test_factory_values_and_layouts(factory, fill):
    mesh = cpu_mesh()
    if factory == "full":
        tensor = dtensor.full(
            (2, 3), fill, device_mesh=mesh, placements=[Shard(0)]
        )
    else:
        tensor = getattr(tp.distributed.tensor, factory)(
            2, 3, device_mesh=mesh, placements=[Shard(0)]
        )

    assert tensor.shape == (2, 3)
    assert tensor.placements == (Shard(0),)
    assert tensor.to_local().tolist() == [[fill] * 3] * 2


def test_random_factories_build_the_requested_shape():
    mesh = cpu_mesh()

    for factory in (dtensor.rand, dtensor.randn):
        tensor = factory(2, 3, device_mesh=mesh, placements=[Replicate()])

        assert tensor.shape == (2, 3)
        assert tensor.to_local().shape == (2, 3)


def test_linspace_and_logspace_build_ranges():
    mesh = cpu_mesh()

    assert dtensor.linspace(
        0, 4, 5, device_mesh=mesh, placements=[Replicate()]
    ).to_local().tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert dtensor.logspace(
        0, 2, 3, device_mesh=mesh, placements=[Replicate()]
    ).to_local().tolist() == [1.0, 10.0, 100.0]


def test_empty_has_an_uninitialised_payload():
    tensor = dtensor.empty(
        2, 3, device_mesh=cpu_mesh(), placements=[Replicate()]
    )

    assert tensor.shape == (2, 3)
    assert tensor.placements == (Replicate(),)


def test_factories_default_to_replication():
    tensor = dtensor.zeros(2, 3, device_mesh=cpu_mesh())

    assert tensor.placements == (Replicate(),)


def test_factories_require_a_mesh():
    with pytest.raises(RuntimeError, match="DeviceMesh is required"):
        dtensor.zeros(2, 3, placements=[Replicate()])


def test_factories_accept_a_dtype():
    tensor = dtensor.zeros(2, 3, device_mesh=cpu_mesh(), dtype=tp.int32)

    assert tensor.dtype == tp.int32


def test_factories_can_require_grad():
    tensor = dtensor.zeros(2, 3, device_mesh=cpu_mesh(), requires_grad=True)

    assert tensor.requires_grad is True


def test_factories_reject_an_out_of_range_shard():
    with pytest.raises(ValueError, match="outside tensor rank"):
        dtensor.zeros(
            2, 3, device_mesh=cpu_mesh(), placements=[Shard(9)]
        )


# --- module distribution ---------------------------------------------------


class _ModuleWithBuffer(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = tp.nn.Linear(3, 2)
        self.register_buffer("offset", tp.arange(3, dtype=tp.float32))

    def forward(self, value):
        return self.linear(value)


class _Identity(tp.nn.Module):
    def forward(self, value):
        return value


def test_distribute_module_replicates_parameters_and_buffers():
    module = distribute_module(_ModuleWithBuffer(), cpu_mesh())

    assert isinstance(module.linear.weight, DTensor)
    assert module.linear.weight.placements == (Replicate(),)
    assert isinstance(module.offset, DTensor)
    assert module.offset.placements == (Replicate(),)


def test_partition_fn_runs_before_replication():
    def clear(name, child, mesh):
        for parameter in child.parameters(recurse=False):
            parameter.data = parameter.data * 0

    module = distribute_module(_ModuleWithBuffer(), cpu_mesh(), partition_fn=clear)

    assert module.linear.weight.to_local().abs().sum().item() == 0.0


def test_input_fn_wraps_forward_inputs():
    def wrap(module, inputs, mesh):
        return tuple(
            distribute_tensor(value, mesh, [Replicate()]) for value in inputs
        )

    module = distribute_module(_Identity(), cpu_mesh(), input_fn=wrap)

    result = module(tp.ones(3))

    assert isinstance(result, DTensor)
    assert result.placements == (Replicate(),)


def test_output_fn_wraps_forward_outputs():
    def wrap(module, output, mesh):
        return distribute_tensor(output, mesh, [Replicate()])

    module = distribute_module(_Identity(), cpu_mesh(), output_fn=wrap)

    result = module(tp.ones(3))

    assert isinstance(result, DTensor)
    assert result.to_local().tolist() == [1.0, 1.0, 1.0]


def test_callbacks_must_take_three_arguments():
    with pytest.raises(ValueError, match="input_fn should take 3 arguments"):
        distribute_module(_Identity(), cpu_mesh(), input_fn=lambda value: value)
    with pytest.raises(ValueError, match="output_fn should take 3 arguments"):
        distribute_module(
            _Identity(), cpu_mesh(), output_fn=lambda module, value: value
        )


def test_distribute_module_is_one_shot():
    module = distribute_module(_Identity(), cpu_mesh())

    with pytest.raises(RuntimeError, match="only be called once"):
        distribute_module(module, cpu_mesh())


def test_distribute_module_loses_parameter_gradient_flags():
    class ModelWithFrozenParam(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.frozen = tp.nn.Parameter(tp.ones(4, 4), requires_grad=False)
            self.trainable = tp.nn.Parameter(tp.ones(4, 4), requires_grad=True)

        def forward(self, value):
            return value + self.frozen + self.trainable

    module = distribute_module(ModelWithFrozenParam(), cpu_mesh())

    # Replication rebuilds parameters from detached data, so the original
    # gradient flags are not carried over.
    assert module.frozen.requires_grad is False
    assert module.trainable.requires_grad is False


def test_distributed_tensor_casting_moves_the_local_payload():
    distributed = distribute_tensor(tp.ones(4), cpu_mesh(), [Replicate()])

    result = distributed.to(tp.bfloat16)

    assert result.dtype == tp.bfloat16
    assert result.to_local().dtype == tp.bfloat16


def test_module_casting_does_not_cast_distributed_parameters():
    module = distribute_module(_ModuleWithBuffer(), cpu_mesh())

    module = module.to(tp.bfloat16)

    # The generic module cast skips distributed values in this implementation.
    assert module.linear.weight.dtype == tp.float32
    assert module.linear.weight.to_local().dtype == tp.float32


def test_placement_kinds_identify_themselves():
    placements = [
        (Shard(3), True, False, False),
        # A strided shard extends the shard placement in this implementation.
        (_StridedShard(3, split_factor=7), True, False, False),
        (Partial("sum"), False, True, False),
        (Partial("max"), False, True, False),
        (Replicate(), False, False, True),
    ]

    for do_deepcopy in (False, True):
        for placement, is_shard, is_partial, is_replicate in placements:
            if do_deepcopy:
                placement = copy.deepcopy(placement)
            assert placement.is_shard() is is_shard
            assert placement.is_partial() is is_partial
            assert placement.is_replicate() is is_replicate


def test_placement_equality_separates_layout_classes():
    classes = [
        (Shard(3),),
        (Shard(4),),
        (_StridedShard(3, split_factor=1),),
        (_StridedShard(3, split_factor=2),),
        (_StridedShard(4, split_factor=9),),
        (Replicate(),),
        (Partial("sum"),),
        (Partial("max"),),
    ]

    for eq_class in classes:
        for lhs, rhs in itertools.product(eq_class, eq_class):
            assert lhs == rhs
        for other_class in classes:
            if other_class is eq_class:
                continue
            for lhs, rhs in itertools.product(eq_class, other_class):
                assert lhs != rhs


def test_strided_shard_accepts_a_positional_split_factor():
    # The split factor is positional here, unlike implementations that make it
    # keyword-only.
    placement = _StridedShard(3, 7)

    assert placement.split_factor == 7
