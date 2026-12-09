"""Tensor-parallel graph transformation helpers.

The checks exercise the operation naming, input resolution, placement
generation and the state-dict partitioning of the transform pass without
building a full exported program.
"""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.device_mesh import init_device_mesh
from tensorplay.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from tensorplay.distributed.tensor._op_schema import OpSchema
from tensorplay.distributed.tensor.experimental import _tp_transform as transform
from tensorplay.distributed.tensor.parallel.style import ColwiseParallel, RowwiseParallel
from tensorplay.distributed.tensor.placement_types import Replicate, Shard


@pytest.fixture(autouse=True)
def _process_group(single_rank_group):
    """Every mesh needs an initialised group, even for a single rank."""

    return single_rank_group


def cpu_mesh(shape=(1,), names=("tp",)):
    return init_device_mesh("cpu", shape, mesh_dim_names=names)


class FakeNode:
    def __init__(self, op="placeholder", args=(), target=None, name="node"):
        self.op = op
        self.args = args
        self.kwargs = {}
        self.target = target
        self.name = name
        self.meta = {}
        self._inputs = list(args)

    @property
    def all_input_nodes(self):
        return list(self._inputs)


# --- operation naming ----------------------------------------------------

def test_operation_name_strips_the_module_and_default_suffix():
    assert transform._operation_name(tp.nn.functional.linear) == "linear"
    # Only the last dotted component is kept, so a ``.default`` suffix is not
    # stripped as a suffix.
    assert transform._operation_name(SimpleNamespace(name="pkg.linear.default")) == "default"
    assert transform._operation_name("foo.bar") == "bar"


def test_operation_name_falls_back_to_the_repr():
    assert transform._operation_name(5) == "5"


# --- metadata ------------------------------------------------------------

def test_tensor_meta_reads_shape_stride_and_dtype():
    meta = transform._tensor_meta(tp.ones(2, 3))

    assert meta.shape == (2, 3)
    assert meta.stride == (3, 1)
    assert meta.dtype == tp.float32


def test_populate_tensor_meta_attaches_metadata_to_a_single_spec():
    mesh = cpu_mesh()
    spec = DTensorSpec(mesh=mesh, placements=(Replicate(),))
    node = FakeNode()
    node.meta["val"] = tp.ones(2, 3)

    transform._populate_tensor_meta(node, spec)

    assert spec.tensor_meta.shape == (2, 3)


def test_populate_tensor_meta_attaches_metadata_to_a_spec_sequence():
    mesh = cpu_mesh()
    specs = [
        DTensorSpec(mesh=mesh, placements=(Replicate(),)),
        DTensorSpec(mesh=mesh, placements=(Replicate(),)),
    ]
    node = FakeNode()
    node.meta["val"] = (tp.ones(2, 3), tp.ones(1))

    transform._populate_tensor_meta(node, specs)

    assert [spec.tensor_meta.shape for spec in specs] == [(2, 3), (1,)]


def test_populate_tensor_meta_rejects_a_bare_spec_for_a_sequence():
    node = FakeNode()
    node.meta["val"] = (tp.ones(2),)

    with pytest.raises(AssertionError):
        transform._populate_tensor_meta(
            node, DTensorSpec(mesh=cpu_mesh(), placements=(Replicate(),))
        )


# --- input node resolution ------------------------------------------------

def test_get_input_node_fqn_reads_parameters_and_buffers():
    signature = SimpleNamespace(
        inputs_to_parameters={"p": "weight"},
        inputs_to_buffers={"b": "buffer"},
    )

    assert transform._get_input_node_fqn("p", signature) == "weight"
    assert transform._get_input_node_fqn("b", signature) == "buffer"


def test_get_input_node_fqn_rejects_unknown_inputs():
    signature = SimpleNamespace(inputs_to_parameters={}, inputs_to_buffers={})

    with pytest.raises(ValueError, match="is not a state input"):
        transform._get_input_node_fqn("missing", signature)


def test_example_inputs_derives_inputs_constants_and_state():
    program = SimpleNamespace(
        graph_signature=SimpleNamespace(
            input_specs=[
                SimpleNamespace(kind=SimpleNamespace(name="INPUT"), arg=SimpleNamespace(name="x")),
                SimpleNamespace(kind=SimpleNamespace(name="PARAMETER"), target="w"),
                SimpleNamespace(kind=SimpleNamespace(name="CONSTANT_TENSOR"), target="c"),
            ]
        ),
        constants={"c": 3},
        example_inputs={"x": 7},
        _resolve_state_value=lambda target: {"w": 2}[target],
    )

    assert transform._example_inputs(program) == (7, 2, 3)


def test_example_inputs_rejects_a_missing_state_target():
    program = SimpleNamespace(
        graph_signature=SimpleNamespace(
            input_specs=[SimpleNamespace(kind=SimpleNamespace(name="PARAMETER"), target=None)]
        ),
        constants={},
        example_inputs={},
        _resolve_state_value=lambda target: None,
    )

    with pytest.raises(ValueError, match="state input is missing its target"):
        transform._example_inputs(program)


# --- placement generation ------------------------------------------------

def test_parameter_placements_read_the_linear_styles():
    params = ["layer.weight", "layer.bias"]

    placements = transform._generate_parameter_and_buffer_placements(
        params, {"layer": ColwiseParallel()}
    )

    # Every linear style shards the weight on the input dimension and keeps the
    # bias replicated in this implementation.
    assert placements == {"layer.weight": Shard(1), "layer.bias": Replicate()}


def test_parameter_placements_require_the_weight_entry():
    with pytest.raises(AssertionError):
        transform._generate_parameter_and_buffer_placements(
            ["layer.bias"], {"layer": RowwiseParallel()}
        )


# --- output specifications ------------------------------------------------

def test_get_output_spec_from_direct_sharding_returns_the_spec():
    spec = DTensorSpec(mesh=cpu_mesh(), placements=(Replicate(),))
    sharding = SimpleNamespace(output_spec=spec)

    assert transform._get_output_spec_from_output_sharding(sharding) is spec


def test_get_output_spec_from_sequence_sharding_returns_the_first_entry():
    spec = DTensorSpec(
        mesh=cpu_mesh(),
        placements=(Shard(0),),
        tensor_meta=TensorMeta((2, 3), (3, 1), tp.float32),
    )
    sharding = SimpleNamespace(output_spec=[spec])

    result = transform._get_output_spec_from_output_sharding(sharding)

    assert result is spec
    assert result.tensor_meta is None


def test_get_output_spec_rejects_unsupported_sharding():
    with pytest.raises(AssertionError):
        transform._get_output_spec_from_output_sharding(SimpleNamespace(output_spec=5))

    with pytest.raises(AssertionError):
        transform._get_output_spec_from_output_sharding(SimpleNamespace(output_spec=[None]))


# --- placement strategy --------------------------------------------------

def test_create_placement_strategy_attaches_tensor_meta():
    mesh = cpu_mesh()
    node = FakeNode()
    node.meta["val"] = tp.ones(2, 3)

    spec = transform._create_placement_strategy(node, mesh, (Replicate(),))

    assert spec.output_specs.placements == (Replicate(),)
    assert spec.output_specs.tensor_meta.shape == (2, 3)


def test_get_op_schema_reads_the_assigned_input_specs(monkeypatch):
    mesh = cpu_mesh()
    spec = DTensorSpec(mesh=mesh, placements=(Replicate(),))
    first, second = FakeNode(), FakeNode()
    node = FakeNode(op="call_function", args=(first, second), target="add")
    monkeypatch.setattr(transform, "Node", FakeNode)

    schema = transform._get_op_schema(
        node, {first: SimpleNamespace(output_specs=spec), second: SimpleNamespace(output_specs=spec)}
    )

    assert schema.op == "add"
    assert schema.args_schema == (spec, spec)


def test_get_input_node_specs_rejects_unassigned_inputs():
    node = FakeNode(op="call_function", args=(FakeNode(),))

    with pytest.raises(ValueError, match="does not have an output specification"):
        transform._get_input_node_specs(node, {})


# --- partitioning --------------------------------------------------------

def test_partition_val_is_the_identity_on_a_single_rank():
    spec = DTensorSpec(mesh=cpu_mesh(), placements=(Shard(0),))
    value = tp.arange(4)

    assert transform._partition_val(value, spec).tolist() == [0.0, 1.0, 2.0, 3.0]


def test_partition_val_keeps_scalars():
    spec = DTensorSpec(mesh=cpu_mesh(), placements=(Shard(0),))

    assert transform._partition_val(tp.tensor(3.0), spec).item() == 3.0


def test_partition_val_walks_lists_and_tuples():
    spec = DTensorSpec(mesh=cpu_mesh(), placements=(Shard(0),))

    assert transform._partition_val([tp.tensor(3.0)], spec)[0].item() == 3.0
    assert transform._partition_val((tp.tensor(4.0),), spec)[0].item() == 4.0


def test_partition_val_rejects_unsupported_values():
    spec = DTensorSpec(mesh=cpu_mesh(), placements=(Shard(0),))

    with pytest.raises(RuntimeError, match="is not supported"):
        transform._partition_val(5, spec)


def test_reshard_local_tensor_requires_a_redistribution():
    mesh = cpu_mesh()
    replicate = DTensorSpec(mesh=mesh, placements=(Replicate(),))
    shard = DTensorSpec(mesh=mesh, placements=(Shard(0),))

    # No redistribution transform is selected for these layouts on a one-rank
    # mesh, so the helper refuses rather than silently returning the payload.
    with pytest.raises(AssertionError):
        transform._reshard_local_tensor(tp.arange(4), replicate, shard)


# --- default output sharding ---------------------------------------------

def test_generate_default_output_sharding_replicates_trailing_inputs():
    mesh = cpu_mesh()
    node = FakeNode()
    node.meta["val"] = tp.ones(2)
    schema = OpSchema(
        op="add",
        args_schema=(DTensorSpec(mesh=mesh, placements=(Replicate(),)),),
        kwargs_schema={},
    )

    sharding = transform._generate_default_output_sharding(node, mesh, schema)

    assert sharding.needs_redistribute is True
    assert sharding.output_spec.placements == (Replicate(),)


# --- state updates -------------------------------------------------------

def test_set_state_value_walks_nested_attributes():
    root = SimpleNamespace(inner=SimpleNamespace(value=1))

    transform._set_state_value(root, "inner.value", 5)

    assert root.inner.value == 5


def test_update_exported_program_resets_bindings():
    graph_module = SimpleNamespace(root=SimpleNamespace())
    program = SimpleNamespace(
        graph_module="old", graph_signature="old", _bindings="set", _unlifted="set"
    )

    result = transform._update_exported_program(
        program, graph_module, "signature", {"weight": 5}
    )

    assert result.graph_module is graph_module
    assert result.graph_signature == "signature"
    assert result._bindings is None
    assert result._unlifted is None


def test_shard_state_dict_partitions_parameter_values():
    mesh = cpu_mesh()
    node = FakeNode(op="placeholder", name="weight")
    node.meta["val"] = tp.arange(4.0)
    op_spec = transform._create_placement_strategy(node, mesh, (Shard(0),))
    signature = SimpleNamespace(inputs_to_parameters={"weight": "layer.weight"}, inputs_to_buffers={})
    state_dict = {"layer.weight": tp.nn.Parameter(tp.arange(4.0))}

    transform._shard_state_dict(state_dict, {node: op_spec}, signature, mesh)

    assert type(state_dict["layer.weight"]).__name__ == "Parameter"
    assert state_dict["layer.weight"].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert state_dict["layer.weight"].requires_grad is True


def test_shard_state_dict_requires_the_target_entry():
    mesh = cpu_mesh()
    node = FakeNode(op="placeholder", name="weight")
    node.meta["val"] = tp.arange(4.0)
    op_spec = transform._create_placement_strategy(node, mesh, (Shard(0),))
    signature = SimpleNamespace(inputs_to_parameters={"weight": "layer.weight"}, inputs_to_buffers={})

    with pytest.raises(AssertionError, match="absent from the state dictionary"):
        transform._shard_state_dict(
            {"other": tp.ones(2)}, {node: op_spec}, signature, mesh
        )