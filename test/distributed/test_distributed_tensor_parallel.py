"""Tensor-parallel styles applied to small modules on a one-rank mesh.

Each style rewrites parameters into distributed tensors and installs input or
output hooks, so a single rank is enough to observe the resulting placements
and the values that cross the module boundary.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed.device_mesh import init_device_mesh
from tensorplay.distributed.tensor import DTensor, Replicate, Shard
from tensorplay.distributed.tensor.parallel import (
    ColwiseParallel,
    ParallelStyle,
    PrepareModuleInput,
    PrepareModuleInputOutput,
    PrepareModuleOutput,
    RowwiseParallel,
    SequenceParallel,
    input_reshard,
    loss_parallel,
    parallelize_module,
)


@pytest.fixture(autouse=True)
def _process_group(single_rank_group):
    return single_rank_group


def tp_mesh():
    return init_device_mesh("cpu", (1,), mesh_dim_names=("tp",))


class _Identity(tp.nn.Module):
    def forward(self, value):
        return value


class _Pair(tp.nn.Module):
    def forward(self, value):
        return value, value


# --- parameter partitioning ------------------------------------------------


def test_colwise_partitions_the_output_dimension():
    linear = tp.nn.Linear(4, 3, bias=True)

    parallelize_module(linear, tp_mesh(), ColwiseParallel())

    assert linear.weight.placements == (Shard(0),)
    assert linear.bias.placements == (Shard(0),)


def test_colwise_default_layouts():
    style = ColwiseParallel()

    assert style.input_layouts == (Replicate(),)
    assert style.output_layouts == (Shard(-1),)
    assert style.use_local_output is True


def test_colwise_rejects_other_modules():
    with pytest.raises(NotImplementedError, match="Linear and Embedding"):
        parallelize_module(tp.nn.LayerNorm(4), tp_mesh(), ColwiseParallel())


def test_colwise_can_keep_the_output_distributed():
    linear = tp.nn.Linear(4, 3)
    parallelize_module(
        linear,
        tp_mesh(),
        ColwiseParallel(output_layouts=Shard(0), use_local_output=False),
    )

    output = linear(tp.randn(2, 4))

    assert isinstance(output, DTensor)
    assert output.placements == (Shard(0),)


def test_rowwise_partitions_the_input_dimension():
    linear = tp.nn.Linear(4, 3, bias=True)

    parallelize_module(linear, tp_mesh(), RowwiseParallel())

    assert linear.weight.placements == (Shard(1),)
    assert linear.bias.placements == (Replicate(),)


def test_rowwise_default_layouts():
    style = RowwiseParallel()

    assert style.input_layouts == (Shard(-1),)
    assert style.output_layouts == (Replicate(),)
    assert style.desired_input_layouts == (Shard(-1),)


def test_rowwise_rejects_other_modules():
    with pytest.raises(NotImplementedError, match="Linear and Embedding"):
        parallelize_module(tp.nn.LayerNorm(4), tp_mesh(), RowwiseParallel())


def test_rowwise_can_keep_the_output_distributed():
    linear = tp.nn.Linear(4, 3)
    parallelize_module(
        linear,
        tp_mesh(),
        RowwiseParallel(output_layouts=Shard(0), use_local_output=False),
    )

    output = linear(tp.randn(2, 4))

    assert isinstance(output, DTensor)
    assert output.placements == (Shard(0),)


def test_an_abstract_style_cannot_be_created():
    with pytest.raises(TypeError, match="abstract"):
        ParallelStyle()


def test_style_reprs_describe_their_layouts():
    assert "ColwiseParallel" in repr(ColwiseParallel())
    assert "RowwiseParallel" in repr(RowwiseParallel())
    assert "SequenceParallel" in repr(SequenceParallel())
    assert "PrepareModuleInput" in repr(
        PrepareModuleInput(input_layouts=Replicate(), desired_input_layouts=Shard(0))
    )
    assert "PrepareModuleOutput" in repr(
        PrepareModuleOutput(
            output_layouts=Replicate(), desired_output_layouts=Shard(0)
        )
    )


# --- sequence parallel -----------------------------------------------------


def test_sequence_parallel_replicates_the_parameters():
    norm = tp.nn.LayerNorm(4)

    parallelize_module(norm, tp_mesh(), SequenceParallel())

    assert norm.weight.placements == (Replicate(),)
    assert norm.bias.placements == (Replicate(),)


def test_sequence_parallel_accepts_a_local_tensor():
    norm = tp.nn.LayerNorm(4)
    parallelize_module(norm, tp_mesh(), SequenceParallel())

    output = norm(tp.randn(2, 4))

    assert isinstance(output, DTensor)


def test_sequence_parallel_rejects_other_inputs():
    norm = tp.nn.LayerNorm(4)
    parallelize_module(norm, tp_mesh(), SequenceParallel())

    with pytest.raises(ValueError, match="expecting input of SequenceParallel"):
        norm([1, 2])


# --- input and output hooks ------------------------------------------------


def test_prepare_module_input_requires_matching_layouts():
    with pytest.raises(ValueError, match="provided together"):
        PrepareModuleInput(input_layouts=Replicate())
    with pytest.raises(ValueError, match="provided together"):
        PrepareModuleInput(
            input_layouts=(Replicate(),),
            desired_input_layouts=(Replicate(), Replicate()),
        )


def test_prepare_module_input_requires_matching_kwarg_keys():
    with pytest.raises(ValueError, match="equal keys"):
        PrepareModuleInput(
            input_kwarg_layouts={"value": Replicate()},
            desired_input_kwarg_layouts={},
        )


def test_prepare_module_input_wraps_positional_arguments():
    module = parallelize_module(
        _Identity(),
        tp_mesh(),
        PrepareModuleInput(
            input_layouts=Replicate(), desired_input_layouts=Shard(0)
        ),
    )

    output = module(tp.ones(2, 3))

    assert isinstance(output, DTensor)
    assert output.placements == (Shard(0),)


def test_prepare_module_input_can_return_local_values():
    module = parallelize_module(
        _Identity(),
        tp_mesh(),
        PrepareModuleInput(
            input_layouts=Replicate(),
            desired_input_layouts=Shard(0),
            use_local_output=True,
        ),
    )

    output = module(tp.ones(2, 3))

    assert isinstance(output, tp.Tensor)
    assert output.shape == (2, 3)


def test_prepare_module_input_handles_keyword_arguments():
    class Keyword(tp.nn.Module):
        def forward(self, value=None):
            return value

    module = parallelize_module(
        Keyword(),
        tp_mesh(),
        PrepareModuleInput(
            input_kwarg_layouts={"value": Replicate()},
            desired_input_kwarg_layouts={"value": Shard(0)},
        ),
    )

    output = module(value=tp.ones(2, 3))

    assert isinstance(output, DTensor)
    assert output.placements == (Shard(0),)


def test_prepare_module_output_requires_matching_layouts():
    with pytest.raises(ValueError, match="equal length"):
        PrepareModuleOutput(
            output_layouts=(Replicate(),),
            desired_output_layouts=(Replicate(), Replicate()),
        )


def test_prepare_module_output_wraps_the_result():
    module = parallelize_module(
        _Identity(),
        tp_mesh(),
        PrepareModuleOutput(
            output_layouts=Replicate(),
            desired_output_layouts=Shard(0),
            use_local_output=False,
        ),
    )

    output = module(tp.ones(2, 3))

    assert isinstance(output, DTensor)
    assert output.placements == (Shard(0),)


def test_prepare_module_output_handles_tuples():
    module = parallelize_module(
        _Pair(),
        tp_mesh(),
        PrepareModuleOutput(
            output_layouts=(Replicate(), Replicate()),
            desired_output_layouts=(Shard(0), Replicate()),
            use_local_output=False,
        ),
    )

    first, second = module(tp.ones(2, 3))

    assert first.placements == (Shard(0),)
    assert second.placements == (Replicate(),)


def test_prepare_module_input_output_combines_both_hooks():
    module = parallelize_module(
        _Identity(),
        tp_mesh(),
        PrepareModuleInputOutput(
            input_layouts=Replicate(),
            desired_input_layouts=Replicate(),
            output_layouts=Replicate(),
            desired_output_layouts=Shard(0),
            use_local_output=False,
        ),
    )

    output = module(tp.ones(2, 3))

    assert isinstance(output, DTensor)
    assert output.placements == (Shard(0),)


# --- parallelize_module ----------------------------------------------------


def test_parallelize_module_returns_the_module():
    linear = tp.nn.Linear(2, 2)

    assert parallelize_module(linear, tp_mesh(), ColwiseParallel()) is linear


def test_parallelize_without_a_plan_is_a_no_op():
    linear = tp.nn.Linear(2, 2)

    assert parallelize_module(linear, tp_mesh()) is linear
    assert isinstance(linear.weight, tp.nn.Parameter)


def test_parallelize_requires_a_mesh():
    with pytest.raises(RuntimeError, match="DeviceMesh is required"):
        parallelize_module(tp.nn.Linear(2, 2), None, ColwiseParallel())


def test_tensor_parallel_requires_a_one_dimensional_mesh():
    mesh = init_device_mesh("cpu", (1, 1))

    with pytest.raises(ValueError, match="1D DeviceMesh"):
        parallelize_module(tp.nn.Linear(2, 2), mesh, ColwiseParallel())


def test_a_plan_mapping_dispatches_by_child_path():
    model = tp.nn.Sequential(tp.nn.Linear(4, 4), tp.nn.Linear(4, 4))

    parallelize_module(
        model, tp_mesh(), {"0": ColwiseParallel(), "1": RowwiseParallel()}
    )

    assert model[0].weight.placements == (Shard(0),)
    assert model[1].weight.placements == (Shard(1),)


def test_an_unmatched_plan_path_warns():
    model = tp.nn.Sequential(tp.nn.Linear(4, 4))

    with pytest.warns(UserWarning, match="does not match a child module"):
        parallelize_module(model, tp_mesh(), {"missing": ColwiseParallel()})


def test_a_plan_entry_must_be_a_style():
    model = tp.nn.Sequential(tp.nn.Linear(4, 4))

    with pytest.raises(TypeError, match="not a ParallelStyle"):
        parallelize_module(model, tp_mesh(), {"0": object()})


def test_a_plan_must_be_a_style_or_a_mapping():
    model = tp.nn.Sequential(tp.nn.Linear(4, 4))

    with pytest.raises(TypeError, match="ParallelStyle or a mapping"):
        parallelize_module(model, tp_mesh(), [ColwiseParallel()])


def test_a_colwise_then_rowwise_pair_keeps_the_output_shape():
    model = tp.nn.Sequential(tp.nn.Linear(4, 8), tp.nn.ReLU(), tp.nn.Linear(8, 3))
    parallelize_module(model[0], tp_mesh(), ColwiseParallel())
    parallelize_module(model[2], tp_mesh(), RowwiseParallel())

    output = model(tp.randn(2, 4))

    assert output.shape == (2, 3)


# --- loss parallel ---------------------------------------------------------


def test_loss_parallel_installs_and_removes_the_loss_handlers():
    handlers = DTensor._op_dispatcher._custom_op_handlers
    before = set(handlers)

    with loss_parallel():
        inside = set(handlers)

    assert {
        "log_softmax",
        "nll_loss",
        "nll_loss_forward",
        "nll_loss_backward",
    } <= inside - before
    assert set(handlers) == before


def test_loss_parallel_restores_the_handlers_after_an_error():
    handlers = DTensor._op_dispatcher._custom_op_handlers
    before = set(handlers)

    with pytest.raises(RuntimeError, match="boom"):
        with loss_parallel():
            raise RuntimeError("boom")

    assert set(handlers) == before


def test_loss_parallel_cross_entropy_accepts_class_sharding():
    logits = tp.randn(4, 5)
    labels = tp.tensor([0, 1, 4, 2])
    sharded = tp.distributed.tensor.distribute_tensor(
        logits, tp_mesh(), [Shard(1)]
    )

    expected = tp.nn.functional.cross_entropy(logits, labels)
    with loss_parallel():
        result = tp.nn.functional.cross_entropy(sharded, labels)

    assert isinstance(result, DTensor)
    assert abs(result.item() - expected.item()) < 1e-5


def test_loss_parallel_rejects_a_replicated_input():
    logits = tp.randn(4, 5)
    labels = tp.tensor([0, 1, 4, 2])
    replicated = tp.distributed.tensor.distribute_tensor(
        logits, tp_mesh(), [Replicate()]
    )

    with loss_parallel():
        with pytest.raises(ValueError, match="exactly one mesh dimension"):
            tp.nn.functional.cross_entropy(replicated, labels)


# --- input resharding ------------------------------------------------------


def test_input_reshard_without_a_dimension_is_a_no_op():
    linear = tp.nn.Linear(4, 3)

    assert input_reshard(linear, tp_mesh(), None) is linear
    assert linear._forward_pre_hooks == {}


def test_input_reshard_installs_forward_hooks():
    linear = tp.nn.Linear(4, 3)

    assert input_reshard(linear, tp_mesh(), 0) is linear
    assert len(linear._forward_pre_hooks) == 1
    assert len(linear._forward_hooks) == 1


def test_input_reshard_keeps_backward_working():
    linear = input_reshard(tp.nn.Linear(4, 3), tp_mesh(), 0)
    value = tp.randn(2, 4, requires_grad=True)

    linear(value).sum().backward()

    assert value.grad.shape == (2, 4)
