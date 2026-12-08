"""Modules that infer their parameter shapes from the first input.

A lazy module is built without knowing the size of the data it will see: its
parameters and buffers start as ``UninitializedParameter`` /
``UninitializedBuffer`` placeholders whose shape is unknown.  The first
forward pass infers the missing dimensions, materializes the placeholders into
real tensors, drops the initialization hooks, and usually changes the module's
class to the equivalent eager layer.

These tests cover the placeholder contract, the inference itself (linear,
convolution, transposed convolution and the normalizations), and the
interaction with state dicts, pickling and optimizers.
"""

import pickle
import warnings

import pytest

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay.nn.modules.lazy import LazyModuleMixin
from tensorplay.nn.parameter import (
    Buffer,
    UninitializedBuffer,
    UninitializedParameter,
    is_lazy,
)


def _lazy_container():
    class LazyContainer(LazyModuleMixin, nn.Module):
        pass

    return LazyContainer()


CONV_CASES = [
    (nn.Conv1d, nn.LazyConv1d, (4, 3, 10), (8, 3, 2), F.conv1d),
    (nn.Conv2d, nn.LazyConv2d, (4, 3, 6, 7), (8, 3, 2, 2), F.conv2d),
    (nn.Conv3d, nn.LazyConv3d, (4, 3, 5, 6, 7), (8, 3, 2, 2, 2), F.conv3d),
]

TRANSPOSED_CASES = [
    (
        nn.ConvTranspose1d,
        nn.LazyConvTranspose1d,
        (4, 3, 10),
        (3, 8, 2),
        F.conv_transpose1d,
        (11,),
    ),
    (
        nn.ConvTranspose2d,
        nn.LazyConvTranspose2d,
        (4, 3, 5, 5),
        (3, 8, 2, 2),
        F.conv_transpose2d,
        (6, 6),
    ),
    (
        nn.ConvTranspose3d,
        nn.LazyConvTranspose3d,
        (4, 3, 5, 5, 5),
        (3, 8, 2, 2, 2),
        F.conv_transpose3d,
        (6, 6, 6),
    ),
]

NORM_CASES = [
    (nn.BatchNorm1d, nn.LazyBatchNorm1d, (16, 3, 6)),
    (nn.BatchNorm2d, nn.LazyBatchNorm2d, (16, 3, 6, 7)),
    (nn.BatchNorm3d, nn.LazyBatchNorm3d, (16, 3, 6, 7, 8)),
]

INSTANCE_CASES = [
    (nn.InstanceNorm1d, nn.LazyInstanceNorm1d, (16, 3, 6)),
    (nn.InstanceNorm2d, nn.LazyInstanceNorm2d, (16, 3, 6, 7)),
    (nn.InstanceNorm3d, nn.LazyInstanceNorm3d, (16, 3, 6, 7, 8)),
]


# ---------------------------------------------------------------------------
# the placeholder tensors
# ---------------------------------------------------------------------------


def test_uninitialized_parameter_has_no_shape():
    parameter = UninitializedParameter()

    with pytest.raises(RuntimeError, match="uninitialized"):
        parameter.shape


def test_uninitialized_buffer_has_no_shape():
    buffer = UninitializedBuffer()

    with pytest.raises(RuntimeError, match="uninitialized"):
        buffer.shape


def test_uninitialized_tensor_cannot_share_memory():
    with pytest.raises(RuntimeError, match="share memory"):
        UninitializedParameter().share_memory_()
    with pytest.raises(RuntimeError, match="share memory"):
        UninitializedBuffer().share_memory_()


def test_materialize_creates_a_tensor_of_the_requested_shape():
    parameter = UninitializedParameter()

    parameter.materialize((3, 4))

    assert tuple(parameter.shape) == (3, 4)
    assert parameter.dtype == tp.get_default_dtype()


def test_materialize_follows_the_module_dtype():
    module = _lazy_container()
    module.register_parameter("test_param", UninitializedParameter())
    module.half()

    module.test_param.materialize(5)

    assert module.test_param.dtype == tp.float16


def test_is_lazy_recognises_the_placeholders():
    assert is_lazy(UninitializedParameter()) is True
    assert is_lazy(UninitializedBuffer()) is True
    assert is_lazy(tp.ones(3)) is False
    assert is_lazy(nn.Parameter(tp.ones(3))) is False


def test_placeholders_print_without_data():
    assert repr(UninitializedParameter()) == "<UninitializedParameter>"
    assert repr(UninitializedBuffer()) == "<UninitializedBuffer>"


def test_arithmetic_on_a_placeholder_raises():
    parameter = UninitializedParameter()

    for operation in (
        lambda: parameter + parameter,
        lambda: parameter - parameter,
        lambda: parameter * 2,
        lambda: 2 * parameter,
        lambda: parameter / 2,
        lambda: -parameter,
        lambda: parameter @ parameter,
        lambda: parameter.clone(),
    ):
        with pytest.raises(ValueError, match="uninitialized parameter"):
            operation()


# ---------------------------------------------------------------------------
# the lazy module contract
# ---------------------------------------------------------------------------


def test_has_uninitialized_params_sees_parameters():
    module = _lazy_container()
    module.register_parameter("test_param", UninitializedParameter())

    assert module.has_uninitialized_params() is True

    module.test_param.materialize((5, 5))

    assert module.has_uninitialized_params() is False


def test_has_uninitialized_params_sees_buffers():
    module = _lazy_container()
    module.test_buffer = UninitializedBuffer()

    assert module.has_uninitialized_params() is True

    module.test_buffer.materialize((2,))

    assert module.has_uninitialized_params() is False


def test_state_dict_keeps_the_placeholders():
    module = _lazy_container()
    module.register_parameter("test_param", UninitializedParameter())

    state = module.state_dict()

    assert isinstance(state["test_param"], UninitializedParameter)


def test_loading_a_materialized_state_fills_the_placeholders():
    lazy = _lazy_container()
    lazy.register_parameter("test_param", UninitializedParameter())
    ready = _lazy_container()
    ready.register_parameter("test_param", nn.Parameter(tp.ones(5, 5)))

    lazy.load_state_dict(ready.state_dict())

    assert lazy.has_uninitialized_params() is False
    assert bool((lazy.test_param == tp.ones(5, 5)).all())


def test_loading_a_placeholder_into_a_materialized_module_raises():
    lazy = _lazy_container()
    lazy.register_parameter("test_param", UninitializedParameter())
    ready = _lazy_container()
    ready.register_parameter("test_param", nn.Parameter(tp.ones(5, 5)))

    with pytest.raises(RuntimeError, match="uninitialized"):
        ready.load_state_dict(lazy.state_dict())


def test_a_lazy_module_runs_its_pre_forward_hooks():
    class Identity(LazyModuleMixin, nn.Module):
        def initialize_parameters(self, input):
            return None

        def forward(self, input):
            return input

    module = Identity()
    module.register_forward_pre_hook(lambda module, inputs: inputs[0] + 1)

    assert module(tp.zeros(2, 2)).tolist() == [[1.0, 1.0], [1.0, 1.0]]


def test_a_lazy_module_runs_its_forward_hooks():
    class Identity(LazyModuleMixin, nn.Module):
        def initialize_parameters(self, input):
            return None

        def forward(self, input):
            return input

    module = Identity()
    module.register_forward_hook(lambda module, inputs, output: inputs[0] + 1)

    assert module(tp.zeros(2, 2)).tolist() == [[1.0, 1.0], [1.0, 1.0]]


def test_share_memory_is_rejected_while_lazy():
    module = _lazy_container()
    module.register_parameter("test_param", UninitializedParameter())

    with pytest.raises(RuntimeError, match="share memory"):
        module.share_memory()


# ---------------------------------------------------------------------------
# LazyLinear
# ---------------------------------------------------------------------------


def test_lazy_linear_starts_withplaceholders():
    module = nn.LazyLinear(10)

    assert isinstance(module.weight, UninitializedParameter)
    assert isinstance(module.bias, UninitializedParameter)
    assert module.has_uninitialized_params() is True


def test_lazy_linear_infers_the_input_width():
    module = nn.LazyLinear(10)
    inputs = tp.ones(5, 5)

    output = module(inputs)

    assert isinstance(module, nn.Linear)
    assert not isinstance(module, nn.LazyLinear)
    assert module.in_features == 5
    assert tuple(module.weight.shape) == (10, 5)
    assert tuple(module.bias.shape) == (10,)
    assert tuple(output.shape) == (5, 10)
    assert not isinstance(module.weight, UninitializedParameter)
    assert not isinstance(module.bias, UninitializedParameter)


def test_lazy_linear_matches_the_functional_form():
    module = nn.LazyLinear(10)
    inputs = tp.ones(5, 5)

    output = module(inputs)

    assert bool((F.linear(inputs, module.weight, module.bias) == output).all())


def test_lazy_linear_keeps_its_weights_after_initialization():
    module = nn.LazyLinear(10)
    inputs = tp.ones(5, 5)
    first = module(inputs)
    weights = module.weight.clone()

    second = module(inputs)

    assert bool((module.weight == weights).all())
    assert bool((first == second).all())


def test_lazy_linear_without_bias():
    module = nn.LazyLinear(10, bias=False)

    output = module(tp.ones(3, 4))

    assert module.bias is None
    assert tuple(module.weight.shape) == (10, 4)
    assert tuple(output.shape) == (3, 10)


def test_lazy_linear_loads_an_initialized_state_without_switching_class():
    ready = nn.Linear(5, 10)
    lazy = nn.LazyLinear(10)

    lazy.load_state_dict(ready.state_dict())

    assert lazy.has_uninitialized_params() is False
    assert isinstance(lazy, nn.LazyLinear)
    assert tuple(lazy.weight.shape) == (10, 5)
    assert bool((lazy.weight == ready.weight).all())


def test_lazy_linear_switches_class_after_loading_and_forwarding():
    ready = nn.Linear(5, 10)
    lazy = nn.LazyLinear(10)
    lazy.load_state_dict(ready.state_dict())

    lazy(tp.ones(3, 5))

    assert isinstance(lazy, nn.Linear)
    assert lazy.in_features == 5


def test_lazy_linear_pickle_before_initialization():
    revived = pickle.loads(pickle.dumps(nn.LazyLinear(10)))

    assert isinstance(revived, nn.LazyLinear)
    assert isinstance(revived.weight, UninitializedParameter)
    assert isinstance(revived.bias, UninitializedParameter)


def test_lazy_linear_pickle_after_initialization():
    module = nn.LazyLinear(10)
    module(tp.ones(5, 5))

    revived = pickle.loads(pickle.dumps(module))

    assert isinstance(revived, nn.Linear)
    assert not isinstance(revived, nn.LazyLinear)
    assert not isinstance(revived.weight, UninitializedParameter)
    assert tuple(revived.weight.shape) == (10, 5)


def test_chained_lazy_linears_infer_successive_shapes():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.LazyLinear(15)
            self.second = nn.LazyLinear(10)

        def forward(self, value):
            return self.second(self.first(value))

    net = Net()
    net(tp.ones(5, 10))

    assert tuple(net.first.weight.shape) == (15, 10)
    assert tuple(net.first.bias.shape) == (15,)
    assert tuple(net.second.weight.shape) == (10, 15)
    assert tuple(net.second.bias.shape) == (10,)


def test_lazy_linear_rejects_precision_transforms_that_do_not_apply():
    module = nn.LazyLinear(10)
    with pytest.raises(ValueError, match="have uninitialized parameters"):
        tp.nn.utils.weight_norm(module)

    module = nn.LazyLinear(10)
    with pytest.raises(ValueError, match="have uninitialized parameters"):
        tp.nn.utils.spectral_norm(module)


def test_an_optimizer_keeps_the_parameter_object():
    module = nn.LazyLinear(5)
    optimizer = tp.optim.SGD(module.parameters(), lr=0.1)
    before = optimizer.param_groups[0]["params"][0]

    module(tp.ones(2, 4))

    after = optimizer.param_groups[0]["params"][0]
    assert before is after
    assert isinstance(after, nn.Parameter)
    assert not isinstance(after, UninitializedParameter)


# ---------------------------------------------------------------------------
# lazy convolutions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "eager_cls,lazy_cls,shape,weight_shape,function",
    CONV_CASES,
    ids=["conv1d", "conv2d", "conv3d"],
)
def test_lazy_convolution_infers_the_channel_count(
    eager_cls, lazy_cls, shape, weight_shape, function
):
    module = lazy_cls(8, 2)
    inputs = tp.ones(*shape)

    output = module(inputs)

    assert isinstance(module, eager_cls)
    assert not isinstance(module, lazy_cls)
    assert tuple(module.weight.shape) == weight_shape
    assert tuple(module.bias.shape) == (8,)
    assert module.in_channels == shape[1]

    expected = function(inputs, module.weight, module.bias)
    assert bool((expected == output).all())


@pytest.mark.parametrize(
    "eager_cls,lazy_cls,shape,weight_shape,function",
    CONV_CASES,
    ids=["conv1d", "conv2d", "conv3d"],
)
def test_lazy_convolution_keeps_its_weights(
    eager_cls, lazy_cls, shape, weight_shape, function
):
    module = lazy_cls(8, 2)
    inputs = tp.ones(*shape)
    first = module(inputs)
    weights = module.weight.clone()

    second = module(inputs)

    assert bool((module.weight == weights).all())
    assert bool((first == second).all())


@pytest.mark.parametrize(
    "eager_cls,lazy_cls,shape,weight_shape,function,output_size",
    TRANSPOSED_CASES,
    ids=["conv_transpose1d", "conv_transpose2d", "conv_transpose3d"],
)
def test_lazy_transposed_convolution_infers_both_channel_counts(
    eager_cls, lazy_cls, shape, weight_shape, function, output_size
):
    module = lazy_cls(8, 2)
    inputs = tp.ones(*shape)

    output = module(inputs, output_size=output_size)

    assert isinstance(module, eager_cls)
    assert tuple(module.weight.shape) == weight_shape
    assert tuple(module.output_padding) == tuple(0 for _ in output_size)
    assert tuple(output.shape[2:]) == output_size


def test_lazy_convolution_without_bias():
    module = nn.LazyConv2d(8, 2, bias=False)

    output = module(tp.ones(4, 3, 5, 5))

    assert module.bias is None
    assert tuple(module.weight.shape) == (8, 3, 2, 2)
    assert tuple(output.shape) == (4, 8, 4, 4)


def test_lazy_convolution_rejects_the_wrong_number_of_dimensions():
    with pytest.raises(RuntimeError, match="unbatched"):
        nn.LazyConv2d(8, 2)(tp.ones(4, 3))


def test_lazy_convolution_checks_channel_divisibility():
    with pytest.raises(ValueError, match="in_channels must be divisible"):
        nn.LazyConv2d(8, 2, groups=2)(tp.ones(4, 5, 6, 6))


def test_lazy_convolution_pickle_round_trip():
    before = pickle.loads(pickle.dumps(nn.LazyConv2d(8, 2)))
    assert isinstance(before, nn.LazyConv2d)
    assert isinstance(before.weight, UninitializedParameter)

    module = nn.LazyConv2d(8, 2)
    module(tp.ones(4, 3, 5, 5))
    after = pickle.loads(pickle.dumps(module))

    assert isinstance(after, nn.Conv2d)
    assert not isinstance(after.weight, UninitializedParameter)
    assert tuple(after.weight.shape) == (8, 3, 2, 2)


def test_lazy_convolution_loads_an_eager_state_dict():
    ready = nn.Conv2d(3, 8, 2)
    lazy = nn.LazyConv2d(8, 2)

    lazy.load_state_dict(ready.state_dict())

    assert lazy.has_uninitialized_params() is False
    assert isinstance(lazy, nn.LazyConv2d)
    assert tuple(lazy.weight.shape) == (8, 3, 2, 2)
    assert tuple(lazy.bias.shape) == (8,)
    assert bool((lazy.weight == ready.weight).all())


# ---------------------------------------------------------------------------
# lazy normalizations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "eager_cls,lazy_cls,shape", NORM_CASES, ids=["batchnorm1d", "batchnorm2d", "batchnorm3d"]
)
@pytest.mark.parametrize("affine", [False, True], ids=["plain", "affine"])
@pytest.mark.parametrize(
    "track_running_stats", [False, True], ids=["no_stats", "stats"]
)
def test_lazy_batchnorm_matches_the_eager_module(
    eager_cls, lazy_cls, shape, affine, track_running_stats
):
    module = lazy_cls(affine=affine, track_running_stats=track_running_stats)
    inputs = tp.ones(*shape)

    if affine:
        assert isinstance(module.weight, UninitializedParameter)
        assert isinstance(module.bias, UninitializedParameter)
    if track_running_stats:
        assert isinstance(module.running_mean, UninitializedBuffer)

    output = module(inputs)

    assert isinstance(module, eager_cls)
    assert not isinstance(module, lazy_cls)

    reference = eager_cls(
        shape[1], affine=affine, track_running_stats=track_running_stats
    )
    assert tp.allclose(output, reference(inputs))
    if reference.weight is not None:
        assert tuple(module.weight.shape) == tuple(reference.weight.shape)
    if reference.running_mean is not None:
        assert tuple(module.running_mean.shape) == tuple(reference.running_mean.shape)


@pytest.mark.parametrize(
    "eager_cls,lazy_cls,shape",
    INSTANCE_CASES,
    ids=["instancenorm1d", "instancenorm2d", "instancenorm3d"],
)
@pytest.mark.parametrize("affine", [False, True], ids=["plain", "affine"])
@pytest.mark.parametrize(
    "track_running_stats", [False, True], ids=["no_stats", "stats"]
)
def test_lazy_instancenorm_matches_the_eager_module(
    eager_cls, lazy_cls, shape, affine, track_running_stats
):
    module = lazy_cls(affine=affine, track_running_stats=track_running_stats)
    inputs = tp.ones(*shape)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        output = module(inputs)

    assert isinstance(module, eager_cls)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference = eager_cls(
            shape[1], affine=affine, track_running_stats=track_running_stats
        )
        expected = reference(inputs)
    assert tp.allclose(output, expected)


def test_lazy_batchnorm_accepts_keyword_input():
    module = nn.LazyBatchNorm2d()

    output = module(input=tp.ones(16, 3, 6, 7))

    assert isinstance(module, nn.BatchNorm2d)
    assert tuple(output.shape) == (16, 3, 6, 7)


def test_lazy_batchnorm_loads_an_eager_state_dict():
    ready = nn.BatchNorm1d(10)
    lazy = nn.LazyBatchNorm1d(affine=True, track_running_stats=True)

    lazy.load_state_dict(ready.state_dict())

    assert lazy.has_uninitialized_params() is False
    assert tuple(lazy.weight.shape) == (10,)
    assert tuple(lazy.bias.shape) == (10,)
    assert tuple(lazy.running_mean.shape) == (10,)
    assert tuple(lazy.running_var.shape) == (10,)


def test_a_materialized_module_rejects_an_uninitialized_state():
    lazy = nn.LazyBatchNorm1d()

    with pytest.raises(RuntimeError, match="uninitialized"):
        nn.BatchNorm1d(10).load_state_dict(lazy.state_dict())


def test_lazy_batchnorm_pickle_round_trip():
    before = pickle.loads(pickle.dumps(nn.LazyBatchNorm2d()))
    assert isinstance(before, nn.LazyBatchNorm2d)
    assert isinstance(before.weight, UninitializedParameter)

    module = nn.LazyBatchNorm2d()
    module(tp.ones(4, 3, 5, 5))
    after = pickle.loads(pickle.dumps(module))

    assert isinstance(after, nn.BatchNorm2d)
    assert not isinstance(after.weight, UninitializedParameter)
    assert tuple(after.weight.shape) == (3,)
