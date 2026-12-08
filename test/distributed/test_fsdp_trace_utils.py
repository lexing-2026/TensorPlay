"""Execution-order tracing for sharded module forwards."""

import functools

import pytest

import tensorplay as tp
from tensorplay.distributed.fsdp import _trace_utils
from tensorplay.graph import Graph, Proxy, Tracer


class _Tracer:
    def __init__(self):
        self.calls = []

    def call_module(self, module, forward, args, kwargs):
        self.calls.append(("module", module))
        return "module-output"

    def create_proxy(self, kind, target, args, kwargs):
        return f"proxy:{kind}"


@pytest.fixture
def tracer():
    return _Tracer()


# --- configuration ---------------------------------------------------------


def test_the_default_tracing_config_creates_a_tracer():
    config = _trace_utils.TracingConfig()

    assert isinstance(config.tracer, Tracer)
    assert config.concrete_args is None


def test_a_supplied_configuration_is_kept():
    tracer = _Tracer()
    config = _trace_utils.TracingConfig(tracer=tracer, concrete_args={"x": 1})

    assert config.tracer is tracer
    assert config.concrete_args == {"x": 1}


# --- execution info --------------------------------------------------------


def test_execution_info_starts_at_the_root():
    module = tp.nn.Linear(2, 2)

    info = _trace_utils._ExecutionInfo(module)

    assert info.curr_module is module
    assert info.module_forward_order == [module]
    assert info.module_to_param_usage_infos == {module: []}
    assert info.param_forward_order == []
    assert info.visited_params == set()


# --- tracer patching -------------------------------------------------------


def test_patching_records_then_restores_the_tracer(tracer):
    module = tp.nn.Linear(2, 2)
    tracing = _trace_utils._ExecOrderTracer(_trace_utils.TracingConfig(tracer))

    with tracing.patch_tracer(tracer, module) as info:
        assert info is tracing.exec_info
        assert isinstance(tracer.call_module, functools.partial)
        assert isinstance(tracer.create_proxy, functools.partial)

    assert tracing.records == [info]
    assert not isinstance(tracer.call_module, functools.partial)
    assert tracer.call_module(module, None, (), {}) == "module-output"


def test_patching_restores_the_tracer_after_an_exception(tracer):
    module = tp.nn.Linear(2, 2)
    tracing = _trace_utils._ExecOrderTracer()

    with pytest.raises(RuntimeError):
        with tracing.patch_tracer(tracer, module):
            raise RuntimeError("stop")

    assert not isinstance(tracer.call_module, functools.partial)
    assert not isinstance(tracer.create_proxy, functools.partial)


def test_resetting_drops_the_records():
    module = tp.nn.Linear(2, 2)
    tracing = _trace_utils._ExecOrderTracer()
    with tracing.patch_tracer(_Tracer(), module):
        pass

    tracing.reset()

    assert tracing.exec_info is None
    assert tracing.records == []


# --- module call recording -------------------------------------------------


def test_a_called_module_is_appended_to_the_forward_order(tracer):
    root = tp.nn.Sequential(tp.nn.Linear(2, 2))
    linear = root[0]
    tracing = _trace_utils._ExecOrderTracer()
    info = _trace_utils._ExecutionInfo(root)

    result = tracing._patched_call_module(
        tracer.call_module, info, linear, None, (), {}
    )

    assert result == "module-output"
    assert info.module_forward_order == [root, linear]
    assert info.curr_module is root
    usage = info.module_to_param_usage_infos[root]
    assert len(usage) == 1
    assert usage[0].module is linear
    assert [name for name, _ in usage[0].named_params] == ["weight", "bias"]


# --- proxy recording -------------------------------------------------------


def test_a_module_proxy_records_the_current_parameters(tracer):
    module = tp.nn.Linear(2, 2)
    info = _trace_utils._ExecutionInfo(module)
    fqn_to_param = dict(module.named_parameters())

    proxy = tracer.create_proxy("call_module", "0", (), {})
    result = _trace_utils._ExecOrderTracer()._patched_create_proxy(
        tracer.create_proxy, info, fqn_to_param, "call_module", "0", (), {}
    )

    assert result == proxy
    assert info.param_forward_order == [module.weight, module.bias]
    assert info.module_to_param_usage_infos[module][0].module is module


def test_a_parameter_proxy_is_recorded_once(tracer):
    module = tp.nn.Linear(2, 2)
    info = _trace_utils._ExecutionInfo(module)
    fqn_to_param = {"weight": module.weight}
    graph = Graph()
    proxy = Proxy(graph.create_node("placeholder", "weight"))

    patched = _trace_utils._ExecOrderTracer()
    patched._patched_create_proxy(
        tracer.create_proxy, info, fqn_to_param, "call_function", None, (proxy,), {}
    )
    patched._patched_create_proxy(
        tracer.create_proxy, info, fqn_to_param, "call_function", None, (proxy,), {}
    )

    assert info.param_forward_order == [module.weight]
    usage = info.module_to_param_usage_infos[module]
    assert len(usage) == 2
    assert usage[0].named_params == [("weight", module.weight)]


def test_create_proxy_retries_without_extra_arguments(tracer):
    module = tp.nn.Linear(2, 2)
    info = _trace_utils._ExecutionInfo(module)
    attempts = []

    def create_proxy(*args):
        attempts.append(len(args))
        if len(args) == 5:
            raise TypeError("too many arguments")
        return "proxy"

    result = _trace_utils._ExecOrderTracer()._patched_create_proxy(
        create_proxy, info, {}, "call_method", None, (), {}, "extra"
    )

    assert result == "proxy"
    assert attempts == [5, 4]


def test_a_non_proxy_argument_records_nothing(tracer):
    module = tp.nn.Linear(2, 2)
    info = _trace_utils._ExecutionInfo(module)

    _trace_utils._ExecOrderTracer()._patched_create_proxy(
        tracer.create_proxy, info, {}, "call_function", None, (3,), {}
    )

    assert info.param_forward_order == []
    assert info.module_to_param_usage_infos[module] == []
