"""The RPC remote module wrapper."""

import pytest

import tensorplay as tp
from tensorplay.distributed.nn.api import remote_module as rm


class Linear(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = tp.nn.Parameter(tp.zeros((2, 2)))

    def forward(self, value):
        return value + 1


def forward(self):
    return self.module_rref


# --- markers and factories -------------------------------------------------

def test_the_interface_marker_is_set():
    class Interface:
        def forward(self, value):
            return value

    marked = rm.interface(Interface)

    assert marked is Interface
    assert Interface.__tensorplay_interface__ is True


def test_a_module_is_created_and_moved():
    module = rm._create_module(Linear, (), {}, "cpu")

    assert isinstance(module, Linear)
    assert module.weight.device.type == "cpu"


def test_a_factory_must_return_a_module():
    with pytest.raises(ValueError, match="must return a tensorplay.nn.Module"):
        rm._create_module(int, (), {}, "cpu")


def test_parameters_are_wrapped_in_rrefs(monkeypatch):
    module = Linear()
    seen = []

    class RRef:
        def __init__(self, value):
            seen.append(value)
            self.value = value

    monkeypatch.setattr(rm.rpc, "RRef", RRef)

    refs = rm._param_rrefs(_Holder(module), recurse=True)

    assert [ref.value for ref in refs] == [module.weight]


class _Holder:
    def __init__(self, value):
        self._value = value

    def local_value(self):
        return self._value


def test_forwarding_uses_the_local_module():
    holder = _Holder(_Forwarder())

    assert rm._remote_forward(holder, "cpu", False, (2,), {"scale": 3}) == 6


class _Forwarder:
    def forward(self, value, scale=1):
        return value * scale


def test_training_toggles_the_local_module():
    class Trainable:
        def __init__(self):
            self.mode = None

        def train(self, mode):
            self.mode = mode

    trainable = Trainable()

    rm._set_training(_Holder(trainable), False)

    assert trainable.mode is False


def test_using_an_unsupported_method_raises():
    with pytest.raises(ValueError, match="'extra_repr' is not supported"):
        rm._raise_not_supported("extra_repr")


# --- unsupported module surface -------------------------------------------

@pytest.fixture
def detached():
    return object.__new__(rm.RemoteModule)


UNSUPPORTED_CALLS = {
    "register_buffer": ("name", tp.zeros(1)),
    "register_parameter": ("name", None),
    "add_module": ("name", None),
    "apply": (lambda module: None,),
    "cuda": (),
    "ipu": (),
    "xpu": (),
    "cpu": (),
    "type": (tp.float32,),
    "float": (),
    "double": (),
    "half": (),
    "bfloat16": (),
    "to": ("cpu",),
    "register_forward_pre_hook": (None,),
    "register_forward_hook": (None,),
    "state_dict": (),
    "load_state_dict": ({},),
    "named_parameters": (),
    "buffers": (),
    "named_buffers": (),
    "children": (),
    "named_children": (),
    "modules": (),
    "named_modules": (),
    "requires_grad_": (),
    "zero_grad": (),
    "share_memory": (),
    "extra_repr": (),
}


@pytest.mark.parametrize("method", sorted(UNSUPPORTED_CALLS))
def test_the_module_surface_is_not_supported(detached, method):
    with pytest.raises(ValueError, match=f"Method '{method}' is not supported"):
        getattr(detached, method)(*UNSUPPORTED_CALLS[method])


def test_parameters_point_to_remote_parameters(detached):
    with pytest.raises(ValueError, match="Use remote_parameters"):
        detached.parameters()


def test_modules_cannot_be_serialized_directly(detached):
    with pytest.raises(RuntimeError, match="serialized by the RPC pickler"):
        detached.__getstate__()
    with pytest.raises(RuntimeError, match="restored by the RPC pickler"):
        detached.__setstate__({})


# --- initialisation --------------------------------------------------------

class WorkerInfo:
    name = "worker0"


class Options:
    device_maps = {"worker0": {"cuda:0": "cuda:1"}}


class Agent:
    options = Options()


@pytest.fixture
def rpc_agent(monkeypatch):
    monkeypatch.setattr(rm.rpc, "_is_current_rpc_agent_set", lambda: True)
    monkeypatch.setattr(rm.rpc, "get_worker_info", lambda: WorkerInfo())
    monkeypatch.setattr(rm.rpc, "_get_current_rpc_agent", lambda: Agent())


def test_preparation_requires_an_rpc_runtime(monkeypatch, detached):
    monkeypatch.setattr(rm.rpc, "_is_current_rpc_agent_set", lambda: False)

    with pytest.raises(AssertionError, match="initialized RPC runtime"):
        detached._prepare_init("cpu")


def test_preparation_records_the_worker_and_device(rpc_agent, detached):
    moves = detached._prepare_init("worker0/cuda:1")

    assert detached.on == "worker0"
    assert detached.device == "cuda:1"
    assert moves is True
    assert detached.is_device_map_set is True


def test_preparation_defaults_to_the_current_worker(rpc_agent, detached):
    moves = detached._prepare_init("cpu")

    assert detached.on == "worker0"
    assert detached.device == "cpu"
    assert moves is False


def test_preparation_accepts_a_rank(rpc_agent, detached):
    detached._prepare_init("rank:2/cpu")

    assert detached.on == 2


def test_generated_methods_are_bound(rpc_agent, detached):
    detached.module_rref = "rref"
    detached.generated_methods = [forward]

    detached._install_generated_methods()

    assert detached.forward() == "rref"


def test_only_classified_attributes_may_be_pickled(detached):
    detached.on = 0
    detached.device = "cpu"
    detached.is_device_map_set = False
    detached.is_scriptable = False
    detached.generated_methods = []
    detached.module_rref = None

    assert detached._check_attribute_picklability() is None

    detached.unknown_attribute = 1

    with pytest.raises(AttributeError, match="must be explicitly classified"):
        detached._check_attribute_picklability()


# --- construction ----------------------------------------------------------

class FakeFuture:
    def wait(self):
        return None


class FakeInstantiator:
    class Template:
        _generated_methods = [forward]

    @staticmethod
    def instantiate_non_scriptable_remote_module_template():
        return FakeInstantiator.Template

    @staticmethod
    def instantiate_scriptable_remote_module_template(interface, enable_moving):
        FakeInstantiator.scriptable_args = (interface, enable_moving)
        return FakeInstantiator.Template


@pytest.fixture
def fake_rpc(monkeypatch, rpc_agent):
    calls = []

    def remote(worker, function, args):
        calls.append(("remote", worker, function, args))
        return "module-rref"

    def rpc_async(worker, function, args):
        calls.append(("async", worker, function, args))
        return FakeFuture()

    monkeypatch.setattr(rm.rpc, "remote", remote)
    monkeypatch.setattr(rm.rpc, "rpc_async", rpc_async)
    monkeypatch.setattr(rm.instantiator, "instantiate_non_scriptable_remote_module_template", FakeInstantiator.instantiate_non_scriptable_remote_module_template)
    monkeypatch.setattr(rm.instantiator, "instantiate_scriptable_remote_module_template", FakeInstantiator.instantiate_scriptable_remote_module_template)
    return calls


def test_a_non_scriptable_module_is_created_remotely(fake_rpc):
    module = rm.RemoteModule("worker0/cpu", Linear, args=(), kwargs={})

    assert module.is_scriptable is False
    assert module.module_rref == "module-rref"
    assert module.forward() == "module-rref"
    assert fake_rpc[0][0] == "remote"
    assert fake_rpc[0][2] is rm._create_module


def test_a_scriptable_module_instantiates_its_template(fake_rpc):
    class Interface:
        def forward(self, value):
            return value

    scriptable = rm._RemoteModule(
        "worker0/cpu", Linear, _module_interface_cls=Interface
    )

    assert scriptable.is_scriptable is True
    assert FakeInstantiator.scriptable_args == (Interface, False)
    assert [call[0] for call in fake_rpc] == ["async", "remote"]


def test_a_module_can_be_restored_from_an_rref(fake_rpc):
    module = rm.RemoteModule.init_from_module_rref("worker0/cpu", "existing-rref")

    assert module.module_rref == "existing-rref"
    assert module.is_scriptable is False
    assert module.forward() == "existing-rref"


def test_restoring_with_an_interface_marks_it_scriptable(fake_rpc):
    class Interface:
        def forward(self, value):
            return value

    module = rm.RemoteModule.init_from_module_rref(
        "worker0/cuda:0", "existing-rref", _module_interface_cls=Interface
    )

    assert module.is_scriptable is True
    assert FakeInstantiator.scriptable_args == (Interface, True)


# --- pickling --------------------------------------------------------------

class FakeHandle:
    def __init__(self, value):
        self.value = value

    def _serialize(self):
        return ("serialized", self.value)


def populated_module():
    module = object.__new__(rm.RemoteModule)
    module.on = "worker0"
    module.device = "cpu"
    module.is_device_map_set = False
    module.is_scriptable = False
    module.generated_methods = [forward]
    module.module_rref = FakeHandle("rref")
    return module


def test_reducing_a_module_serializes_every_classified_attribute(monkeypatch, capsys):
    module = populated_module()
    module.unclassified = 1

    receiver, values = rm._remote_module_reducer(module)

    assert receiver is rm._remote_module_receiver
    assert values[0] == "worker0"
    assert values[-1] == ("serialized", "rref")
    assert "ignored unclassified RemoteModule attribute 'unclassified'" in capsys.readouterr().err


def test_receiving_rebuilds_the_module(monkeypatch):
    monkeypatch.setattr(
        rm.rpc.RRef, "_deserialize", staticmethod(lambda value: ("restored", value))
    )

    module = rm._remote_module_receiver(
        "worker0", "cpu", False, [], [forward], ("serialized", "rref")
    )

    assert module.on == "worker0"
    assert module.module_rref == ("restored", ("serialized", "rref"))
    assert module.forward() == ("restored", ("serialized", "rref"))
