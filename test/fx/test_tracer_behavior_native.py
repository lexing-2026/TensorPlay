"""What a capture accepts and what it produces.

Tracing runs an ordinary Python callable once with stand-ins for its tensor
arguments, so the capture records exactly the path that call took.  What the
callable is allowed to do on the way (which arguments are specialised away,
which non-tensor values become constants, which shapes a return value may have)
decides what the resulting graph can represent.  The tests below pin those
boundaries and the values that survive them.
"""

import operator

import pytest

import tensorplay as tp
from tensorplay.graph import GraphCaptureError, Tracer, symbolic_trace
from tensorplay.graph.proxy import TraceError


def _scaled_module_input():
    class Model(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = tp.tensor([2.0])

        def forward(self, x):
            return x * self.scale

    return symbolic_trace(Model())


# ---------------------------------------------------------------------------
# Specialised arguments
# ---------------------------------------------------------------------------


def test_a_specialised_dict_argument_leaves_no_placeholder():
    def fn(x, cfg=None):
        return x * cfg["scale"]

    module = Tracer(concrete_args={"cfg": {"scale": 2}}).trace(fn)
    assert [node.name for node in module.graph.placeholders] == ["x"]
    assert list(module.signature.parameters) == ["x"]
    assert tp.allclose(module(tp.tensor([3.0])), tp.tensor([6.0]))


def test_a_specialised_keyword_only_argument_is_inlined():
    def fn(x, *, scale=2):
        return x * scale

    module = Tracer(concrete_args={"scale": 4}).trace(fn)
    assert [node.name for node in module.graph.placeholders] == ["x"]
    assert tp.allclose(module(tp.tensor([2.0])), tp.tensor([8.0]))


def test_an_unknown_specialised_argument_is_reported():
    def fn(x):
        return x

    with pytest.raises(GraphCaptureError, match="not.*parameters"):
        Tracer(concrete_args={"missing": 1}).trace(fn)


def test_a_tensor_attribute_is_captured_as_a_constant():
    module = _scaled_module_input()
    constants = [
        node for node in module.graph.nodes
        if node.op == "get_attr" and str(node.target).startswith("_tensor_constant")
    ]
    assert [node.name for node in constants] == ["_tensor_constant0"]
    # The constant is owned by the module, so it travels with its state.
    assert [name for name, _ in module.named_buffers()] == ["_tensor_constant0"]
    assert list(module.state_dict()) == ["_tensor_constant0"]
    assert tp.allclose(module(tp.tensor([3.0])), tp.tensor([6.0]))


# ---------------------------------------------------------------------------
# Callable shapes
# ---------------------------------------------------------------------------


def test_a_bound_method_can_be_captured():
    class Holder:
        def method(self, x):
            return x * 3

    module = Tracer().trace(Holder().method)
    assert [node.name for node in module.graph.placeholders] == ["x"]
    assert tp.allclose(module(tp.tensor([2.0])), tp.tensor([6.0]))


def test_variadic_callees_are_refused():
    def fn(*args):
        return args[0] + args[1]

    with pytest.raises(GraphCaptureError, match="varargs and varkw"):
        Tracer().trace(fn)


def test_separate_traces_produce_independent_graphs():
    def fn(x):
        return x + 1

    first = Tracer().trace(fn)
    second = Tracer().trace(fn)
    assert first.graph is not second.graph
    assert [node.name for node in first.graph.nodes] == ["x", "add", "output"]
    assert [node.name for node in second.graph.nodes] == ["x", "add", "output"]


def test_signature_defaults_are_kept_for_keyword_parameters():
    def fn(x, y=3, *, z=4):
        return x * y + z

    module = symbolic_trace(fn)
    assert list(module.signature.parameters) == ["x", "y", "z"]
    assert module.signature.parameters["y"].default == 3
    assert module.signature.parameters["z"].default == 4
    assert tp.allclose(module(tp.tensor([1.0])), tp.tensor([7.0]))


# ---------------------------------------------------------------------------
# Return shapes
# ---------------------------------------------------------------------------


def test_a_none_return_becomes_an_empty_output():
    def fn(x):
        return None

    module = Tracer().trace(fn)
    assert [node.op for node in module.graph.nodes] == ["placeholder", "output"]
    assert module(tp.tensor([1.0])) is None


def test_a_dict_return_keeps_its_keys():
    def fn(x):
        return {"a": x + 1, "b": [x - 1, -x]}

    module = Tracer().trace(fn)
    result = module(tp.tensor([2.0]))
    assert sorted(result) == ["a", "b"]
    assert tp.allclose(result["a"], tp.tensor([3.0]))
    assert isinstance(result["b"], list) and len(result["b"]) == 2
    assert tp.allclose(result["b"][0], tp.tensor([1.0]))
    assert tp.allclose(result["b"][1], tp.tensor([-2.0]))


def test_a_list_return_keeps_its_order():
    def fn(x):
        return [x, x * 2]

    module = Tracer().trace(fn)
    first, second = module(tp.tensor([2.0]))
    assert tp.allclose(first, tp.tensor([2.0]))
    assert tp.allclose(second, tp.tensor([4.0]))


def test_a_tuple_return_keeps_its_arity():
    def fn(x):
        return x + 1, x - 1, x * 2

    module = Tracer().trace(fn)
    values = module(tp.tensor([3.0]))
    assert isinstance(values, tuple) and len(values) == 3
    assert tp.allclose(values[0], tp.tensor([4.0]))
    assert tp.allclose(values[2], tp.tensor([6.0]))


def test_a_return_of_one_tensor_is_not_wrapped():
    def fn(x):
        return x * 2

    module = Tracer().trace(fn)
    assert tp.equal(module(tp.tensor([1.0])), tp.tensor([2.0]))


# ---------------------------------------------------------------------------
# Recorded call kinds
# ---------------------------------------------------------------------------


def test_control_flow_on_a_captured_argument_is_refused():
    def fn(x, flag):
        if flag:
            return x + 1
        return x - 1

    with pytest.raises(TraceError, match="control flow"):
        symbolic_trace(fn)


def test_a_specialised_value_decides_the_branch_while_capturing():
    def fn(x, flag):
        if flag:
            return x + 1
        return x - 1

    module = Tracer(concrete_args={"flag": True}).trace(fn)
    assert [node.name for node in module.graph.placeholders] == ["x"]
    recorded = [node.target for node in module.graph.find_nodes(op="call_function")]
    assert recorded == [operator.add]
    assert tp.allclose(module(tp.tensor([1.0])), tp.tensor([2.0]))
