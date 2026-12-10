"""Node-by-node execution and symbolic transformation.

An interpreter walks a recorded graph in order, resolving each node's inputs
from the values already computed for the nodes before it.  The tests below
cover how arguments reach the graph (positionally, by keyword, by default, and
in a mutable boxed list), what happens to computed values as the walk moves on,
where dispatch can be redirected, and how a transformation produces a new
graph module from the same walk.
"""

import inspect
import operator

import pytest

import tensorplay as tp
from tensorplay.graph import (
    Graph,
    GraphCaptureError,
    GraphModule,
    Interpreter,
    Transformer,
    symbolic_trace,
)


def _graph_module(graph, root=None, params=("x",)):
    signature = inspect.Signature(
        [
            inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for name in params
        ]
    )
    return GraphModule(root, graph, signature)


def _neg_graph(name="x"):
    graph = Graph()
    x = graph.placeholder(name)
    out = graph.call_function(operator.neg, (x,))
    graph.output(out)
    return graph


def _two_input_graph():
    graph = Graph()
    x = graph.placeholder("x")
    y = graph.placeholder("y")
    mul = graph.call_function(operator.mul, (x, y))
    add = graph.call_function(operator.add, (mul, 1))
    graph.output(add)
    return graph


class Recorder:
    """An operation driver that answers the kinds it was configured for."""

    def __init__(self):
        self.seen = []

    def call_function(self, target, args, kwargs):
        self.seen.append(target)
        return "handled"


# ---------------------------------------------------------------------------
# Plain execution
# ---------------------------------------------------------------------------


def test_run_agrees_with_eager_execution():
    def fn(x, y):
        return x * y + 1

    module = symbolic_trace(fn)
    x, y = tp.tensor([1.0, 2.0]), tp.tensor([3.0, 4.0])
    assert tp.allclose(Interpreter(module).run(x, y), fn(x, y))


def test_run_returns_the_output_value_for_a_multi_node_graph():
    module = _graph_module(_two_input_graph(), params=("x", "y"))
    result = Interpreter(module).run(tp.tensor([2.0]), tp.tensor([5.0]))
    assert tp.allclose(result, tp.tensor([11.0]))


def test_values_are_released_as_the_walk_moves_past_them():
    module = _graph_module(_two_input_graph(), params=("x", "y"))
    collecting = Interpreter(module)
    collecting.run(tp.tensor([2.0]), tp.tensor([5.0]))
    assert len(collecting.env) == 1  # only the output node's value survives

    keeping = Interpreter(module, garbage_collect_values=False)
    keeping.run(tp.tensor([2.0]), tp.tensor([5.0]))
    assert len(keeping.env) == len(list(module.graph.nodes))


# ---------------------------------------------------------------------------
# How arguments arrive
# ---------------------------------------------------------------------------


def test_keyword_arguments_bind_by_placeholder_name():
    graph = _two_input_graph()
    module = _graph_module(graph, params=("x", "y"))
    result = Interpreter(module).run(x=tp.tensor([4.0]), y=tp.tensor([2.0]))
    assert tp.allclose(result, tp.tensor([9.0]))


def test_placeholder_defaults_stand_in_for_missing_arguments():
    def fn(x, y=2.0):
        return x * y

    module = symbolic_trace(fn)
    placeholders = module.graph.placeholders
    assert [p.name for p in placeholders] == ["x", "y"]
    assert placeholders[1].meta["default"] == 2.0

    result = Interpreter(module).run(tp.tensor([3.0]))
    assert tp.allclose(result, tp.tensor([6.0]))


def test_star_placeholder_collects_the_remaining_arguments():
    graph = Graph()
    rest = graph.placeholder("*args")
    out = graph.call_function(len, (rest,))
    graph.output(out)

    result = Interpreter(_graph_module(graph, params=())).run(
        tp.tensor([1.0]), tp.tensor([2.0])
    )
    assert result == 2


def test_missing_positional_argument_names_the_parameter():
    module = _graph_module(_neg_graph(), params=("x",))
    with pytest.raises(RuntimeError, match="missing positional argument for parameter 'x'"):
        Interpreter(module).run()


def test_boxed_run_binds_positionally_and_clears_the_list():
    module = _graph_module(_two_input_graph(), params=("x", "y"))
    values = [tp.tensor([2.0]), tp.tensor([3.0])]
    result = Interpreter(module).boxed_run(values)
    assert tp.allclose(result, tp.tensor([7.0]))
    assert values == []


def test_boxed_run_reports_missing_and_extra_arguments():
    module = _graph_module(_two_input_graph(), params=("x", "y"))
    interpreter = Interpreter(module)
    with pytest.raises(RuntimeError, match="expected 2 arguments.*missing"):
        interpreter.boxed_run([tp.tensor([1.0])])
    with pytest.raises(RuntimeError, match="expected 2 arguments.*extra"):
        interpreter.boxed_run([tp.tensor([1.0]), tp.tensor([2.0]), tp.tensor([3.0])])


def test_initial_environment_supplies_a_placeholder_value():
    graph = _neg_graph()
    module = _graph_module(graph)
    placeholder = graph.placeholders[0]
    result = Interpreter(module).run(
        initial_env={placeholder: tp.tensor([5.0])}
    )
    assert tp.allclose(result, tp.tensor([-5.0]))


def test_initial_environment_value_for_the_output_short_circuits_the_walk():
    graph = _neg_graph()
    module = _graph_module(graph)
    output = graph.output_node
    result = Interpreter(module).run(
        tp.tensor([5.0]), initial_env={output: tp.tensor([9.0])}
    )
    assert tp.allclose(result, tp.tensor([9.0]))


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def test_run_node_can_be_overridden_for_one_operation():
    class NegateAsAbs(Interpreter):
        def run_node(self, node):
            if node.target is operator.neg:
                args, _ = self.fetch_args_kwargs_from_env(node)
                return args[0]
            return super().run_node(node)

    module = _graph_module(_neg_graph())
    assert tp.allclose(NegateAsAbs(module).run(tp.tensor([2.0])), tp.tensor([2.0]))


def test_handler_answers_the_kinds_it_is_given():
    module = _graph_module(_neg_graph())
    recorder = Recorder()
    result = Interpreter(module, handler=recorder).run(tp.tensor([2.0]))
    assert result == "handled"
    assert recorder.seen == [operator.neg]


def test_handler_is_not_asked_about_other_kinds():
    module = _graph_module(_neg_graph())
    recorder = Recorder()
    result = Interpreter(
        module, handler=recorder, handler_ops=("placeholder",)
    ).run(tp.tensor([2.0]))
    assert recorder.seen == []
    assert tp.allclose(result, tp.tensor([-2.0]))


def test_handler_that_declines_falls_back_to_the_graph():
    class Silent:
        pass

    module = _graph_module(_neg_graph())
    assert tp.allclose(
        Interpreter(module, handler=Silent()).run(tp.tensor([2.0])),
        tp.tensor([-2.0]),
    )


def test_operation_hooks_can_be_swapped_on_the_instance():
    class SwapMultiply(Interpreter):
        def call_function(self, target, args, kwargs):
            if target is operator.mul:
                return args[0] + args[1]
            return super().call_function(target, args, kwargs)

    module = _graph_module(_two_input_graph(), params=("x", "y"))
    result = SwapMultiply(module).run(tp.tensor([2.0]), tp.tensor([5.0]))
    assert tp.allclose(result, tp.tensor([8.0]))


# ---------------------------------------------------------------------------
# Failure reporting
# ---------------------------------------------------------------------------


def test_failure_names_the_node_and_keeps_the_original_traceback():
    graph = Graph()
    x = graph.placeholder("x")
    boom = graph.call_function(operator.floordiv, (1, 0))
    graph.output(boom)
    module = _graph_module(graph)

    with pytest.raises(ZeroDivisionError) as info:
        Interpreter(module).run(tp.tensor([1.0]))
    message = str(info.value)
    assert "While executing" in message
    assert "call_function" in message


def test_key_error_is_reported_as_a_runtime_error():
    graph = Graph()
    x = graph.placeholder("x")
    lookup = graph.call_function(operator.getitem, ({}, "missing"))
    graph.output(lookup)
    module = _graph_module(graph)

    with pytest.raises(RuntimeError) as info:
        Interpreter(module).run(tp.tensor([1.0]))
    assert "While executing" in str(info.value)


def test_extra_traceback_can_be_turned_off():
    graph = Graph()
    x = graph.placeholder("x")
    boom = graph.call_function(operator.floordiv, (1, 0))
    graph.output(boom)
    module = _graph_module(graph)

    interpreter = Interpreter(module)
    interpreter.extra_traceback = False
    with pytest.raises(ZeroDivisionError):
        interpreter.run(tp.tensor([1.0]))


def test_missing_attribute_is_reported_by_name():
    graph = Graph()
    graph.placeholder("x")
    attr = graph.get_attr("nope.weight")
    graph.output(attr)
    module = _graph_module(graph)

    with pytest.raises(RuntimeError, match="missing attribute 'nope.weight'"):
        Interpreter(module).run(tp.tensor([1.0]))


def test_missing_attribute_is_reported_against_a_plain_root():
    graph = Graph()
    graph.placeholder("x")
    attr = graph.get_attr("nope")
    graph.output(attr)

    class Root:
        pass

    with pytest.raises(RuntimeError, match="missing attribute 'nope'"):
        Interpreter(Root(), graph=graph).run(tp.tensor([1.0]))


def test_map_nodes_to_values_reports_an_unavailable_value():
    graph = _neg_graph()
    module = _graph_module(graph)
    interpreter = Interpreter(module)
    interpreter.env = {}
    neg = graph.nodes[1]
    with pytest.raises(RuntimeError, match="references an unavailable value"):
        interpreter.map_nodes_to_values((neg,), graph.output_node)


def test_targets_are_validated_by_the_operation_hooks():
    module = _graph_module(_neg_graph())
    interpreter = Interpreter(module)
    with pytest.raises(TypeError, match="placeholder target must be a string"):
        interpreter.placeholder(3, (), {})
    with pytest.raises(TypeError, match="get_attr target must be a string"):
        interpreter.get_attr(3, (), {})
    with pytest.raises(TypeError, match="call_function target is not callable"):
        interpreter.call_function(3, (), {})
    with pytest.raises(TypeError, match="call_method target must be a string"):
        interpreter.call_method(3, (), {})
    with pytest.raises(TypeError, match="call_module target must be a string"):
        interpreter.call_module(3, (), {})


def test_call_method_without_a_receiver_is_refused():
    graph = Graph()
    graph.placeholder("x")
    graph.call_method("relu", ())
    graph.output(graph.placeholders[0])

    # The generated function cannot name a receiver, so the module refuses to
    # build; the operation hook refuses the same call on its own.
    with pytest.raises(GraphCaptureError, match="no receiver"):
        _graph_module(graph)

    interpreter = Interpreter(object(), graph=graph)
    with pytest.raises(RuntimeError, match="no receiver"):
        interpreter.call_method("relu", (), {})


def test_output_node_must_hold_exactly_one_value():
    graph = Graph()
    x = graph.placeholder("x")
    graph.create_node("output", "output", (x, x))
    module = _graph_module(graph)
    with pytest.raises(RuntimeError, match="exactly one value"):
        Interpreter(module).run(tp.tensor([1.0]))


def test_call_module_runs_the_named_child():
    body = tp.nn.Linear(2, 2)

    graph = Graph()
    x = graph.placeholder("x")
    out = graph.call_module("body", (x,))
    graph.output(out)
    module = _graph_module(graph, root={"body": body})

    x = tp.tensor([1.0, 2.0])
    assert tp.allclose(Interpreter(module).run(x), body(x))


# ---------------------------------------------------------------------------
# Transformation
# ---------------------------------------------------------------------------


def test_transformation_preserves_the_graph_it_walks():
    def fn(x, y):
        return x * y + 1

    module = symbolic_trace(fn)
    transformed = Transformer(module).transform()

    before = [(node.op, node.name) for node in module.graph.nodes]
    after = [(node.op, node.name) for node in transformed.graph.nodes]
    assert after == before
    x, y = tp.tensor([1.0, 2.0]), tp.tensor([3.0, 4.0])
    assert tp.allclose(transformed(x, y), module(x, y))


def test_transformation_can_replace_one_operation():
    class MultiplyAsAdd(Transformer):
        def call_function(self, target, args, kwargs):
            if target is operator.mul:
                return super().call_function(operator.add, args, kwargs)
            return super().call_function(target, args, kwargs)

    def fn(x, y):
        return x * y

    module = symbolic_trace(fn)
    transformed = MultiplyAsAdd(module).transform()
    targets = [node.target for node in transformed.graph.nodes if node.op == "call_function"]
    assert targets == [operator.add]
    result = transformed(tp.tensor([2.0]), tp.tensor([5.0]))
    assert tp.allclose(result, tp.tensor([7.0]))


def test_transformation_keeps_child_module_calls():
    body = tp.nn.Linear(2, 2)

    graph = Graph()
    x = graph.placeholder("x")
    out = graph.call_module("body", (x,))
    graph.output(out)
    module = _graph_module(graph, root={"body": body})

    transformed = Transformer(module).transform()
    calls = [node for node in transformed.graph.nodes if node.op == "call_module"]
    assert [node.target for node in calls] == ["body"]
    x = tp.tensor([1.0, 2.0])
    assert tp.allclose(transformed(x), module(x))


def test_transformation_carries_metadata_and_annotations():
    graph = Graph()
    x = graph.placeholder("x")
    neg = graph.call_function(operator.neg, (x,))
    graph.output(neg)
    neg.meta["val"] = "shape-hint"
    neg.type = tp.Tensor

    transformed = Transformer(_graph_module(graph)).transform()
    neg_after = transformed.graph.nodes[1]
    assert neg_after.meta["val"] == "shape-hint"
    assert neg_after.type is tp.Tensor


def test_transformation_keeps_positional_defaults():
    def fn(x, y=2.0):
        return x * y

    module = symbolic_trace(fn)
    transformed = Transformer(module).transform()
    assert [p.name for p in transformed.graph.placeholders] == ["x", "y"]
    assert transformed.graph.placeholders[1].meta["default"] == 2.0
    assert tp.allclose(transformed(tp.tensor([3.0])), tp.tensor([6.0]))


def test_transformation_keeps_multi_value_outputs():
    def fn(x):
        return x + 1, x - 1

    module = symbolic_trace(fn)
    transformed = Transformer(module).transform()
    x = tp.tensor([2.0, 4.0])
    before = module(x)
    after = transformed(x)
    assert isinstance(after, tuple) and len(after) == 2
    assert all(tp.allclose(left, right) for left, right in zip(before, after))


def test_transformation_preserves_codegen():
    def fn(x):
        return -x

    module = symbolic_trace(fn)
    transformed = Transformer(module).transform()
    assert type(transformed.graph._codegen) is type(module.graph._codegen)
    assert "def forward" in transformed.code
