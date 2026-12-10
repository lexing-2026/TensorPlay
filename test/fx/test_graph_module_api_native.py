"""The module a graph becomes.

A graph module owns its graph, the values the graph reads from outside it, and
the lifecycle around running that graph: registration of parameters and child
modules, generated code, forward hooks, copying, and exporting the module to a
folder.  The tests below build modules from a graph directly so each behaviour
is observed on its own rather than through a capture.
"""

import copy
import importlib.util
import operator

import pytest

import tensorplay as tp
from tensorplay.graph import Graph, GraphCaptureError, GraphModule


def _linear_graph():
    graph = Graph()
    x = graph.placeholder("x")
    weight = graph.get_attr("weight")
    bias = graph.get_attr("bias")
    out = graph.call_function(tp.nn.functional.linear, (x, weight, bias))
    graph.output(out)
    return graph


def _linear_module(linear=None):
    linear = tp.nn.Linear(2, 3) if linear is None else linear
    return GraphModule({"weight": linear.weight, "bias": linear.bias}, _linear_graph())


def _neg_module():
    graph = Graph()
    x = graph.placeholder("x")
    out = graph.call_function(operator.neg, (x,))
    graph.output(out)
    return GraphModule(None, graph)


# ---------------------------------------------------------------------------
# Generated code
# ---------------------------------------------------------------------------


def test_generated_code_names_the_requested_forward():
    module = _neg_module()
    assert "def forward(self, x)" in module.code
    readable = module.print_readable(print_output=False)
    assert readable.startswith("class GraphModule(Module):")
    assert "def forward(self, x)" in readable


def test_module_text_points_at_the_readable_form():
    module = _neg_module()
    text = str(module)
    assert text.startswith("GraphModule(")
    assert text.splitlines()[-1].endswith("# use print_readable() for graph details")


def test_an_edited_graph_runs_before_its_code_is_regenerated():
    graph = Graph()
    x = graph.placeholder("x")
    first = graph.call_function(operator.abs, (x,))
    graph.output(first)
    module = GraphModule(None, graph)

    value = tp.tensor([-2.0])
    assert tp.allclose(module(value), tp.tensor([2.0]))

    added = graph.call_function(operator.neg, (first,))
    graph.output(added)
    assert tp.allclose(module(value), tp.tensor([-2.0]))
    assert "neg" not in module.code

    module.recompile()
    assert "neg" in module.code
    assert tp.allclose(module(value), tp.tensor([-2.0]))


# ---------------------------------------------------------------------------
# Forward hooks
# ---------------------------------------------------------------------------


def test_pre_hooks_see_the_caller_arguments_in_registration_order():
    module = _neg_module()
    seen = []
    module.register_forward_pre_hook(lambda model, args: seen.append(("first", args[0].shape)))
    module.register_forward_pre_hook(
        lambda model, args: seen.append(("prepended", args[0].shape)), prepend=True
    )
    module.register_forward_pre_hook(lambda model, args: seen.append(("last", args[0].shape)))

    module(tp.randn(2, 3))
    assert [entry[0] for entry in seen] == ["prepended", "first", "last"]


def test_pre_hooks_can_read_keyword_arguments():
    module = _neg_module()
    seen = []
    module.register_forward_pre_hook(
        lambda model, args, kwargs: seen.append(tuple(kwargs)), with_kwargs=True
    )
    module(x=tp.ones(1))
    assert seen == [("x",)]


def test_forward_hooks_see_the_output():
    module = _neg_module()
    seen = []
    module.register_forward_hook(
        lambda model, args, output: seen.append(float(output.sum()))
    )
    module(tp.tensor([1.0, 2.0]))
    assert seen == [-3.0]


def test_a_hook_handle_removes_the_hook():
    module = _neg_module()
    calls = []
    handle = module.register_forward_hook(lambda model, args, output: calls.append(1))
    module(tp.ones(1))
    handle.remove()
    module(tp.ones(1))
    assert calls == [1]


def test_a_hook_handle_removes_the_hook_as_a_context_manager():
    module = _neg_module()
    calls = []
    with module.register_forward_hook(lambda model, args, output: calls.append(1)):
        module(tp.ones(1))
    module(tp.ones(1))
    assert calls == [1]


def test_an_always_called_hook_runs_when_the_forward_fails():
    graph = Graph()
    x = graph.placeholder("x")
    boom = graph.call_function(operator.floordiv, (1, 0))
    graph.output(boom)
    module = GraphModule(None, graph)

    calls = []
    module.register_forward_hook(
        lambda model, args, output: calls.append(output), always_call=True
    )
    with pytest.raises(ZeroDivisionError):
        module(tp.ones(1))
    assert calls == [None]


# ---------------------------------------------------------------------------
# Parameters and child modules
# ---------------------------------------------------------------------------


def test_parameters_are_registered_and_roundtrip_through_state():
    first = _linear_module()
    second = _linear_module()

    assert sorted(first.state_dict()) == ["bias", "weight"]
    assert [name for name, _ in first.named_parameters()] == ["bias", "weight"]
    assert first.get_parameter("weight").shape == tp.Size([3, 2])

    value = tp.randn(2, 2)
    assert not tp.allclose(first(value), second(value))
    second.load_state_dict(first.state_dict())
    assert tp.allclose(first(value), second(value))


def test_child_modules_can_be_added_looked_up_and_removed():
    module = _linear_module()
    module.add_submodule("extra", tp.nn.ReLU())
    assert isinstance(module.get_submodule("extra"), tp.nn.ReLU)
    assert "extra" in [name for name, _ in module.named_modules()]

    module.set_submodule("extra", tp.nn.Tanh())
    assert isinstance(module.get_submodule("extra"), tp.nn.Tanh)

    assert module.delete_submodule("extra") is True
    assert "extra" not in [name for name, _ in module.named_modules()]
    assert module.delete_submodule("extra") is False


def test_unused_child_modules_are_pruned_after_cleanup():
    module = _linear_module()
    value = tp.randn(2, 2)
    before = module(value)

    module.add_submodule("scratch", tp.nn.ReLU())
    module.delete_all_unused_submodules()

    assert [name for name, _ in module.named_modules()] == [""]
    # The values the graph reads are not children, so they survive the sweep.
    assert sorted(module.state_dict()) == ["bias", "weight"]
    assert tp.allclose(module(value), before)


def test_a_child_module_is_looked_up_by_its_dotted_path():
    module = _linear_module()
    holder = tp.nn.Module()
    holder.add_module("inner", tp.nn.Linear(2, 3))
    module.add_submodule("holder", holder)
    assert module.get_submodule("holder.inner") is holder.inner
    with pytest.raises(AttributeError):
        module.get_submodule("holder.missing")


# ---------------------------------------------------------------------------
# Copying
# ---------------------------------------------------------------------------


def test_deepcopy_copies_the_parameters_and_still_runs():
    module = _linear_module()
    clone = copy.deepcopy(module)
    assert clone.get_parameter("weight") is not module.get_parameter("weight")
    assert tp.allclose(
        clone.get_parameter("weight"), module.get_parameter("weight")
    )
    value = tp.randn(2, 2)
    assert tp.allclose(clone(value), module(value))
    assert sorted(clone.state_dict()) == ["bias", "weight"]


# ---------------------------------------------------------------------------
# Export to a folder
# ---------------------------------------------------------------------------


def test_a_module_exported_to_a_folder_loads_back(tmp_path):
    module = _linear_module()
    module.to_folder(tmp_path, "Exported")

    spec = importlib.util.spec_from_file_location(
        "exported_probe_module", tmp_path / "module.py"
    )
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)

    value = tp.randn(2, 2)
    assert tp.allclose(loaded.Exported(value), module(value))
    assert (tmp_path / "__init__.py").read_text() == (
        "from .module import Exported\n"
    )


# ---------------------------------------------------------------------------
# Mode switching
# ---------------------------------------------------------------------------


def test_mode_switching_reaches_child_modules():
    graph = Graph()
    x = graph.placeholder("x")
    out = graph.call_module("body", (x,))
    graph.output(out)
    module = GraphModule({"body": tp.nn.Dropout(0.5)}, graph)

    module.eval()
    assert module.training is False
    assert [child.training for _, child in module.named_children()] == [False]

    assert module.train().training is True
    assert [child.training for _, child in module.named_children()] == [True]


def test_a_graph_without_an_output_is_refused():
    graph = Graph()
    graph.placeholder("x")
    with pytest.raises(GraphCaptureError, match="no output"):
        GraphModule(None, graph)
