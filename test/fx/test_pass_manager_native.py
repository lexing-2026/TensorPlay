"""Pass scheduling: the result record, the two managers, and the wrappers that
adapt plain functions into passes.

Both managers run a list of passes until the graph stops changing; they differ
in how a pass reports that it changed something, so each is exercised through a
pass that counts its own calls.
"""

import pytest

import tensorplay as tp
from tensorplay.graph import Graph, symbolic_trace
from tensorplay.graph.passes.base import PassBase, PassResult, _as_graph_module
from tensorplay.graph.passes.infra.pass_manager import (
    PassManager as InfraPassManager,
    pass_result_wrapper,
)
from tensorplay.graph.passes.infra.pass_manager import (
    this_before_that_pass_constraint as infra_this_before_that,
)
from tensorplay.graph.passes.pass_manager import (
    PassManager,
    inplace_wrapper,
    log_hook,
    loop_pass,
    these_before_those_pass_constraint,
    this_before_that_pass_constraint,
)


def _module():
    return symbolic_trace(lambda x: (x + 0.0).exp())


def _recording(events, modified):
    def record(module):
        events.append(module)
        return PassResult(module, modified)

    return record


def _noop(module):
    return PassResult(module, False)


# --- result record and pass base --------------------------------------------------------------


def test_pass_result_is_a_named_pair():
    module = _module()
    result = PassResult(module, True)
    assert result._fields == ("graph_module", "modified")
    assert (result.graph_module, result.modified) == (module, True)
    with pytest.raises(AttributeError):
        result.modified = False


def test_pass_base_requires_an_implementation():
    module = _module()
    assert PassBase().constraint() is None
    with pytest.raises(NotImplementedError):
        PassBase()(module)


def test_as_graph_module_accepts_both_input_forms():
    module = _module()
    assert _as_graph_module(module) is module
    graph = Graph()
    graph.output(graph.placeholder("x"))
    wrapped = _as_graph_module(graph)
    assert wrapped.graph is graph
    with pytest.raises(TypeError, match="passes expect a GraphModule or Graph"):
        _as_graph_module(3)


# --- the scheduling manager ---------------------------------------------------------------------


def test_passes_repeat_until_a_round_reports_no_change():
    module = _module()
    events = []
    result = PassManager([_recording(events, True)], max_iterations=3)(module)
    assert len(events) == 3
    assert result.modified is True
    assert result.graph_module is module


def test_run_passes_once_stops_after_one_round():
    events = []
    result = PassManager([_recording(events, True)], run_passes_once=True)(_module())
    assert len(events) == 1
    assert result.modified is True


def test_a_stable_round_reports_no_change():
    events = []
    result = PassManager([_recording(events, False)])(_module())
    assert len(events) == 1
    assert result.modified is False


def test_a_modified_round_followed_by_a_stable_one_stops_early():
    events = []
    toggling = iter([True, False])

    def pass_once(module):
        events.append(module)
        return PassResult(module, next(toggling, False))

    assert PassManager([pass_once], max_iterations=8)(_module()).modified is True
    assert len(events) == 2


def test_schedule_constraints_are_checked_before_running():
    module = _module()
    ordered = _recording([], False)
    later = _noop
    constraint = this_before_that_pass_constraint(ordered, later)
    assert constraint(ordered, later) is True
    assert constraint(later, ordered) is False

    with pytest.raises(RuntimeError, match="schedule constraint was violated"):
        PassManager([later, ordered], [constraint])(module)


def test_constraint_can_be_added_and_lowered_from_wrapped_passes():
    module = _module()
    manager = PassManager([_noop])
    constraint = these_before_those_pass_constraint(_noop, _noop)
    manager.add_constraint(constraint)
    assert manager(constraint and module) is not None
    assert manager.constraints == [constraint]


def test_manager_edits_its_pass_list():
    first = _recording([], False)
    second = _noop
    manager = PassManager([first, second])
    manager.remove_pass(["_noop"])
    assert manager.passes == [first]
    manager.replace_pass(second, _noop)
    assert manager.passes == [first]
    assert PassManager().add(first).passes == [first]
    assert PassManager.build_from_passlist([first]).passes == [first]


# --- wrappers ------------------------------------------------------------------------------------


def test_loop_pass_repeats_a_fixed_number_of_times():
    assert loop_pass(lambda value: value + 1, n_iter=3)(0) == 3
    assert loop_pass(lambda value: value - 1, predicate=lambda value: value > 0)(3) == 0


def test_loop_pass_needs_exactly_one_repetition_rule():
    with pytest.raises(AssertionError, match="exactly one of n_iter and predicate"):
        loop_pass(lambda value: value)
    with pytest.raises(ValueError, match="non-negative"):
        loop_pass(lambda value: value, n_iter=-1)(0)


def test_inplace_wrapper_returns_its_argument():
    def mutate(values):
        values.append(1)

    values = []
    assert inplace_wrapper(mutate)(values) is values
    assert values == [1]


def test_log_hook_keeps_the_return_value():
    module = _module()
    pass_ = _recording([], True)
    wrapped = log_hook(pass_)
    assert wrapped.__name__ == "record"
    assert wrapped(module).modified is True


# --- the infrastructure manager -------------------------------------------------------------------


def test_pass_result_wrapper_adapts_plain_functions():
    module = _module()

    def returns_nothing(graph_module):
        return None

    wrapped = pass_result_wrapper(returns_nothing)
    result = wrapped(module)
    # The infrastructure layer carries its own result record, so the contract
    # is checked structurally rather than by class.
    assert result._fields == ("graph_module", "modified")
    assert result.graph_module is module
    # A pass that swallows its return value is reported as having changed it.
    assert result.modified is True


def test_infra_manager_runs_passes_repeatedly():
    module = _module()
    events = []

    def counting(graph_module):
        events.append(graph_module)
        return PassResult(graph_module, True)

    result = InfraPassManager([counting], steps=2)(module)
    assert len(events) == 2
    assert result.modified is True


def test_infra_manager_rejects_unwrapped_passes():
    module = _module()

    def legacy(graph_module):
        return graph_module

    with pytest.raises(Exception, match="error occurred when running the 'legacy' pass"):
        InfraPassManager([legacy])(module)


def test_infra_manager_counts_the_passes_it_ran():
    module = _module()
    with pytest.raises(Exception, match="after the following passes: \\['_noop'\\]"):
        InfraPassManager([_noop, lambda graph_module: None])(module)


def test_infra_constraint_orders_its_two_passes():
    first, second = _noop, lambda graph_module: None
    constraint = infra_this_before_that(first, second)
    assert constraint(first, second) is True
    assert constraint(second, first) is False
