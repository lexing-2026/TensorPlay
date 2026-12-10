"""Pass scheduling, constraint ordering and check hooks."""

import pytest

import tensorplay as tp
from tensorplay.graph import symbolic_trace
from tensorplay.graph.graph_module import GraphModule
from tensorplay.graph.passes.infra.pass_base import PassBase, PassResult
from tensorplay.graph.passes.infra.pass_manager import (
    PassManager,
    _topological_sort_passes,
    pass_result_wrapper,
    this_before_that_pass_constraint,
)


class _AddToMul(PassBase):
    def call(self, graph_module):
        modified = False
        for node in graph_module.graph.nodes:
            if node.op == "call_function" and node.target is tp.add:
                node.target = tp.mul
                modified = True
        return PassResult(graph_module, modified)


def _mul_to_div(graph_module):
    modified = False
    for node in graph_module.graph.nodes:
        if node.op == "call_function" and node.target is tp.mul:
            node.target = tp.div
            modified = True
    return PassResult(graph_module, modified)


class _DivToSub(PassBase):
    def call(self, graph_module):
        for node in graph_module.graph.nodes:
            if node.op == "call_function" and node.target is tp.div:
                node.target = tp.sub


def _sub_to_add(graph_module):
    for node in graph_module.graph.nodes:
        if node.op == "call_function" and node.target is tp.sub:
            node.target = tp.add


class _AddModule(tp.nn.Module):
    def forward(self, x):
        first = tp.add(x, x)
        return tp.add(first, x)


def _targets(graph_module):
    return [
        node.target for node in graph_module.graph.nodes if node.op == "call_function"
    ]


def test_pass_manager_runs_until_the_graph_settles():
    traced = symbolic_trace(_AddModule())
    manager = PassManager(
        passes=[
            _AddToMul(),
            _mul_to_div,
            pass_result_wrapper(_DivToSub()),
            pass_result_wrapper(_sub_to_add),
        ],
        steps=5,
    )

    manager.validate_constraints()
    assert len(manager.passes) == 4

    result = manager(traced)
    assert isinstance(result.graph_module, GraphModule)
    assert all(target is tp.add for target in _targets(result.graph_module))


def test_constraint_must_respect_the_original_order():
    passes = [lambda value: 2 * value for _ in range(10)]
    manager = PassManager(passes)
    manager.add_constraint(this_before_that_pass_constraint(passes[-1], passes[0]))

    with pytest.raises(RuntimeError):
        manager.validate_constraints()


def test_check_hook_can_reject_the_result():
    class M(tp.nn.Module):
        def forward(self, x):
            return tp.add(x, x)

    traced = symbolic_trace(M())
    manager = PassManager(passes=[_AddToMul(), _mul_to_div])

    def check_div_target(graph_module):
        for node in graph_module.graph.nodes:
            if node.op == "call_function" and node.target is not tp.div:
                raise ValueError("Target should be div!")

    manager.add_checks(check_div_target)

    with pytest.raises(ValueError, match="Target should be div!"):
        manager(traced)


def test_check_hook_must_take_one_argument():
    def check_bad_args(graph_module, index):
        pass

    manager = PassManager()
    with pytest.raises(TypeError):
        manager.add_checks(check_bad_args)


def test_topological_sort_orders_by_constraints():
    def pass0(value):
        return value

    def pass1(value):
        return value + 1

    def pass2(value):
        return value + 2

    def pass3(value):
        return value + 3

    def pass4(value):
        return value + 4

    def pass5(value):
        return value + 5

    passes = [pass0, pass1, pass2, pass3, pass4, pass5]
    assert _topological_sort_passes(passes, []) == passes

    constraints = [
        this_before_that_pass_constraint(pass5, pass0),
        this_before_that_pass_constraint(pass5, pass2),
        this_before_that_pass_constraint(pass4, pass0),
        this_before_that_pass_constraint(pass4, pass1),
        this_before_that_pass_constraint(pass2, pass3),
        this_before_that_pass_constraint(pass3, pass1),
    ]
    assert _topological_sort_passes(passes, constraints) == [
        pass4,
        pass5,
        pass0,
        pass2,
        pass3,
        pass1,
    ]

    cycle = [pass0, pass1, pass2]
    cyclic_constraints = [
        this_before_that_pass_constraint(cycle[0], cycle[1]),
        this_before_that_pass_constraint(cycle[1], cycle[2]),
        this_before_that_pass_constraint(cycle[2], cycle[0]),
    ]
    with pytest.raises(RuntimeError) as error:
        _topological_sort_passes(cycle, cyclic_constraints)
    assert (
        error.value.args[0]
        == f"Circular dependency detected within the following passes: {cycle}"
    )


def test_pass_manager_reports_the_passes_before_the_failure():
    traced = symbolic_trace(_AddModule())

    def pass_fail(graph_module):
        raise RuntimeError("bad")

    manager = PassManager(
        passes=[
            _AddToMul(),
            _mul_to_div,
            _DivToSub(),
            pass_result_wrapper(_sub_to_add),
        ]
    )
    with pytest.raises(
        Exception,
        match=r"_DivToSub.*_AddToMul.*_mul_to_div",
    ):
        manager(traced)

    manager = PassManager(
        passes=[
            _AddToMul(),
            _mul_to_div,
            pass_result_wrapper(_DivToSub()),
            pass_result_wrapper(_sub_to_add),
            pass_fail,
        ]
    )
    with pytest.raises(
        Exception,
        match=r"pass_fail.*_AddToMul.*_mul_to_div.*_DivToSub.*_sub_to_add",
    ):
        manager(traced)
