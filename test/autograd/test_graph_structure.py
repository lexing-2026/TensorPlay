"""The shape of the graph an operation records.

Every tensor that takes part in differentiation carries a node; the node
names the operation, and its ``next_functions`` are edges to the nodes of
the inputs that asked for a gradient.  A leaf ends an edge with an
accumulator that holds the leaf's value; a frozen input leaves the slot
empty.  Tests here read that structure back -- names, edge counts, which
tensor an edge points at -- rather than the numbers that flow through it.
"""
import pytest

import tensorplay as tp
from tensorplay.autograd import Function

DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


def edges(tensor):
    return list(tensor.grad_fn.next_functions)


def names(tensor):
    return [
        node.name() if node is not None else None
        for node, _ in tensor.grad_fn.next_functions
    ]


def walk(node, seen=None):
    """Nodes reachable from ``node``, each visited once."""
    seen = set() if seen is None else seen
    order = []
    pending = [node]
    while pending:
        current = pending.pop(0)
        if current is None:
            continue
        key = current._raw_ptr()
        if key in seen:
            continue
        seen.add(key)
        order.append(current)
        pending.extend(next_node for next_node, _ in current.next_functions)
    return order


def test_a_leaf_starts_without_a_node():
    x = tp.ones(3, requires_grad=True)
    assert x.grad_fn is None
    assert x.detach().grad_fn is None
    assert x.clone().grad_fn is not None


def test_a_recorded_node_is_a_node_object():
    x = tp.ones(3, requires_grad=True)
    assert isinstance((x * 2).grad_fn, tp.Node)


@pytest.mark.parametrize("device", DEVICES)
def test_tensors_without_a_gradient_request_record_nothing(device):
    x = tp.ones(3, device=device)
    assert (x + 1).grad_fn is None
    assert (x * 2).sum().grad_fn is None
    with tp.no_grad():
        y = tp.ones(3, device=device, requires_grad=True)
        assert (y * 2).grad_fn is None
    with tp.inference_mode():
        z = tp.ones(3, device=device, requires_grad=True)
        assert (z * 2).grad_fn is None


NAMES = {
    "sum": (lambda x: x.sum(), "SumBackward"),
    "mean": (lambda x: x.mean(), "MeanBackward"),
    "exp": (lambda x: x.exp(), "ExpBackward"),
    "log": (lambda x: x.log(), "LogBackward"),
    "sin": (lambda x: x.sin(), "SinBackward"),
    "tanh": (lambda x: x.tanh(), "TanhBackward"),
    "sigmoid": (lambda x: x.sigmoid(), "SigmoidBackward"),
    "relu": (lambda x: tp.relu(x), "ReluBackward"),
    "abs": (lambda x: x.abs(), "AbsBackward"),
    "softmax": (lambda x: tp.softmax(x, 0), "SoftmaxBackward"),
    "log_softmax": (lambda x: tp.log_softmax(x, 0), "LogSoftmaxBackward"),
    "clone": (lambda x: x.clone(), "CloneBackward"),
    "view": (lambda x: x.view(6), "ViewBackward"),
    "reshape": (lambda x: x.reshape(2, 3), "ReshapeBackward"),
    "pow": (lambda x: x ** 2, "PowTensorScalarBackward"),
    "square": (lambda x: x * x, "MulTensorBackward"),
    "select": (lambda x: x[0], "SelectIntBackward"),
    "sum_dim": (lambda x: x.sum(0), "SumDimIntlistBackward"),
    "max_dim": (lambda x: tp.max(x, 0).values, "MaxDimBackward"),
}


@pytest.mark.parametrize("name", sorted(NAMES))
def test_a_node_is_named_after_the_operation(name):
    op, expected = NAMES[name]
    x = tp.randn(2, 3, requires_grad=True)
    assert op(x).grad_fn.name() == expected


def test_a_node_name_is_a_non_empty_string():
    x = tp.randn(2, 3, requires_grad=True)
    for op in (lambda t: t.sum(), lambda t: t.exp(), lambda t: t.view(6)):
        name = op(x).grad_fn.name()
        assert isinstance(name, str)
        assert name
        assert name.endswith("Backward")


def test_the_same_operation_always_reports_the_same_name():
    x = tp.randn(2, 3, requires_grad=True)
    first = (x.exp()).grad_fn.name()
    second = (x.exp()).grad_fn.name()
    assert first == second


def test_a_binary_operation_keeps_one_edge_per_gradient_input():
    x = tp.randn(3, requires_grad=True)
    y = tp.randn(3, requires_grad=True)
    node = (x + y).grad_fn
    assert len(edges(x + y)) == 2
    assert all(next_node is not None for next_node, _ in node.next_functions)


def test_a_scalar_operand_contributes_no_edge():
    x = tp.randn(3, requires_grad=True)
    assert len(edges(x + 5)) == 1
    assert len(edges(x * 2)) == 1


def test_an_operand_that_does_not_need_a_gradient_leaves_its_slot_empty():
    x = tp.randn(3, requires_grad=True)
    frozen = tp.randn(3)
    names_of_edges = names(x + frozen)
    assert len(names_of_edges) == 2
    assert names_of_edges[0] == "AccumulateGrad"
    assert names_of_edges[1] is None


def test_an_edge_from_a_non_leaf_points_at_the_node_that_produced_it():
    x = tp.randn(3, requires_grad=True)
    y = tp.randn(3, requires_grad=True)
    middle = x + y
    outer = middle + 5
    assert outer.grad_fn.next_functions[0][0] is middle.grad_fn


def test_the_same_leaf_filling_two_slots_shares_one_accumulator():
    x = tp.randn(3, requires_grad=True)
    first, second = (x * x).grad_fn.next_functions
    assert first[0] is second[0]
    assert first[0].name() == "AccumulateGrad"


@pytest.mark.parametrize("device", DEVICES)
def test_an_accumulator_edge_exposes_the_leaf_it_collects(device):
    x = tp.randn(2, 3, device=device, requires_grad=True)
    acc = x.sum().grad_fn.next_functions[0][0]
    assert acc.name() == "AccumulateGrad"
    assert acc.variable.tolist() == x.tolist()
    assert tuple(acc.variable.shape) == (2, 3)
    assert acc.variable.requires_grad


def test_two_leaves_of_one_operation_get_their_own_accumulators():
    x = tp.randn(3, requires_grad=True)
    y = tp.randn(3, requires_grad=True)
    acc_x, acc_y = [node for node, _ in (x + y).grad_fn.next_functions]
    assert acc_x is not acc_y
    assert acc_x.variable.tolist() == x.tolist()
    assert acc_y.variable.tolist() == y.tolist()


def test_only_an_accumulator_node_carries_a_variable():
    x = tp.randn(3, requires_grad=True)
    assert (x * 2).grad_fn.variable is None
    assert (x * 2).sum().grad_fn.variable is None


def test_a_leafs_accumulator_reports_the_leaf_whichever_way_it_is_reached():
    leaf = tp.randn(2, 3, requires_grad=True)
    direct = leaf._accumulate_grad_node
    through_graph = leaf.sum().grad_fn.next_functions[0][0]
    assert direct is through_graph
    for node in (direct, through_graph):
        assert node.variable is not None
        assert node.variable.tolist() == leaf.tolist()
        assert node.variable.requires_grad


def test_each_edge_carries_an_input_slot():
    x = tp.randn(3, requires_grad=True)
    y = tp.randn(3, requires_grad=True)
    for node, slot in (x + y).grad_fn.next_functions:
        assert isinstance(slot, int)
        assert slot >= 0


def test_a_view_node_points_back_at_the_tensor_it_views():
    x = tp.randn(2, 3, requires_grad=True)
    for tensor in (x.view(6), x.reshape(6), x.transpose(0, 1), x.t()):
        assert [name for name in names(tensor)] == ["AccumulateGrad"]


def test_a_slice_node_points_back_at_the_tensor_it_sliced():
    x = tp.randn(3, 4, requires_grad=True)
    for sliced in (x[:, :2], x.narrow(1, 0, 2)):
        assert sliced.grad_fn.name().endswith("Backward")
        assert len(edges(sliced)) == 1
        reached = [node.name() for node in walk(sliced.grad_fn)]
        assert reached[-1] == "AccumulateGrad"
        assert all(name.endswith("Backward") for name in reached[:-1])


def test_advanced_indexing_keeps_an_edge_for_the_index():
    x = tp.randn(3, 4, requires_grad=True)
    picked = x[tp.tensor([0, 1])]
    names_of_edges = names(picked)
    assert names_of_edges[0] == "AccumulateGrad"
    assert names_of_edges[1:] == [None]


@pytest.mark.parametrize("device", DEVICES)
def test_one_node_serves_every_output_of_a_multi_output_operation(device):
    x = tp.randn(4, 3, device=device, requires_grad=True)
    outputs = {
        "chunk": (x.chunk(2, 0), 2, "SplitBackward"),
        "split": (x.split(2, 0), 2, "SplitBackward"),
        "unbind": (x.unbind(0), 4, "UnbindBackward"),
    }
    for label, (parts, count, expected) in outputs.items():
        assert len(parts) == count
        assert all(part.grad_fn is not None for part in parts)
        pointers = {part.grad_fn._raw_ptr() for part in parts}
        assert len(pointers) == 1
        assert parts[0].grad_fn.name() == expected
        assert len(edges(parts[0])) == 1


def test_values_and_indices_of_a_maximum_do_not_share_a_node():
    x = tp.randn(3, 4, requires_grad=True)
    values, indices = tp.max(x, 0)
    assert values.grad_fn is not None
    assert values.grad_fn.name() == "MaxDimBackward"
    assert indices.grad_fn is None
    assert not indices.requires_grad


def test_a_two_output_reduction_shares_its_node():
    x = tp.randn(3, 4, requires_grad=True)
    first, second = tp.var_mean(x, 0)
    assert first.grad_fn._raw_ptr() == second.grad_fn._raw_ptr()
    assert first.grad_fn.name() == "VarMeanBackward"


class Mul(Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        return a * b

    @staticmethod
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        return grad * b, grad * a


class Split(Function):
    @staticmethod
    def forward(ctx, x):
        return x[:2].clone(), x[2:].clone()

    @staticmethod
    def backward(ctx, grad_first, grad_second):
        return tp.cat([grad_first, grad_second])


class _Prefixed(Function):
    @staticmethod
    def forward(ctx, x):
        return x * 2

    @staticmethod
    def backward(ctx, grad):
        return grad * 2


@pytest.mark.parametrize("device", DEVICES)
def test_a_custom_function_names_its_node_after_the_class(device):
    x = tp.randn(3, device=device, requires_grad=True)
    y = tp.randn(3, device=device, requires_grad=True)
    assert Mul.apply(x, y).grad_fn.name() == "MulBackward"
    assert _Prefixed.apply(x).grad_fn.name() == "_PrefixedBackward"


def test_a_custom_function_keeps_one_edge_per_tensor_input():
    x = tp.randn(3, requires_grad=True)
    y = tp.randn(3, requires_grad=True)
    result = Mul.apply(x, y)
    assert len(edges(result)) == 2
    assert all(next_node is not None for next_node, _ in edges(result))


def test_a_custom_function_with_two_outputs_shares_one_node():
    x = tp.randn(4, requires_grad=True)
    first, second = Split.apply(x)
    assert first.grad_fn._raw_ptr() == second.grad_fn._raw_ptr()
    assert first.grad_fn.name() == "SplitBackward"


def test_a_custom_function_node_is_a_python_node():
    x = tp.randn(3, requires_grad=True)
    assert type(Mul.apply(x, x).grad_fn).__name__ == "PyNode"


@pytest.mark.parametrize("device", DEVICES)
def test_a_combining_op_keeps_an_edge_for_each_operand(device):
    x = tp.randn(3, device=device, requires_grad=True)
    y = tp.randn(3, device=device, requires_grad=True)
    for combined in (tp.cat([x, y], 0), tp.stack([x, y], 0)):
        assert len(edges(combined)) == 2
        assert names(combined) == ["AccumulateGrad", "AccumulateGrad"]


def test_a_frozen_operand_of_a_combination_keeps_an_empty_slot():
    x = tp.randn(3, requires_grad=True)
    frozen = tp.randn(3)
    assert names(tp.cat([x, frozen], 0)) == ["AccumulateGrad", None]


def test_a_node_keeps_its_identity_for_as_long_as_its_tensor_lives():
    x = tp.randn(3, requires_grad=True)
    middle = x * 2
    pointer = middle.grad_fn._raw_ptr()
    assert middle.grad_fn._raw_ptr() == pointer
    assert (x * 3).grad_fn._raw_ptr() != pointer


def test_walking_a_model_graph_reaches_every_leaf_accumulator():
    linear = tp.nn.Linear(3, 2)
    x = tp.randn(4, 3, requires_grad=True)
    out = linear(x).relu().sum()
    nodes = walk(out.grad_fn)
    names_of_nodes = [node.name() for node in nodes]
    assert names_of_nodes[:3] == [
        "SumBackward", "ReluBackward", "LinearBackward"
    ]
    accumulators = [name for name in names_of_nodes
                    if name == "AccumulateGrad"]
    assert len(accumulators) == 3


def test_walking_a_chain_visits_each_node_once():
    x = tp.randn(3, requires_grad=True)
    y = x
    for _ in range(10):
        y = y * 2 + 1
    nodes = walk(y.grad_fn)
    pointers = [node._raw_ptr() for node in nodes]
    assert len(pointers) == len(set(pointers))
    assert len(nodes) == 21
