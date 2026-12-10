"""Common-subexpression elimination applied to graphs captured from real runs.

Each case is checked by running the rewritten module and comparing against the
original function, so a pass that drops a needed mutation is caught by a value
mismatch rather than by graph shape alone.
"""

import pytest

import tensorplay as tp
from tensorplay.graph.experimental.proxy_tensor import make_graph
from tensorplay.graph.passes.dialect.common.cse_pass import CSEPass

_DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


def _factory_function_call(x, device):
    y = tp.full(x.shape, 3, device=device)
    z = tp.add(y, x)
    return z


def _take_list(x):
    z = tp.cat([x, x])
    return z


def _return_list(x):
    a = tp.arange(10).reshape(5, 2)
    z = tp.split(a, [1, 4])
    return z


def _mutation(x):
    y = x + 2
    y.add_(1)
    return x + y


def _mutation_input(x):
    x.add_(1)
    y = x + 2
    return x + y


def _mutation_factory(x, device):
    y = tp.full(x.shape, 3, device=device)
    y.add_(1)
    return x + y


def _mutation_tensor_call(x):
    y = tp.tensor(3)
    y.add_(1)
    return x + y


def _mutation_metadata(x):
    x.resize_(2)
    return x


def _values(module, inputs):
    with tp.no_grad():
        return module(*inputs)


def _assert_same(result, expected):
    if isinstance(expected, (tuple, list)):
        assert isinstance(result, (tuple, list))
        assert len(result) == len(expected)
        for got_item, want_item in zip(result, expected):
            assert tp.allclose(got_item, want_item)
        return
    assert tp.allclose(result, expected)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    "function",
    [
        _take_list,
        _return_list,
        _mutation,
        _mutation_input,
        _mutation_metadata,
        _mutation_tensor_call,
    ],
)
def test_elimination_keeps_the_program_meaning(function, device):
    sample = tp.randn(10, device=device)
    traced = make_graph(function)(sample)

    result = CSEPass()(traced)
    rewritten = result.graph_module
    assert isinstance(rewritten, tp.graph.GraphModule)
    assert result._fields == ("graph_module", "modified")

    _assert_same(_values(rewritten, (sample.clone(),)), _values(function, (sample.clone(),)))

    # A captured program may not drift between calls, so the rewritten module is
    # run again against the same expectation.
    _assert_same(_values(rewritten, (sample.clone(),)), _values(function, (sample.clone(),)))


def test_mutation_of_a_constant_stays_out_of_the_replayed_graph():
    def rewrite_constant(x):
        y = tp.tensor(3)
        y.add_(1)
        return x + y

    sample = tp.randn(10)
    traced = make_graph(rewrite_constant)(sample)
    in_place = [
        node
        for node in traced.graph.nodes
        if node.op == "call_function" and str(node.target).startswith("tp.add_")
    ]
    # The change already happened while capturing, so nothing in the graph may
    # apply it again.
    assert in_place == []
    for _ in range(3):
        _assert_same(
            _values(traced, (sample.clone(),)),
            _values(rewrite_constant, (sample.clone(),)),
        )


def test_reading_a_constant_before_rewriting_it_keeps_both_values():
    def read_then_rewrite(x):
        y = tp.tensor(3)
        early = x + y
        y.add_(1)
        return early, x + y

    sample = tp.randn(10)
    traced = make_graph(read_then_rewrite)(sample)
    for _ in range(2):
        _assert_same(
            _values(traced, (sample.clone(),)),
            _values(read_then_rewrite, (sample.clone(),)),
        )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("function", [_factory_function_call, _mutation_factory])
def test_elimination_keeps_factory_calls_correct(function, device):
    sample = tp.randn(10, device=device)
    traced = make_graph(function)(sample, device)

    result = CSEPass()(traced)
    rewritten = result.graph_module
    assert isinstance(rewritten, tp.graph.GraphModule)

    _assert_same(
        _values(rewritten, (sample.clone(), device)),
        _values(function, (sample.clone(), device)),
    )


def test_repeated_expressions_are_collapsed():
    def repeated(x):
        first = tp.exp(x)
        second = tp.exp(x)
        return first + second

    def exponential_nodes(module):
        return [
            node
            for node in module.graph.nodes
            if node.op == "call_function" and str(node.target).startswith("tp.exp")
        ]

    traced = make_graph(repeated)(tp.randn(4))
    assert len(exponential_nodes(traced)) == 2

    result = CSEPass()(traced)
    assert result.modified is True
    assert len(exponential_nodes(result.graph_module)) == 1
    sample = tp.randn(4)
    _assert_same(
        _values(result.graph_module, (sample.clone(),)), _values(repeated, (sample.clone(),))
    )


def test_graphs_without_repeats_are_reported_unchanged():
    def single_use(x):
        return tp.exp(x) + 1.0

    traced = make_graph(single_use)(tp.randn(3))
    result = CSEPass()(traced)
    assert result.modified is False
    assert result.graph_module is traced
