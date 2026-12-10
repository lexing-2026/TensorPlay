"""Shape inference: reading dimensions out of error text, and annotating a graph
with the shapes its sample inputs produce.
"""

from collections import defaultdict

import tensorplay as tp
from tensorplay.graph import symbolic_trace
from tensorplay.graph.experimental.shape_inference.infer_shape import infer_shape, mksym
from tensorplay.graph.experimental.shape_inference.infer_symbol_values import (
    calculate_value,
    infer_symbol_values,
    solve_equation,
    update_equation,
)
from tensorplay.graph.experimental.symbolic_shapes import DimDynamic, ShapeEnv


class _Source:
    """Named origin of a symbol, standing in for a real input location."""

    def __init__(self, name):
        self.name = name

    def __str__(self):
        return self.name


class _LinearStack(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.w_1 = tp.empty([256, 328])
        self.b_1 = tp.empty([256])
        self.w_2 = tp.empty([328, 256])
        self.b_2 = tp.empty([328])

    def forward(self, x):
        l_1 = tp.nn.functional.linear(x, self.w_1, bias=self.b_1)
        s_1 = tp.sigmoid(l_1)
        l_2 = tp.nn.functional.linear(s_1, self.w_2, bias=self.b_2)
        return tp.tanh(l_2)


def _symbols(count):
    shape_env = ShapeEnv()
    initial = [
        mksym(shape_env, 2, _Source(f"s{index}"), DimDynamic.DYNAMIC)
        for index in range(count)
    ]
    return initial, {f"s{index}": index for index in range(count)}


_MESSAGE_ONE = (
    "The size of tensor a (s1) must match the size of tensor b (1773)"
    " at non-singleton dimension 1)"
)
_MESSAGE_TWO = (
    "Expected size for first two dimensions of batch2 tensor to be:"
    " [s0, (s2//2) + 12] but got: [s0, 120]."
)
_MESSAGE_THREE = "shape '[s0, -1, 32]' is invalid for input of size s0*s3"
_MESSAGE_FOUR = "a and b must have same reduction dim, but got [32*s0, s3] X [20, 15]."
_MESSAGE_FIVE = (
    "a and b must have same reduction dim, but got [s0, s4 + 1568] X [5728, 1024]."
)
_MESSAGE_SIX = (
    "Expected size for first two dimensions of batch2 tensor to be:"
    " [s0, 40] but got: [s0, s5]."
)
_MESSAGE_SEVEN = "shape '[s0, -1, 32]' is invalid for input of size s0*s6 + 1344*s0"
_MESSAGE_EIGHT = "shape '[-1, 47]' is invalid for input of size 32*s0*s6 + 1344*s0"
_MESSAGE_NINE = (
    "Expected size for first two dimensions of batch2 tensor to be:"
    " [s0, 47*s6] but got: [s0*s6, 47]."
)
_MESSAGE_TEN = "Split sizes add up to 4258 but got the tensor's size of s7"

_MESSAGES = [
    _MESSAGE_ONE,
    _MESSAGE_TWO,
    _MESSAGE_THREE,
    _MESSAGE_FOUR,
    _MESSAGE_FIVE,
    _MESSAGE_SIX,
    _MESSAGE_SEVEN,
    _MESSAGE_EIGHT,
    _MESSAGE_NINE,
    _MESSAGE_TEN,
]


def test_symbol_values_are_recovered_from_error_messages():
    initial, index_by_name = _symbols(8)
    symints = list(initial)
    padding = defaultdict(list)

    for message in _MESSAGES:
        infer_symbol_values(symints, initial, index_by_name, padding, message)

    assert [str(value) for value in symints] == [
        "s0",
        "1773",
        "216",
        "640",
        "4160",
        "40",
        "160",
        "4258",
    ]


def test_solving_a_plain_equation_reports_the_symbol_and_its_value():
    assert solve_equation("s1", "1773") == ("s1", 1773)
    assert solve_equation("s3", "20") == ("s3", 20)


def test_solving_through_a_whole_number_division():
    # (s2 // 2) + 12 == 120 leaves s2 = 216.
    assert solve_equation("(s2//2) + 12", "120") == ("s2", 216)


def test_solving_rejects_equations_without_a_symbolic_side():
    try:
        solve_equation("17", "4")
    except ValueError as error:
        assert "no symbolic variable" in str(error)
    else:
        raise AssertionError("expected a rejection")


def test_calculating_a_value_substitutes_into_the_current_expression():
    initial, index_by_name = _symbols(2)
    symints = list(initial)
    calculate_value("s1", "17", symints, index_by_name)
    assert str(symints[1]) == "17"
    # Substituting again does not disturb a value that no longer holds the
    # symbol.
    calculate_value("s1", "18", symints, index_by_name)
    assert str(symints[1]) == "17"


def test_updating_an_equation_accumulates_a_modulus():
    initial, index_by_name = _symbols(1)
    symints = list(initial)
    padding = defaultdict(list)
    padding[tuple()] = []

    import sympy

    variable = sympy.Symbol("s0")
    padding[variable].append(sympy.Symbol("s0") / 32)
    update_equation(
        symints, initial, padding, padding[variable][0], 32, variable, index_by_name["s0"]
    )
    # The recorded modulus scales the initial symbol.
    assert str(symints[0]) == "32*s0"
    assert [str(value) for value in padding[variable]] == ["s0/32", "32"]


def test_shape_inference_annotates_a_linear_stack():
    graph_module = symbolic_trace(_LinearStack())
    # The first layer expects 328 features and produces 256; the second layer
    # takes those 256 and produces 328.
    result = infer_shape(graph_module, [tp.randn(2, 328)])
    assert result is not None
    annotated_module, inputs, shape_env, first_symbol = result
    assert annotated_module is graph_module
    assert len(inputs) == 1
    assert isinstance(shape_env, ShapeEnv)
    assert str(first_symbol) == "s0"
    assert {str(key): value for key, value in shape_env.var_to_val.items()} == {
        "s0": 2,
        "s1": 328,
    }

    linear = next(
        node for node in graph_module.graph.nodes if node.op == "call_function"
    )
    assert tuple(linear.meta["tensor_meta"].shape) == (2, 256)
