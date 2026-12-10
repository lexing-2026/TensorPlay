"""The written-out input check reads each value's metadata once per call."""

import sympy
import tensorplay as tp

from tensorplay.compiler.backends.stax.shape_guards import build_input_guard


class _Layout:
    """One input's planned sizes and strides, as the capture recorded them."""

    def __init__(self, sizes, strides):
        self._sizes = sizes
        self._strides = strides

    def get_size(self):
        return self._sizes

    def get_stride(self):
        return self._strides


class _Graph:
    """As much of a captured graph as the check is written from."""

    def __init__(self, inputs, layouts, offsets=None, guards=(), assertions=None):
        self.graph_input_names = tuple(inputs)
        self.graph_inputs = inputs
        self.graph_input_storage_offsets = offsets or {name: 0 for name in inputs}
        self.shape_env = type(
            "ShapeEnv",
            (),
            {"guards": list(guards), "deferred_runtime_asserts": dict(assertions or {})},
        )()
        self.module = type("Module", (), {"meta": {}, "graph": None})()


def _two_by_two():
    first = symbolic = sympy.Symbol("first")
    second = sympy.Symbol("second")
    sizes, strides = [first, second], [second, sympy.Integer(1)]
    graph = _Graph(
        {"a": _Layout(sizes, strides), "b": _Layout(sizes, strides)},
        None,
    )
    return graph, first, second


def test_one_reading_of_a_value_answers_every_relation_about_it():
    graph, _, _ = _two_by_two()
    source = build_input_guard(graph).source
    assert source.count("args[0].size()") == 1
    assert source.count("args[0].stride()") == 1
    assert source.count("args[0].shape") == 0
    assert source.count("args[1].size()") == 1
    assert source.count("args[1].stride()") == 1


def test_a_relation_whose_sides_are_one_reading_is_not_written_out():
    graph, first, _ = _two_by_two()
    source = build_input_guard(graph).source
    # The read that gave each dimension its value is not compared against it,
    # and another value's dimension still is.
    assert "_size0[0] == (" not in source
    assert "_size0[1] == (" not in source
    assert f"_size1[0] == ({first.name})" in source


def test_the_check_accepts_the_layout_it_was_written_for():
    graph, _, _ = _two_by_two()
    validate = build_input_guard(graph)
    a = tp.zeros((4, 6))
    b = tp.zeros((4, 6))
    assert validate([a, b])


def test_the_check_rejects_a_stride_that_moved():
    graph, _, _ = _two_by_two()
    validate = build_input_guard(graph)
    a = tp.zeros((4, 6)).t()
    b = tp.zeros((4, 6))
    assert not validate([a, b])


def test_the_check_rejects_a_rank_that_moved():
    graph, _, _ = _two_by_two()
    validate = build_input_guard(graph)
    a = tp.zeros((4, 6, 1))
    b = tp.zeros((4, 6))
    assert not validate([a, b])


def test_the_check_rejects_a_dimension_too_small_for_the_kernel():
    graph, _, _ = _two_by_two()
    validate = build_input_guard(graph)
    a = tp.zeros((1, 6))
    b = tp.zeros((1, 6))
    assert not validate([a, b])


def test_the_check_rejects_a_pair_whose_shared_dimension_disagrees():
    graph, _, _ = _two_by_two()
    validate = build_input_guard(graph)
    a = tp.zeros((4, 6))
    b = tp.zeros((5, 6))
    assert not validate([a, b])


def test_the_check_rejects_a_shifted_window():
    graph, _, _ = _two_by_two()
    graph.graph_input_storage_offsets = {"a": 0, "b": 0}
    validate = build_input_guard(graph)
    base = tp.zeros((2, 4, 6))
    a = base[1]
    b = tp.zeros((4, 6))
    assert not validate([a, b])
