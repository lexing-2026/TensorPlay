"""Splitting a module into a constant region and a data region.

A region whose inputs are all module constants can be evaluated once instead of
on every call.  The split keeps the data region's graph intact, parks the
constant region behind one attribute, and the folded module agrees with the
original numerically.
"""

import operator
from typing import Any, List

import tensorplay as tp
from tensorplay.graph.experimental.const_fold import (
    get_unique_attr_name_in_module,
    split_const_subgraphs,
)


def _call_targets(graph) -> List[str]:
    return [str(node.target) for node in graph.nodes]


def _folded_attr_names(graph) -> List[str]:
    return [
        str(node.target) for node in graph.nodes if node.op == "get_attr"
    ]


def _assert_same(actual: Any, expected: Any) -> None:
    if isinstance(expected, dict):
        assert set(actual) == set(expected)
        for key in expected:
            assert tp.allclose(actual[key], expected[key])
        return
    if isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            assert tp.allclose(left, right)
        return
    assert tp.allclose(actual, expected)


def _verify_split(module, *inputs):
    """The constant region is present and the split module matches the original."""

    folded = split_const_subgraphs(module)
    assert folded.const_subgraph_module is not None
    assert folded.const_folded_attrs_name is not None

    folded_attrs = [
        name
        for name in _folded_attr_names(folded.graph)
        if name.startswith(folded.const_folded_attrs_name)
    ]
    assert folded_attrs, "the constant region is not read anywhere"
    assert not any(
        node.op == "call_module" and node.target in {"submod_0", "submod_1"}
        for node in folded.graph.nodes
    )

    _assert_same(folded(*inputs), module(*inputs))
    # Folding happens once, on first use.
    assert folded.has_folding_been_run
    return folded


def _verify_no_split(module, *inputs):
    folded = split_const_subgraphs(module)
    assert folded.const_subgraph_module is None
    assert folded.const_folded_attrs_name is None
    _assert_same(folded(*inputs), module(*inputs))
    return folded


def test_basic_one_attr():
    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.attr_1 = tp.nn.Parameter(tp.tensor([[-0.9]]))
            self.attr_2 = tp.nn.Parameter(tp.tensor([[17.1]]))

        def forward(self, x, y):
            a = self.attr_1 + self.attr_1
            return (x - a) * y + self.attr_2

    module = _Module()
    folded = _verify_split(module, tp.tensor([[-0.45]]), tp.tensor([0.9]))
    # The doubled attribute collapses into the constant region, so the data
    # region no longer reads it.
    assert "attr_1" not in _folded_attr_names(folded.graph)


def test_one_attr_name_collision():
    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.add_1__CF = tp.nn.Parameter(tp.tensor([[1.0]]))
            self.add_2__CF = tp.nn.Parameter(tp.tensor([[17.1]]))
            # Occupy the name the folded region would like to use.
            self._constant_values = "already taken"

        def forward(self, x, y):
            a = self.add_1__CF + self.add_1__CF
            return (x - a) * y + self.add_2__CF

    module = _Module()
    folded = _verify_split(module, tp.tensor([[5.0]]), tp.tensor([4.0]))
    assert folded.const_folded_attrs_name == "_constant_values_1"
    # The pre-existing attribute keeps its own name and value.
    assert folded._constant_values == "already taken"


def test_placeholder_reordered():
    """A placeholder that appears after an operation does not upset the split."""

    class _Module(tp.nn.Module):
        def forward(self, x, y):
            return x * 2 + y

    _verify_no_split(_Module(), tp.tensor([[-0.45]]), tp.tensor([[0.45]]))


def test_noop():
    """A graph with nothing to fold keeps its shape and still runs."""

    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.attr1 = tp.nn.Parameter(tp.tensor([[-0.9]]))

        def forward(self, x):
            return x - self.attr1

    _verify_no_split(_Module(), tp.tensor([[-0.45]]))


def test_two_attr_three_input():
    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.attr1 = tp.nn.Parameter(tp.tensor([[1.32]]))

        def forward(self, x, y, z):
            a = self.attr1 + self.attr1
            return (x - a) * y / z

    _verify_split(
        _Module(), tp.tensor([[-0.45]]), tp.tensor([0.9]), tp.tensor([1.1])
    )


def test_two_attr():
    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.attr1 = tp.nn.Parameter(tp.randn(2, 3))
            self.attr2 = tp.nn.Parameter(tp.randn(2, 3))

        def forward(self, x):
            return x + (self.attr1 + self.attr2)

    _verify_split(_Module(), tp.randn(2, 3))


def test_multi_const_folded_attrs():
    """Two independent constant regions both fold, each into its own value."""

    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.attr1 = tp.nn.Parameter(tp.randn(4, 4))
            self.attr2 = tp.nn.Parameter(tp.randn(4, 4))
            self.lin = tp.nn.Linear(4, 4)

        def forward(self, x, y):
            a = self.attr1 + self.attr1.permute(1, 0)
            x = x - a
            amax = tp.sum(self.attr2, dim=1)
            return tp.sigmoid(self.lin(x + (y + amax)))

    _verify_split(_Module(), tp.randn(4, 4), tp.randn(4))


def test_submod_hierarchy():
    """A constant produced inside a child module folds into the parent split."""

    class _Inner(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.internal_attr = tp.nn.Parameter(tp.randn(2, 3))

        def forward(self):
            return self.internal_attr

    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.my_mod = _Inner()
            self.attr = tp.nn.Parameter(tp.randn(2, 3))

        def forward(self, x):
            return self.attr + self.my_mod() + x

    _verify_split(_Module(), tp.randn(2, 3))


def test_retain_node_meta():
    """Surviving nodes keep the metadata they carried before the split."""

    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.attr = tp.nn.Parameter(tp.randn(2, 3))

        def forward(self, x):
            a = self.attr + self.attr
            return x - a

    module = _Module()
    graph_module = tp.graph.symbolic_trace(module)
    for index, node in enumerate(graph_module.graph.nodes):
        if node.op != "output":
            node.meta["meta_idx"] = index

    folded = split_const_subgraphs(graph_module)
    assert folded.const_subgraph_module is not None

    for node in folded.graph.nodes:
        if node.op == "placeholder":
            assert node.meta["meta_idx"] == 0
        elif node.op == "output":
            continue
        elif node.op == "call_function":
            assert node.target is operator.sub
            assert node.meta["meta_idx"] == 3
        else:
            # The generated read of the constant region carries no history.
            assert node.op == "get_attr"
            assert "meta_idx" not in node.meta

    sample = tp.randn(2, 3)
    _assert_same(folded(sample), module(sample))


def test_has_inlined_call_module():
    """A child module inlined during tracing folds like any other region."""

    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.attr = tp.nn.Parameter(tp.randn(2, 3))
            self.mod = tp.nn.Identity()
            self.mod.relu = tp.nn.ReLU()

        def forward(self, x):
            a = self.attr + self.attr
            return self.mod.relu(x - a)

    _verify_split(_Module(), tp.randn(2, 3))


def test_module_attr():
    """A constant stored on a child module is folded too."""

    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.const = tp.nn.Parameter(tp.randn(2, 3))
            self.mod = tp.nn.Identity()
            self.mod.attr = tp.nn.Parameter(tp.randn(2, 3))

        def forward(self, x):
            a = self.const + self.mod.attr
            return x + a + self.mod.attr

    _verify_split(_Module(), tp.randn(2, 3))


def test_unused_placeholder():
    """Inputs the result does not use stay as placeholders."""

    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.const = tp.nn.Parameter(tp.randn(2, 3))

        def forward(self, x, y, z):
            return y + (self.const + self.const)

    module = _Module()
    sample = tp.randn(2, 3)
    folded = _verify_split(module, sample, sample, sample)
    assert [node.target for node in folded.graph.nodes if node.op == "placeholder"] == [
        "x",
        "y",
        "z",
    ]


def test_dict_output():
    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.const = tp.nn.Parameter(tp.randn(2, 3))

        def forward(self, x):
            a = self.const + self.const
            return {"result": x + a}

    _verify_split(_Module(), tp.randn(2, 3))


def test_two_outputs():
    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.const = tp.nn.Parameter(tp.randn(2, 3))

        def forward(self, x):
            a = self.const + self.const
            return x, x + a

    _verify_split(_Module(), tp.randn(2, 3))


def test_three_outputs():
    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.const = tp.nn.Parameter(tp.randn(2, 3))

        def forward(self, x):
            a = self.const + self.const
            return x, x + a, x + a

    _verify_split(_Module(), tp.randn(2, 3))


def test_inline_non_const_has_no_call_module():
    """The data region is a flat graph: every child module is inlined."""

    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.attr = tp.nn.Parameter(tp.randn(2, 3))

        def forward(self, x):
            a = self.attr + self.attr
            return (x - a * x) / 2

    module = _Module()
    folded = _verify_split(module, tp.randn(2, 3))
    assert not any(node.op == "call_module" for node in folded.graph.nodes)


def test_fold_module():
    """A child module applied to a constant input folds as a whole."""

    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin_input = tp.nn.Parameter(tp.randn(4, 4))
            self.lin = tp.nn.Linear(4, 4)

        def forward(self, x):
            return self.lin(self.lin_input) + x

    _verify_split(_Module(), tp.randn(4, 4))


def test_skip_folding_node_fn():
    """A skip that matches everything folds nothing and still runs correctly."""

    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.attr1 = tp.nn.Parameter(tp.randn(2, 3))

        def forward(self, x):
            return x + (self.attr1 + self.attr1)

    module = _Module()
    folded = split_const_subgraphs(module, skip_folding_node_fn=lambda node: True)
    assert folded.const_subgraph_module is None
    sample = tp.randn(2, 3)
    _assert_same(folded(sample), module(sample))


def test_skip_folding_node_fn_leaves_untouched_regions_alone():
    """A skip that matches only the sum keeps the read of the attribute."""

    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.attr1 = tp.nn.Parameter(tp.randn(2, 3))

        def forward(self, x):
            return x + self.attr1 + self.attr1

    module = _Module()
    folded = split_const_subgraphs(
        module, skip_folding_node_fn=lambda node: "add" in str(node.target)
    )
    assert folded.const_subgraph_module is None
    sample = tp.randn(2, 3)
    _assert_same(folded(sample), module(sample))


def test_is_impure_node_preserves_dead_node():
    """A node with no users survives when the caller declares it effectful."""

    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.attr1 = tp.nn.Parameter(tp.randn(2, 3))
            self.attr2 = tp.nn.Parameter(tp.randn(2, 3))

        def forward(self, x):
            folded = self.attr1 + self.attr2
            unused = tp.relu(x)
            return x + folded

    def _userless_relu(node) -> bool:
        return "relu" in str(node.target) and len(node.users) == 0

    def _count_userless_relus(graph) -> int:
        return sum(
            1
            for node in graph.nodes
            if "relu" in str(node.target) and len(node.users) == 0
        )

    default = split_const_subgraphs(_Module())
    assert _count_userless_relus(default.graph) == 0

    kept = split_const_subgraphs(_Module(), is_impure_node=_userless_relu)
    assert _count_userless_relus(kept.graph) == 1


def test_get_unique_attr_name_in_module():
    class _Module(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.taken = 1

        def forward(self, x):
            return x

    module = tp.graph.symbolic_trace(_Module())
    assert get_unique_attr_name_in_module(module, "fresh") == "fresh"
    assert get_unique_attr_name_in_module(module, "taken") == "taken_1"
    assert get_unique_attr_name_in_module(module, "a b.c") == "a_b_c"
    assert get_unique_attr_name_in_module(module, "123") == "_123"
    assert get_unique_attr_name_in_module(module, "") == "constant"
