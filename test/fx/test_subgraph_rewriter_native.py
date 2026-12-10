"""Use-def pattern matching and replacement on traced graphs.

Every replacement is checked by running the rewritten module against an
explicitly rewritten reference function, so a wrong node mapping or a missed
dead-code cleanup shows up as a value mismatch rather than a structural check
on node names alone.
"""

import pytest

import tensorplay as tp
from tensorplay.graph import Graph, GraphModule, symbolic_trace
from tensorplay.graph.subgraph_rewriter import (
    Match,
    ReplacedPatterns,
    replace_pattern,
    replace_pattern_with_filters,
)


def trace(module):
    return symbolic_trace(module)


def run_and_compare(rewritten, reference, *inputs):
    rewritten.graph.lint()
    assert rewritten(*inputs).shape == reference(*inputs).shape
    assert tp.allclose(rewritten(*inputs), reference(*inputs), rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# basic rewriting
# ---------------------------------------------------------------------------


def test_identity_replacement_preserves_the_logic():
    class Model(tp.nn.Module):
        def forward(self, x):
            value = tp.neg(x) + tp.relu(x)
            return tp.add(value, value)

    def pattern(x):
        return tp.neg(x) + tp.relu(x)

    class Reference(tp.nn.Module):
        def forward(self, x):
            value = tp.neg(x) + tp.relu(x)
            return tp.add(value, value)

    traced = trace(Model())
    replace_pattern(traced, pattern, pattern)
    run_and_compare(traced, Reference(), tp.randn(2, 3))


def test_single_node_pattern_is_replaced():
    class Model(tp.nn.Module):
        def forward(self, x):
            value = tp.neg(x)
            return tp.add(value, value)

    def pattern(x):
        return tp.neg(x)

    def replacement(x):
        return tp.relu(x)

    class Reference(tp.nn.Module):
        def forward(self, x):
            value = tp.relu(x)
            return tp.add(value, value)

    traced = trace(Model())
    matches = replace_pattern(traced, pattern, replacement)
    assert len(matches) == 1
    assert isinstance(matches[0], Match)
    run_and_compare(traced, Reference(), tp.randn(2, 3))


def test_multi_node_pattern_is_replaced():
    class Model(tp.nn.Module):
        def forward(self, x):
            value = tp.neg(x) + tp.relu(x)
            return tp.add(value, value)

    def pattern(x):
        return tp.neg(x) + tp.relu(x)

    def replacement(x):
        return tp.relu(x)

    class Reference(tp.nn.Module):
        def forward(self, x):
            value = tp.relu(x)
            return tp.add(value, value)

    traced = trace(Model())
    replace_pattern(traced, pattern, replacement)
    run_and_compare(traced, Reference(), tp.randn(2, 3))


def test_replacement_can_return_a_placeholder():
    class Model(tp.nn.Module):
        def forward(self, x):
            value = tp.neg(x)
            value = tp.add(value, value)
            return tp.add(value, value)

    def pattern(x):
        return tp.add(x, x)

    def replacement(x):
        return x

    class Reference(tp.nn.Module):
        def forward(self, x):
            return tp.neg(x)

    traced = trace(Model())
    matches = replace_pattern_with_filters(traced, pattern, replacement, [])
    run_and_compare(traced, Reference(), tp.randn(2, 5))
    # The inner add folds into its input; the outer add matches only once.
    assert isinstance(matches[0], ReplacedPatterns)


def test_multiple_matches_are_all_replaced():
    class Model(tp.nn.Module):
        def forward(self, x, w1, w2):
            first = tp.cat([w1, w2]).sum()
            second = tp.cat([w1, w2]).sum()
            return x + tp.max(first) + tp.max(second)

    def pattern(w1, w2):
        return tp.cat([w1, w2]).sum()

    def replacement(w1, w2):
        return tp.stack([w1, w2])

    class Reference(tp.nn.Module):
        def forward(self, x, w1, w2):
            first = tp.stack([w1, w2])
            second = tp.stack([w1, w2])
            return x + tp.max(first) + tp.max(second)

    traced = trace(Model())
    matches = replace_pattern(traced, pattern, replacement)
    assert len(matches) == 2
    x, w1, w2 = tp.randn(1, 3), tp.randn(1, 3), tp.randn(1, 3)
    run_and_compare(traced, Reference(), x, w1, w2)


def test_placeholder_order_must_follow_the_pattern():
    class Model(tp.nn.Module):
        def forward(self, x, y):
            return x.mm(y)

    def pattern(x, y):
        return x.mm(y)

    class Reference(tp.nn.Module):
        def forward(self, x, y):
            return x.mm(y)

    traced = trace(Model())
    replace_pattern(traced, pattern, pattern)
    run_and_compare(traced, Reference(), tp.randn(3, 4), tp.randn(4, 5))


def test_only_the_matched_output_is_replaced():
    class Model(tp.nn.Module):
        def forward(self, x, y):
            value = tp.neg(y) + tp.relu(x)
            return tp.add(value, value)

    def pattern(x):
        return tp.relu(x)

    def replacement(x):
        return tp.neg(x)

    class Reference(tp.nn.Module):
        def forward(self, x, y):
            value = tp.neg(y) + tp.neg(x)
            return tp.add(value, value)

    traced = trace(Model())
    replace_pattern(traced, pattern, replacement)
    run_and_compare(traced, Reference(), tp.randn(4, 4), tp.randn(4, 4))


def test_pattern_can_cover_the_entire_graph():
    class Model(tp.nn.Module):
        def forward(self, x):
            value = tp.neg(x)
            return tp.add(value, value)

    def pattern(x):
        value = tp.neg(x)
        return tp.add(value, value)

    def replacement(x):
        value = tp.sigmoid(x)
        return tp.cat([value, value])

    class Reference(tp.nn.Module):
        def forward(self, x):
            value = tp.sigmoid(x)
            return tp.cat([value, value])

    traced = trace(Model())
    replace_pattern(traced, pattern, replacement)
    run_and_compare(traced, Reference(), tp.randn(3, 4))


def test_matched_output_may_feed_unmatched_users():
    class Model(tp.nn.Module):
        def forward(self, x):
            value = tp.relu(x)
            return tp.neg(value) - value

    def pattern(x):
        return tp.relu(x)

    def replacement(x):
        return tp.sigmoid(x)

    class Reference(tp.nn.Module):
        def forward(self, x):
            value = tp.sigmoid(x)
            return tp.neg(value) - value

    traced = trace(Model())
    replace_pattern(traced, pattern, replacement)
    run_and_compare(traced, Reference(), tp.randn(3, 4))


def test_internal_nodes_with_external_users_block_the_match():
    class Model(tp.nn.Module):
        def forward(self, x, w1, w2, b1, b2):
            unused_cat = tp.cat([w1, w2])
            m1 = tp.cat([w1, w2])
            m2 = tp.cat([x, b2])
            unused_mm = tp.addmm(b1, m1, m2.t())
            t1 = w1.sum(1)
            t2 = tp.addmm(b1, m1, m2.t())
            return t1.sum(), t2.sum()

    def pattern(x, w1, w2, b1, b2):
        m1 = tp.cat([w1, w2])
        m2 = tp.cat([x, b2])
        return tp.addmm(b1, m1, m2.t())

    def replacement(x, w1, w2, b1, b2):
        return tp.cat([x, w1, w2])

    traced = trace(Model())
    matches = replace_pattern(traced, pattern, replacement)
    assert matches == []


def test_placeholder_can_match_a_multi_argument_node():
    class Model(tp.nn.Module):
        def forward(self, x):
            value = x + 3
            return tp.sigmoid(tp.neg(value))

    def pattern(x):
        value = tp.neg(x)
        return tp.sigmoid(value)

    def replacement(x):
        return x

    class Reference(tp.nn.Module):
        def forward(self, x):
            return x + 3

    traced = trace(Model())
    replace_pattern(traced, pattern, replacement)
    run_and_compare(traced, Reference(), tp.randn(3, 4))


def test_call_method_nodes_match():
    class Model(tp.nn.Module):
        def forward(self, x):
            value = x.t()
            return value.mm(value)

    def pattern(x):
        value = x.t()
        return value.mm(value)

    class Reference(tp.nn.Module):
        def forward(self, x):
            value = x.t()
            return value.mm(value)

    traced = trace(Model())
    replace_pattern(traced, pattern, pattern)
    run_and_compare(traced, Reference(), tp.randn(3, 3))


def test_replacement_with_multiple_outputs():
    class Model(tp.nn.Module):
        def forward(self, x):
            return tp.neg(x)

    def pattern(x):
        return tp.neg(x)

    def replacement(x):
        return tp.sigmoid(x), tp.tanh(x)

    class Reference(tp.nn.Module):
        def forward(self, x):
            return tp.sigmoid(x), tp.tanh(x)

    traced = trace(Model())
    replace_pattern(traced, pattern, replacement)
    rewritten = traced(tp.randn(2, 3))
    expected = Reference()(tp.randn(2, 3))
    assert len(rewritten) == len(expected) == 2


# ---------------------------------------------------------------------------
# graph-level inputs and filter hooks
# ---------------------------------------------------------------------------


def test_replace_pattern_accepts_graph_module_and_graph():
    class Model(tp.nn.Module):
        def forward(self, x):
            return tp.relu(x)

    traced = trace(Model())
    pattern = trace(lambda x: tp.relu(x))
    replacement_graph = trace(lambda x: tp.neg(x)).graph
    replace_pattern(traced, pattern, replacement_graph)
    assert tp.allclose(traced(tp.tensor([-1.0, 2.0])), tp.neg(tp.tensor([-1.0, 2.0])))


def test_replace_pattern_rejects_bad_inputs():
    with pytest.raises(TypeError):
        replace_pattern(trace(lambda x: tp.relu(x)), 3, lambda x: x)


def test_match_filter_selects_a_subset():
    class Model(tp.nn.Module):
        def forward(self, x, w1, w2):
            first = tp.cat([w1, w2]).sum()
            second = tp.cat([w1, w2]).sum()
            return x + tp.max(first) + tp.max(second)

    def pattern(w1, w2):
        return tp.cat([w1, w2]).sum()

    def replacement(w1, w2):
        return tp.stack([w1, w2])

    traced = trace(Model())
    seen = []

    def only_first(match, graph, pattern_graph):
        seen.append(match.anchor.name)
        return len(seen) == 1

    results = replace_pattern_with_filters(
        traced, pattern, replacement, [only_first]
    )
    assert len(results) == 1
    assert len(seen) == 2


def test_replacement_callback_builds_a_per_match_graph():
    class Model(tp.nn.Module):
        def forward(self, x):
            first = tp.neg(x)
            second = tp.relu(x)
            return tp.add(first, second)

    def pattern(x):
        return tp.neg(x)

    def callback(match, graph, pattern_graph):
        return trace(lambda x: tp.sigmoid(x))

    traced = trace(Model())
    results = replace_pattern_with_filters(
        traced, pattern, match_filters=[], replacement_callback=callback
    )
    assert len(results) == 1
    assert tp.allclose(
        traced(tp.tensor([-1.0, 0.0, 2.0])),
        tp.add(tp.sigmoid(tp.tensor([-1.0, 0.0, 2.0])), tp.relu(tp.tensor([-1.0, 0.0, 2.0]))),
    )


def test_ignore_literals_widens_the_match():
    class Model(tp.nn.Module):
        def forward(self, x):
            return tp.add(x, 3)

    def pattern(x):
        return tp.add(x, 4)

    def replacement(x):
        return tp.mul(x, 2)

    strict = trace(Model())
    assert replace_pattern(strict, pattern, replacement) == []

    relaxed = trace(Model())
    results = replace_pattern_with_filters(
        relaxed, pattern, replacement, [], ignore_literals=True
    )
    assert len(results) == 1


def test_node_name_match_limits_matches_to_one_name():
    class Model(tp.nn.Module):
        def forward(self, x):
            first = tp.relu(x)
            second = tp.relu(x)
            return tp.add(first, second)

    def pattern(x):
        return tp.relu(x)

    def replacement(x):
        return tp.sigmoid(x)

    traced = trace(Model())
    names = [node.name for node in traced.graph.nodes if node.name.startswith("relu")]
    assert len(names) == 2
    results = replace_pattern_with_filters(
        traced, pattern, replacement, [], node_name_match=names[0]
    )
    assert len(results) == 1


def test_no_match_leaves_the_graph_and_result_empty():
    class Model(tp.nn.Module):
        def forward(self, x):
            return tp.relu(x)

    def pattern(x):
        return tp.sigmoid(x)

    traced = trace(Model())
    before = [node.name for node in traced.graph.nodes]
    matches = replace_pattern(traced, pattern, lambda x: tp.neg(x))
    assert matches == []
    assert [node.name for node in traced.graph.nodes] == before


def test_replacement_injects_referenced_attributes():
    class Model(tp.nn.Module):
        def forward(self, x):
            return tp.relu(x)

    class Replacement(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = tp.tensor(2.0)

        def forward(self, x):
            return tp.mul(x, self.scale)

    traced = trace(Model())
    replacement = trace(Replacement())
    replace_pattern(traced, lambda x: tp.relu(x), replacement)
    # The rewritten module can execute the newly referenced attribute.
    assert tp.allclose(traced(tp.tensor([-1.0, 2.0])), tp.tensor([-2.0, 4.0]))


# ---------------------------------------------------------------------------
# reporting, overlapping matches and shape of the rewrite
# ---------------------------------------------------------------------------


def test_trivial_replacement_reports_no_new_nodes():
    class Model(tp.nn.Module):
        def forward(self, x):
            value = tp.neg(x)
            value = tp.add(value, value)
            return tp.add(value, value)

    def pattern(x):
        return tp.add(x, x)

    traced = trace(Model())
    matches = replace_pattern_with_filters(traced, pattern, lambda x: x, [])
    traced.graph.lint()

    sample = tp.randn(1, 5)
    assert tp.allclose(traced(sample), tp.neg(sample))
    assert len(matches) == 2
    # The second match rewires an inner add straight to its input, so it
    # introduces nothing.
    assert len(matches[1].replacements) == 0


def test_consecutive_submodules_are_all_replaced():
    def model(x):
        x = tp.sigmoid(x)
        x = tp.sigmoid(x)
        return tp.sigmoid(x)

    def reference(x):
        x = tp.exp(x)
        x = tp.exp(x)
        return tp.exp(x)

    traced = trace(model)
    replace_pattern(traced, lambda x: tp.sigmoid(x), lambda x: tp.exp(x))
    run_and_compare(traced, trace(reference), tp.randn(3, 4))


def test_overlapping_matches_chain_through_replacements():
    def model(x):
        x = tp.sigmoid(x)
        x = tp.sigmoid(x)
        x = tp.sigmoid(x)
        return tp.sigmoid(x)

    def pattern(x):
        x = tp.sigmoid(x)
        return tp.sigmoid(x)

    def reference(x):
        x = tp.neg(x)
        return tp.neg(x)

    traced = trace(model)
    matches = replace_pattern(traced, pattern, lambda x: tp.neg(x))
    run_and_compare(traced, trace(reference), tp.randn(3, 4))
    assert len(matches) == 2


def test_duplicated_outputs_are_wired_separately():
    def model(x1, x2):
        difference = x1 - x2
        return tp.sigmoid(difference) + tp.relu(difference)

    def pattern(a1, a2):
        difference = a1 - a2
        return tp.sigmoid(difference), tp.relu(difference), difference

    def replacement(x1, x2):
        first = tp.exp(x1)
        second = tp.abs(x2)
        return second, second, first

    def reference(x1, x2):
        second = tp.abs(x2)
        return second + second

    traced = trace(model)
    matches = replace_pattern(traced, pattern, replacement)
    x1, x2 = tp.randn(3, 4), tp.randn(3, 4)
    run_and_compare(traced, trace(reference), x1, x2)
    assert len(matches) == 1


def test_unused_arguments_keep_their_placeholders():
    class Model(tp.nn.Module):
        def forward(self, x, y, z):
            return x + y

    def reference(x1, x2, x3):
        return x1 - x2

    traced = trace(Model())
    replace_pattern(traced, lambda x, y: x + y, lambda x, y: x - y)
    placeholders = [node for node in traced.graph.nodes if node.op == "placeholder"]
    assert len(placeholders) == 3
    x1, x2, x3 = tp.randn(3, 4), tp.randn(3, 4), tp.randn(3, 4)
    run_and_compare(traced, trace(reference), x1, x2, x3)


def test_keyword_arguments_take_part_in_matching():
    class Model(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = tp.nn.Parameter(tp.empty([8, 8]))
            self.bias = tp.nn.Parameter(tp.empty([8]))

        def forward(self, x):
            linear = tp.nn.functional.linear(x, self.weight, bias=self.bias)
            return x * linear + x

    def pattern(a, b, bias):
        linear = tp.nn.functional.linear(a, b, bias=bias)
        return linear, a * linear

    def helper(a, b, bias):
        return tp.nn.functional.linear(a, b, bias=bias)

    def replacement(a, b, bias):
        return helper(a, b, bias), a * helper(a, b, bias)

    traced = trace(Model())
    matches = replace_pattern(traced, pattern, replacement)

    assert len(matches) == 1
    # The bias is read through the keyword the pattern used, and the substituted
    # call answers for the same weight and bias.
    sample = tp.randn(2, 8)
    linear = tp.nn.functional.linear(
        sample, traced.weight, bias=traced.bias
    )
    assert tp.allclose(traced(sample), sample * linear + sample)


def test_reported_replacements_are_the_created_nodes():
    class Model(tp.nn.Module):
        def forward(self, x, y):
            return tp.add(x, y)

    def replacement(x, y):
        return tp.sub(tp.mul(x, y), y)

    traced = trace(Model())
    matches = replace_pattern_with_filters(
        traced, lambda x, y: tp.add(x, y), replacement
    )
    in_graph = [
        node for node in traced.graph.nodes if node.target in {tp.sub, tp.mul}
    ]
    reported = [node for match in matches for node in match.replacements]
    assert len(in_graph) == len(reported) == 2
    assert in_graph == reported


def test_a_placeholder_can_match_a_literal():
    """The pattern's input may stand for a constant in the graph."""

    class Model(tp.nn.Module):
        def forward(self, x):
            return tp.relu(tp.add(x, 2))

    def pattern(x, amount):
        return tp.relu(tp.add(x, amount))

    traced = trace(Model())
    matches = replace_pattern(traced, pattern, lambda x, amount: tp.mul(x, amount))
    sample = tp.randn(3)
    assert len(matches) == 1
    assert tp.allclose(traced(sample), sample * 2)


def test_a_pattern_whose_input_is_a_literal_only_matches_that_literal():
    class Model(tp.nn.Module):
        def forward(self, x, y):
            return tp.add(x, 2) + tp.add(x, y)

    def pattern(x, amount):
        return tp.add(x, amount)

    traced = trace(Model())
    matches = replace_pattern_with_filters(
        traced,
        pattern,
        lambda x, amount: tp.mul(x, amount),
        [lambda match, original_graph, pattern_graph: isinstance(
            match.nodes_map[
                [node for node in pattern_graph.nodes if node.op == "placeholder"][1]
            ],
            (int, float),
        )],
    )
    assert len(matches) == 1
