"""Node lifecycle hooks fire for creation, replacement and erasure.

A rewrite that copies a node, points the old uses at the copy and then drops the
original exercises all three, so one pass over the graph is enough to see that
each hook was reached and that unregistering clears it.
"""

import tensorplay as tp
from tensorplay.graph import symbolic_trace


def _traced():
    def fn(a, b, c):
        x = tp.nn.functional.linear(a, b)
        x = x + c
        return x.cos()

    return symbolic_trace(fn)


def test_hooks_observe_node_updates():
    graph_module = _traced()
    seen = []

    def create_hook(node):
        seen.append(("create", node.name))

    def erase_hook(node):
        seen.append(("erase", node.name))

    def replace_hook(old, new, user):
        seen.append(("replace", old.name, new, user.name))

    graph_module._register_create_node_hook(create_hook)
    graph_module._register_erase_node_hook(erase_hook)
    graph_module._register_replace_node_hook(replace_hook)

    graph = graph_module.graph
    placeholder = next(node for node in graph.find_nodes(op="placeholder"))
    # The copy goes in front of the first reader, so the graph stays ordered.
    with graph.inserting_before(placeholder.next):
        duplicate = graph.node_copy(placeholder)
    placeholder.replace_all_uses_with(duplicate)
    graph.erase_node(placeholder)

    assert seen[0] == ("create", duplicate.name)
    assert duplicate.name.startswith("a_")
    assert ("replace", "a", duplicate.name, "linear") in seen
    assert seen[-1] == ("erase", "a")

    graph_module._unregister_create_node_hook(create_hook)
    graph_module._unregister_erase_node_hook(erase_hook)
    graph_module._unregister_replace_node_hook(replace_hook)
    assert graph_module._create_node_hooks == []
    assert graph_module._erase_node_hooks == []
    assert graph_module._replace_hooks == []


def test_every_registered_hook_is_called():
    graph_module = _traced()
    calls = []

    graph_module._register_create_node_hook(lambda node: calls.append(("first", node.name)))
    graph_module._register_create_node_hook(lambda node: calls.append(("second", node.name)))

    graph = graph_module.graph
    placeholder = next(node for node in graph.find_nodes(op="placeholder"))
    with graph.inserting_before(placeholder.next):
        graph.node_copy(placeholder)

    assert [kind for kind, _ in calls] == ["first", "second"]


def test_a_node_replaced_by_a_later_one_is_refused():
    graph_module = _traced()
    graph = graph_module.graph
    placeholder = next(node for node in graph.find_nodes(op="placeholder"))
    appended = graph.node_copy(placeholder)

    try:
        placeholder.replace_all_uses_with(appended)
    except tp.graph._utils.GraphCaptureError as error:
        assert "appears later in the graph" in str(error)
    else:
        raise AssertionError("expected the graph to refuse the replacement")
