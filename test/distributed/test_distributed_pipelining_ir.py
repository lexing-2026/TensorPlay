"""Pipeline graph construction and execution."""

import collections

import pytest

import tensorplay as tp
from tensorplay.distributed.pipelining import _IR
from tensorplay.graph.graph import Graph


class TwoLayer(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = tp.nn.Linear(4, 4)
        self.second = tp.nn.Linear(4, 4)

    def forward(self, x):
        return self.second(tp.relu(self.first(x)))


def traced_pipeline():
    model = TwoLayer()
    example = tp.randn(2, 4)
    expected = model(example)
    pipe = _IR.pipeline(
        model, (example,), split_spec={"first": _IR.SplitPoint.END}
    )
    return pipe, model, example, expected


# --- naming ----------------------------------------------------------------


def test_stage_modules_are_named_by_index():
    assert _IR.get_submod_name(0) == "submod_pp_0"
    assert _IR.get_submod_name(3) == "submod_pp_3"


# --- loss selection --------------------------------------------------------


class _GraphValue:
    op = "call_function"


def value_with_op():
    return _GraphValue()


def test_a_false_spec_selects_nothing():
    assert _IR._find_loss_from_output_and_spec(value_with_op(), False) is None


def test_a_true_spec_selects_a_graph_value():
    value = value_with_op()

    assert _IR._find_loss_from_output_and_spec(value, True) is value


def test_a_true_spec_needs_a_graph_value():
    with pytest.raises(RuntimeError, match="must select a graph value"):
        _IR._find_loss_from_output_and_spec(5, True)


def test_a_mapping_spec_selects_the_marked_entry():
    value = value_with_op()

    found = _IR._find_loss_from_output_and_spec(
        {"loss": value, "other": 1}, {"loss": True, "other": False}
    )

    assert found is value


def test_mapping_keys_must_match():
    with pytest.raises(RuntimeError, match="keys do not match"):
        _IR._find_loss_from_output_and_spec({"a": 1}, {"b": True})


def test_a_sequence_spec_selects_the_marked_position():
    value = value_with_op()

    found = _IR._find_loss_from_output_and_spec(
        (1, value), (False, True)
    )

    assert found is value


def test_sequence_lengths_must_match():
    with pytest.raises(RuntimeError, match="length does not match"):
        _IR._find_loss_from_output_and_spec((1, 2), (True,))


def test_mismatched_structures_are_rejected():
    with pytest.raises(RuntimeError, match="structure does not match"):
        _IR._find_loss_from_output_and_spec(1, {"loss": True})


def test_a_selection_that_matches_nothing_is_rejected():
    with pytest.raises(RuntimeError, match="did not select"):
        _IR._find_loss_from_output_and_spec((1, 2), (False, False))


class _OutputNode:
    op = "output"

    def __init__(self, args):
        self.args = args


class _FakeGraph:
    def __init__(self, nodes):
        self.nodes = nodes


def test_the_output_node_is_found():
    value = tp.ones(2)

    found, node, spec = _IR._find_loss_output(
        object(), _FakeGraph([_OutputNode((value,))]), None
    )

    assert found is None
    assert node.op == "output"
    assert spec is None


def test_a_dict_output_named_loss_is_selected_automatically():
    value = tp.ones(2)

    found, _, spec = _IR._find_loss_output(
        object(), _FakeGraph([_OutputNode(({"loss": value, "aux": 1},))]), None
    )

    assert found is value
    assert spec == {"loss": True, "aux": False}


def test_a_trivial_wrapper_selects_the_only_output():
    value = tp.ones(2)
    wrapper = _IR.TrivialLossWrapper(tp.nn.Linear(2, 2), lambda a, b: a)

    found, _, spec = _IR._find_loss_output(
        wrapper, _FakeGraph([_OutputNode((value,))]), None
    )

    assert found is value
    assert spec is True


def test_exactly_one_output_node_is_required():
    with pytest.raises(RuntimeError, match="exactly one output node"):
        _IR._find_loss_output(
            object(),
            _FakeGraph([_OutputNode((1,)), _OutputNode((2,))]),
            None,
        )


def test_a_missing_loss_node_leaves_the_graph_unchanged():
    graph = _FakeGraph([])

    assert _IR._insert_stage_symbolic_backward(graph, None, None) is graph


# --- placeholder ordering --------------------------------------------------


class _Node:
    def __init__(self, op):
        self.op = op


def test_placeholders_are_moved_before_other_nodes():
    placeholders = [_Node("placeholder"), _Node("placeholder")]
    graph = _FakeGraph([_Node("call_function"), placeholders[0], _Node("output"), placeholders[1]])

    _IR._move_placeholders_to_front(graph)

    assert [node.op for node in graph.nodes] == [
        "placeholder",
        "placeholder",
        "call_function",
        "output",
    ]


def test_an_empty_graph_is_returned_as_is():
    graph = _FakeGraph([])

    assert _IR._move_placeholders_to_front(graph) is graph


def test_a_graph_without_placeholders_is_returned_as_is():
    graph = _FakeGraph([_Node("output")])

    assert _IR._move_placeholders_to_front(graph) is graph


def test_a_read_only_node_list_is_left_unchanged():
    class _ReadOnly(_FakeGraph):
        def __init__(self):
            self._nodes = []

        @property
        def nodes(self):
            return self._nodes

        @nodes.setter
        def nodes(self, value):
            raise AttributeError("read only")

    graph = _ReadOnly()
    graph._nodes = [_Node("call_function"), _Node("placeholder")]
    original = list(graph.nodes)

    result = _IR._move_placeholders_to_front(graph)

    assert result is graph
    assert [node.op for node in graph.nodes] == [
        node.op for node in original
    ]


# --- sequencing ------------------------------------------------------------


def test_a_sequential_can_be_rebuilt_as_a_pipe_sequential():
    source = tp.nn.Sequential(tp.nn.Linear(2, 2), tp.nn.ReLU())

    rebuilt = _IR.PipeSequential.from_sequential(source)

    assert isinstance(rebuilt, _IR.PipeSequential)
    assert len(rebuilt) == 2


def test_a_pipe_sequential_applies_every_member():
    layers = _IR.PipeSequential(
        tp.nn.Linear(2, 2, bias=False), tp.nn.ReLU()
    )
    layers[0].weight.data = tp.ones(2, 2)

    assert layers(tp.ones(1, 2)).tolist() == [[2.0, 2.0]]


def test_the_split_marker_is_a_no_op_outside_tracing():
    assert _IR.pipe_split() is None


def test_a_loss_wrapper_must_be_overridden():
    with pytest.raises(NotImplementedError, match="must be overridden"):
        _IR.LossWrapper(tp.nn.Identity(), lambda a, b: a)(1, 2)


def test_a_trivial_loss_wrapper_feeds_the_target():
    wrapper = _IR.TrivialLossWrapper(
        tp.nn.Identity(), lambda output, target: (output - target).abs()
    )

    assert wrapper(tp.tensor([3.0]), tp.tensor([1.0])).tolist() == [2.0]


# --- executor helpers ------------------------------------------------------


def test_values_are_mapped_through_tuples_lists_and_mappings():
    mapped = _IR.DetachExecutor._map_values(
        ([1, 2], {"a": 3}, slice(1, 4, 1)),
        lambda value: value * 2 if isinstance(value, int) else value,
    )

    assert mapped == ([2, 4], {"a": 6}, slice(2, 8, 2))


def test_named_tuples_keep_their_type():
    Pair = collections.namedtuple("Pair", ["left", "right"])

    mapped = _IR.DetachExecutor._map_values(Pair(1, 2), lambda value: value + 1)

    assert mapped == Pair(2, 3)
    assert type(mapped) is Pair


def test_detached_tensors_keep_requiring_gradients():
    executor = _IR.DetachExecutor(None)
    source = tp.ones(3).requires_grad_(True)

    detached = executor._detach_tensor(source)

    assert detached is not source
    assert detached.requires_grad is True
    assert executor._detach_tensor(source) is detached


def test_plain_tensors_and_other_values_pass_through():
    executor = _IR.DetachExecutor(None)
    tensor = tp.ones(3)

    assert executor._detach_tensor(tensor) is tensor
    assert executor._detach_tensor(5) == 5


def test_a_module_without_a_graph_is_called_directly():
    executor = _IR.DetachExecutor(tp.nn.ReLU())
    executor.value_remap[1] = 2

    assert executor.run(tp.tensor([-1.0, 2.0])).tolist() == [0.0, 2.0]
    assert executor.value_remap == {}


def test_a_traced_module_is_executed_by_the_forward_loop():
    pipe, _, example, expected = traced_pipeline()
    executor = _IR.DetachExecutor(pipe.split_gm)

    result = executor.run(example)

    assert result.tolist() == expected.tolist()


# --- node serialization ----------------------------------------------------


def test_node_references_are_resolved_through_containers():
    references = {"a": "first", "b": "second"}
    value = (
        _IR._NodeReference("a"),
        [_IR._NodeReference("b")],
        {"a": _IR._NodeReference("a")},
        slice(_IR._NodeReference("a"), None, None),
    )

    resolved = _IR._resolve_node_references(value, references)

    assert resolved[0] == "first"
    assert resolved[1] == ["second"]
    assert resolved[2] == {"a": "first"}
    assert resolved[3] == slice("first", None, None)


def test_a_graph_survives_a_node_list_round_trip():
    graph = Graph()
    left = graph.placeholder("left")
    right = graph.placeholder("right")
    added = graph.call_function(tp.add, (left, right))
    graph.output(added)

    rebuilt = _IR._LinearNodeList(list(graph.nodes)).to_graph()

    assert [node.op for node in rebuilt.nodes] == [
        node.op for node in graph.nodes
    ]
    assert [node.name for node in rebuilt.nodes] == [
        node.name for node in graph.nodes
    ]
    assert rebuilt.nodes[2].target is tp.add
    assert rebuilt.nodes[2].args[0] is rebuilt.nodes[0]
    assert rebuilt.nodes[2].args[1] is rebuilt.nodes[1]


def test_a_dummy_module_takes_its_body_from_a_mapping():
    module = _IR.DummyModule({"answer": 42})

    assert module.answer == 42


def test_direct_serialization_round_trips_a_graph_module():
    pipe, _, example, expected = traced_pipeline()

    factory, arguments = _IR._direct_serialization_reduce(pipe.split_gm)
    rebuilt = factory(*arguments)

    assert factory is _IR._direct_serialization_deserialize
    assert "graph" not in arguments[0]
    assert isinstance(rebuilt, type(pipe.split_gm))
    assert rebuilt(example).tolist() == expected.tolist()


# --- split annotation ------------------------------------------------------


def test_split_points_can_be_annotated():
    model = TwoLayer()

    annotated = _IR.annotate_split_points(
        model, {"first": _IR.SplitPoint.END}
    )

    assert isinstance(annotated.first, _IR.PipeSplitWrapper)
    assert annotated.first.split_point is _IR.SplitPoint.END


def test_a_split_point_must_be_a_marker():
    with pytest.raises(TypeError, match="must be a SplitPoint"):
        _IR.annotate_split_points(TwoLayer(), {"first": "end"})


def test_a_missing_module_path_is_reported():
    with pytest.raises(AttributeError, match="does not exist"):
        _IR.annotate_split_points(TwoLayer(), {"missing": _IR.SplitPoint.END})


def test_a_wrapper_can_split_before_or_after_forwarding():
    inner = tp.nn.ReLU()
    before = _IR.PipeSplitWrapper(inner, _IR.SplitPoint.BEGINNING)
    after = _IR.PipeSplitWrapper(inner, _IR.SplitPoint.END)
    value = tp.tensor([-1.0, 2.0])

    assert before(value).tolist() == [0.0, 2.0]
    assert after(value).tolist() == [0.0, 2.0]


def test_an_unknown_split_point_is_rejected():
    wrapper = _IR.PipeSplitWrapper(tp.nn.ReLU(), None)

    with pytest.raises(ValueError, match="unsupported split point"):
        wrapper(tp.ones(2))


# --- stage extraction ------------------------------------------------------


def test_a_pipe_sequential_yields_its_members():
    pipe = _IR.PipeSequential(tp.nn.Linear(2, 2), tp.nn.ReLU())

    assert _IR._extract_stages(pipe, 0) == list(pipe)


def test_split_wrappers_divide_a_sequential():
    sequential = tp.nn.Sequential(
        tp.nn.Linear(2, 2),
        _IR.PipeSplitWrapper(tp.nn.ReLU(), _IR.SplitPoint.END),
        tp.nn.Linear(2, 2),
    )

    stages = _IR._extract_stages(sequential, 0)

    assert len(stages) == 2
    assert all(isinstance(stage, _IR.PipeSequential) for stage in stages)
    assert [len(stage) for stage in stages] == [2, 1]


def test_a_sequential_without_markers_is_one_stage():
    sequential = tp.nn.Sequential(tp.nn.Linear(2, 2), tp.nn.ReLU())

    stages = _IR._extract_stages(sequential, 0)

    assert stages == [sequential]


def test_numbered_submodules_are_sorted_by_name():
    holder = tp.nn.ModuleDict(
        {
            "submod_1": tp.nn.ReLU(),
            "submod_0": tp.nn.Sigmoid(),
        }
    )

    stages = _IR._extract_stages(holder, 0)

    assert [type(stage).__name__ for stage in stages] == ["Sigmoid", "ReLU"]


def test_a_leaf_module_repeats_to_the_requested_count():
    layer = tp.nn.Linear(2, 2)

    assert _IR._extract_stages(layer, 0) == [layer]
    assert _IR._extract_stages(layer, 3) == [layer, layer, layer]


# --- full pipeline construction --------------------------------------------


def test_a_pipeline_is_split_at_the_marker():
    pipe, _, example, expected = traced_pipeline()

    assert pipe.num_stages == 2
    assert pipe.has_loss_and_backward is False
    assert pipe.loss_spec is None
    assert [type(stage).__name__ for stage in pipe._stages] == [
        "GraphModule",
        "GraphModule",
    ]
    assert pipe.executor.run(example).tolist() == expected.tolist()


def test_pipeline_inspection_helpers_work():
    pipe, _, _, _ = traced_pipeline()

    info = pipe.info()
    readable = pipe.print_readable(False)

    assert info.num_stages == 2
    assert "GraphModule" in readable or "GraphModuleImpl" in readable
    assert isinstance(pipe.get_stage_module(0), type(pipe.split_gm))
    assert repr(pipe)


def test_split_spec_and_policy_are_exclusive():
    with pytest.raises(ValueError, match="cannot be used together"):
        _IR.pipeline(
            TwoLayer(),
            (tp.randn(2, 4),),
            split_spec={"first": _IR.SplitPoint.END},
            split_policy=lambda node: 1,
        )


def test_an_unexpected_graph_node_is_rejected():
    graph = Graph()
    left = graph.placeholder("left")
    right = graph.placeholder("right")
    graph.call_function(tp.add, (left, right))
    graph.output(graph.call_function(tp.add, (left, right)))

    class _Module:
        def __init__(self, graph):
            self.graph = graph

        def named_children(self):
            return []

    with pytest.raises(AssertionError, match="Unexpected node"):
        _IR.Pipe(_Module(graph), 1)


def test_iterating_graph_modules_visits_each_module_once():
    pipe, _, _, _ = traced_pipeline()

    modules = _IR._iter_graph_modules(pipe.split_gm)
    repeated = _IR._iter_graph_modules(pipe.split_gm, {id(pipe.split_gm)})

    assert pipe.split_gm in modules
    assert len({id(module) for module in modules}) == len(modules)
    assert repeated == []
