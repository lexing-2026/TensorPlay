"""Forward signatures survive tracing, whether annotations are values or text.

An annotation is not part of what the graph computes, so tracing must not trip
over one that names a type only available as a string, nor over a callable taken
as an ordinary argument.
"""

import tensorplay as tp
from tensorplay.graph import symbolic_trace


class _Doubler:
    def __call__(self, x):
        return tp.add(x, x)


class _PlainAnnotation(tp.nn.Module):
    def forward(self, x: tp.Tensor, doubler: _Doubler) -> tp.Tensor:
        return doubler(x)


class _TextAnnotation(tp.nn.Module):
    def forward(self, x: "tp.Tensor", doubler: "_Doubler") -> "tp.Tensor":
        return doubler(x)


class _SequenceAnnotation(tp.nn.Module):
    def forward(self, x: list[tp.Tensor], doubler: _Doubler) -> tp.Tensor:
        return doubler(x[0])


class _SequenceTextAnnotation(tp.nn.Module):
    def forward(self, x: "list[tp.Tensor]", doubler: "_Doubler") -> "tp.Tensor":
        return doubler(x[0])


def _sample():
    return tp.rand(2, 3)


def _assert_doubled(module, argument):
    traced = symbolic_trace(module)
    tensor = argument[0] if isinstance(argument, list) else argument
    assert tp.allclose(traced(argument, _Doubler()), tp.add(tensor, tensor))


def test_plain_annotations_trace():
    _assert_doubled(_PlainAnnotation(), _sample())


def test_text_annotations_trace():
    _assert_doubled(_TextAnnotation(), _sample())


def test_sequence_annotations_trace():
    _assert_doubled(_SequenceAnnotation(), [_sample()])


def test_sequence_text_annotations_trace():
    _assert_doubled(_SequenceTextAnnotation(), [_sample()])


def test_graph_keeps_one_placeholder_per_argument():
    traced = symbolic_trace(_PlainAnnotation())
    placeholders = [node for node in traced.graph.nodes if node.op == "placeholder"]
    assert [node.name for node in placeholders] == ["x", "doubler"]
