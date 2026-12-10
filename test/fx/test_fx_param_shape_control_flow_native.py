"""Control flow decided by a parameter's shape, size, rank or element count.

The shape of a parameter is fixed for the lifetime of a module, so a branch on it
resolves once at capture time and the traced graph keeps only the chosen path.
The other path is not recorded, and no data guard is needed to protect the
decision because nothing about the input can change it.
"""

from typing import Any, Callable, List

import pytest

import tensorplay as tp
from tensorplay.graph import GraphModule, Tracer
from tensorplay.graph.proxy import TraceError


class _MmOrReluMm(tp.nn.Module):
    def forward(self, x):
        matrix = self.get_mul_matrix()
        if self.no_relu():
            return tp.mm(x, matrix)
        return tp.relu(tp.mm(x, matrix))

    def get_mul_matrix(self) -> Any:
        return self.param

    def no_relu(self) -> bool:
        raise NotImplementedError


def _by_count(predicate: Callable[[Any], Any]):
    """A module whose branch reads a fact about the parameter's extent."""

    class _ShapeBranch(_MmOrReluMm):
        def __init__(self, channels):
            super().__init__()
            self.param = tp.nn.Parameter(tp.randn(channels, 3))

        def no_relu(self) -> bool:
            return predicate(self.param)

    return _ShapeBranch


def _by_rank(rank: Callable[[Any], Any]):
    """A module whose branch reads the parameter's rank and picks accordingly."""

    class _RankBranch(_MmOrReluMm):
        def __init__(self, param):
            super().__init__()
            self.param = param

        def no_relu(self) -> bool:
            return rank(self.param) == 3

        def get_mul_matrix(self) -> Any:
            return self.param[0] if rank(self.param) == 3 else self.param

    return _RankBranch


_ByShape = _by_count(lambda p: p.shape[0] < 10)
_BySize = _by_count(lambda p: p.size()[0] < 10)
_ByNumel = _by_count(lambda p: p.numel() < 30)
_ByNelement = _by_count(lambda p: p.nelement() < 30)
_ByDim = _by_rank(lambda p: p.dim())
_ByNdim = _by_rank(lambda p: p.ndim)


def _targets(graph) -> List[str]:
    return [str(node.target).rsplit(" ", 1)[0] for node in graph.nodes]


def _assert_same(actual: Any, expected: Any) -> None:
    assert tp.allclose(actual, expected), (actual, expected)


def _verify(mm_only_mod, relu_mod) -> None:
    """The narrow module captures a single matmul, the wide one matmul plus relu,
    and both captured graphs reproduce the eager result."""
    x = tp.randn(10, 5)
    _assert_same(mm_only_mod(x), tp.mm(x, mm_only_mod.get_mul_matrix()))

    narrow = Tracer(execute=True).trace(mm_only_mod)
    narrow_targets = _targets(narrow.graph)
    assert any("mm" in target for target in narrow_targets)
    assert not any("relu" in target for target in narrow_targets)
    _assert_same(
        GraphModule(mm_only_mod, narrow.graph)(x),
        tp.mm(x, mm_only_mod.get_mul_matrix()),
    )
    # A parameter extent is structural, so the branch needs no data guard, and
    # reading the extent leaves no computation behind in the graph.
    assert narrow.meta.get("data_specializations", {}) == {}
    assert not any("numel" in t or "nelement" in t for t in narrow_targets)

    x = tp.randn(10, 15)
    _assert_same(relu_mod(x), tp.relu(tp.mm(x, relu_mod.get_mul_matrix())))

    wide = Tracer(execute=True).trace(relu_mod)
    wide_targets = _targets(wide.graph)
    assert any("mm" in target for target in wide_targets)
    assert any("relu" in target for target in wide_targets)
    _assert_same(
        GraphModule(relu_mod, wide.graph)(x),
        tp.relu(tp.mm(x, relu_mod.get_mul_matrix())),
    )
    assert wide.meta.get("data_specializations", {}) == {}
    assert not any("numel" in t or "nelement" in t for t in wide_targets)


def test_shape():
    _verify(_ByShape(5), _ByShape(15))


def test_size():
    _verify(_BySize(5), _BySize(15))


def test_dim():
    _verify(
        _ByDim(tp.nn.Parameter(tp.randn(2, 5, 3))),
        _ByDim(tp.nn.Parameter(tp.randn(15, 3))),
    )


def test_ndim():
    _verify(
        _ByNdim(tp.nn.Parameter(tp.randn(2, 5, 3))),
        _ByNdim(tp.nn.Parameter(tp.randn(15, 3))),
    )


def test_numel():
    _verify(_ByNumel(5), _ByNumel(15))


def test_nelement():
    _verify(_ByNelement(5), _ByNelement(15))


def test_a_branch_on_an_input_extent_is_refused():
    """The same branch on a captured input is decided by the input, so it cannot
    be resolved during capture; it is refused rather than fixed to one answer."""

    class _InputExtentBranch(tp.nn.Module):
        def forward(self, x):
            if x.shape[0] < 10:
                return tp.mm(x, tp.randn(5, 3))
            return tp.relu(tp.mm(x, tp.randn(15, 3)))

    with pytest.raises(TraceError):
        Tracer().trace(_InputExtentBranch())
