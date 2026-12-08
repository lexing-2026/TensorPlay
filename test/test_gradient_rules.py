"""Gradient stencils: the two borders, the interior, and the graph.

``gradient`` differentiates along one axis with central differences inside
and a one- or three-point stencil at each end.  The edge rule is the part
worth pinning: the interior is the same for both edge orders, a two-point
axis answers the chord at both ends, and the three-point border is the
Lagrange fit through the first (or last) three samples.  Because the answer
is a composition, it also has to carry the recording of the input.
"""

import numpy as np
import pytest

import tensorplay as tp


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


def _t(values):
    return tp.tensor(np.asarray(values, dtype=np.float64))


# ---- border stencils -------------------------------------------------------

def test_a_two_point_axis_answers_the_chord_at_both_ends():
    got = tp.gradient(_t([1.0, 3.0]), spacing=0.5)[0]

    assert _numpy(got).tolist() == [4.0, 4.0]


def test_a_first_order_border_is_the_one_sided_chord():
    got = tp.gradient(_t([1.0, 3.0, 2.0]), edge_order=1)[0]

    assert _numpy(got).tolist() == [2.0, 0.5, -1.0]


def test_a_second_order_border_fits_the_first_three_samples():
    # Left: (-3*y0 + 4*y1 - y2) / 2, right: (3*y5 - 4*y4 + y3) / 2.
    got = tp.gradient(_t([1.0, 3.0, 2.0, 5.0, 4.0, 1.0]), edge_order=2)[0]

    assert _numpy(got).tolist() == [3.5, 0.5, 1.0, 1.0, -2.0, -4.0]


def test_the_interior_is_the_same_for_both_edge_orders():
    values = _t([1.0, 3.0, 2.0, 5.0, 4.0, 1.0])

    first = _numpy(tp.gradient(values, edge_order=1)[0])
    second = _numpy(tp.gradient(values, edge_order=2)[0])

    np.testing.assert_allclose(first[1:-1], second[1:-1])
    assert first[0] != second[0]
    assert first[-1] != second[-1]


def test_the_stencil_runs_along_the_requested_axis():
    matrix = _t([[1.0, 2.0, 4.0], [2.0, 1.0, 3.0]])

    down = tp.gradient(matrix, dim=0)[0]
    across = tp.gradient(matrix, dim=1)[0]

    assert _numpy(down).tolist() == [[1.0, -1.0, -1.0],
                                     [1.0, -1.0, -1.0]]
    assert _numpy(across).tolist() == [[1.0, 1.5, 2.0],
                                       [-1.0, 0.5, 2.0]]


def test_a_negative_axis_counts_from_the_end():
    matrix = _t([[1.0, 2.0, 4.0], [2.0, 1.0, 3.0]])

    np.testing.assert_array_equal(_numpy(tp.gradient(matrix, dim=-1)[0]),
                                  _numpy(tp.gradient(matrix, dim=1)[0]))


# ---- the recording ---------------------------------------------------------

def test_the_answer_carries_the_input_graph():
    source = _t([0.0, 1.0, 3.0, 6.0]).requires_grad_(True)

    got = tp.gradient(source)[0]

    assert source.requires_grad
    assert got.requires_grad
    assert got.grad_fn is not None


def test_a_summed_answer_backpropagates_the_stencil_weights():
    source = _t([0.0, 1.0, 3.0, 6.0]).requires_grad_(True)

    tp.gradient(source)[0].sum().backward()

    np.testing.assert_allclose(_numpy(source.grad),
                               [-1.5, 0.5, -0.5, 1.5])


def test_the_border_stays_differentiable():
    source = _t([0.0, 1.0, 3.0, 6.0]).requires_grad_(True)

    first = tp.gradient(source, edge_order=2)[0]
    second = tp.autograd.grad(first.sum(), source, create_graph=True)[0]

    assert second.grad_fn is not None
    np.testing.assert_allclose(_numpy(second), [-2.0, 2.0, -2.0, 2.0])


# ---- refused forms ---------------------------------------------------------

def test_a_second_order_border_needs_three_samples():
    with pytest.raises(RuntimeError, match="edge_order"):
        tp.gradient(_t([1.0, 2.0]), edge_order=2)


def test_an_edge_order_beyond_two_is_refused():
    with pytest.raises(RuntimeError, match="edge_order"):
        tp.gradient(_t([1.0, 2.0, 3.0]), edge_order=3)
