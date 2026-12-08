"""Histogram edges and counts: the range rules, including an empty input.

``histogram`` answers the bin counts and the edges that produced them.  The
edges are the interesting half: an explicit range is used as given, a missing
range is taken from the data, an empty input falls back to the unit interval,
and an all-equal input is widened by half a bin so the width is never zero.
Each count is checked against the same rule the edges define: low edge
included, high edge excluded, last bin closed on both ends, values off the
range dropped, missing values dropped.
"""

import numpy as np
import pytest

import tensorplay as tp

NAN = float("nan")


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


def _run(data, bins, **kwargs):
    counts, edges = tp.histogram(tp.tensor(np.asarray(data, dtype=np.float32)),
                                 bins, **kwargs)
    return _numpy(counts), _numpy(edges)


def test_an_empty_input_falls_back_to_the_unit_interval():
    counts, edges = _run([], 3)

    np.testing.assert_allclose(edges, np.linspace(0.0, 1.0, 4))
    np.testing.assert_array_equal(counts, np.zeros(3))


def test_an_empty_input_keeps_an_explicit_range():
    counts, edges = _run([], 3, range=(2.0, 3.0))

    np.testing.assert_allclose(edges, np.linspace(2.0, 3.0, 4))
    np.testing.assert_array_equal(counts, np.zeros(3))


def test_an_all_equal_input_is_widened_by_half_a_bin():
    counts, edges = _run([2.0, 2.0], 3)

    np.testing.assert_allclose(edges, np.linspace(1.5, 2.5, 4))
    assert counts.tolist() == [0.0, 2.0, 0.0]


def test_an_explicit_range_wider_than_the_data_is_used_as_given():
    counts, edges = _run([1.0, 1.0], 4, range=(0.0, 4.0))

    np.testing.assert_allclose(edges, [0.0, 1.0, 2.0, 3.0, 4.0])
    assert counts.tolist() == [0.0, 2.0, 0.0, 0.0]


def test_a_value_on_the_high_edge_belongs_to_the_last_bin():
    counts, edges = _run([0.0, 1.0, 1.5, 2.0], 2, range=(0.0, 2.0))

    np.testing.assert_allclose(edges, [0.0, 1.0, 2.0])
    assert counts.tolist() == [1.0, 3.0]


def test_values_outside_the_range_and_missing_values_are_dropped():
    counts, _ = _run([-1.0, 0.5, 3.0, NAN], 2, range=(0.0, 2.0))

    assert counts.tolist() == [1.0, 0.0]


def test_a_weight_contributes_its_own_mass():
    counts, _ = tp.histogram(tp.tensor([0.5, 0.5, 1.5]), 2,
                             range=(0.0, 2.0),
                             weight=tp.tensor([1.0, 2.0, 3.0]))

    assert _numpy(counts).tolist() == [3.0, 3.0]


def test_density_divides_each_count_by_its_width_and_the_total():
    counts, _ = tp.histogram(tp.tensor([0.5, 0.5, 1.5]), 2,
                             range=(0.0, 2.0), density=True)

    np.testing.assert_allclose(_numpy(counts), [2.0 / 3.0, 1.0 / 3.0])


def test_a_tensor_of_edges_is_taken_verbatim():
    counts, edges = tp.histogram(tp.tensor([1.0, 3.0, 5.0]),
                                 tp.tensor([0.0, 2.0, 4.0, 6.0]))

    np.testing.assert_array_equal(_numpy(edges), [0.0, 2.0, 4.0, 6.0])
    assert _numpy(counts).tolist() == [1.0, 1.0, 1.0]


def test_a_whole_number_input_is_refused():
    with pytest.raises(TypeError, match="floating-point"):
        tp.histogram(tp.tensor([0, 1, 2]), 2)


def test_a_non_positive_bin_count_is_refused():
    with pytest.raises(ValueError, match="bins must be"):
        tp.histogram(tp.tensor([1.0]), 0)


def test_a_reversed_range_is_refused():
    with pytest.raises(ValueError, match="min should not exceed max"):
        tp.histogram(tp.tensor([1.0]), 2, range=(2.0, 1.0))


def test_a_non_finite_range_is_refused():
    with pytest.raises(ValueError, match="not finite"):
        tp.histogram(tp.tensor([1.0]), 2, range=(0.0, float("inf")))
