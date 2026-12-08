"""Sequence index balancers for context-parallel attention.

The balancers only permute integer ranges, so their output can be compared
against concrete index lists on a single process.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed.tensor.experimental._context_parallel._load_balancer import (
    _HeadTailLoadBalancer,
    _LoadBalancer,
    _PerDocumentHeadTailLoadBalancer,
    _PTRRLoadBalancer,
)


# --- head/tail balancing ---------------------------------------------------


def test_head_and_tail_chunks_are_paired():
    indices = _HeadTailLoadBalancer(8, 2, "cpu")._generate_indices()

    assert indices.tolist() == [[0, 1, 6, 7, 2, 3, 4, 5]]
    assert tuple(indices.shape) == (1, 8)
    assert indices.dtype == tp.int32


def test_restoring_inverts_the_permutation():
    balancer = _HeadTailLoadBalancer(8, 2, "cpu")
    indices = balancer._generate_indices()
    restored = balancer._generate_indices(restore=True)

    assert restored.tolist() == [[0, 1, 4, 5, 6, 7, 2, 3]]
    assert restored[0][indices[0]].tolist() == list(range(8))


def test_an_indivisible_sequence_is_rejected():
    with pytest.raises(AssertionError):
        _HeadTailLoadBalancer(7, 2, "cpu")._generate_indices()


# --- per-document balancing ------------------------------------------------


def test_documents_are_balanced_within_one_batch():
    indices = _PerDocumentHeadTailLoadBalancer([[4, 4]], 2, "cpu")._generate_indices()

    assert indices.tolist() == [[0, 3, 4, 7, 1, 2, 5, 6]]


def test_a_per_document_permutation_can_be_restored():
    balancer = _PerDocumentHeadTailLoadBalancer([[4, 4]], 2, "cpu")

    assert balancer._generate_indices(restore=True).tolist() == [
        [0, 4, 5, 1, 2, 6, 7, 3]
    ]


def test_each_batch_entry_is_balanced_independently():
    indices = _PerDocumentHeadTailLoadBalancer([[4], [4]], 2, "cpu")._generate_indices()

    assert indices.tolist() == [[0, 3, 1, 2], [0, 3, 1, 2]]


def test_a_document_that_cannot_be_split_is_rejected():
    with pytest.raises(AssertionError):
        _PerDocumentHeadTailLoadBalancer([[3]], 2, "cpu")._generate_indices()


# --- task scheduling -------------------------------------------------------


def test_tasks_are_paired_by_descending_cost():
    costs = tp.tensor([1.0, 9.0, 5.0, 3.0])

    scheduled = _PTRRLoadBalancer.ptrr_scheduling(costs, 2)

    assert scheduled.tolist() == [[0, 1], [2, 3]]


def test_scheduling_requires_a_one_dimensional_cost_vector():
    with pytest.raises(AssertionError):
        _PTRRLoadBalancer.ptrr_scheduling(tp.ones(2, 2), 2)


def test_scheduling_requires_a_divisible_task_count():
    with pytest.raises(NotImplementedError, match="must be divisible"):
        _PTRRLoadBalancer.ptrr_scheduling(tp.ones(3), 2)


def test_the_balancer_interface_cannot_be_created():
    with pytest.raises(TypeError, match="abstract"):
        _LoadBalancer()
