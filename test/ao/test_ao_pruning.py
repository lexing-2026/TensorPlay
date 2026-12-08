"""Pruning of module tensors.

A pruning method replaces one named tensor of a module by a reparameterized
pair: the original values live in ``<name>_orig``, a binary mask lives in the
``<name>_mask`` buffer, and ``<name>`` holds their product.  Before every
forward pass a pre-hook recomputes the product, so training keeps updating the
original values while the pruned entries stay at zero.

The methods differ only in how the mask is chosen: by magnitude, at random,
over whole channels, across several modules under one shared budget, or from a
mask supplied by the caller.
"""

import io
import pickle

import pytest

import tensorplay as tp
import tensorplay.nn as nn
from tensorplay.ao.pruning import (
    BasePruningMethod,
    L1Unstructured,
    LnStructured,
    PruningContainer,
    RandomStructured,
    RandomUnstructured,
    custom_from_mask,
    global_unstructured,
    identity,
    is_pruned,
    l1_unstructured,
    ln_structured,
    random_structured,
    random_unstructured,
    remove,
)
from tensorplay.ao.pruning.utils import compute_nparams_to_prune


def _fresh_linear(dims=3):
    tp.manual_seed(42)
    return nn.Linear(dims, dims)


def _zero_count(module, name="weight"):
    return int((getattr(module, name) == 0).sum())


def _zero_rows(module, name="weight"):
    tensor = getattr(module, name)
    return [bool((tensor[i] == 0).all()) for i in range(tensor.shape[0])]


# ---------------------------------------------------------------------------
# amount validation and conversion
# ---------------------------------------------------------------------------


def test_amount_must_be_numeric():
    with pytest.raises(TypeError, match="Invalid type for amount"):
        L1Unstructured(amount="half")


def test_amount_must_be_a_fraction_or_a_non_negative_count():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        L1Unstructured(amount=-1)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        L1Unstructured(amount=1.5)


def test_amount_bounds_are_inclusive():
    assert L1Unstructured(amount=0.0).amount == 0.0
    assert L1Unstructured(amount=1.0).amount == 1.0


def test_fractional_amounts_round_to_the_nearest_count():
    assert compute_nparams_to_prune(0.0, 10) == 0
    assert compute_nparams_to_prune(0.25, 10) == 2
    assert compute_nparams_to_prune(1.0, 10) == 10
    assert compute_nparams_to_prune(0.5, 3) == 2


def test_integer_amounts_are_used_directly():
    assert compute_nparams_to_prune(4, 100) == 4


def test_count_cannot_exceed_the_number_of_units():
    module = _fresh_linear(4)

    with pytest.raises(ValueError, match="should be smaller"):
        l1_unstructured(module, "weight", amount=100)


def test_structured_pruning_requires_a_multidimensional_tensor():
    module = _fresh_linear()

    with pytest.raises(ValueError, match="multidimensional"):
        ln_structured(module, "bias", amount=1, n=1, dim=0)


def test_structured_pruning_rejects_an_out_of_range_dimension():
    with pytest.raises(IndexError, match="Invalid index"):
        ln_structured(_fresh_linear(), "weight", amount=1, n=1, dim=5)


# ---------------------------------------------------------------------------
# unstructured methods
# ---------------------------------------------------------------------------


def test_l1_unstructured_prunes_the_smallest_magnitudes():
    module = nn.Linear(2, 2)
    with tp.no_grad():
        module.weight.copy_(tp.tensor([[0.1, -5.0], [3.0, 0.2]]))

    l1_unstructured(module, "weight", amount=1)

    assert module.weight_mask.tolist() == [[0.0, 1.0], [1.0, 1.0]]


def test_l1_unstructured_prunes_half():
    module = _fresh_linear(4)

    l1_unstructured(module, "weight", amount=0.5)

    assert is_pruned(module)
    assert int((module.weight_mask == 0).sum()) == module.weight.numel() // 2


def test_l1_unstructured_honours_importance_scores():
    module = nn.Linear(4, 3)
    scores = tp.tensor(
        [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]]
    )
    before = module.weight.clone()

    l1_unstructured(module, "weight", amount=4, importance_scores=scores)

    # The lowest scores sit in the first row, which is entirely removed.
    assert module.weight_mask.tolist() == [
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
    ]
    assert bool((module.weight_orig == before).all())


def test_importance_scores_must_match_the_parameter_shape():
    module = _fresh_linear(4)

    with pytest.raises(AssertionError, match="same shape"):
        l1_unstructured(module, "weight", amount=1, importance_scores=tp.ones(2, 2))


def test_random_unstructured_prunes_the_requested_count():
    module = _fresh_linear(4)

    random_unstructured(module, "weight", amount=3)

    assert int((module.weight_mask == 0).sum()) == 3


def test_random_unstructured_with_a_zero_amount_keeps_everything():
    module = _fresh_linear(4)

    random_unstructured(module, "weight", amount=0.0)

    assert int((module.weight_mask == 0).sum()) == 0
    assert bool((module.weight == module.weight_orig).all())


def test_identity_pruning_keeps_every_value():
    module = nn.Linear(2, 2)

    identity(module, "weight")

    assert is_pruned(module)
    assert float(module.weight_mask.sum()) == 4.0
    assert bool((module.weight == module.weight_orig).all())


def test_custom_mask_zeroes_the_entries_it_selects():
    module = _fresh_linear()

    mask = tp.ones_like(module.weight)
    mask[:, 0] = 0
    custom_from_mask(module, "weight", mask)

    assert int((module.weight_mask == 0).sum()) == 3
    assert int((module.weight == 0).sum()) == 3


def test_custom_mask_accepts_boolean_values():
    module = nn.Linear(3, 2)

    custom_from_mask(
        module,
        "weight",
        tp.tensor([[True, False, True], [False, True, False]]),
    )

    assert module.weight_mask.dtype == tp.float32
    assert module.weight_mask.tolist() == [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]


# ---------------------------------------------------------------------------
# forward and backward behaviour
# ---------------------------------------------------------------------------


def test_pruned_forward_uses_the_mask():
    module = _fresh_linear(3)
    inputs = tp.rand(2, 3)
    reference = module(inputs)

    l1_unstructured(module, "weight", amount=0.5)

    assert not tp.allclose(module(inputs), reference)
    assert tuple(module(inputs).shape) == tuple(reference.shape)


def test_mask_is_reapplied_before_each_forward():
    module = _fresh_linear(4)
    random_unstructured(module, "weight", amount=3)
    pruned = int((module.weight_mask == 0).sum())
    assert pruned == 3

    with tp.no_grad():
        module.weight_orig.fill_(5.0)
    module(tp.ones(4))

    assert int((module.weight == 0).sum()) == pruned


def test_gradient_reaches_only_the_unpruned_entries():
    module = nn.Linear(3, 2)
    custom_from_mask(
        module, "weight", tp.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    )

    module(tp.ones(2, 3)).sum().backward()

    assert module.weight_orig.grad.tolist() == [[2.0, 0.0, 2.0], [0.0, 2.0, 0.0]]


def test_structured_pruning_zeroes_the_gradient_of_whole_channels():
    module = _fresh_linear(4)
    ln_structured(module, "weight", amount=1, n=1, dim=0)
    removed = [i for i, zero in enumerate(_zero_rows(module)) if zero]
    assert len(removed) == 1

    module(tp.ones(2, 4)).sum().backward()

    for i in range(module.weight.shape[0]):
        row = module.weight_orig.grad[i]
        if i in removed:
            assert bool((row == 0).all())
        else:
            assert float(row.abs().sum()) > 0.0


def test_remove_keeps_the_values_and_restores_a_trainable_parameter():
    module = _fresh_linear(4)
    l1_unstructured(module, "weight", amount=0.5)
    zeros = int((module.weight == 0).sum())

    remove(module, "weight")

    assert not is_pruned(module)
    assert not hasattr(module, "weight_orig")
    assert not hasattr(module, "weight_mask")
    assert int((module.weight == 0).sum()) == zeros
    assert module.weight.requires_grad is True
    assert module.weight.is_leaf is True
    assert tuple(module(tp.ones(4)).shape) == (4,)


def test_remove_without_pruning_raises():
    with pytest.raises(ValueError, match="has to be pruned"):
        remove(_fresh_linear(), "weight")


def test_remove_cannot_run_twice():
    module = _fresh_linear()
    l1_unstructured(module, "weight", amount=0.5)
    remove(module, "weight")

    with pytest.raises(ValueError, match="has to be pruned"):
        remove(module, "weight")


# ---------------------------------------------------------------------------
# iterative pruning and containers
# ---------------------------------------------------------------------------


def test_second_pruning_is_folded_into_one_container():
    module = _fresh_linear(4)
    random_structured(module, "weight", amount=2, dim=0)
    l1_unstructured(module, "weight", amount=0.5)

    hooks = [
        hook
        for hook in module._forward_pre_hooks.values()
        if isinstance(hook, BasePruningMethod)
    ]
    assert len(hooks) == 1
    assert isinstance(hooks[0], PruningContainer)
    assert len(hooks[0]._pruning_methods) == 2
    # The structured pass removed two rows; the later pass only ranks what is
    # left, so those rows stay entirely zero.
    assert sum(_zero_rows(module)) >= 2


def test_container_exposes_its_methods_as_a_sequence():
    method = L1Unstructured(amount=0.1)
    method._tensor_name = "weight"
    container = PruningContainer(method)

    assert len(container) == 1
    assert [type(item) for item in container] == [L1Unstructured]
    assert isinstance(container[0], L1Unstructured)
    assert container._tensor_name == "weight"


def test_container_rejects_a_method_for_another_tensor():
    method = L1Unstructured(amount=0.1)
    method._tensor_name = "weight"
    container = PruningContainer(method)

    other = L1Unstructured(amount=0.1)
    other._tensor_name = "bias"

    with pytest.raises(ValueError, match="parameter named"):
        container.add_pruning_method(other)


def test_container_rejects_a_non_method():
    method = L1Unstructured(amount=0.1)
    method._tensor_name = "weight"
    container = PruningContainer(method)

    with pytest.raises(TypeError, match="not a BasePruningMethod"):
        container.add_pruning_method("prune it")


def test_container_accepts_a_none_entry():
    method = L1Unstructured(amount=0.1)
    method._tensor_name = "weight"
    container = PruningContainer(method)

    container.add_pruning_method(None)

    assert len(container) == 2
    assert container[1] is None


def test_later_pruning_respects_the_previous_mask():
    module = _fresh_linear(4)
    random_structured(module, "weight", amount=2, dim=0)
    removed_rows = [i for i, zero in enumerate(_zero_rows(module)) if zero]

    l1_unstructured(module, "weight", amount=0.2)

    assert [i for i, zero in enumerate(_zero_rows(module)) if zero] == removed_rows


# ---------------------------------------------------------------------------
# structured methods
# ---------------------------------------------------------------------------


def test_ln_structured_prunes_channel_rows():
    module = _fresh_linear(4)

    ln_structured(module, "weight", amount=1, n=2, dim=0)

    assert sum(_zero_rows(module)) == 1


def test_ln_structured_accepts_a_negative_dimension():
    module = nn.Linear(6, 4)

    ln_structured(module, "weight", amount=1, n=1, dim=-1)

    columns = [
        bool((module.weight[:, j] == 0).all()) for j in range(module.weight.shape[1])
    ]
    assert sum(columns) == 1


def test_ln_structured_honours_importance_scores():
    module = nn.Linear(4, 4)
    scores = tp.tensor(
        [[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0],
         [3.0, 3.0, 3.0, 3.0], [4.0, 4.0, 4.0, 4.0]]
    )

    ln_structured(module, "weight", amount=2, n=1, dim=0, importance_scores=scores)

    assert _zero_rows(module) == [True, True, False, False]


def test_random_structured_zeroes_whole_channels():
    module = nn.Linear(6, 3)

    random_structured(module, "weight", amount=2, dim=0)

    rows = _zero_rows(module, "weight_mask")
    assert sum(rows) == 2
    assert int((module.weight_mask == 0).sum()) == 12


def test_structured_pruning_works_on_convolution_channels():
    module = nn.Conv2d(2, 4, 3)

    random_structured(module, "weight", amount=2, dim=0)

    rows = [bool((module.weight[i] == 0).all()) for i in range(4)]
    assert sum(rows) == 2


def test_structured_methods_declare_their_kind():
    assert L1Unstructured(amount=0).PRUNING_TYPE == "unstructured"
    assert RandomUnstructured(amount=0).PRUNING_TYPE == "unstructured"
    assert RandomStructured(amount=0).PRUNING_TYPE == "structured"
    assert LnStructured(amount=0, n=1).PRUNING_TYPE == "structured"


# ---------------------------------------------------------------------------
# global budgets
# ---------------------------------------------------------------------------


def test_global_pruning_shares_one_budget():
    first, second = _fresh_linear(4), _fresh_linear(3)

    global_unstructured(
        [(first, "weight"), (second, "weight")],
        pruning_method=L1Unstructured,
        amount=5,
    )

    assert _zero_count(first) + _zero_count(second) == 5
    assert is_pruned(first) and is_pruned(second)


def test_global_pruning_uses_the_supplied_importance_scores():
    first, second = nn.Linear(3, 3), nn.Linear(3, 3)
    scores = {
        (first, "weight"): tp.full_like(first.weight, 10.0),
        (second, "weight"): tp.arange(9, dtype=tp.float32).reshape(3, 3),
    }

    global_unstructured(
        [(first, "weight"), (second, "weight")],
        pruning_method=L1Unstructured,
        amount=3,
        importance_scores=scores,
    )

    assert _zero_count(first) == 0
    assert _zero_count(second) == 3


def test_global_pruning_rejects_a_budget_larger_than_the_parameters():
    module = _fresh_linear(3)

    with pytest.raises(ValueError, match="should be smaller"):
        global_unstructured(
            [(module, "weight")], pruning_method=L1Unstructured, amount=99
        )


# ---------------------------------------------------------------------------
# pruning a tensor without installing the reparameterization
# ---------------------------------------------------------------------------


def test_prune_returns_a_masked_copy_and_leaves_the_input_alone():
    module = nn.Linear(4, 3)
    with tp.no_grad():
        module.weight.copy_(
            tp.tensor(
                [[1.0, -1.0, 2.0, -2.0], [3.0, -3.0, 4.0, -4.0],
                 [5.0, -5.0, 6.0, -6.0]]
            )
        )
    original = module.weight.clone()

    pruned = L1Unstructured(amount=0.5).prune(module.weight)

    assert int((pruned == 0).sum()) == 6
    assert bool((module.weight == original).all())
    assert not is_pruned(module)


def test_prune_respects_an_existing_default_mask():
    method = L1Unstructured(amount=1)
    tensor = tp.tensor([[1.0, 100.0, 2.0], [3.0, 4.0, 5.0]])
    previous = tp.tensor([[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]])

    pruned = method.prune(tensor, default_mask=previous)

    # Only the two masked entries remain in the ranking pool and the smallest
    # of them is removed.
    assert pruned.tolist() == [[0.0, 100.0, 2.0], [3.0, 4.0, 5.0]]


def test_prune_uses_importance_scores_when_given():
    method = L1Unstructured(amount=4)
    tensor = tp.ones(3, 4)

    pruned = method.prune(tensor, importance_scores=tp.arange(12).reshape(3, 4))

    assert [bool((pruned[i] == 0).all()) for i in range(3)] == [True, False, False]


def test_prune_rejects_mismatched_importance_scores():
    with pytest.raises(AssertionError, match="same shape"):
        L1Unstructured(amount=1).prune(
            tp.ones(3, 3), importance_scores=tp.ones(2, 2)
        )


# ---------------------------------------------------------------------------
# persistence and rollback
# ---------------------------------------------------------------------------


def test_state_dict_carries_the_mask_and_the_original_values():
    module = _fresh_linear(4)
    l1_unstructured(module, "weight", amount=0.5)
    state = module.state_dict()

    assert sorted(state) == ["bias", "weight_mask", "weight_orig"]

    clone = _fresh_linear(4)
    l1_unstructured(clone, "weight", amount=0.5)
    clone.load_state_dict(state)

    assert bool((clone.weight_mask == module.weight_mask).all())
    assert bool((clone.weight_orig == module.weight_orig).all())
    assert bool((clone.weight == module.weight).all())


def test_pickle_round_trip_keeps_the_pruning_state():
    module = _fresh_linear(3)
    random_unstructured(module, "weight", amount=0.25)
    buffer = io.BytesIO()
    pickle.dump(module, buffer)

    buffer.seek(0)
    revived = pickle.load(buffer)

    assert bool((revived.weight_mask == module.weight_mask).all())
    assert bool((revived.weight == module.weight).all())
    assert tuple(revived(tp.ones(3)).shape) == (3,)


def test_a_failed_mask_computation_rolls_back():
    module = nn.Linear(3, 2)

    with pytest.raises(AssertionError):
        custom_from_mask(module, "weight", tp.ones(2, 2))

    assert not is_pruned(module)
    assert "weight" in module._parameters
    assert not hasattr(module, "weight_orig")
    assert not hasattr(module, "weight_mask")
    assert tuple(module(tp.ones(2, 3)).shape) == (2, 2)


# ---------------------------------------------------------------------------
# recurrent parameters and discovery
# ---------------------------------------------------------------------------


def test_recurrent_input_weights_can_be_pruned():
    module = nn.RNN(4, 3, 1, batch_first=True)

    l1_unstructured(module, "weight_ih_l0", amount=0.5)

    assert is_pruned(module)
    assert hasattr(module, "weight_ih_l0_mask")
    output, hidden = module(tp.ones(1, 2, 4))
    assert tuple(output.shape) == (1, 2, 3)


def test_is_pruned_walks_submodules():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(nn.Linear(3, 3))

        def forward(self, value):
            return self.body(value)

    net = Net()
    assert is_pruned(net) is False

    l1_unstructured(net.body[0], "weight", amount=0.5)

    assert is_pruned(net) is True


def test_is_pruned_rejects_a_non_module():
    with pytest.raises(AttributeError):
        is_pruned("not a module")


def test_pruning_an_unknown_tensor_name_raises():
    with pytest.raises(AttributeError):
        l1_unstructured(_fresh_linear(), "nope", amount=1)
