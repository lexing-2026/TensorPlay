"""Placement-combination validation helpers.

The helpers in this module normalise placement names, walk nested argument
containers and summarise discrepancies.  Strategy records are built from a
small stand-in mesh, so the rule extraction runs without a process group.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from tensorplay.distributed.tensor._op_schema import OpSpec, OpStrategy
from tensorplay.distributed.tensor._ops import strategy_validation as validation
from tensorplay.distributed.tensor.placement_types import Partial, Replicate, Shard


class FakeMesh:
    shape = (2,)

    def size(self, dim=None):
        return 2 if dim is None else self.shape[dim]


def spec(placement):
    return DTensorSpec(FakeMesh(), (placement,), TensorMeta((4,), (1,), tp.float32))


@dataclass
class Sample:
    input: object
    args: tuple = ()
    kwargs: dict = None

    def __post_init__(self):
        if self.kwargs is None:
            self.kwargs = {}


# --- placement parsing and normalisation -----------------------------------

def test_replicated_placement_is_parsed():
    assert validation.parse_placement("R") == Replicate()


def test_shard_placement_is_parsed_with_its_dimension():
    assert validation.parse_placement(" S(2) ") == Shard(2)


def test_partial_placement_is_parsed_with_its_reduction():
    assert validation.parse_placement("P(sum)") == Partial("sum")


def test_unknown_partial_reductions_are_rejected():
    assert validation.parse_placement("P(not_a_reduction)") is None


def test_free_form_placement_strings_are_rejected():
    assert validation.parse_placement("garbage") is None
    assert validation.parse_placement("") is None


def test_a_tuple_of_replicates_is_fully_replicated():
    assert validation.is_fully_replicated((Replicate(), Replicate())) is True
    assert validation.is_fully_replicated((Replicate(), Shard(0))) is False
    assert validation.is_fully_replicated(()) is True


def test_a_shard_of_a_singleton_dimension_is_trivial():
    assert validation.is_trivial_shard(Shard(0), (1, 3)) is True
    assert validation.is_trivial_shard(Shard(1), (2, 1)) is True


def test_non_singleton_and_non_shard_placements_are_not_trivial():
    assert validation.is_trivial_shard(Shard(0), (2, 3)) is False
    assert validation.is_trivial_shard(Replicate(), (1,)) is False
    assert validation.is_trivial_shard(Shard(5), (2,)) is False


def test_trivial_shards_normalise_to_replication():
    assert validation.normalize_placement(Shard(0), (1, 3)) == Replicate()
    assert validation.normalize_placement(Shard(0), (2, 3)) == Shard(0)


def test_placement_strings_normalise_only_trivial_shards():
    assert validation.normalize_placement_str("S(0)", (1, 3)) == "R"
    assert validation.normalize_placement_str("S(1)", (2, 1)) == "R"
    assert validation.normalize_placement_str("S(0)", (2, 3)) == "S(0)"


def test_unparseable_placement_strings_are_kept_verbatim():
    assert validation.normalize_placement_str("custom", (1,)) == "custom"


def test_a_combo_key_is_normalised_pair_by_pair():
    key = (("R", "S(0)"), ("S(1)",))

    normalized = validation.normalize_combo_key(key, ((1, 3), (2, 4)), ((2, 1),))

    assert normalized == (("R", "S(0)"), ("R",))


# --- candidate placements --------------------------------------------------

def test_one_dimensional_candidates_list_replication_and_each_shard():
    candidates = validation.get_1d_input_placements_for_tensor(tp.zeros(3, 4))

    assert candidates == [Replicate(), Shard(0), Shard(1)]


def test_partial_candidates_are_optional():
    candidates = validation.get_1d_input_placements_for_tensor(tp.zeros(3), True)

    assert candidates[:2] == [Replicate(), Shard(0)]
    assert candidates[2:] == [Partial(op) for op in validation.PARTIAL_REDUCE_OPS]


def test_output_candidates_include_partials():
    assert validation.get_1d_output_placements_for_tensor(tp.zeros(2)) == (
        validation.get_1d_input_placements_for_tensor(tp.zeros(2), include_partial=True)
    )


def test_boolean_tensors_get_no_partial_candidates():
    candidates = validation.get_1d_input_placements_for_tensor(
        tp.zeros(2, dtype=tp.bool), True
    )

    assert candidates == [Replicate(), Shard(0)]


# --- nested container walking ----------------------------------------------

def test_tree_map_descends_into_mappings_lists_and_tuples():
    result = validation._tree_map(lambda value: value + 1, {"a": [1, (2,)], "b": 3})

    assert result == {"a": [2, (3,)], "b": 4}


def test_tree_map_rebuilds_named_tuples():
    from collections import namedtuple

    Pair = namedtuple("Pair", "x y")

    result = validation._tree_map(lambda value: value * 2, Pair(1, 2))

    assert result == Pair(2, 4)


def test_sample_parts_read_input_arguments_and_keywords():
    sample = Sample(tp.ones(2), (tp.ones(3), 5), {"k": tp.ones(4)})

    sample_input, args, kwargs = validation._sample_parts(sample)

    assert tuple(sample_input.shape) == (2,)
    assert len(args) == 2
    assert set(kwargs) == {"k"}


def test_sample_parts_default_to_empty_containers():
    _, args, kwargs = validation._sample_parts(SimpleNamespace(input=None))

    assert args == ()
    assert kwargs == {}


def test_replace_sample_uses_the_dataclass_constructor():
    sample = Sample(tp.ones(2))

    replaced = validation._replace_sample(sample, "input", (1,), {"k": 2})

    assert replaced.input == "input"
    assert replaced.args == (1,)
    assert replaced.kwargs == {"k": 2}


def test_replace_sample_falls_back_to_copying():
    sample = SimpleNamespace(input=tp.ones(2), args=(), kwargs={})

    replaced = validation._replace_sample(sample, "input", (1,), {"k": 2})

    assert replaced is not sample
    assert replaced.input == "input"
    assert replaced.kwargs == {"k": 2}


# --- tensor extraction -----------------------------------------------------

def test_sample_tensors_are_named_in_traversal_order():
    sample = Sample(tp.ones(2), (tp.ones(3), 5), {"k": tp.ones(4)})

    tensors = validation.extract_tensors_from_sample(sample)

    assert [name for name, _ in tensors] == ["tensor_0", "tensor_1", "tensor_2"]


def test_argument_tensors_cover_both_positional_and_keyword_values():
    tensors = validation.extract_tensors_from_args(
        (tp.ones(1), [tp.ones(2)]), {"k": tp.ones(3)}
    )

    assert [name for name, _ in tensors] == ["tensor_0", "tensor_1", "tensor_2"]


def test_non_tensor_arguments_are_ignored():
    assert validation.extract_tensors_from_args((1, "two"), {}) == []


# --- checkerboard masks ----------------------------------------------------

def test_checkerboard_starts_on_the_even_entries():
    mask = validation._checkerboard_mask(tp.zeros(2, 2), tensor_idx=0, mask_shift=0)

    assert mask.tolist() == [True, False, False, True]


def test_tensor_index_flips_the_checkerboard():
    mask = validation._checkerboard_mask(tp.zeros(2, 2), tensor_idx=1, mask_shift=0)

    assert mask.tolist() == [False, True, True, False]


def test_mask_shift_flips_the_checkerboard():
    mask = validation._checkerboard_mask(tp.zeros(2, 2), tensor_idx=0, mask_shift=1)

    assert mask.tolist() == [False, True, True, False]


def test_a_scalar_tensor_gets_a_single_entry_mask():
    assert validation._checkerboard_mask(tp.zeros(()), tensor_idx=0).tolist() == [True]
    assert validation._checkerboard_mask(tp.zeros(()), tensor_idx=1).tolist() == [False]


# --- partial placement predicates ------------------------------------------

def test_minimum_and_maximum_partials_are_detected():
    assert validation.has_pmin_pmax((Partial("min"),), (Replicate(),)) is True
    assert validation.has_pmin_pmax((Replicate(),), (Partial("max"),)) is True
    assert validation.has_pmin_pmax((Partial("sum"),), ()) is False


def test_any_partial_covers_every_reduction():
    assert validation.has_any_partial((Partial("sum"),), ()) is True
    assert validation.has_any_partial((Replicate(),), (Shard(0),)) is False


# --- negated samples -------------------------------------------------------

def test_negating_collected_tensors_keeps_their_names():
    negated = validation.negate_all_tensors([("a", tp.ones(2)), ("b", tp.ones(3))])

    assert [name for name, _ in negated] == ["a", "b"]
    assert all(bool((-value == 1).all().item()) for _, value in negated)


def test_a_fully_negated_sample_negates_every_tensor():
    sample = Sample(tp.ones(2), (tp.ones(3), 5), {"k": tp.ones(4)})

    negated = validation.create_fully_negated_sample(sample)

    assert bool((negated.input == -1).all().item())
    assert bool((negated.args[0] == -1).all().item())
    assert negated.args[1] == 5
    assert bool((negated.kwargs["k"] == -1).all().item())


def test_tensors_in_a_tree_are_negated_and_other_values_are_kept():
    result = validation._negate_tensors_in_tree([tp.ones(2), 3])

    assert bool((result[0] == -1).all().item())
    assert result[1] == 3


# --- operation outputs -----------------------------------------------------

def test_a_single_tensor_is_a_tensor_output():
    assert validation._is_tensor_output(tp.ones(1)) is True


def test_a_sequence_of_tensors_is_a_tensor_output():
    assert validation._is_tensor_output([tp.ones(1), tp.ones(2)]) is True
    assert validation._is_tensor_output((tp.ones(1),)) is True


def test_non_tensor_sequences_are_not_tensor_outputs():
    assert validation._is_tensor_output([1, 2]) is False
    assert validation._is_tensor_output(3) is False


def test_an_empty_sequence_counts_as_a_tensor_output():
    # An empty sequence satisfies the "all values are tensors" predicate.
    assert validation._is_tensor_output([]) is True


def test_mixed_sequences_are_unsupported():
    with pytest.raises(NotImplementedError, match="mixed tensor"):
        validation._is_tensor_output([tp.ones(1), 1])


def test_ground_truth_keeps_a_tensor_and_lists_a_sequence():
    tensor = tp.ones(2)

    assert validation._to_ground_truth(tensor) is tensor
    assert isinstance(validation._to_ground_truth([tensor]), list)


# --- ground-truth screening ------------------------------------------------

def test_degenerate_ground_truth_is_discarded():
    assert validation._check_ground_truth(3) is None
    assert validation._check_ground_truth([1, 2]) is None
    assert validation._check_ground_truth(tp.zeros(2)) is None
    assert validation._check_ground_truth(tp.full((2,), float("nan"))) is None


def test_a_nonzero_tensor_is_accepted_as_ground_truth():
    result = validation._check_ground_truth(tp.ones(2))

    assert result.tolist() == [1.0, 1.0]


def test_a_list_ground_truth_is_returned_as_a_list():
    result = validation._check_ground_truth([tp.ones(2), tp.ones(3)])

    assert isinstance(result, list)
    assert len(result) == 2


# --- normalised key assertion ---------------------------------------------

def test_normalised_keys_pass_the_assertion():
    assert (
        validation._assert_keys_normalized({(("R",), ("R",))}, ((1,),), ((1,),)) is None
    )


def test_unnormalised_keys_are_rejected():
    with pytest.raises(AssertionError, match="un-normalized placement key"):
        validation._assert_keys_normalized({(("S(0)",), ("R",))}, ((1,),), ((1,),))


# --- strategy rule extraction ---------------------------------------------

def test_a_sharded_input_contributes_a_rule():
    strategy = OpStrategy(
        [OpSpec(spec(Shard(0)), input_specs=[spec(Shard(0))])]
    )

    rules = validation._extract_rules_from_op_strategy(
        strategy, ((4,),), ((4,),)
    )

    assert rules == {(("S(0)",), ("S(0)",))}


def test_a_fully_replicated_input_contributes_no_rule():
    strategy = OpStrategy(
        [OpSpec(spec(Replicate()), input_specs=[spec(Replicate())])]
    )

    assert validation._extract_rules_from_op_strategy(strategy, ((4,),), ((4,),)) == set()


def test_strategies_without_input_specs_are_skipped():
    strategy = OpStrategy([OpSpec(spec(Shard(0)), input_specs=None)])

    assert validation._extract_rules_from_op_strategy(strategy, ((4,),), ((4,),)) == set()


def test_multiple_outputs_are_recorded_per_output():
    strategy = OpStrategy(
        [
            OpSpec(
                (spec(Shard(0)), spec(Replicate())),
                input_specs=[spec(Shard(0))],
            )
        ]
    )

    rules = validation._extract_rules_from_op_strategy(
        strategy, ((4,),), ((4,), (4,))
    )

    assert rules == {(("S(0)",), ("S(0)", "R"))}


def test_a_missing_output_spec_skips_the_strategy():
    strategy = OpStrategy(
        [OpSpec((spec(Shard(0)), None), input_specs=[spec(Shard(0))])]
    )

    assert (
        validation._extract_rules_from_op_strategy(strategy, ((4,),), ((4,), (4,)))
        == set()
    )


def test_non_strategy_values_contribute_no_rules():
    assert validation._extract_rules_from_op_strategy(object(), ((4,),), ((4,),)) == set()


# --- operation capture -----------------------------------------------------

def test_capture_records_every_call_and_the_last_match():
    capture = validation._OperationCapture("add")

    capture.record(lambda: 0, (1,), {}, "A")
    capture.record(type("Add", (), {"__name__": "add"}), (2,), {}, "B")

    assert len(capture.all_ops) == 2
    assert capture.best_match_result == "B"
    assert capture.best_match_args == (2,)


def test_capture_without_a_target_keeps_the_last_call():
    capture = validation._OperationCapture("")

    capture.record(lambda: 0, (1,), {}, "X")
    capture.record(lambda: 0, (2,), {}, "Y")

    assert capture.best_match_result == "Y"


def test_capture_works_as_a_context_manager():
    with validation._OperationCapture() as capture:
        assert isinstance(capture, validation._OperationCapture)


def test_capture_matches_the_operation_name_case_insensitively():
    capture = validation._OperationCapture("ADD")

    capture.record(type("Add", (), {"__name__": "Add"}), (), {}, "matched")

    assert capture.best_match_result == "matched"


def test_get_operation_for_sample_runs_the_operation():
    sample = Sample(tp.ones(2))

    capture = validation.get_operation_for_sample(lambda value: value + 1, sample)

    assert capture.best_match_result.tolist() == [2.0, 2.0]
    assert len(capture.all_ops) == 1


def test_get_operation_for_sample_unpacks_sequence_inputs():
    sample = Sample([tp.ones(2), tp.ones(3)])

    capture = validation.get_operation_for_sample(
        lambda left, right: left.sum() + right.sum(), sample
    )

    assert capture.best_match_result.item() == 5.0


def test_get_operation_for_sample_swallows_errors():
    capture = validation.get_operation_for_sample(
        lambda value: 1 / 0, Sample(tp.ones(2))
    )

    assert capture.best_match is None
    assert capture.all_ops == []


# --- operation-name resolution --------------------------------------------

def test_registered_operation_names_include_common_ops():
    names = validation.get_registered_op_names()

    assert names == sorted(names)
    assert "add" in names


def test_resolving_an_exact_name_returns_it():
    assert validation.resolve_op_names(["add"]) == ["add"]


def test_resolving_a_glob_returns_sorted_matches():
    matches = validation.resolve_op_names(["add"])

    assert matches == ["add"]
    assert validation.resolve_op_names(["add*"])[:3] == ["add", "add_", "addcdiv"]


def test_comma_separated_patterns_are_all_resolved():
    assert validation.resolve_op_names(["add,mul"]) == ["add", "mul"]


def test_duplicate_matches_are_removed():
    assert validation.resolve_op_names(["add", "add"]) == ["add"]


def test_blank_pattern_parts_are_skipped():
    assert validation.resolve_op_names(["add,,mul"]) == ["add", "mul"]


def test_an_unmatched_pattern_is_rejected():
    with pytest.raises(ValueError, match="no registered operation matches"):
        validation.resolve_op_names(["definitely_not_an_operation"])


# --- reporting records -----------------------------------------------------

def test_discrepancy_defaults_are_empty():
    record = validation.Discrepancy(("R",), ("S(0)",), 1, ((2,),), "overflow")

    assert record.error_msg == ""
    assert record.scalar_args == ()
    assert record.scalar_kwargs == {}
    assert record.sample is None


def test_comparison_stats_start_empty():
    stats = validation.ComparisonStats()

    assert stats.true_positives == 0
    assert stats.false_positives == []
    assert stats.skip_reasons == {}
    assert stats.no_dtensor_support is False


def test_a_reproduction_line_lists_inputs_and_arguments():
    sample = Sample(tp.ones(2), (5,), {"k": 6})

    line = validation._format_sample_repro(sample)

    assert line.startswith("input=")
    assert "args[0]=5" in line
    assert "k=6" in line
