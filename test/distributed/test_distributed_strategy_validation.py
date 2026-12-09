"""Placement-combination validation helpers and false-positive mitigations."""

import collections
from dataclasses import dataclass, field

import pytest

import tensorplay as tp
from tensorplay.distributed._local_tensor import LocalTensor
from tensorplay.distributed.tensor import Partial, Replicate, Shard
from tensorplay.distributed.tensor._ops import strategy_validation as sv


@dataclass
class Sample:
    input: object
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)


def tensor(values=(1.0, 2.0, 3.0, 4.0), shape=None):
    value = tp.tensor(list(values), dtype=tp.float32)
    return value.reshape(shape) if shape else value


# --- tree mapping ----------------------------------------------------------

def test_mappings_tuples_lists_and_named_tuples_are_mapped():
    Pair = collections.namedtuple("Pair", ["left", "right"])
    value = {"a": (1, [2]), "b": Pair(3, 4)}

    result = sv._tree_map(lambda item: item + 10, value)

    assert result["a"] == (11, [12])
    assert isinstance(result["b"], Pair)
    assert result["b"] == Pair(13, 14)


def test_scalars_are_passed_to_the_function():
    assert sv._tree_map(str, 5) == "5"


# --- tensor extraction -----------------------------------------------------

def test_tensors_are_extracted_from_a_sample_in_order():
    first = tensor()
    second = tensor()
    sample = Sample(first, args=(second,), kwargs={"other": first})

    assert sv.extract_tensors_from_sample(sample) == [
        ("tensor_0", first),
        ("tensor_1", second),
        ("tensor_2", first),
    ]


def test_tensors_are_extracted_from_arguments_and_kwargs():
    first = tensor()
    second = tensor()

    assert sv.extract_tensors_from_args((first, 3), {"b": second}) == [
        ("tensor_0", first),
        ("tensor_1", second),
    ]


def test_a_shape_without_tensors_yields_nothing():
    assert sv.extract_tensors_from_args((1, 2), {"b": None}) == []


# --- output classification -------------------------------------------------

def test_a_tensor_output_is_recognized():
    assert sv._is_tensor_output(tensor()) is True


def test_a_sequence_must_be_all_tensors_or_none():
    assert sv._is_tensor_output([tensor(), tensor()]) is True
    assert sv._is_tensor_output((tensor(),)) is True
    assert sv._is_tensor_output([]) is True
    assert sv._is_tensor_output(5) is False
    with pytest.raises(NotImplementedError, match="mixed"):
        sv._is_tensor_output([tensor(), 5])


def test_ground_truth_keeps_tensors_and_lists_sequences():
    value = tensor()
    assert sv._to_ground_truth(value) is value
    assert sv._to_ground_truth((1, 2)) == [1, 2]


# --- placement predicates --------------------------------------------------

def test_partial_predicates_scan_both_sides():
    assert sv.has_any_partial((Partial("sum"),), (Replicate(),)) is True
    assert sv.has_any_partial((Replicate(),), (Partial("avg"),)) is True
    assert sv.has_any_partial((Replicate(),), (Shard(0),)) is False
    assert sv.has_pmin_pmax((Partial("min"),), ()) is True
    assert sv.has_pmin_pmax((), (Partial("max"),)) is True
    assert sv.has_pmin_pmax((Partial("sum"),), ()) is False


# --- negation --------------------------------------------------------------

def test_tensors_are_negated_in_place_of_a_list():
    first = tensor()
    second = tensor()

    negated = sv.negate_all_tensors([("a", first), ("b", second)])

    assert [name for name, _ in negated] == ["a", "b"]
    assert tp.allclose(negated[0][1], -first)
    assert tp.allclose(negated[1][1], -second)


def test_a_sample_is_negated_through_every_field():
    value = tensor()
    sample = Sample(value, args=(value + 1,), kwargs={"other": value})

    negated = sv.create_fully_negated_sample(sample)

    assert tp.allclose(negated.input, -value)
    assert tp.allclose(negated.args[0], -(value + 1))
    assert tp.allclose(negated.kwargs["other"], -value)
    assert isinstance(negated, Sample)


def test_running_a_sample_uses_a_single_input_when_it_is_a_tensor():
    sample = Sample(tensor([1.0]), args=(2,))

    result = sv._run_op_on_sample(lambda x, y: x + y, sample)

    assert result.tolist() == [3.0]


def test_running_a_sample_unpacks_tuple_inputs():
    sample = Sample((1, 2))

    assert sv._run_op_on_sample(lambda x, y: x + y, sample) == 3


# --- operation capture -----------------------------------------------------

def test_a_capture_records_every_operation():
    capture = sv._OperationCapture()

    capture.record("add", (1,), {}, 2)
    capture.record("sub", (3,), {}, 4)

    assert len(capture.all_ops) == 2
    # Without a target name the most recent operation is kept.
    assert capture.best_match == "sub"
    assert capture.best_match_args == (3,)
    assert capture.best_match_result == 4


def test_a_named_capture_prefers_matching_operations():
    capture = sv._OperationCapture("add")

    capture.record("mul", (1,), {}, 1)
    capture.record("my_add_op", (2,), {}, 2)
    capture.record("div", (3,), {}, 3)

    assert capture.best_match == "my_add_op"
    assert capture.best_match_args == (2,)
    assert capture.best_match_result == 2


def test_capture_is_a_context_manager():
    with sv._OperationCapture() as capture:
        assert isinstance(capture, sv._OperationCapture)


def test_a_working_operation_is_captured_after_execution():
    value = tensor([1.0])
    capture = sv.get_operation_for_sample(lambda x: x + 1, Sample(value))

    assert len(capture.all_ops) == 1
    assert capture.best_match_result.tolist() == [2.0]


def test_a_failing_operation_is_not_captured():
    def boom(value):
        raise RuntimeError("nope")

    capture = sv.get_operation_for_sample(boom, Sample(1))

    assert capture.all_ops == []
    assert capture.best_match is None


# --- operation name resolution --------------------------------------------

def test_registered_names_are_matched_by_glob(monkeypatch):
    monkeypatch.setattr(
        sv, "_registered_operation_names", lambda: {"add", "addmm", "sub"}
    )

    assert sv.resolve_op_names(["add*", "sub"]) == ["add", "addmm", "sub"]
    assert sv.resolve_op_names(["add,sub"]) == ["add", "sub"]


def test_duplicate_matches_are_removed(monkeypatch):
    monkeypatch.setattr(
        sv, "_registered_operation_names", lambda: {"add", "addmm"}
    )

    assert sv.resolve_op_names(["add", "add*"]) == ["add", "addmm"]


def test_an_unknown_pattern_is_rejected(monkeypatch):
    monkeypatch.setattr(sv, "_registered_operation_names", lambda: {"add"})

    with pytest.raises(ValueError, match="no registered operation"):
        sv.resolve_op_names(["missing"])


def test_registered_names_are_sorted(monkeypatch):
    monkeypatch.setattr(
        sv, "_registered_operation_names", lambda: {"b", "a"}
    )

    assert sv.get_registered_op_names() == ["a", "b"]


# --- sharding plain tensors -----------------------------------------------

def test_replicated_tensors_are_copied_per_rank():
    value = tensor()

    shards = sv._shard_tensors(
        [("value", value)], (Replicate(),), 2, mesh=None
    )[0]

    assert set(shards._local_tensors) == {0, 1}
    assert all(tp.allclose(item, value) for item in shards._local_tensors.values())
    assert shards._local_tensors[0] is not value


def test_sharded_tensors_are_split_and_cloned():
    value = tp.arange(4, dtype=tp.float32)

    shards = sv._shard_tensors([("value", value)], (Shard(0),), 2, mesh=None)[0]

    assert [tuple(item.shape) for item in shards._local_tensors.values()] == [
        (2,),
        (2,),
    ]
    assert shards._local_tensors[0].tolist() == [0.0, 1.0]
    assert shards._local_tensors[1].tolist() == [2.0, 3.0]


def test_a_partial_sum_reconstructs_the_input():
    value = tensor()

    shards = sv._shard_tensors(
        [("value", value)], (Partial("sum"),), 2, mesh=None
    )[0]

    assert isinstance(shards, LocalTensor)
    reconstructed = shards._local_tensors[0] + shards._local_tensors[1]
    assert tp.allclose(reconstructed, value)


def test_an_unknown_placement_is_rejected():
    with pytest.raises(TypeError, match="unsupported placement"):
        sv._shard_tensors([("value", tensor())], ("bad",), 2, mesh=None)


def test_a_two_dimensional_checkerboard_alternates():
    mask = sv._checkerboard_mask(tp.zeros((2, 2)))

    assert mask.tolist() == [True, False, False, True]


def test_a_scalar_mask_alternates_by_index():
    mask = sv._checkerboard_mask(tp.zeros(()))

    assert mask.tolist() == [True]
    assert sv._checkerboard_mask(tp.zeros(()), tensor_idx=1).tolist() == [False]


# --- output comparison (count checks) -------------------------------------

def test_output_count_checks_run_before_redistribution():
    valid, message = sv._compare_outputs(1, [1, 2], (), None, 2)

    assert valid is False
    assert "output count mismatch" in message


def test_output_placement_count_is_checked():
    valid, message = sv._compare_outputs([1], [1], (), None, 2)

    assert valid is False
    assert "output placement count mismatch" in message


def test_a_non_local_output_is_rejected():
    valid, message = sv._compare_outputs([1], [1], (Replicate(),), None, 2)

    assert valid is False
    assert "not a LocalTensor" in message


# --- false-positive mitigations -------------------------------------------

def test_a_negated_sample_provides_negated_ground_truth():
    sample = Sample(tensor(), kwargs={"scale": 2})

    mitigations = sv._prepare_false_positive_mitigations(
        lambda x, scale=1: x * scale, sample, [("x", sample.input)]
    )

    assert mitigations.negated_sample is not None
    assert tp.allclose(mitigations.negated_ground_truth, -sample.input * 2)
    assert mitigations.non_rounded_sample is None


def test_a_non_tensor_result_discards_the_negated_sample():
    mitigations = sv._prepare_false_positive_mitigations(
        lambda x: "text", Sample(tensor()), [("x", tensor())]
    )

    assert mitigations.negated_sample is None


def test_a_failing_operation_discards_the_negated_sample():
    def boom(value):
        raise RuntimeError("nope")

    mitigations = sv._prepare_false_positive_mitigations(
        boom, Sample(tensor()), [("x", tensor())]
    )

    assert mitigations.negated_sample is None
    assert mitigations.negated_tensors is None


def test_rounding_arguments_produce_an_unrounded_sample():
    sample = Sample(tensor(), kwargs={"rounding_mode": "trunc"})

    mitigations = sv._prepare_false_positive_mitigations(
        lambda x, rounding_mode=None: x * 2,
        sample,
        [("x", sample.input)],
    )

    assert mitigations.non_rounded_sample is not None
    assert mitigations.non_rounded_ground_truth is not None
    assert mitigations.non_rounded_negated_sample is not None
    assert mitigations.non_rounded_negated_ground_truth is not None


def test_a_failing_unrounded_run_clears_it():
    def op(value, rounding_mode=None):
        if rounding_mode is None:
            raise RuntimeError("needs rounding")
        return value

    sample = Sample(tensor(), kwargs={"rounding_mode": "trunc"})

    mitigations = sv._prepare_false_positive_mitigations(
        op, sample, [("x", sample.input)]
    )

    assert mitigations.non_rounded_sample is None
    assert mitigations.non_rounded_ground_truth is None


# --- validation branching --------------------------------------------------

def test_operation_mitigations_negate_arguments():
    value = tensor()

    mitigations = sv._prepare_operation_mitigations(
        lambda x: x * 3, (value,), {}
    )

    assert mitigations.negated_args is not None
    assert tp.allclose(mitigations.negated_ground_truth, -value * 3)


def test_operation_mitigations_reset_on_failure():
    def boom(value):
        raise RuntimeError("nope")

    mitigations = sv._prepare_operation_mitigations(boom, (tensor(),), {})

    assert mitigations.negated_args is None
    assert mitigations.negated_kwargs is None
    assert mitigations.negated_ground_truth is None


def test_sample_validation_stops_on_an_uneven_shard():
    mitigations = sv._FalsePositiveMitigations()
    calls = []

    def validate(*args):
        calls.append(args)
        return None, "uneven shard"

    original = sv.validate_combination
    sv.validate_combination = validate
    try:
        result = sv._validate_with_mitigations(
            None, None, [], (Shard(0),), (Replicate(),), None, 2, None, mitigations
        )
    finally:
        sv.validate_combination = original

    assert result is None
    assert len(calls) == 1


def test_partial_placements_are_retried_with_a_shifted_mask():
    mitigations = sv._FalsePositiveMitigations()
    calls = []

    def validate(*args):
        calls.append(args)
        return True, ""

    original = sv.validate_combination
    sv.validate_combination = validate
    try:
        result = sv._validate_with_mitigations(
            None, None, [], (Partial("sum"),), (Replicate(),), None, 2, None, mitigations
        )
    finally:
        sv.validate_combination = original

    assert result is True
    assert len(calls) == 2
    assert calls[1][-1] == 1


def test_negated_data_is_required_for_min_max_validation():
    mitigations = sv._FalsePositiveMitigations(negated_sample=Sample(1))
    original = sv.validate_combination
    sv.validate_combination = lambda *args: (True, "")
    try:
        with pytest.raises(AssertionError, match="negated validation data"):
            sv._validate_with_mitigations(
                None, None, [], (Partial("min"),), (Replicate(),), None, 2, None, mitigations
            )
    finally:
        sv.validate_combination = original


def test_operation_validation_stops_on_an_uneven_shard():
    calls = []

    def validate(*args):
        calls.append(args)
        return None, "uneven shard"

    original = sv.validate_operation_combination
    sv.validate_operation_combination = validate
    try:
        result = sv._validate_operation_with_mitigations(
            None,
            (),
            {},
            (Shard(0),),
            (Replicate(),),
            None,
            2,
            None,
            sv._OperationFalsePositiveMitigations(),
        )
    finally:
        sv.validate_operation_combination = original

    assert result is None
    assert len(calls) == 1


def test_partial_operation_validation_is_retried():
    calls = []

    def validate(*args, **kwargs):
        calls.append(kwargs)
        return True, ""

    original = sv.validate_operation_combination
    sv.validate_operation_combination = validate
    try:
        result = sv._validate_operation_with_mitigations(
            None,
            (),
            {},
            (Partial("sum"),),
            (Replicate(),),
            None,
            2,
            None,
            sv._OperationFalsePositiveMitigations(),
        )
    finally:
        sv.validate_operation_combination = original

    assert result is True
    assert calls == [{}, {"mask_shift": 1}]


def test_negated_operation_data_is_required_for_min_max():
    mitigations = sv._OperationFalsePositiveMitigations(negated_args=())
    original = sv.validate_operation_combination
    sv.validate_operation_combination = lambda *args, **kwargs: (True, "")
    try:
        with pytest.raises(AssertionError, match="negated operation data"):
            sv._validate_operation_with_mitigations(
                None, (), {}, (Partial("max"),), (Replicate(),), None, 2, None, mitigations
            )
    finally:
        sv.validate_operation_combination = original
