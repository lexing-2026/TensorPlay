"""Memory-tracker bookkeeping: sizes, weak references and snapshots.

The tracker records byte counts per device and execution phase.  These checks
exercise the pure accounting helpers and the textual snapshot renderers
without starting a distributed run.
"""

import contextlib
import io
import warnings

import pytest

import tensorplay as tp
from tensorplay.distributed._tools import mem_tracker as tracker


class SizedStorage:
    def __init__(self, size):
        self._size = size

    def size(self):
        return self._size


class ByteStorage:
    def __init__(self, nbytes):
        self._nbytes = nbytes

    def nbytes(self):
        return self._nbytes


class FakeTensor:
    def __init__(self, numel, element_size):
        self._numel = numel
        self._element_size = element_size

    def numel(self):
        return self._numel

    def element_size(self):
        return self._element_size


# --- storage sizes ---------------------------------------------------------

def test_storage_bytes_are_read_from_nbytes():
    assert tracker._storage_size(ByteStorage(24), FakeTensor(10, 4)) == 24


def test_storage_elements_are_multiplied_by_the_element_size():
    assert tracker._storage_size(SizedStorage(6), FakeTensor(10, 4)) == 24


def test_storage_falls_back_to_the_tensor_size():
    assert tracker._storage_size(object(), FakeTensor(3, 4)) == 12


def test_storage_falls_back_to_zero_without_size_information():
    assert tracker._storage_size(object(), object()) == 0


# --- unit handling ---------------------------------------------------------

def test_memory_units_map_to_their_byte_divisors():
    assert tracker._get_mem_divisor("B") == 1
    assert tracker._get_mem_divisor("KiB") == 1024
    assert tracker._get_mem_divisor("MiB") == 1024**2
    assert tracker._get_mem_divisor("GiB") == 1024**3


def test_an_unknown_memory_unit_is_rejected():
    with pytest.raises(ValueError, match="unsupported memory unit"):
        tracker._get_mem_divisor("TiB")


def test_byte_values_are_returned_unchanged():
    assert tracker._rounding_fn(100, 1, 2) == 100


def test_larger_units_round_to_the_requested_precision():
    assert tracker._rounding_fn(1536, 1024, 1) == 1.5
    assert tracker._rounding_fn(1024, 1024, 2) == 1.0


# --- weak-reference records -----------------------------------------------

def test_cpu_memory_is_counted_without_rounding():
    record = tracker._WeakRefInfo(3, 4, object(), tracker._MemRefType.PARAM)

    assert record.mem_consumed == 12


def test_device_memory_is_rounded_to_512_bytes():
    device = type("Device", (), {"type": "cuda"})()

    record = tracker._WeakRefInfo(600, 1, device, tracker._MemRefType.PARAM)

    assert record.mem_consumed == 1024


def test_zero_sized_records_consume_nothing():
    device = type("Device", (), {"type": "cuda"})()

    record = tracker._WeakRefInfo(0, 4, device, tracker._MemRefType.PARAM)

    assert record.mem_consumed == 0


def test_updating_a_record_recomputes_its_memory():
    record = tracker._WeakRefInfo(2, 4, object(), tracker._MemRefType.BUFFER)

    assert record.update_mem_consumed(SizedStorage(5)) == 20
    assert record.size == 5
    assert record.reftype is tracker._MemRefType.BUFFER


def test_an_unchanged_record_keeps_its_memory():
    record = tracker._WeakRefInfo(5, 4, object(), tracker._MemRefType.BUFFER)

    assert record.update_mem_consumed(SizedStorage(5)) == 20


def test_a_record_keeps_a_weak_reference_to_its_storage():
    tensor = tp.ones(2, 3)
    storage = tensor.untyped_storage()

    record, reference = tracker._WeakRefInfo.create_winfo(
        storage, tensor.device, tracker._MemRefType.TEMP
    )

    assert reference() is storage
    assert record.size == int(storage.size())
    assert record.element_size == 1


def test_a_non_weakrefable_storage_keeps_a_strong_reference():
    class Storage:
        __slots__ = ()

        def size(self):
            return 2

        def element_size(self):
            return 3

    storage = Storage()

    record, reference = tracker._WeakRefInfo.create_winfo(
        storage, object(), tracker._MemRefType.OTH
    )

    assert record.size == 2
    assert record.element_size == 3
    assert reference() is storage


# --- tree walking ----------------------------------------------------------

def test_tensors_are_collected_from_nested_containers():
    first, second = tp.ones(2, 3), tp.ones(1)

    found = list(tracker._walk_tensors({"a": [first, (second,)], "b": 1}))

    assert found == [first, second]


def test_strings_are_not_walked_as_sequences():
    assert list(tracker._walk_tensors("text")) == []


def test_tensor_memory_uses_the_underlying_storage():
    tensor = tp.ones(2, 3)

    assert tracker._tensor_memory(tensor) == tensor.untyped_storage().nbytes()


def test_tensor_memory_of_a_plain_value_is_zero():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert tracker._tensor_memory("text") == 0


# --- module statistics -----------------------------------------------------

def test_module_statistics_start_at_zero():
    stats = tracker._ModMemStats("layer")

    assert stats.mod_fqn == "layer"
    assert stats.parameter_mem == 0
    assert stats.buffer_mem == 0
    assert stats.input_mem == 0
    assert stats.output_mem == 0
    assert stats.local_peak == {}
    assert stats.snapshots == {}


def test_reference_types_cover_every_memory_class():
    assert tracker._MemRefType.PARAM.value == "Parameter"
    assert tracker._MemRefType.BUFFER.value == "Buffer"
    assert tracker._MemRefType.GRAD.value == "Gradient"
    assert tracker._MemRefType.ACT.value == "Activation"
    assert tracker._MemRefType.TEMP.value == "Temp"
    assert tracker._MemRefType.OPT.value == "Optstate"
    assert tracker._MemRefType.OTH.value == "Other"


def test_module_states_cover_the_execution_phases():
    assert tracker._ModState.PRE_FW.value == "Pre-Forward"
    assert tracker._ModState.POST_FW.value == "Post-Forward"
    assert tracker._ModState.PRE_BW.value == "Pre-Backward"
    assert tracker._ModState.POST_BW.value == "Post-Backward"


# --- snapshot rendering ----------------------------------------------------

def render(function, *args):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        function(*args)
    return buffer.getvalue()


def test_an_empty_snapshot_reports_nothing_tracked():
    assert render(tracker._print_snapshot, {}, "B") == "No memory tracked.\n"


def test_a_snapshot_without_a_total_is_skipped():
    snapshot = {"cpu": {tracker._MemRefType.PARAM: 0}}

    assert render(tracker._print_snapshot, snapshot, "B") == ""


def test_a_snapshot_lists_each_device_and_its_categories():
    snapshot = {"cpu": {tracker._MemRefType.PARAM: 1024, "Total": 2048}}

    text = render(tracker._print_snapshot, snapshot, "KiB")

    assert "Device: cpu" in text
    assert "Parameter: 1.0 KiB" in text
    assert "Total: 2.0 KiB" in text


def test_tabular_snapshots_list_every_device_with_headings():
    snapshot = {
        "cpu": {tracker._MemRefType.PARAM: 1024, "Total": 2048},
        "other": {tracker._MemRefType.PARAM: 0},
    }

    text = render(tracker._print_snapshot_tabular, snapshot, "B")

    assert text.splitlines()[0] == "Device | Parameter | Total"
    assert "cpu | 1024 | 2048" in text
    assert "other | 0 | 0" in text


def test_an_empty_tabular_snapshot_reports_nothing_tracked():
    assert (
        render(tracker._print_snapshot_tabular, {}, "B") == "No memory tracked.\n"
    )


def test_state_snapshots_group_by_phase():
    snapshots = {
        tracker._ModState.PRE_FW: [
            {"cpu": {tracker._MemRefType.PARAM: 1, "Total": 1}},
            {},
        ]
    }

    text = render(tracker._print_state_snapshots, snapshots, "B")

    assert text.startswith("Pre-Forward\n#1:")
    assert "#2:\nNo memory tracked." in text


def test_tabular_state_snapshots_label_each_phase():
    snapshots = {
        tracker._ModState.PRE_FW: [
            {"cpu": {tracker._MemRefType.PARAM: 1, "Total": 1}}
        ]
    }

    text = render(tracker._print_state_snapshots_tabular, snapshots, "B")

    assert text.startswith("Pre-Forward #1")


# --- tracker state ---------------------------------------------------------

def test_a_new_tracker_has_no_snapshots():
    mem = tracker.MemTracker()

    assert mem.get_tracker_snapshot("current") == {}
    assert mem.get_tracker_snapshot("peak") == {}


def test_missing_snapshot_types_are_rejected():
    with pytest.raises(ValueError, match="invalid snapshot type"):
        tracker.MemTracker().get_tracker_snapshot("other")


def test_an_empty_device_snapshot_counts_every_category():
    snapshot = tracker.MemTracker()._empty_device_snapshot()

    assert set(snapshot) == set(tracker._MemRefType) | {"Total"}
    assert all(value == 0 for value in snapshot.values())


def test_resetting_module_statistics_clears_the_table():
    mem = tracker.MemTracker()
    mem.reset_mod_stats()

    assert mem.memory_tracking == {}
