"""Record containers used by the streaming checkpointer.

The pseudo archive writes a pickled header followed by raw payloads, so the
reader validation is exercised with hand-built streams and a round trip.
"""

import io
import pickle
import struct

import pytest

import tensorplay as tp
from tensorplay.distributed._serialization import (
    _Entry,
    _PseudoZipFile,
    _streaming_load,
    _streaming_save,
)


def archive():
    container = _PseudoZipFile()
    container.write_record("bytes", b"hello", 5)
    container.write_record("mapping", {"value": 1}, 0)
    container.write_record("tensor", tp.tensor([1.0, 2.0]), 0)
    return container


def encoded(container):
    stream = io.BytesIO()
    container.write_to(stream)
    return stream.getvalue()


# --- entries ---------------------------------------------------------------


def test_an_entry_records_its_key_and_kind():
    entry = _Entry(key="weight", is_storage=True, length=8)

    assert entry.key == "weight"
    assert entry.is_storage is True
    assert entry.length == 8


# --- record bookkeeping ----------------------------------------------------


def test_records_are_addressable_by_key():
    container = archive()

    assert container.has_record("bytes") is True
    assert container.has_record("missing") is False
    assert container.get_record("bytes") == b"hello"
    assert container.get_record("mapping") == {"value": 1}
    assert container.serialization_id() == "tensorplay-stream"


def test_a_missing_record_raises_a_key_error():
    container = _PseudoZipFile()

    with pytest.raises(KeyError):
        container.get_record("missing")
    with pytest.raises(KeyError):
        container.get_storage_from_record("missing", 0, 0)


# --- round trip ------------------------------------------------------------


def test_a_round_trip_restores_every_record():
    restored = _PseudoZipFile()

    restored.read_from(io.BytesIO(encoded(archive())))

    assert restored.get_record("bytes") == b"hello"
    assert restored.get_record("mapping") == {"value": 1}
    assert restored.get_record("tensor").tolist() == [1.0, 2.0]


def test_the_header_marks_tensor_records_as_storage():
    stream = io.BytesIO(encoded(archive()))
    (header_size,) = struct.unpack("<Q", stream.read(8))
    entries = pickle.loads(stream.read(header_size))

    kinds = {entry.key: entry.is_storage for entry in entries}

    assert kinds == {"bytes": False, "mapping": False, "tensor": True}


def test_an_empty_archive_round_trips():
    container = _PseudoZipFile()

    restored = _PseudoZipFile()
    restored.read_from(io.BytesIO(encoded(container)))

    assert restored.records == {}


def test_a_declared_length_must_match_the_payload():
    container = _PseudoZipFile()
    container.write_record("wrong", b"abc", 5)

    with pytest.raises(ValueError, match="length does not match"):
        container.write_to(io.BytesIO())


# --- reader validation -----------------------------------------------------


def test_a_truncated_header_is_rejected():
    with pytest.raises(ValueError, match="truncated streaming header"):
        _PseudoZipFile().read_from(io.BytesIO(b"123"))


def test_a_non_list_header_is_rejected():
    header = pickle.dumps(5, protocol=5)

    with pytest.raises(ValueError, match="invalid streaming record table"):
        _PseudoZipFile().read_from(io.BytesIO(struct.pack("<Q", len(header)) + header))


def test_a_non_entry_record_is_rejected():
    header = pickle.dumps([3], protocol=5)

    with pytest.raises(ValueError, match="invalid streaming record"):
        _PseudoZipFile().read_from(io.BytesIO(struct.pack("<Q", len(header)) + header))


def test_a_truncated_payload_is_rejected():
    header = pickle.dumps([_Entry("key", False, 5)], protocol=5)

    with pytest.raises(ValueError, match="truncated record 'key'"):
        _PseudoZipFile().read_from(
            io.BytesIO(struct.pack("<Q", len(header)) + header + b"ab")
        )


# --- storage view ----------------------------------------------------------


def test_a_tensor_record_is_returned_directly():
    restored = _PseudoZipFile()
    restored.read_from(io.BytesIO(encoded(archive())))

    value = restored.get_storage_from_record("tensor", 0, 0)

    assert isinstance(value, tp.Tensor)
    assert value.tolist() == [1.0, 2.0]


def test_a_byte_record_is_viewed_as_unsigned_bytes():
    restored = _PseudoZipFile()
    restored.read_from(io.BytesIO(encoded(archive())))

    value = restored.get_storage_from_record("bytes", 5, 0)

    assert value.tolist() == [104, 101, 108, 108, 111]


def test_a_pickled_mapping_is_returned_unchanged():
    restored = _PseudoZipFile()
    restored.read_from(io.BytesIO(encoded(archive())))

    assert restored.get_storage_from_record("mapping", 0, 0) == {"value": 1}


# --- streaming helpers -----------------------------------------------------


def test_a_streaming_save_and_load_round_trip():
    stream = io.BytesIO()

    _streaming_save({"value": [1, 2]}, stream, pickle_protocol=4)
    stream.seek(0)

    assert _streaming_load(stream) == {"value": [1, 2]}


def test_the_load_arguments_reach_the_pickle_module():
    class _Loader:
        def load(self, stream, **kwargs):
            return stream.read(), kwargs

    payload, kwargs = _streaming_load(
        io.BytesIO(b"data"), pickle_module=_Loader(), encoding="utf-8"
    )

    assert payload == b"data"
    assert kwargs == {"encoding": "utf-8"}
