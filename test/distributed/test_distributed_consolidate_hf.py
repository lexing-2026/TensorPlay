"""Merging sharded safetensors checkpoints into full files."""

import json
import struct

import pytest

import numpy as np

import tensorplay as tp
from tensorplay.distributed.checkpoint import _consolidate_hf_safetensors as consolidate
from tensorplay.distributed.checkpoint._hf_utils import (
    CUSTOM_METADATA_KEY,
    DEFAULT_EXTRA_METADATA_KEY,
    DTYPE_KEY,
    SAVED_OFFSETS_KEY,
    SHAPE_KEY,
)


# --- dtype helpers ---------------------------------------------------------

def test_a_dtype_reports_its_element_size():
    assert consolidate._dtype_size(tp.float32) == 4
    assert consolidate._dtype_size(tp.float64) == 8
    assert consolidate._dtype_size(tp.bfloat16) == 2


def test_safetensors_dtype_names_map_to_dtypes():
    assert consolidate._dtype_for_name("F32") == tp.float32
    assert consolidate._dtype_for_name("BF16") == tp.bfloat16
    assert consolidate._dtype_for_name("BOOL") == tp.bool
    assert consolidate._dtype_for_name("C128") == tp.complex128


def test_an_unknown_dtype_name_is_rejected():
    with pytest.raises(ValueError, match="unsupported safetensors dtype"):
        consolidate._dtype_for_name("NOPE")


# --- contiguous run lengths ------------------------------------------------

def test_a_partial_row_only_covers_the_remaining_columns():
    assert consolidate._calculate_max_contiguous_elements([0, 1], [1, 4], [2, 4]) == 3


def test_a_full_row_run_covers_every_row():
    assert consolidate._calculate_max_contiguous_elements([0, 0], [2, 4], [2, 4]) == 8


def test_a_full_three_dimensional_run_covers_every_element():
    assert consolidate._calculate_max_contiguous_elements([0, 0, 0], [2, 3, 4], [2, 3, 4]) == 24


def test_an_index_behind_the_start_is_rejected():
    with pytest.raises(ValueError, match="out of bounds"):
        consolidate._calculate_max_contiguous_elements([-1], [2], [2])


def test_an_index_past_the_end_is_rejected():
    with pytest.raises(ValueError, match="out of bounds"):
        consolidate._calculate_max_contiguous_elements([0, 2], [2, 2], [2, 4])


def test_a_sub_tensor_larger_than_the_target_is_rejected():
    with pytest.raises(ValueError, match="exceeds tensor dimension"):
        consolidate._calculate_max_contiguous_elements([0], [3], [2])


def test_mismatched_dimension_counts_are_rejected():
    with pytest.raises(ValueError, match="same length"):
        consolidate._calculate_max_contiguous_elements([0], [1], [2, 3])


def test_empty_descriptions_are_rejected():
    with pytest.raises(ValueError, match="cannot be empty"):
        consolidate._calculate_max_contiguous_elements([], [], [])


# --- byte-level sub-tensor copies -----------------------------------------

def test_a_sub_tensor_is_written_at_its_offset():
    full = bytearray(8)

    consolidate._write_sub_tensor_to_file_optimized(
        memoryview(full), b"\x05\x06", 1, [2, 4], [1, 2], [1, 2]
    )

    assert list(full) == [0, 0, 0, 0, 0, 0, 5, 6]


def test_a_single_row_is_copied_from_the_start():
    full = bytearray(8)

    consolidate._write_sub_tensor_to_file_optimized(
        memoryview(full), b"\x01\x02", 1, [2, 4], [0, 0], [1, 2]
    )

    assert list(full) == [1, 2, 0, 0, 0, 0, 0, 0]


def test_a_scalar_sub_tensor_copies_every_byte():
    full = bytearray(4)

    consolidate._write_sub_tensor_to_file_optimized(
        memoryview(full), b"\x09\x09", 1, [4], [], []
    )

    assert list(full) == [9, 9, 0, 0]


def test_an_empty_sub_tensor_changes_nothing():
    full = bytearray(4)

    consolidate._write_sub_tensor_to_file_optimized(
        memoryview(full), b"", 1, [4], [0], [0]
    )

    assert list(full) == [0, 0, 0, 0]


# --- metadata parsing ------------------------------------------------------

def input_data(metadata, size=0):
    return consolidate._InputFileData(metadata_size=size, metadata=metadata)


def output_data(name="w"):
    return {"out.safetensors": consolidate._OutputFileData(fqn_data={name: consolidate._FqnData()})}


def tensor_metadata(shape, dtype="F32", offsets=(0, 8)):
    return {SHAPE_KEY: list(shape), DTYPE_KEY: dtype, "data_offsets": list(offsets)}


def shard_metadata(fqn, offsets):
    return {CUSTOM_METADATA_KEY: json.dumps({fqn: {SAVED_OFFSETS_KEY: offsets}})}


def test_overlapping_shards_grow_to_the_union_shape():
    files = {
        "a": input_data({"w": tensor_metadata((1, 2))}),
        "b": input_data(
            {"w": tensor_metadata((1, 2))},
        ),
    }
    files["b"].metadata[DEFAULT_EXTRA_METADATA_KEY] = shard_metadata("w", [1, 0])

    target = output_data()
    consolidate._parse_input_metadata(files, target)

    data = target["out.safetensors"].fqn_data["w"]
    assert data.shape_in_file == [2, 2]
    assert data.dtype_size == 4
    assert data.dtype_str == "F32"


def test_metadata_must_be_a_dictionary():
    with pytest.raises(ValueError, match="metadata must be a dictionary"):
        consolidate._parse_input_metadata({"a": input_data(["bad"])}, output_data())


def test_each_tensor_entry_must_be_a_dictionary():
    with pytest.raises(ValueError, match="invalid tensor metadata"):
        consolidate._parse_input_metadata({"a": input_data({"w": 5})}, output_data())


def test_the_shard_offset_count_must_match_the_rank():
    metadata = {"w": tensor_metadata((1, 2))}
    metadata[DEFAULT_EXTRA_METADATA_KEY] = shard_metadata("w", [0])

    with pytest.raises(ValueError, match="invalid shard offsets"):
        consolidate._parse_input_metadata({"a": input_data(metadata)}, output_data())


def test_mixed_dtypes_for_one_name_are_rejected():
    files = {
        "a": input_data({"w": tensor_metadata((1, 2), "F32")}),
        "b": input_data({"w": tensor_metadata((1, 2), "BF16")}),
    }

    with pytest.raises(ValueError, match="inconsistent dtypes"):
        consolidate._parse_input_metadata(files, output_data())


# --- writing headers -------------------------------------------------------

def test_the_header_offsets_follow_the_tensor_sizes(tmp_path):
    path = tmp_path / "part.safetensors"
    path.write_bytes(b"")
    data = consolidate._OutputFileData(
        fqn_data={
            "a": consolidate._FqnData(shape_in_file=[2], dtype_size=4, dtype_str="F32"),
            "b": consolidate._FqnData(shape_in_file=[3], dtype_size=2, dtype_str="F16"),
        }
    )

    consolidate._write_metadata({str(path): data})

    raw = path.read_bytes()
    length = struct.unpack("<Q", raw[:8])[0]
    metadata = json.loads(raw[8 : 8 + length])
    assert metadata["a"]["data_offsets"] == [0, 8]
    assert metadata["b"]["data_offsets"] == [8, 14]
    assert length % 8 == 0
    assert data.metadata_size == 8 + length
    assert data.fqn_data["a"].offset_in_file == 0
    assert data.fqn_data["b"].offset_in_file == 8


def test_the_index_records_sizes_and_file_names(tmp_path):
    data = {
        str(tmp_path / "nested" / "part.safetensors"): consolidate._OutputFileData(
            fqn_data={
                "w": consolidate._FqnData(shape_in_file=[2, 3], dtype_size=4, dtype_str="F32")
            }
        )
    }

    consolidate._write_overall_metadata_file(str(tmp_path), data)

    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    assert index["metadata"]["total_size"] == 24
    assert index["weight_map"] == {"w": "part.safetensors"}


# --- end-to-end consolidation ---------------------------------------------

def write_shard(path, entries):
    metadata = {}
    body = b""
    shard_info = {}
    for fqn, (shape, dtype, offsets, payload) in entries.items():
        start = len(body)
        body += payload
        metadata[fqn] = {
            SHAPE_KEY: list(shape),
            DTYPE_KEY: dtype,
            "data_offsets": [start, len(body)],
        }
        shard_info[fqn] = {SAVED_OFFSETS_KEY: list(offsets)}
    metadata[DEFAULT_EXTRA_METADATA_KEY] = {CUSTOM_METADATA_KEY: json.dumps(shard_info)}
    raw = json.dumps(metadata).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + body)


def payload(values):
    return np.asarray(values, dtype=np.float32).tobytes()


def read_safetensors(path):
    raw = path.read_bytes()
    length = struct.unpack("<Q", raw[:8])[0]
    return json.loads(raw[8 : 8 + length]), raw[8 + length :]


def test_two_shards_are_merged_into_one_tensor(tmp_path):
    source = tmp_path / "input"
    output = tmp_path / "output"
    source.mkdir()
    write_shard(source / "a.safetensors", {"w": ((1, 2), "F32", (0, 0), payload([[1, 2]]))})
    write_shard(source / "b.safetensors", {"w": ((1, 2), "F32", (1, 0), payload([[3, 4]]))})

    consolidate.consolidate_safetensors_files(str(source), str(output), {"w": 0})

    metadata, body = read_safetensors(output / "model-00000-of-00000.safetensors")
    assert metadata["w"]["shape"] == [2, 2]
    assert np.frombuffer(body, dtype=np.float32).tolist() == [1, 2, 3, 4]
    index = json.loads((output / "model.safetensors.index.json").read_text())
    assert index["weight_map"] == {"w": "model-00000-of-00000.safetensors"}
    assert index["metadata"]["total_size"] == 16


def test_tensors_can_be_spread_over_several_files(tmp_path):
    source = tmp_path / "input"
    output = tmp_path / "output"
    source.mkdir()
    write_shard(source / "a.safetensors", {"a": ((2,), "F32", (0,), payload([1, 2]))})
    write_shard(source / "b.safetensors", {"b": ((1,), "F32", (0,), payload([3]))})

    consolidate.consolidate_safetensors_files(
        str(source), str(output), {"a": 0, "b": 1}
    )

    index = json.loads((output / "model.safetensors.index.json").read_text())
    assert index["weight_map"] == {
        "a": "model-00000-of-00001.safetensors",
        "b": "model-00001-of-00001.safetensors",
    }
    _, first = read_safetensors(output / "model-00000-of-00001.safetensors")
    _, second = read_safetensors(output / "model-00001-of-00001.safetensors")
    assert np.frombuffer(first, dtype=np.float32).tolist() == [1, 2]
    assert np.frombuffer(second, dtype=np.float32).tolist() == [3]


def test_threaded_writing_produces_the_same_result(tmp_path):
    source = tmp_path / "input"
    output = tmp_path / "output"
    source.mkdir()
    write_shard(source / "a.safetensors", {"w": ((1, 2), "F32", (0, 0), payload([[5, 6]]))})
    write_shard(source / "b.safetensors", {"w": ((1, 2), "F32", (1, 0), payload([[7, 8]]))})

    consolidate.consolidate_safetensors_files(
        str(source), str(output), {"w": 0}, num_threads=2
    )

    _, body = read_safetensors(output / "model-00000-of-00000.safetensors")
    assert np.frombuffer(body, dtype=np.float32).tolist() == [5, 6, 7, 8]


def test_an_empty_mapping_only_writes_the_index(tmp_path):
    output = tmp_path / "output"

    consolidate.consolidate_safetensors_files(str(tmp_path), str(output), {})

    assert list(output.iterdir()) == [output / "model.safetensors.index.json"]
    index = json.loads((output / "model.safetensors.index.json").read_text())
    assert index == {"metadata": {"total_size": 0}, "weight_map": {}}


def test_an_uninitialised_group_falls_back_to_local_consolidation(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(consolidate.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(
        consolidate,
        "consolidate_safetensors_files",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    consolidate.consolidate_safetensors_files_on_every_rank(
        "in", "out", {"w": 0}, num_threads=3, process_group="group"
    )

    assert calls == [(("in", "out", {"w": 0}, 3), {})]
