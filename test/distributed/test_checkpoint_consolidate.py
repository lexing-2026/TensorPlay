"""Consolidation of sharded checkpoint files into whole-tensor files."""

import json
import struct

import pytest

import tensorplay as tp
from tensorplay.distributed.checkpoint import _consolidate_hf_safetensors as consolidate
from tensorplay.distributed.checkpoint import _hf_utils


_DTYPE_NAMES = {
    "tensorplay.float32": "F32",
    "tensorplay.float16": "F16",
    "tensorplay.int64": "I64",
}


def dtype_name(dtype):
    return _DTYPE_NAMES[str(dtype)]


def write_shard(path, entries):
    """Write one shard file holding the given ``(fqn, tensor, offsets)`` rows."""

    header = {}
    sharding = {}
    blobs = []
    offset = 0
    for fqn, tensor, offsets in entries:
        raw = tensor.contiguous().view(tp.uint8).numpy().tobytes()
        header[fqn] = {
            "shape": list(tensor.shape),
            "dtype": dtype_name(tensor.dtype),
            "data_offsets": [offset, offset + len(raw)],
        }
        sharding[fqn] = {"saved_offsets": list(offsets)}
        blobs.append(raw)
        offset += len(raw)
    header["__metadata__"] = {
        _hf_utils.CUSTOM_METADATA_KEY: json.dumps(sharding)
    }
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * ((8 - len(encoded) % 8) % 8)
    with open(path, "wb") as stream:
        stream.write(struct.pack("<Q", len(encoded)))
        stream.write(encoded)
        for blob in blobs:
            stream.write(blob)


def read_output(path):
    with open(path, "rb") as stream:
        header, metadata_size = _hf_utils._get_safetensors_file_metadata(stream)
        values = {}
        for fqn, details in header.items():
            if fqn == _hf_utils.DEFAULT_EXTRA_METADATA_KEY:
                continue
            start, end = details["data_offsets"]
            stream.seek(metadata_size + start)
            raw = stream.read(end - start)
            dtype = _hf_utils._get_dtype(details["dtype"])
            values[fqn] = tp.frombuffer(raw, dtype=dtype).reshape(details["shape"])
    return header, values


# --- dtype helpers ---------------------------------------------------------


def test_the_element_size_comes_from_the_dtype():
    assert consolidate._dtype_size(tp.float32) == 4
    assert consolidate._dtype_size(tp.uint8) == 1


def test_a_missing_element_size_defaults_to_one():
    assert consolidate._dtype_size(object()) == 1


def test_a_callable_element_size_is_invoked():
    class _Dtype:
        @staticmethod
        def itemsize():
            return 3

    assert consolidate._dtype_size(_Dtype) == 3


@pytest.mark.parametrize(
    "name, expected",
    [
        ("F32", tp.float32),
        ("F16", tp.float16),
        ("BF16", tp.bfloat16),
        ("I64", tp.int64),
        ("U8", tp.uint8),
        ("C64", tp.complex64),
    ],
)
def test_names_resolve_to_element_types(name, expected):
    assert consolidate._dtype_for_name(name) == expected


def test_an_unknown_name_is_rejected():
    with pytest.raises(ValueError, match="unsupported safetensors dtype"):
        consolidate._dtype_for_name("NOT_A_DTYPE")


# --- contiguous runs -------------------------------------------------------


def test_a_full_row_starts_from_the_left_edge():
    assert consolidate._calculate_max_contiguous_elements(
        [1, 0], [2, 3], [4, 3]
    ) == 3


def test_a_full_leading_block_is_treated_as_contiguous():
    assert consolidate._calculate_max_contiguous_elements(
        [0, 0, 0], [2, 2, 3], [2, 2, 3]
    ) == 12


def test_a_partial_row_reports_the_remaining_elements():
    assert consolidate._calculate_max_contiguous_elements(
        [0, 0, 1], [1, 1, 3], [4, 4, 3]
    ) == 2


def test_indices_must_stay_inside_the_sub_tensor():
    with pytest.raises(ValueError, match="out of bounds"):
        consolidate._calculate_max_contiguous_elements([3], [2], [4])


def test_a_sub_tensor_cannot_be_larger_than_its_target():
    with pytest.raises(ValueError, match="exceeds tensor dimension"):
        consolidate._calculate_max_contiguous_elements([0], [5], [4])


def test_all_lists_must_have_the_same_rank():
    with pytest.raises(ValueError, match="same length"):
        consolidate._calculate_max_contiguous_elements([0, 0], [2], [4, 4])


def test_empty_lists_are_rejected():
    with pytest.raises(ValueError, match="cannot be empty"):
        consolidate._calculate_max_contiguous_elements([], [], [])


# --- sub-tensor placement --------------------------------------------------


def test_a_scalar_sub_tensor_copies_its_bytes():
    buffer = memoryview(bytearray(4))

    consolidate._write_sub_tensor_to_file_optimized(
        buffer, b"\x01\x02", 1, [], [], []
    )

    assert bytes(buffer) == b"\x01\x02\x00\x00"


def test_a_zero_sized_sub_tensor_writes_nothing():
    buffer = memoryview(bytearray(4))

    consolidate._write_sub_tensor_to_file_optimized(
        buffer, b"", 1, [2, 2], [0, 0], [0, 2]
    )

    assert bytes(buffer) == b"\x00\x00\x00\x00"


def test_a_block_is_placed_at_its_offsets():
    buffer = memoryview(bytearray(4 * 4 * 4))
    block = tp.arange(4, dtype=tp.float32).reshape(2, 2)
    raw = block.contiguous().view(tp.uint8).numpy().tobytes()

    consolidate._write_sub_tensor_to_file_optimized(
        buffer, raw, 4, [4, 4], [1, 1], [2, 2]
    )

    decoded = tp.frombuffer(bytes(buffer), dtype=tp.float32).reshape(4, 4)
    assert decoded.tolist() == [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 2.0, 3.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]


# --- input metadata --------------------------------------------------------


def input_data(path, entries, sharding=None):
    """Build the in-memory structures started from a shard file on disk."""

    write_shard(path, entries)
    with open(path, "rb") as stream:
        metadata, metadata_size = _hf_utils._get_safetensors_file_metadata(stream)
    return consolidate._InputFileData(metadata_size=metadata_size, metadata=metadata)


def output_data(mapping):
    result = {}
    for fqn, path in mapping.items():
        result.setdefault(path, consolidate._OutputFileData())
        result[path].fqn_data[fqn] = consolidate._FqnData()
    return result


def test_shard_offsets_define_the_full_tensor_shape(tmp_path):
    first = input_data(
        tmp_path / "a.safetensors",
        [("weight", tp.zeros(2, 4), [0, 0])],
    )
    second = input_data(
        tmp_path / "b.safetensors",
        [("weight", tp.zeros(2, 2), [2, 2])],
    )
    outputs = output_data({"weight": "out.safetensors"})

    consolidate._parse_input_metadata(
        {"a": first, "b": second}, outputs
    )

    details = outputs["out.safetensors"].fqn_data["weight"]
    assert details.shape_in_file == [4, 4]
    assert details.dtype_size == 4
    assert details.dtype_str == "F32"


def test_a_name_absent_from_an_output_is_left_alone(tmp_path):
    first = input_data(
        tmp_path / "a.safetensors", [("weight", tp.zeros(2), [0])]
    )
    outputs = output_data({"other": "out.safetensors"})

    consolidate._parse_input_metadata({"a": first}, outputs)

    assert outputs["out.safetensors"].fqn_data["other"].shape_in_file == []


def test_the_extra_metadata_section_is_ignored(tmp_path):
    first = input_data(
        tmp_path / "a.safetensors", [("weight", tp.zeros(2), [0])]
    )
    outputs = output_data({"weight": "out.safetensors"})

    consolidate._parse_input_metadata({"a": first}, outputs)

    assert list(outputs["out.safetensors"].fqn_data) == ["weight"]


def test_inconsistent_dtypes_are_rejected(tmp_path):
    first = input_data(
        tmp_path / "a.safetensors", [("weight", tp.zeros(2), [0])]
    )
    second = input_data(
        tmp_path / "b.safetensors", [("weight", tp.zeros(2, dtype=tp.int64), [0])]
    )
    outputs = output_data({"weight": "out.safetensors"})

    with pytest.raises(ValueError, match="inconsistent dtypes"):
        consolidate._parse_input_metadata({"a": first, "b": second}, outputs)


def test_a_bad_offset_count_is_rejected(tmp_path):
    first = input_data(
        tmp_path / "a.safetensors", [("weight", tp.zeros(2, 2), [0, 0, 0])]
    )
    outputs = output_data({"weight": "out.safetensors"})

    with pytest.raises(ValueError, match="invalid shard offsets"):
        consolidate._parse_input_metadata({"a": first}, outputs)


def test_metadata_must_be_a_mapping():
    data = consolidate._InputFileData(metadata_size=16, metadata=[1, 2])
    outputs = output_data({"weight": "out.safetensors"})

    with pytest.raises(ValueError, match="metadata must be a dictionary"):
        consolidate._parse_input_metadata({"a": data}, outputs)


def test_entries_must_be_mappings():
    data = consolidate._InputFileData(
        metadata_size=16, metadata={"weight": [1, 2, 3]}
    )
    outputs = output_data({"weight": "out.safetensors"})

    with pytest.raises(ValueError, match="invalid tensor metadata"):
        consolidate._parse_input_metadata({"a": data}, outputs)


# --- consolidation ---------------------------------------------------------


def four_by_four():
    return tp.arange(16, dtype=tp.float32).reshape(4, 4)


def write_quadrants(directory):
    tensor = four_by_four()
    write_shard(
        directory / "q00.safetensors",
        [("weight", tensor[:2, :2], [0, 0])],
    )
    write_shard(
        directory / "q01.safetensors",
        [("weight", tensor[:2, 2:], [0, 2])],
    )
    write_shard(
        directory / "q10.safetensors",
        [("weight", tensor[2:, :2], [2, 0])],
    )
    write_shard(
        directory / "q11.safetensors",
        [("weight", tensor[2:, 2:], [2, 2])],
    )
    return tensor


def test_quadrant_shards_are_joined_into_one_tensor(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    expected = write_quadrants(source)
    target = tmp_path / "output"

    consolidate.consolidate_safetensors_files(source, target, {"weight": 0})

    index = json.loads(
        (target / _hf_utils._metadata_fn).read_text(encoding="utf-8")
    )
    assert index["metadata"]["total_size"] == expected.numel() * 4
    assert index["weight_map"] == {
        "weight": "model-00000-of-00000.safetensors"
    }
    header, values = read_output(target / "model-00000-of-00000.safetensors")
    assert header["weight"]["shape"] == [4, 4]
    assert values["weight"].tolist() == expected.tolist()


def test_multiple_names_can_land_in_separate_files(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    write_shard(
        source / "a.safetensors",
        [("first", tp.arange(3, dtype=tp.float32), [0])],
    )
    write_shard(
        source / "b.safetensors",
        [("second", tp.arange(2, dtype=tp.float32), [0])],
    )
    target = tmp_path / "output"

    consolidate.consolidate_safetensors_files(
        source, target, {"first": 0, "second": 1}, num_threads=2
    )

    index = json.loads(
        (target / _hf_utils._metadata_fn).read_text(encoding="utf-8")
    )
    assert index["weight_map"] == {
        "first": "model-00000-of-00001.safetensors",
        "second": "model-00001-of-00001.safetensors",
    }
    _, first = read_output(target / "model-00000-of-00001.safetensors")
    _, second = read_output(target / "model-00001-of-00001.safetensors")
    assert first["first"].tolist() == [0.0, 1.0, 2.0]
    assert second["second"].tolist() == [0.0, 1.0]


def test_an_empty_mapping_writes_an_empty_index(tmp_path):
    target = tmp_path / "output"

    consolidate.consolidate_safetensors_files(tmp_path, target, {})

    index = json.loads(
        (target / _hf_utils._metadata_fn).read_text(encoding="utf-8")
    )
    assert index == {"metadata": {"total_size": 0}, "weight_map": {}}


def test_every_rank_consolidation_works_for_one_rank(tmp_path, single_rank_group):
    source = tmp_path / "input"
    source.mkdir()
    expected = write_quadrants(source)
    target = tmp_path / "output"

    consolidate.consolidate_safetensors_files_on_every_rank(
        source, target, {"weight": 0}
    )

    index = json.loads(
        (target / _hf_utils._metadata_fn).read_text(encoding="utf-8")
    )
    assert index["weight_map"] == {
        "weight": "model-00000-of-00000.safetensors"
    }
    _, values = read_output(target / "model-00000-of-00000.safetensors")
    assert values["weight"].tolist() == expected.tolist()
