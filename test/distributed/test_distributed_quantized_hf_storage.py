"""Block-quantised Hugging Face checkpoint reader."""

import json
from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.checkpoint.hf_storage import HuggingFaceStorageReader
from tensorplay.distributed.checkpoint.metadata import (
    Metadata,
    TensorProperties,
    TensorStorageMetadata,
)
from tensorplay.distributed.checkpoint.quantized_hf_storage import (
    QuantizedHuggingFaceStorageReader,
)


def make_reader(tmp_path, **kwargs):
    return QuantizedHuggingFaceStorageReader(str(tmp_path), **kwargs)


def make_request(fqn="weight", offsets=(0, 0), lengths=(2, 2)):
    return SimpleNamespace(
        storage_index=SimpleNamespace(fqn=fqn),
        storage_offsets=offsets,
        lengths=lengths,
    )


# --- construction ----------------------------------------------------------

def test_defaults_are_float32_and_a_128_block(tmp_path):
    reader = make_reader(tmp_path)

    assert reader.target_dtype == tp.float32
    assert reader.block_size == 128
    assert reader._weight_scale_mapping == {}
    assert reader._tensor_full_shapes == {}


def test_the_target_dtype_can_be_chosen(tmp_path):
    reader = make_reader(tmp_path, target_dtype=tp.float16)

    assert reader.target_dtype == tp.float16


def test_the_block_size_must_be_positive(tmp_path):
    with pytest.raises(ValueError, match="block_size must be positive"):
        make_reader(tmp_path, block_size=0)


def test_reset_clears_the_derived_maps(tmp_path):
    reader = make_reader(tmp_path)
    reader._weight_scale_mapping["a"] = "b"
    reader._weight_map["a"] = "f"
    reader._tensor_full_shapes["a"] = (1,)

    reader.reset()

    assert reader._weight_scale_mapping == {}
    assert reader._weight_map == {}
    assert reader._tensor_full_shapes == {}


# --- scale mapping ---------------------------------------------------------

def test_scale_inverse_names_map_to_their_weight(tmp_path):
    reader = make_reader(tmp_path)

    mapping = reader._build_weight_scale_mapping(
        {"layer.weight": "f", "layer.weight_scale_inv": "f"}
    )

    assert mapping == {"layer.weight": "layer.weight_scale_inv"}
    assert reader._weight_map == {"layer.weight": "f", "layer.weight_scale_inv": "f"}


def test_block_names_map_to_their_scale_tensor(tmp_path):
    reader = make_reader(tmp_path)

    mapping = reader._build_weight_scale_mapping(
        {"layer_blocks": "f", "layer_scales": "f"}
    )

    assert mapping == {"layer_blocks": "layer_scales"}


def test_scale_names_without_a_matching_weight_are_ignored(tmp_path):
    reader = make_reader(tmp_path)

    assert reader._build_weight_scale_mapping({"layer.weight_scale_inv": "f"}) == {}
    assert reader._build_weight_scale_mapping({"layer_scales": "f"}) == {}


def test_rebuilding_replaces_the_previous_mapping(tmp_path):
    reader = make_reader(tmp_path)
    reader._build_weight_scale_mapping({"a.weight": "f", "a.weight_scale_inv": "f"})

    reader._build_weight_scale_mapping({"b.weight": "f", "b.weight_scale_inv": "f"})

    assert reader._weight_scale_mapping == {"b.weight": "b.weight_scale_inv"}


def test_quantisation_is_detected_from_the_mapping(tmp_path):
    reader = make_reader(tmp_path)
    reader._build_weight_scale_mapping({"a.weight": "f", "a.weight_scale_inv": "f"})

    assert reader._is_tensor_quantized("a.weight") is True
    assert reader._is_tensor_quantized("a.weight_scale_inv") is False


def test_the_index_file_is_read_for_the_mapping(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w.weight": "f", "w.weight_scale_inv": "f"}})
    )
    reader = make_reader(tmp_path)

    reader._load_quantization_metadata()

    assert reader._weight_scale_mapping == {"w.weight": "w.weight_scale_inv"}


def test_a_missing_index_file_leaves_the_mapping_empty(tmp_path):
    reader = make_reader(tmp_path)

    reader._load_quantization_metadata()

    assert reader._weight_scale_mapping == {}


# --- block slicing ---------------------------------------------------------

def test_a_request_is_translated_to_whole_blocks():
    reader = QuantizedHuggingFaceStorageReader.__new__(QuantizedHuggingFaceStorageReader)
    reader.block_size = 128

    row_blocks, col_blocks, rows, cols = reader._get_slice_to_block_mapping(
        make_request(offsets=(128, 300), lengths=(130, 60))
    )

    assert row_blocks == (1, 3)
    assert col_blocks == (2, 3)
    assert (rows.start, rows.stop) == (128, 258)
    assert (cols.start, cols.stop) == (300, 360)


def test_the_block_size_is_honoured():
    reader = QuantizedHuggingFaceStorageReader.__new__(QuantizedHuggingFaceStorageReader)
    reader.block_size = 4

    row_blocks, col_blocks, _, _ = reader._get_slice_to_block_mapping(
        make_request(offsets=(0, 4), lengths=(4, 4))
    )

    assert row_blocks == (0, 1)
    assert col_blocks == (1, 2)


# --- dequantisation --------------------------------------------------------

def make_dequant_reader(block_size=2):
    reader = QuantizedHuggingFaceStorageReader.__new__(QuantizedHuggingFaceStorageReader)
    reader.target_dtype = tp.float32
    reader.block_size = block_size
    return reader


def test_each_block_uses_its_own_scale():
    reader = make_dequant_reader()
    weight = tp.arange(16).reshape(4, 4).float()
    scales = tp.tensor([[1.0, 10.0], [100.0, 1000.0]])

    result = reader._dequantize_tensor(
        weight, scales, (4, 4), ((0, 2), (0, 2), slice(0, 4), slice(0, 4))
    )

    assert result.tolist() == [
        [0.0, 1.0, 20.0, 30.0],
        [4.0, 5.0, 60.0, 70.0],
        [800.0, 900.0, 10000.0, 11000.0],
        [1200.0, 1300.0, 14000.0, 15000.0],
    ]


def test_a_partial_slice_writes_at_the_local_column():
    # The block indices come from the global offsets but the write-back uses
    # positions relative to the slice start, so a window that begins at column
    # two lands on local column zero instead.
    reader = make_dequant_reader()
    weight = tp.ones((4, 4))
    scales = tp.tensor([[2.0, 3.0], [5.0, 7.0]])

    result = reader._dequantize_tensor(
        weight, scales, (4, 4), ((0, 2), (1, 2), slice(0, 2), slice(2, 3))
    )

    assert result[0, 0].item() == 3.0
    assert result[0, 2].item() == 1.0


def test_dequantisation_can_alias_the_input_when_dtypes_match():
    # ``to`` returns the same storage for an identical dtype, so the write-back
    # below mutates the caller's weight tensor in place.
    reader = make_dequant_reader()
    weight = tp.ones((2, 2))
    scales = tp.tensor([[2.0]])

    result = reader._dequantize_tensor(
        weight, scales, (2, 2), ((0, 1), (0, 1), slice(0, 2), slice(0, 2))
    )

    assert result is weight
    assert weight.tolist() == [[2.0, 2.0], [2.0, 2.0]]


def test_the_target_dtype_is_used_for_the_result():
    reader = make_dequant_reader()
    reader.target_dtype = tp.float64

    result = reader._dequantize_tensor(
        tp.ones((2, 2)),
        tp.tensor([[1.0]]),
        (2, 2),
        ((0, 1), (0, 1), slice(0, 2), slice(0, 2)),
    )

    assert result.dtype == tp.float64


# --- mxfp4 dequantisation --------------------------------------------------

def mxfp4_request(length):
    return SimpleNamespace(lengths=(length,))


def test_mxfp4_expands_two_values_per_byte():
    reader = make_dequant_reader(block_size=2)
    # Low nibble 1 -> 0.5, high nibble 0 -> 0.0, low 2 -> 1.0, high 0 -> 0.0.
    blocks = tp.tensor([[0x01, 0x02]], dtype=tp.uint8)
    scales = tp.tensor([[127, 127]])

    decoded = reader._dequantize_tensor_mxfp4(blocks, scales, mxfp4_request(4), 0, 0)

    assert decoded.tolist() == [0.5, 0.0, 1.0, 0.0]


def test_mxfp4_scales_by_the_exponent():
    reader = make_dequant_reader(block_size=2)
    blocks = tp.tensor([[0x01, 0x02]], dtype=tp.uint8)
    scales = tp.tensor([[128, 128]])

    decoded = reader._dequantize_tensor_mxfp4(blocks, scales, mxfp4_request(4), 0, 0)

    assert decoded.tolist() == [1.0, 0.0, 2.0, 0.0]


def test_mxfp4_decodes_the_sign_nibbles():
    reader = make_dequant_reader(block_size=2)
    # Low nibble 8 -> -0.0, low 9 -> -0.5.
    blocks = tp.tensor([[0x08, 0x09]], dtype=tp.uint8)
    scales = tp.tensor([[127, 127]])

    decoded = reader._dequantize_tensor_mxfp4(blocks, scales, mxfp4_request(4), 0, 0)

    assert decoded.tolist() == [-0.0, 0.0, -0.5, 0.0]


def test_mxfp4_applies_the_request_offset_and_length():
    reader = make_dequant_reader(block_size=2)
    blocks = tp.tensor([[0x01, 0x02, 0x03]], dtype=tp.uint8)
    scales = tp.tensor([[127, 127, 127]])

    decoded = reader._dequantize_tensor_mxfp4(blocks, scales, mxfp4_request(3), 0, 2)

    # Six values are decoded and the request starts two values in.
    assert decoded.tolist() == [1.0, 0.0, 1.5]


# --- reading quantised tensors --------------------------------------------

def test_quantised_reads_require_a_tensor_mapping(tmp_path):
    reader = make_reader(tmp_path)
    reader._weight_scale_mapping["w"] = "w_scale"

    with pytest.raises(TypeError, match="tensor mapping"):
        reader._read_quantized_tensor_with_block_alignment(make_request(fqn="w"), [])


def test_a_quantised_weight_is_scaled(tmp_path):
    reader = make_reader(tmp_path)
    reader._weight_scale_mapping["w"] = "w_scale"
    reader._tensor_full_shapes["w"] = (2, 2)
    values = {
        "w": tp.tensor([[1.0, 2.0], [3.0, 4.0]]),
        "w_scale": tp.tensor([[2.0]]),
    }

    result = reader._read_quantized_tensor_with_block_alignment(
        make_request(fqn="w"), values
    )

    assert result.tolist() == [[2.0, 4.0], [6.0, 8.0]]


def test_a_block_weight_is_dequantised_from_the_group(tmp_path, monkeypatch):
    reader = make_reader(tmp_path)
    reader._weight_scale_mapping["b_blocks"] = "b_scales"
    reader._tensor_full_shapes["b_blocks_quantized"] = (2, 2)
    captured = {}

    def decode(blocks, scales, req, group_start, offset_in_first_group):
        captured.update(
            blocks_shape=tuple(blocks.shape), group_start=group_start, offset=offset_in_first_group
        )
        return tp.zeros(4)

    monkeypatch.setattr(reader, "_dequantize_tensor_mxfp4", decode)
    values = {
        "b_blocks": tp.zeros((2, 2, 2), dtype=tp.uint8),
        "b_scales": tp.zeros((2, 1)),
    }

    reader._read_quantized_tensor_with_block_alignment(
        make_request(fqn="b_blocks", offsets=(1, 0), lengths=(1, 4)), values
    )

    assert captured == {"blocks_shape": (1, 1, 2), "group_start": 0, "offset": 0}


# --- planning --------------------------------------------------------------

def make_metadata():
    metadata = Metadata({}, {})
    metadata.state_dict_metadata["layer_blocks"] = TensorStorageMetadata(
        TensorProperties(dtype=tp.uint8), (1, 2, 3), []
    )
    metadata.state_dict_metadata["layer.weight"] = TensorStorageMetadata(
        TensorProperties(dtype=tp.float32), (4, 4), []
    )
    return metadata


def test_metadata_reports_the_expanded_quantised_shape(tmp_path, monkeypatch):
    reader = make_reader(tmp_path)
    monkeypatch.setattr(
        HuggingFaceStorageReader, "read_metadata", lambda self: make_metadata()
    )

    metadata = reader.read_metadata()

    # The trailing group and value dimensions are folded into one.
    assert metadata.state_dict_metadata["layer_blocks"].size == (1, 12)
    assert reader._tensor_full_shapes["layer_blocks"] == (1, 12)
    assert reader._tensor_full_shapes["layer_blocks_quantized"] == (1, 2, 3)
    assert reader._tensor_full_shapes["layer.weight"] == (4, 4)


def test_metadata_leaves_short_block_names_alone(tmp_path, monkeypatch):
    reader = make_reader(tmp_path)
    metadata = Metadata({}, {})
    metadata.state_dict_metadata["weird_blocks"] = TensorStorageMetadata(
        TensorProperties(dtype=tp.uint8), (4,), []
    )
    monkeypatch.setattr(
        HuggingFaceStorageReader, "read_metadata", lambda self: metadata
    )

    reader.read_metadata()

    assert reader._tensor_full_shapes["weird_blocks"] == (4,)


class Planner:
    def __init__(self):
        self.resolved = []
        self.committed = []

    def resolve_tensor(self, req):
        self.resolved.append(req)
        return tp.zeros(2)

    def commit_tensor(self, req, value):
        self.committed.append((req, value))


def test_quantised_requests_are_written_through_the_planner(tmp_path, monkeypatch):
    reader = make_reader(tmp_path)
    reader._weight_scale_mapping["w"] = "w_scale"
    reader._tensor_full_shapes["w"] = (2, 2)
    monkeypatch.setattr(
        reader,
        "_read_quantized_tensor_with_block_alignment",
        lambda req, values: tp.ones(2),
    )
    planner = Planner()

    reader._process_read_request({"w": tp.zeros(2)}, make_request(fqn="w"), planner)

    assert len(planner.resolved) == 1
    assert planner.committed[0][1].tolist() == [1.0, 1.0]


def test_plain_requests_delegate_to_the_base_reader(tmp_path, monkeypatch):
    reader = make_reader(tmp_path)
    calls = []
    monkeypatch.setattr(
        HuggingFaceStorageReader,
        "_process_read_request",
        lambda self, values, req, planner: calls.append((values, req, planner)),
    )
    planner = Planner()
    values = {"w": tp.zeros(2)}
    request = make_request(fqn="w")

    reader._process_read_request(values, request, planner)

    assert calls == [(values, request, planner)]
