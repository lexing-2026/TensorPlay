"""Naming, dtype and header helpers for the safetensors-backed storage.

The helpers are pure, so the tests build an in-memory header instead of
writing real files.
"""

import io
import json
import struct

import pytest

import tensorplay as tp
from tensorplay.distributed.checkpoint import _hf_utils


# --- file names ------------------------------------------------------------


def test_plain_file_names_are_zero_padded():
    assert _hf_utils._gen_file_name(1, 3) == "model-00001-of-00003.safetensors"


def test_sharded_file_names_include_the_shard_index():
    assert (
        _hf_utils._gen_file_name(1, 3, 2)
        == "shard-00002-model-00001-of-00003.safetensors"
    )


def test_the_index_and_suffix_constants_are_fixed():
    assert _hf_utils._metadata_fn == "model.safetensors.index.json"
    assert _hf_utils.SUFFIX == ".safetensors"
    assert _hf_utils.CUSTOM_METADATA_KEY == "DCP_SHARDING_INFO"
    assert _hf_utils.HF_DCP_VERSION == 1.0


# --- dtypes ----------------------------------------------------------------


@pytest.mark.parametrize(
    "name,dtype",
    [
        ("F16", tp.float16),
        ("F32", tp.float32),
        ("F64", tp.float64),
        ("BF16", tp.bfloat16),
        ("I8", tp.int8),
        ("U8", tp.uint8),
        ("I16", tp.int16),
        ("I32", tp.int32),
        ("I64", tp.int64),
    ],
)
def test_each_known_safetensors_dtype_maps_to_a_tensor_dtype(name, dtype):
    assert _hf_utils._get_dtype(name) == dtype


@pytest.mark.parametrize("name", ["BOOL", "UNKNOWN"])
def test_an_unmapped_dtype_falls_back_to_the_default(name):
    assert _hf_utils._get_dtype(name) == tp.get_default_dtype()


# --- storage info ----------------------------------------------------------


def test_storage_info_holds_path_shape_and_dtype():
    info = _hf_utils._HFStorageInfo("model-00001", (2, 3), tp.float32)

    assert info.relative_path == "model-00001"
    assert info.shape == (2, 3)
    assert info.dtype == tp.float32


# --- header parsing --------------------------------------------------------


def test_a_header_is_read_with_its_total_length():
    header = {"weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}
    encoded = json.dumps(header).encode()
    stream = io.BytesIO(struct.pack("<Q", len(encoded)) + encoded + b"\0" * 8)

    parsed, offset = _hf_utils._get_safetensors_file_metadata(stream)

    assert parsed == header
    assert offset == len(encoded) + 8


def test_a_truncated_length_prefix_is_rejected():
    with pytest.raises(struct.error):
        _hf_utils._get_safetensors_file_metadata(io.BytesIO(b"123"))


# --- custom metadata -------------------------------------------------------


def test_packed_custom_metadata_is_decoded():
    metadata = {
        _hf_utils.DEFAULT_EXTRA_METADATA_KEY: {
            _hf_utils.CUSTOM_METADATA_KEY: json.dumps({"shards": 2})
        }
    }

    assert _hf_utils._get_dcp_custom_metadata(metadata) == {"shards": 2}


def test_an_already_decoded_custom_metadata_is_returned():
    metadata = {
        _hf_utils.DEFAULT_EXTRA_METADATA_KEY: {
            _hf_utils.CUSTOM_METADATA_KEY: {"shards": 2}
        }
    }

    assert _hf_utils._get_dcp_custom_metadata(metadata) == {"shards": 2}


def test_missing_custom_metadata_yields_none():
    assert _hf_utils._get_dcp_custom_metadata({}) is None
    assert (
        _hf_utils._get_dcp_custom_metadata(
            {_hf_utils.DEFAULT_EXTRA_METADATA_KEY: {}}
        )
        is None
    )


def test_a_non_mapping_header_yields_none():
    assert _hf_utils._get_dcp_custom_metadata(5) is None
