"""Storage records, archive hardening and package validation.

These tests cover the parts of :mod:`tensorplay.package` that make it usable
for real checkpoints: tensor payloads written as per-storage records, shared
storages, ``map_location``, archive layout metadata, transactional writes and
clear failures for corrupt input.
"""

import gc
import io
import sys
import zipfile

import pytest

import tensorplay as tp
from tensorplay.package import PackageExporter, PackageImporter
from tensorplay.package._archive import FORMAT_VERSION, VERSION_RECORD
from tensorplay.package._storage import byteswap_storage_bytes


def _export(obj, *, name="data", **save_kwargs):
    buffer = io.BytesIO()
    with PackageExporter(buffer) as exporter:
        exporter.save_pickle("checkpoint", name, obj, **save_kwargs)
    buffer.seek(0)
    return buffer


def _records(buffer):
    return zipfile.ZipFile(io.BytesIO(buffer.getvalue())).namelist()


def _storage_records(buffer):
    return sorted(
        record
        for record in _records(buffer)
        if record.startswith(".data/") and record.endswith(".storage")
    )


def _rewrite(buffer, transform):
    """Return a copy of ``buffer`` with every record passed through ``transform``."""
    source = zipfile.ZipFile(io.BytesIO(buffer.getvalue()))
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as target:
        for name in source.namelist():
            replacement = transform(name, source.read(name))
            if replacement is not None:
                target.writestr(name, replacement)
    output.seek(0)
    return output


# ---------------------------------------------------------------------------
# Tensor round trips
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype",
    [
        tp.float32,
        tp.float16,
        tp.bfloat16,
        tp.float64,
        tp.int64,
        tp.int32,
        tp.int16,
        tp.int8,
        tp.uint8,
        tp.bool,
        tp.complex64,
        tp.complex128,
    ],
)
def test_tensor_dtype_roundtrip(dtype):
    if dtype in (tp.complex64, tp.complex128):
        value = tp.tensor([1 + 2j, 3 + 4j], dtype=dtype)
    elif dtype is tp.bool:
        value = tp.tensor([True, False], dtype=dtype)
    elif dtype in (tp.float32, tp.float16, tp.bfloat16, tp.float64):
        value = tp.tensor([1.5, -2.25], dtype=dtype)
    else:
        value = tp.tensor([1, 2], dtype=dtype)

    loaded = PackageImporter(_export(value)).load_pickle("checkpoint", "data")
    assert loaded.dtype == value.dtype
    assert loaded.shape == value.shape
    assert bool((loaded == value).all())


def test_payload_lives_in_storage_records_not_in_the_pickle():
    buffer = _export(tp.ones(1024, dtype=tp.float32))

    records = _records(buffer)
    storages = _storage_records(buffer)
    assert len(storages) == 1
    assert VERSION_RECORD in records
    assert ".data/byteorder" in records
    assert ".data/serialization_id" in records

    # A 4 KiB tensor must not be copied into the pickle record itself.
    pickle_payload = zipfile.ZipFile(io.BytesIO(buffer.getvalue())).read(
        "checkpoint/data"
    )
    assert len(pickle_payload) < 1024


def test_views_share_one_storage_record():
    base = tp.arange(12, dtype=tp.float32)
    obj = {"first": base[1:4], "second": base[5:9], "base": base}

    buffer = _export(obj)
    assert len(_storage_records(buffer)) == 1

    loaded = PackageImporter(buffer).load_pickle("checkpoint", "data")
    assert bool((loaded["first"] == base[1:4]).all())
    assert bool((loaded["second"] == base[5:9]).all())
    # The two views still share one backing storage after loading.
    assert (
        loaded["first"].untyped_storage()._cdata
        == loaded["base"].untyped_storage()._cdata
    )


def test_non_contiguous_tensor_preserves_shape_and_stride():
    value = tp.arange(12, dtype=tp.float32).reshape(3, 4).t()

    loaded = PackageImporter(_export(value)).load_pickle("checkpoint", "data")
    assert loaded.shape == value.shape
    assert list(loaded.stride()) == list(value.stride())
    assert bool((loaded == value).all())


def test_empty_tensor_roundtrip():
    value = tp.empty(0, dtype=tp.float32)

    loaded = PackageImporter(_export(value)).load_pickle("checkpoint", "data")
    assert loaded.shape == value.shape
    assert loaded.dtype == value.dtype
    assert loaded.numel() == 0


def test_requires_grad_is_preserved():
    value = tp.ones(3)
    value.requires_grad_(True)

    loaded = PackageImporter(_export(value)).load_pickle("checkpoint", "data")
    assert loaded.requires_grad


def test_parameter_roundtrip():
    value = tp.nn.Parameter(tp.arange(5, dtype=tp.float32))
    assert value.requires_grad

    loaded = PackageImporter(_export(value)).load_pickle("checkpoint", "data")
    assert isinstance(loaded, tp.nn.Parameter)
    assert loaded.requires_grad
    assert bool((loaded.detach() == value.detach()).all())


def test_nested_container_roundtrip():
    obj = {
        "weights": [tp.ones(2), {"bias": tp.zeros(3)}],
        "config": {"depth": 4, "name": "tiny"},
    }

    loaded = PackageImporter(_export(obj)).load_pickle("checkpoint", "data")
    assert bool((loaded["weights"][0] == tp.ones(2)).all())
    assert bool((loaded["weights"][1]["bias"] == tp.zeros(3)).all())
    assert loaded["config"] == obj["config"]


def test_bare_storage_is_rejected():
    with pytest.raises(NotImplementedError, match="bare storage"):
        _export(tp.ones(2).untyped_storage())


def test_package_without_tensors_has_no_storage_records():
    buffer = _export({"learning_rate": 0.1, "names": ["a", "b"]})
    assert _storage_records(buffer) == []


# ---------------------------------------------------------------------------
# map_location
# ---------------------------------------------------------------------------


def test_map_location_string_and_mapping():
    buffer = _export({"a": tp.ones(2)})
    importer = PackageImporter(buffer)

    assert importer.load_pickle("checkpoint", "data", map_location="cpu")[
        "a"
    ].device.type in ("cpu", tp.DeviceType.CPU)
    loaded = importer.load_pickle(
        "checkpoint", "data", map_location={"cpu": "cpu"}
    )
    assert bool((loaded["a"] == tp.ones(2)).all())


def test_map_location_callable_receives_saved_location():
    buffer = _export({"a": tp.ones(2)})
    seen = []

    def relocator(storage, location):
        seen.append(location)
        return "cpu"

    PackageImporter(buffer).load_pickle(
        "checkpoint", "data", map_location=relocator
    )
    assert seen == ["cpu"]


def test_map_location_rejects_unknown_form():
    buffer = _export(tp.ones(2))
    with pytest.raises(TypeError, match="map_location"):
        PackageImporter(buffer).load_pickle(
            "checkpoint", "data", map_location=3.5
        )


def test_map_location_onto_destination_tensor():
    keep = tp.zeros(2)
    buffer = _export(tp.ones(2))

    def relocator(storage, location):
        return keep

    loaded = PackageImporter(buffer).load_pickle(
        "checkpoint", "data", map_location=relocator
    )
    assert bool((loaded == tp.ones(2)).all())
    assert bool((keep == tp.ones(2)).all())


@pytest.mark.skipif(
    not tp.cuda.is_available(), reason="package storage export needs CUDA"
)
def test_cuda_tensor_is_written_from_host_memory_and_mapped_to_cpu():
    value = tp.ones(4, dtype=tp.float32, device="cuda")

    buffer = _export(value)
    loaded = PackageImporter(buffer).load_pickle(
        "checkpoint", "data", map_location="cpu"
    )
    assert loaded.device.type in ("cpu", tp.DeviceType.CPU)
    assert bool((loaded == value.cpu()).all())


# ---------------------------------------------------------------------------
# Directory-backed packages
# ---------------------------------------------------------------------------


def test_directory_import_loads_storage_records(tmp_path):
    buffer = _export(tp.arange(4, dtype=tp.float32))

    root = tmp_path / "unzipped"
    with zipfile.ZipFile(io.BytesIO(buffer.getvalue())) as archive:
        archive.extractall(root)

    loaded = PackageImporter(root).load_pickle("checkpoint", "data")
    assert bool((loaded == tp.arange(4, dtype=tp.float32)).all())


def test_directory_reader_rejects_escaping_records(tmp_path):
    from tensorplay.package._directory_reader import DirectoryReader

    root = tmp_path / "pkg"
    root.mkdir()
    reader = DirectoryReader(root)
    with pytest.raises(KeyError):
        reader.get_record("../outside.txt")


def test_directory_reader_rejects_symlink_escape(tmp_path):
    from tensorplay.package._directory_reader import DirectoryReader

    root = tmp_path / "pkg"
    root.mkdir()
    (root / "real.txt").write_text("inside")
    outside = tmp_path / "secret.txt"
    outside.write_text("secret")
    (root / "link.txt").symlink_to(outside)

    reader = DirectoryReader(root)
    assert reader.get_record("real.txt") == b"inside"
    with pytest.raises(KeyError):
        reader.get_record("link.txt")


# ---------------------------------------------------------------------------
# Archive layout metadata
# ---------------------------------------------------------------------------


def test_archive_metadata_is_reported():
    importer = PackageImporter(_export(tp.ones(1)))
    assert importer.format_version() == FORMAT_VERSION
    assert importer.python_version() is not None
    assert len(importer.serialization_id()) == 64


def test_importer_rejects_newer_layout():
    buffer = _export(tp.ones(1))
    patched = _rewrite(
        buffer,
        lambda name, data: str(FORMAT_VERSION + 1).encode()
        if name == VERSION_RECORD
        else data,
    )
    with pytest.raises(ImportError, match="layout version"):
        PackageImporter(patched)


def test_importer_rejects_non_package_archive():
    buffer = _export(tp.ones(1))
    patched = _rewrite(
        buffer,
        lambda name, data: None if name == ".data/extern_modules" else data,
    )
    with pytest.raises(ImportError, match="not a readable package"):
        PackageImporter(patched)


def test_importer_rejects_bad_zip():
    with pytest.raises(ImportError, match="not a readable package"):
        PackageImporter(io.BytesIO(b"this is not a zip archive"))


def test_importer_rejects_invalid_byteorder_record():
    buffer = _export(tp.ones(1))
    patched = _rewrite(
        buffer,
        lambda name, data: b"middle" if name == ".data/byteorder" else data,
    )
    with pytest.raises(ImportError, match="byte order"):
        PackageImporter(patched)


def test_importer_rejects_invalid_extern_record():
    buffer = _export(tp.ones(1))
    patched = _rewrite(
        buffer,
        lambda name, data: b"\xff\xfe" if name == ".data/extern_modules" else data,
    )
    with pytest.raises(ImportError, match="extern_modules"):
        PackageImporter(patched)


def test_cross_endian_archive_is_swapped_on_load():
    value = tp.tensor([1.5, -2.25], dtype=tp.float32)
    buffer = _export(value)
    native = sys.byteorder

    def flip(name, data):
        if name == ".data/byteorder":
            return b"big" if native == "little" else b"little"
        if name.startswith(".data/") and name.endswith(".storage"):
            return byteswap_storage_bytes(data, "float32")
        return data

    patched = _rewrite(buffer, flip)
    loaded = PackageImporter(patched).load_pickle("checkpoint", "data")
    assert bool((loaded == value).all())


def test_missing_storage_record_is_reported():
    buffer = _export(tp.ones(2))
    patched = _rewrite(
        buffer,
        lambda name, data: None
        if name.startswith(".data/") and name.endswith(".storage")
        else data,
    )
    importer = PackageImporter(patched)
    with pytest.raises(KeyError, match="storage record"):
        importer.load_pickle("checkpoint", "data")


def test_truncated_storage_record_is_reported():
    buffer = _export(tp.ones(8, dtype=tp.float32))

    def truncate(name, data):
        if name.startswith(".data/") and name.endswith(".storage"):
            return data[: len(data) // 2]
        return data

    patched = _rewrite(buffer, truncate)
    importer = PackageImporter(patched)
    with pytest.raises(ValueError, match="storage record"):
        importer.load_pickle("checkpoint", "data")


# ---------------------------------------------------------------------------
# Exporter lifecycle and validation
# ---------------------------------------------------------------------------


def test_close_is_idempotent_and_writes_stop():
    buffer = io.BytesIO()
    exporter = PackageExporter(buffer)
    exporter.save_pickle("checkpoint", "data", tp.ones(2))
    exporter.close()
    exporter.close()  # must be a no-op

    with pytest.raises(RuntimeError, match="already closed"):
        exporter.save_pickle("checkpoint", "other", tp.ones(2))

    buffer.seek(0)
    assert bool(
        (PackageImporter(buffer).load_pickle("checkpoint", "data") == tp.ones(2)).all()
    )


def test_failed_export_leaves_existing_archive_untouched(tmp_path):
    destination = tmp_path / "checkpoint.zip"
    destination.write_bytes(b"previous contents")

    with pytest.raises(RuntimeError):
        with PackageExporter(destination) as exporter:
            exporter.save_pickle("checkpoint", "data", tp.ones(2))
            raise RuntimeError("export aborted")

    assert destination.read_bytes() == b"previous contents"


def test_failed_export_leaves_no_partial_archive(tmp_path):
    destination = tmp_path / "checkpoint.zip"
    with pytest.raises(RuntimeError):
        with PackageExporter(destination) as exporter:
            exporter.save_pickle("checkpoint", "data", tp.ones(2))
            raise RuntimeError("export aborted")

    assert not destination.exists()


def test_unclosed_exporter_does_not_publish_an_archive(tmp_path):
    destination = tmp_path / "checkpoint.zip"
    exporter = PackageExporter(destination)
    exporter.save_pickle("checkpoint", "data", tp.ones(2))
    del exporter
    gc.collect()

    assert not destination.exists()


@pytest.mark.parametrize(
    "package, resource",
    [
        ("a/b", "data"),
        ("a.", "data"),
        (".a", "data"),
        ("a..b", "data"),
        ("", "data"),
        ("pkg", "data/part"),
        ("pkg", ".."),
        ("pkg", ""),
    ],
)
def test_invalid_package_and_resource_names(package, resource):
    with pytest.raises((TypeError, ValueError)):
        with PackageExporter(io.BytesIO()) as exporter:
            exporter.save_pickle(package, resource, 1)


def test_invalid_module_names_are_rejected():
    with pytest.raises(ValueError):
        with PackageExporter(io.BytesIO()) as exporter:
            exporter.save_source_string("bad/module", "VALUE = 1\n")


def test_pickle_protocol_is_validated():
    with pytest.raises(AssertionError, match="protocols 3 and 4"):
        with PackageExporter(io.BytesIO()) as exporter:
            exporter.save_pickle("checkpoint", "data", 1, pickle_protocol=5)

    # Protocol 3 is accepted and readable.
    buffer = _export(tp.ones(2), pickle_protocol=3)
    assert bool(
        (PackageImporter(buffer).load_pickle("checkpoint", "data") == tp.ones(2)).all()
    )

    # Protocol 4 also carries the storage records.
    buffer = _export(tp.ones(2), pickle_protocol=4)
    assert len(_storage_records(buffer)) == 1
    assert bool(
        (PackageImporter(buffer).load_pickle("checkpoint", "data") == tp.ones(2)).all()
    )


def test_duplicate_resource_is_rejected():
    with pytest.raises(AssertionError, match="already exists"):
        with PackageExporter(io.BytesIO()) as exporter:
            exporter.save_text("pkg", "notes.txt", "one")
            exporter.save_binary("pkg", "notes.txt", b"two")


# ---------------------------------------------------------------------------
# Importer resource lookup
# ---------------------------------------------------------------------------


def test_missing_resources_raise_key_error():
    importer = PackageImporter(_export({"a": 1}))
    for call in (
        lambda: importer.load_pickle("checkpoint", "missing"),
        lambda: importer.load_binary("checkpoint", "missing"),
        lambda: importer.load_text("checkpoint", "missing"),
    ):
        with pytest.raises(KeyError, match="no resource"):
            call()


def test_closed_importer_rejects_resource_reads():
    buffer = _export({"a": 1})
    importer = PackageImporter(buffer)
    importer.close()
    with pytest.raises(RuntimeError, match="closed"):
        importer.load_binary("checkpoint", "missing")


# ---------------------------------------------------------------------------
# Byte-swapping helper
# ---------------------------------------------------------------------------


def test_byteswap_storage_bytes_component_wise():
    # Complex values swap each component independently so real and imaginary
    # parts keep their positions.
    data = bytes(range(16))
    assert byteswap_storage_bytes(data, "complex64") == bytes(
        [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12]
    )
    assert byteswap_storage_bytes(b"\x01\x02", "uint8") == b"\x01\x02"
    assert byteswap_storage_bytes(b"\x00\x01\x02\x03", "float32") == b"\x03\x02\x01\x00"


def test_byteswap_storage_bytes_rejects_partial_component():
    with pytest.raises(ValueError, match="component size"):
        byteswap_storage_bytes(b"\x00\x01\x02", "float32")
