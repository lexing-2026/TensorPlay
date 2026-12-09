"""Checkpoint stream extensions and their registry."""

import io

import pytest

from tensorplay.distributed.checkpoint import _extension


def compressor():
    return _extension.ZStandard()


# --- extension contract ----------------------------------------------------

def test_the_base_extension_is_abstract():
    with pytest.raises(TypeError):
        _extension.Extension()


def test_the_stream_extension_adds_transforms():
    with pytest.raises(TypeError):
        _extension.StreamTransformExtension()


def test_the_registry_name_is_exposed():
    assert _extension.ZStandard.registry_name() == "stream.zstd"


def test_an_unsupported_version_is_rejected():
    with pytest.raises(ValueError, match="Unknown extension version"):
        _extension.ZStandard.from_descriptor("2.0")


def test_a_supported_version_round_trips():
    assert compressor().get_descriptor() == "stream.zstd/1"


def test_a_version_prefix_is_checked():
    with pytest.raises(ValueError, match="Unknown extension version"):
        _extension.ZStandard.from_descriptor("10.1")


def test_construction_requires_an_available_codec(monkeypatch):
    monkeypatch.setattr(_extension, "stdlib_zstd", None)
    monkeypatch.setattr(_extension, "zstandard", None)
    monkeypatch.setattr(_extension, "pyzstd", None)

    assert _extension.ZStandard.is_available() is False
    with pytest.raises(ValueError, match="unavailable"):
        _extension.ZStandard()


# --- compression -----------------------------------------------------------

def test_data_survives_a_compression_round_trip():
    payload = b"hello world" * 100
    sink = io.BytesIO()
    writer = compressor().transform_to(sink)

    written = writer.write(payload)
    writer.flush()
    compressed = sink.getvalue()
    reader = compressor().transform_from(io.BytesIO(compressed))

    assert written == len(payload)
    assert len(compressed) < len(payload)
    assert reader.read() == payload


def test_an_empty_payload_compresses():
    sink = io.BytesIO()
    writer = compressor().transform_to(sink)
    writer.write(b"")
    writer.flush()

    assert compressor().transform_from(io.BytesIO(sink.getvalue())).read() == b""


# --- registry --------------------------------------------------------------

def test_the_registry_starts_with_the_builtin_extension():
    registry = _extension.ExtensionRegistry()

    assert list(registry.extensions) == ["stream.zstd"]
    assert isinstance(
        registry.from_descriptor_list(["stream.zstd/1"])[0], _extension.ZStandard
    )


def test_an_unknown_extension_is_rejected():
    registry = _extension.ExtensionRegistry()

    with pytest.raises(ValueError, match="unknown extension"):
        registry.from_descriptor_list(["missing/1"])


def test_a_descriptor_without_a_version_is_rejected():
    registry = _extension.ExtensionRegistry()

    with pytest.raises(ValueError, match="Unknown extension version"):
        registry.from_descriptor_list(["stream.zstd"])


def test_a_custom_extension_can_be_registered():
    class Custom(_extension.StreamTransformExtension):
        @staticmethod
        def registry_name():
            return "stream.custom"

        @staticmethod
        def from_descriptor(version):
            assert version == "2"
            return Custom()

        def get_descriptor(self):
            return "stream.custom/2"

        def transform_to(self, output):
            return output

        def transform_from(self, input):
            return input

    registry = _extension.ExtensionRegistry()
    registry.register(Custom)

    extension = registry.from_descriptor_list(["stream.custom/2"])[0]

    assert isinstance(extension, Custom)
    assert extension.get_descriptor() == "stream.custom/2"


def test_registering_a_name_overwrites_it():
    class Replacement(_extension.Extension):
        @staticmethod
        def registry_name():
            return "stream.zstd"

        @staticmethod
        def from_descriptor(version):
            return Replacement()

        def get_descriptor(self):
            return "stream.zstd/9"

    registry = _extension.ExtensionRegistry()
    registry.register(Replacement)

    assert isinstance(registry.extensions["stream.zstd"], type)
    assert isinstance(
        registry.from_descriptor_list(["stream.zstd/9"])[0], Replacement
    )


def test_several_descriptors_are_resolved_in_order():
    registry = _extension.ExtensionRegistry()

    result = registry.from_descriptor_list(["stream.zstd/1", "stream.zstd/1"])

    assert len(result) == 2
    assert all(isinstance(item, _extension.ZStandard) for item in result)
