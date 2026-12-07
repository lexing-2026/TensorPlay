# mypy: allow-untyped-defs
"""Archive primitives for reading and writing package files.

A package is an uncompressed zip archive whose members are addressed by record
name (for example ``my_package/module.py``, ``.data/extern_modules`` or
``.data/0.storage``). :class:`PackageExporter` writes through
:class:`PackageFileWriter` and :class:`PackageImporter` reads through
:class:`PackageFileReader`.

Path-backed writers are transactional: records go to a sibling temporary file
and the finished archive is moved into place only when the exporter closes
successfully. A failed export therefore leaves no partial archive behind (and
does not disturb an existing file at the destination).
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import zipfile
from typing import IO

__all__ = [
    "VERSION_RECORD",
    "BYTEORDER_RECORD",
    "EXTERN_MODULES_RECORD",
    "FORMAT_VERSION",
    "PYTHON_VERSION_RECORD",
    "SERIALIZATION_ID_RECORD",
    "PackageFileReader",
    "PackageFileWriter",
    "package_record_name",
    "validate_package_name",
    "validate_resource_name",
]


#: Current package archive layout. Bump when the meaning of an existing record
#: changes; readers reject archives written by a newer layout.
FORMAT_VERSION = 2

VERSION_RECORD = ".data/version"
BYTEORDER_RECORD = ".data/byteorder"
EXTERN_MODULES_RECORD = ".data/extern_modules"
PYTHON_VERSION_RECORD = ".data/python_version"
SERIALIZATION_ID_RECORD = ".data/serialization_id"


# ---------------------------------------------------------------------------
# record names
# ---------------------------------------------------------------------------


def validate_package_name(package: str) -> str:
    """Validate the ``package`` argument of a save/load call.

    The name addresses a directory inside the archive, so path separators,
    parent references and empty segments are rejected.
    """
    if not isinstance(package, str):
        raise TypeError(f"package name must be a string, got {type(package).__name__}")
    if not package:
        raise ValueError("package name must not be empty")
    if "\x00" in package:
        raise ValueError("package name must not contain NUL bytes")
    if "/" in package or "\\" in package:
        raise ValueError(
            f"package name {package!r} must be dotted, not a path; "
            "use dots to separate subpackages"
        )
    parts = package.split(".")
    for part in parts:
        if part in ("", ".", ".."):
            raise ValueError(f"package name {package!r} has an empty path segment")
    return package


def validate_resource_name(resource: str) -> str:
    """Validate the ``resource`` argument of a save/load call."""
    if not isinstance(resource, str):
        raise TypeError(
            f"resource name must be a string, got {type(resource).__name__}"
        )
    if not resource:
        raise ValueError("resource name must not be empty")
    if "\x00" in resource:
        raise ValueError("resource name must not contain NUL bytes")
    if "/" in resource or "\\" in resource:
        raise ValueError(
            f"resource name {resource!r} must be a single file name without "
            "path separators"
        )
    if resource in (".", ".."):
        raise ValueError(f"resource name {resource!r} is not a valid file name")
    return resource


def package_record_name(package: str, resource: str) -> str:
    """Return the archive record name for a package resource."""
    package = validate_package_name(package)
    resource = validate_resource_name(resource)
    return f"{package.replace('.', '/')}/{resource}"


def _validate_record_name(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"record name must be a string, got {type(name).__name__}")
    if not name or name.startswith("/") or "\x00" in name:
        raise ValueError(f"invalid archive record name {name!r}")
    if any(part == ".." for part in name.split("/")):
        raise ValueError(f"archive record name {name!r} must not contain '..'")
    return name


# ---------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------


class PackageFileWriter:
    """Writes records into an in-progress package archive.

    ``f`` may be a filename/path or a binary write-mode file object. The
    temporary file used for path-backed writers is created eagerly and only
    moved to the destination when :meth:`close` succeeds. :meth:`abort` (also
    used by :meth:`__del__`) discards the partial archive instead.
    """

    def __init__(self, f: str | os.PathLike | IO[bytes]) -> None:
        self._final_path: str | None = None
        self._temp_path: str | None = None

        if isinstance(f, (str, os.PathLike)):
            final_path = os.path.abspath(os.fspath(f))
            if os.path.isdir(final_path):
                raise IsADirectoryError(
                    f"package destination {final_path!r} is a directory; pass a file path"
                )
            directory = os.path.dirname(final_path) or os.curdir
            os.makedirs(directory, exist_ok=True)
            prefix = f".{os.path.basename(final_path)}."
            fd, temp_path = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=directory)
            os.close(fd)
            self._final_path = final_path
            self._temp_path = temp_path
            target = temp_path
        else:
            if not callable(getattr(f, "write", None)):
                raise TypeError(
                    "export destination must be a path or a writable binary "
                    f"file object, got {type(f).__name__}"
                )
            target = f

        self._hash = hashlib.sha256()
        try:
            self._zf: zipfile.ZipFile | None = zipfile.ZipFile(
                target, mode="w", compression=zipfile.ZIP_STORED
            )
        except BaseException:
            self._discard_temp()
            raise

    @property
    def path(self) -> str | None:
        """Destination path for a path-backed writer, else ``None``."""
        return self._final_path

    def set_min_version(self, version: int) -> None:
        """Accepted for interface compatibility; the zip writer manages its own
        format version."""

    def write_record(self, name: str, data, length: int | None = None) -> None:
        """Write one record.

        ``data`` may be any bytes-like object. When ``length`` is given, only
        that many leading bytes are stored.
        """
        name = _validate_record_name(name)
        if self._zf is None:
            raise RuntimeError("PackageFileWriter is already closed")
        if isinstance(data, str):
            data = data.encode("utf-8")
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError(
                f"record payload must be bytes-like, got {type(data).__name__}"
            )
        if length is None:
            payload = bytes(data)
        else:
            if not isinstance(length, int) or length < 0:
                raise ValueError(f"record length must be a non-negative int, got {length!r}")
            if length > len(data):
                raise ValueError(
                    f"record length {length} exceeds the {len(data)} bytes provided "
                    f"for {name!r}"
                )
            payload = bytes(data[:length])

        # The identity record is not allowed to influence its own digest.
        if name != SERIALIZATION_ID_RECORD:
            self._hash.update(name.encode("utf-8"))
            self._hash.update(b"\x00")
            self._hash.update(payload)
        self._zf.writestr(name, payload)

    def content_digest(self) -> str:
        """Return the digest of every record written so far."""
        return self._hash.hexdigest()

    def close(self) -> None:
        """Finalize the archive and move it into place."""
        zf, self._zf = self._zf, None
        if zf is None:
            return
        try:
            zf.close()
            if self._temp_path is not None and self._final_path is not None:
                os.replace(self._temp_path, self._final_path)
                self._temp_path = None
        except BaseException:
            self._discard_temp()
            raise

    def abort(self) -> None:
        """Close the archive and discard the partial result."""
        zf, self._zf = self._zf, None
        if zf is not None:
            try:
                zf.close()
            except Exception:
                pass
        self._discard_temp()

    def _discard_temp(self) -> None:
        path, self._temp_path = self._temp_path, None
        if path is not None:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass

    def __del__(self) -> None:
        try:
            self.abort()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------


class PackageFileReader:
    """Reads records from an existing package archive.

    ``f`` may be a filename/path or a binary read/seek-mode file object.
    """

    def __init__(self, f: str | os.PathLike | IO[bytes]) -> None:
        target = os.fspath(f) if isinstance(f, (os.PathLike, str)) else f
        try:
            self._zf = zipfile.ZipFile(target, mode="r")
        except zipfile.BadZipFile as error:
            raise ImportError(
                f"{target!r} is not a readable package: {error}"
            ) from None
        except (FileNotFoundError, IsADirectoryError) as error:
            raise ImportError(
                f"cannot open package archive {target!r}: {error}"
            ) from None
        self._names = frozenset(self._zf.namelist())

    def get_record(self, name: str) -> bytes:
        """Return the raw bytes of the record ``name``.

        Raises:
            KeyError: the record does not exist in the archive.
        """
        return self._zf.read(name)

    def has_record(self, name: str) -> bool:
        return name in self._names

    def get_all_records(self) -> list[str]:
        """Return the names of every record in the archive."""
        return list(self._zf.namelist())

    def serialization_id(self) -> str:
        """Identity of the archive contents recorded by the exporter."""
        if SERIALIZATION_ID_RECORD not in self._names:
            return ""
        return self._zf.read(SERIALIZATION_ID_RECORD).decode("ascii", "replace")

    def close(self) -> None:
        zf, self._zf = self._zf, None
        if zf is not None:
            zf.close()

    def __enter__(self) -> "PackageFileReader":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
