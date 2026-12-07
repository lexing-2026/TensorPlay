# mypy: allow-untyped-defs
"""Reader for packages that were extracted to a directory.

A package does not have to stay zipped: the same record layout works when the
archive is unzipped to a directory. :class:`~tensorplay.package.PackageImporter`
uses this reader in that case. The methods mirror
:class:`~tensorplay.package._archive.PackageFileReader`.

Directory reads are confined to the package root: record names that would
resolve to a path outside the root are rejected instead of being followed.
"""

import os

from ._archive import SERIALIZATION_ID_RECORD


class DirectoryReader:
    """Read records from an unzipped package directory."""

    def __init__(self, directory):
        if not isinstance(directory, (str, os.PathLike)):
            raise TypeError(
                f"package directory must be a path, got {type(directory).__name__}"
            )
        self.directory = os.path.abspath(os.fspath(directory))
        if not os.path.isdir(self.directory):
            raise FileNotFoundError(
                f"package directory {os.fspath(directory)!r} does not exist"
            )
        self._real_directory = os.path.realpath(self.directory)

    def _resolve(self, name: str) -> str:
        if not isinstance(name, str) or not name or "\x00" in name:
            raise KeyError(f"invalid record name {name!r}")
        joined = os.path.abspath(os.path.join(self.directory, name))
        # Comparing real paths also rejects a symlink that points outside the
        # package root.
        real = os.path.realpath(joined)
        if os.path.commonpath([self._real_directory, real]) != self._real_directory:
            raise KeyError(f"record {name!r} resolves outside the package directory")
        return joined

    def get_record(self, name):
        path = self._resolve(name)
        try:
            with open(path, "rb") as handle:
                return handle.read()
        except (FileNotFoundError, IsADirectoryError):
            raise KeyError(name) from None

    def has_record(self, path):
        try:
            return os.path.isfile(self._resolve(path))
        except KeyError:
            return False

    def get_all_records(self):
        records = []
        for root, _dirs, files in os.walk(self.directory, followlinks=False):
            for filename in files:
                full = os.path.join(root, filename)
                records.append(os.path.relpath(full, self.directory).replace(os.sep, "/"))
        return records

    def serialization_id(self):
        if self.has_record(SERIALIZATION_ID_RECORD):
            return self.get_record(SERIALIZATION_ID_RECORD).decode("ascii", "replace")
        return ""

    def close(self):
        """No resources are held for directory-backed packages."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
