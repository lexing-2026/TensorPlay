"""Bundle Python code, pickled data, and resources into self-contained archives.

A package is a zip archive that carries Python source, pickled objects and
arbitrary resources. :class:`PackageExporter` writes one; :class:`PackageImporter`
loads code and data from it in a hermetic way, resolving imports against the
package itself rather than the surrounding interpreter.

Tensors inside pickled objects are stored as per-storage records, so shared
storages are written once and :meth:`PackageImporter.load_pickle` can remap the
payload with ``map_location``.
"""

import types as _types

from .file_structure_representation import Directory
from .glob_group import GlobGroup
from .importer import (
    Importer,
    ObjMismatchError,
    ObjNotFoundError,
    OrderedImporter,
    sys_importer,
)
from ._mangling import is_mangled as _is_mangled
from .package_exporter import (
    EmptyMatchError,
    PackageExporter,
    PackagingError,
    PackagingErrorReason,
)
from .package_importer import PackageImporter


__all__ = [
    "Directory",
    "EmptyMatchError",
    "GlobGroup",
    "Importer",
    "ObjMismatchError",
    "ObjNotFoundError",
    "OrderedImporter",
    "PackageExporter",
    "PackageImporter",
    "PackagingError",
    "PackagingErrorReason",
    "is_from_package",
    "sys_importer",
]


def is_from_package(obj: object) -> bool:
    """
    Return whether an object was loaded from a package.

    Note: packaged objects from externed modules will return ``False``.
    """
    if type(obj) is _types.ModuleType:
        return _is_mangled(obj.__name__)
    else:
        return _is_mangled(type(obj).__module__)
