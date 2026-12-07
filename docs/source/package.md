# tensorplay.package

`tensorplay.package` writes self-contained archives that hold Python source,
pickled objects and arbitrary resources. Code in an archive is loaded from the
archive itself instead of the surrounding interpreter, so a package keeps
working when it is copied to another machine or opened much later.
Tensor payloads are kept in separate storage records, which lets the importer
remap devices and lets views share one copy of the data.

```{warning}
The module builds on Python's `pickle` protocol. Unpickling can execute arbitrary
code, so only open packages you created or otherwise trust. Never load a package
from an untrusted source, and never load one that may have been modified.
```

```{contents}
:local:
:depth: 2
```

## Quickstart

A package is a regular ZIP archive. Use {class}`tensorplay.package.PackageExporter` to write one
and {class}`tensorplay.package.PackageImporter` to read it back:

```python
import tensorplay as tp
from tensorplay.package import PackageExporter, PackageImporter

with PackageExporter("model_package.pt") as exporter:
    # Copy the source of a module into the archive and record its imports.
    exporter.intern("my_model.**")
    exporter.save_module("my_model")
    # Pickle an object; tensors become storage records, not pickle payload.
    exporter.save_pickle("my_model", "state.pkl", {"weights": tp.ones(4)})
    # Save plain resources next to the code.
    exporter.save_text("my_model", "config.json", '{"depth": 4}')
    exporter.save_binary("my_model", "blob.bin", b"\x00\x01")

importer = PackageImporter("model_package.pt")
module = importer.import_module("my_model")
state = importer.load_pickle("my_model", "state.pkl")
config = importer.load_text("my_model", "config.json")
blob = importer.load_binary("my_model", "blob.bin")
```

`module` is a private copy of the source: it is not registered in
`sys.modules`, its name is mangled, and its classes are distinct from the
classes in the exporter's process. `state["weights"]` is a tensor rebuilt from
the archive.

## Packaging code

### Choosing what to include

`save_module()` copies the source of a module that is already importable in the
exporting process. `save_source_file()` and `save_source_string()` add files or
literal source without importing anything. When `dependencies=True` (the
default), the exporter scans the added source for import statements and asks the
user what to do with each dependency:

```python
with PackageExporter("bundle.pt") as exporter:
    exporter.intern("my_model.**")        # include source in the archive
    exporter.extern("numpy.**")           # resolve from the host environment
    exporter.mock("matplotlib.**")        # replace with stubs that raise on use
    exporter.deny("subprocess")           # fail the export if it is required
    exporter.save_module("my_model")
```

`intern`, `extern`, `mock` and `deny` accept glob-style module patterns and an
optional `exclude=` argument. A module that is required but matches no rule
fails the export with {class}`tensorplay.package.PackagingError`, and `allow_empty=False` makes an
unmatched pattern an error as well ({class}`tensorplay.package.EmptyMatchError`).

`extern` is the escape hatch for modules that must come from the runtime
environment. Every externed module is recorded in the archive, and
`PackageImporter` refuses to load a package whose externs are not allowed by its
`module_allowed` callback. This makes the boundary explicit instead of failing
later on the target machine.

### Inspecting the dependency graph

```python
print(exporter.interned_modules())
print(exporter.externed_modules())
print(exporter.denied_modules())
print(exporter.get_rdeps("my_model.layers"))     # modules that depend on it
print(exporter.all_paths("my_model", "numpy"))   # DOT graph of one path
print(exporter.dependency_graph_string())        # full DOT graph
```

`register_intern_hook`, `register_extern_hook` and `register_mock_hook` observe
decisions while the archive is being written.

### Replacing code at packaging time

`save_source_string()` accepts a module name and Python source, which is useful
for pinning a small patch:

```python
with PackageExporter("patched.pt") as exporter:
    exporter.intern("my_model.**")
    exporter.save_module("my_model")
    exporter.save_source_string(
        "my_model.patch",
        "def version():\n    return 'packaged'\n",
    )
```

Pass `is_package=True` to write the source as `package/__init__.py` instead of
`package.py`.

## Saving and loading objects

`save_pickle(package, resource, obj, pickle_protocol=...)` serializes an
arbitrary picklable object. Supported pickle protocols are 3 and 4;
`pickle_protocol` defaults to protocol 3.

```python
with PackageExporter("state.pt") as exporter:
    exporter.save_pickle("state", "training.pkl", {"step": 12, "weight": tp.ones(3)})

importer = PackageImporter("state.pt")
state = importer.load_pickle("state", "training.pkl")
```

Resources are addressed by a dotted package name and a single file name:

- the package name addresses a directory (for example `"my_model.layers"`);
- the resource name is one file name and may not contain `/`, `\`, `..` or be
  empty.

The same names are used by `save_text`/`load_text` and `save_binary`/`load_binary`.

### Tensors and storage records

A tensor is not copied into the pickle stream. The exporter writes each distinct
backing storage once as `.data/<key>.storage` and the pickle stores only the
view metadata: dtype, device location, element count, storage offset, shape and
strides. This has several consequences:

- **Views share a payload.** Slices and transposes of one tensor write one
  record; loading restores the shared storage.
- **Tied weights survive.** Parameters and buffers that share a storage keep
  sharing it after loading.
- **Accelerator tensors are exportable.** The record is a contiguous host-side
  copy, so a CUDA tensor can be written even when the loading machine has no
  GPU.
- **The pickle stays small.** A multi-megabyte tensor adds a few hundred bytes
  to the pickle record.

`load_pickle` rebuilds every tensor with its original dtype, shape and strides.
`map_location` redirects the payloads while loading:

```python
importer = PackageImporter("state.pt")

# Load everything on the CPU.
state = importer.load_pickle("state", "training.pkl", map_location="cpu")

# Load a CUDA checkpoint on CPU.
state = importer.load_pickle(
    "state", "training.pkl", map_location={"cuda:0": "cpu"}
)

# Decide per storage from the location recorded in the archive.
state = importer.load_pickle(
    "state", "training.pkl", map_location=lambda storage, location: "cpu"
)
```

`map_location` accepts `None`, a device string such as `"cpu"` or `"cuda:1"`, a
`tensorplay.Device`, a mapping from saved location to destination, or a callable
receiving `(storage, location)`. A callable may also return a destination tensor
whose elements are overwritten with the payload. See
`tensorplay.serialization.resolve_map_location` for the same rules used by
`tensorplay.load`.

Tensor metadata recorded in the archive includes the dtype and the original
device. Supported dtypes are the boolean, unsigned and signed integer types,
`float16`, `bfloat16`, `float32`, `float64`, `complex64`, `complex128` and the
8-bit float formats. Quantized tensors and bare storages are rejected with a
clear error; save the owning tensor instead.

### Sharing one archive between objects

A `PackageExporter` assigns storage keys for its whole lifetime. Saving two
pickles that reference the same storage writes that payload only once, and both
pickles load it. Storage keys are scoped to the exporter, not to the loaded
object graph.

## Inspecting a package

Because the archive is ZIP, standard tools work on it:

```bash
unzip model_package.pt
tree model_package
```

Inside, `.data/` holds metadata and storage records, while the rest of the tree
is the packaged source and resources.

The importer exposes a printable, queryable view:

```python
importer = PackageImporter("model_package.pt")
print(importer.file_structure())
print(importer.file_structure(include="**/*.py", exclude="**/.data/**"))
tree = importer.file_structure()
tree.has_file("my_model/__init__.py")  # True
```

Metadata accessors:

```python
importer.format_version()    # archive layout version
importer.serialization_id()  # digest of the records written by the exporter
importer.python_version()    # Python version recorded at export time
```

## Using resources from packaged code

Packaged modules can read resources from their own archive through the standard
`importlib.resources` API:

```python
# my_model/config.py
import importlib.resources
import my_model


def load_config():
    return importlib.resources.read_text(my_model, "config.json")
```

They can also reach the active importer, which additionally supports pickled
objects:

```python
import tensorplay_package_importer


def load_state():
    return tensorplay_package_importer.load_pickle("my_model", "state.pkl")
```

## Custom pickle behavior: `__reduce_package__`

A class can control how it is saved by defining
`__reduce_package__(self, exporter)` and returning
`(unpackage_function, args)`. The exporter calls the method while saving, and
the importer calls `unpackage_function(importer, *args)` while loading:

```python
import time


class Checkpoint:
    def __init__(self, value):
        self.value = value
        self.loaded_at = None

    def __reduce_package__(self, exporter):
        token = exporter.get_unique_id()
        exporter.save_text(f"checkpoint_data._{token}", "value.txt", self.value)
        return (_unpackage_checkpoint, (f"checkpoint_data._{token}", time.time()))


def _unpackage_checkpoint(importer, package_name, packed_at):
    obj = Checkpoint(importer.load_text(package_name, "value.txt"))
    obj.loaded_at = time.time()
    return obj
```

The de-packaging function must itself be importable from an externed module, so
that the importer can resolve it while unpickling.

## Re-exporting an imported object

Objects loaded from one package can be saved into another, but the new exporter
must be able to resolve the source of their classes. Pass the original importer
in the `importer` argument:

```python
from tensorplay.package import OrderedImporter, sys_importer

first = PackageImporter("first.pt")
obj = first.load_pickle("model", "state.pkl")

with PackageExporter("second.pt", importer=OrderedImporter([first, sys_importer])) as exporter:
    exporter.save_pickle("model", "state.pkl", obj)
```

## Archive layout and compatibility

Each package is an uncompressed ZIP archive with the following metadata under
`.data/`:

| Record | Meaning |
| --- | --- |
| `.data/version` | Archive layout version. Readers reject newer layouts. |
| `.data/byteorder` | Byte order of storage payloads (`little` or `big`). |
| `.data/serialization_id` | Digest of all other records. |
| `.data/python_version` | Python version used to write the archive. |
| `.data/extern_modules` | Modules the package expects from the host environment. |
| `.data/<key>.storage` | One tensor storage payload. |
| `<package>/<resource>` | Source files and user resources. |

A path-backed export is transactional: records are written to a temporary file
next to the destination and moved into place only when `close()` succeeds. If
the export raises, or an exporter is garbage-collected without being closed, the
partial archive is discarded and an existing file at the destination is left
untouched. `close()` is idempotent; writing after close raises `RuntimeError`.

Loading validates the metadata it relies on. A missing `.data/extern_modules`
record, an unknown layout version, an invalid byte-order record, a missing
storage record, or a payload whose length disagrees with the pickle all raise an
`ImportError`, `KeyError` or `ValueError` that names the problematic record.
Storage payloads written on the other endianness are swapped while loading.

`PackageImporter` also accepts an already extracted directory. The same records
are read from disk, and record paths that would escape the package directory are
rejected.

## Detecting packaged code

{func}`tensorplay.package.is_from_package` returns ``True`` for modules and instances
whose defining module was loaded from a package. Objects from externed modules
and the standard library return ``False``:

```python
import tensorplay.package as tp_package

module = importer.import_module("my_model")
instance = importer.load_pickle("my_model", "state.pkl")

assert tp_package.is_from_package(module)
assert tp_package.is_from_package(instance)
```

Packaged modules also receive `__tensorplay_package__ = True` in their
namespace. Prefer checking that flag only when code must behave differently
inside a package; in general the same source should work in both contexts.

## Limitations

- **Only plain Python source is packaged.** C extension modules, shared objects
  and other compiled artifacts cannot be interned. Mark them `extern` and make
  sure the host environment provides them.
- **No TorchScript packaging.** This module handles eager Python modules and
  arbitrary picklable objects. Scripted modules are not serialized through the
  archive format.
- **The archive format is specific to this project.** Archives are not
  interchangeable with packages written by other libraries, and there is no
  promise of reading a foreign archive layout.
- **Pickle is not a safe format.** See the warning at the top of this page.
- **Python compatibility is bounded by pickle and the recorded source.** The
  archive stores the Python version it was written with, but a package can still
  fail if its source uses language or library features that the loading
  interpreter lacks.
- **Storage records are not deduplicated across exporters.** Keys are only
  unique within one archive.
- **Bare storages are not supported.** A storage read from a tensor carries no
  dtype or device, so save the tensor that owns it.

## API reference

### Classes

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.package.Directory
    tensorplay.package.EmptyMatchError
    tensorplay.package.GlobGroup
    tensorplay.package.Importer
    tensorplay.package.ObjMismatchError
    tensorplay.package.ObjNotFoundError
    tensorplay.package.OrderedImporter
    tensorplay.package.PackageExporter
    tensorplay.package.PackageImporter
    tensorplay.package.PackagingError
    tensorplay.package.PackagingErrorReason
```

### Functions

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.package.is_from_package
```
