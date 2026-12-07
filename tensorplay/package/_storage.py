# mypy: allow-untyped-defs
"""Storage records used by packaged pickles.

A pickle written by :class:`~tensorplay.package.PackageExporter` does not embed
tensor payloads inside the pickle stream. Every distinct backing storage is
written once as a ``.data/<key>.storage`` record, and the pickle refers to it by
key, dtype, device location and element count. Deferring to per-storage records:

* keeps shared storages (views and tied weights) from being written twice;
* lets the importer remap payloads with ``map_location``;
* allows tensors that live on an accelerator to be exported, since the record
  is always written as a contiguous host-side byte string.

Payload bytes are stored in the byte order named by the archive's
``.data/byteorder`` record. Records are raw: no header, no compression, and no
padding between elements.
"""

from __future__ import annotations

from typing import Any, Iterable

import tensorplay

__all__ = [
    "PackedStorage",
    "StorageContext",
    "byteswap_storage_bytes",
    "contiguous_stride",
    "dtype_name_of",
    "dtype_itemsize",
    "rebuild_tensor",
    "storage_bytes",
    "storage_nbytes",
]


# ---------------------------------------------------------------------------
# dtype plumbing
# ---------------------------------------------------------------------------

# Names accepted in storage records. ``dtype.name`` is the canonical spelling
# exposed by the dtype object itself; this set only guards against recording a
# dtype the loader cannot rebuild.
_SUPPORTED_DTYPES: tuple[str, ...] = (
    "bool",
    "uint8",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint16",
    "uint32",
    "uint64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "complex64",
    "complex128",
    "float8_e4m3fn",
    "float8_e4m3fnuz",
    "float8_e5m2",
    "float8_e5m2fnuz",
    "float8_e8m0fnu",
)

# Width of the independently byte-swapped unit inside one element. Complex
# values are swapped per component so the real and imaginary parts keep their
# order; narrow float formats are swapped as a whole.
_BYTESWAP_GROUP: dict[str, int] = {
    "bool": 1,
    "uint8": 1,
    "int8": 1,
    "float8_e4m3fn": 1,
    "float8_e4m3fnuz": 1,
    "float8_e5m2": 1,
    "float8_e5m2fnuz": 1,
    "float8_e8m0fnu": 1,
    "complex64": 4,
    "complex128": 8,
}

_itemsize_cache: dict[str, int] = {}


def _dtype_object(dtype_name: str):
    if dtype_name not in _SUPPORTED_DTYPES:
        raise NotImplementedError(
            f"tensorplay.package cannot store dtype {dtype_name!r}"
        )
    dtype = getattr(tensorplay, dtype_name, None)
    if dtype is None:
        raise NotImplementedError(
            f"this build of tensorplay does not expose dtype {dtype_name!r}"
        )
    return dtype


def dtype_itemsize(dtype_name: str) -> int:
    """Return the element width in bytes for a recorded dtype name."""
    cached = _itemsize_cache.get(dtype_name)
    if cached is None:
        dtype = _dtype_object(dtype_name)
        cached = int(tensorplay.empty((0,), dtype=dtype).element_size())
        _itemsize_cache[dtype_name] = cached
    return cached


def dtype_name_of(tensor) -> str:
    """Return the canonical name for ``tensor``'s dtype."""
    dtype = tensor.dtype
    if getattr(tensor, "is_quantized", None) is not None and tensor.is_quantized():
        raise NotImplementedError(
            "quantized tensors cannot be stored by tensorplay.package; "
            "dequantize the tensor or save the quantized module with tensorplay.save"
        )
    name = getattr(dtype, "name", None)
    if isinstance(name, str):
        try:
            _dtype_object(name)
        except NotImplementedError:
            pass
        else:
            return name
    # Fall back to comparing against the dtype objects this build exposes.
    for candidate in _SUPPORTED_DTYPES:
        if dtype == getattr(tensorplay, candidate, None):
            return candidate
    raise NotImplementedError(f"tensorplay.package cannot store dtype {dtype!r}")


def dtype_name_from_value(value: Any) -> str:
    """Coerce a persisted dtype field (name string) into a recorded name."""
    if isinstance(value, bytes):
        value = value.decode("ascii")
    if not isinstance(value, str):
        raise TypeError(
            f"storage dtype must be a string, got {type(value).__name__}"
        )
    _dtype_object(value)
    return value


# ---------------------------------------------------------------------------
# export side
# ---------------------------------------------------------------------------


def storage_nbytes(storage) -> int:
    """Return the size of a backing storage in bytes."""
    value = getattr(storage, "nbytes", 0)
    value = value() if callable(value) else value
    return max(int(value), 0)


def device_string(tensor) -> str:
    """Return the device location recorded for a tensor's storage."""
    device = tensor.device
    kind = device.type
    if isinstance(kind, str):
        kind = kind.lower()
        if kind == "cpu":
            return "cpu"
        if kind == "cuda":
            return f"cuda:{device.index or 0}"
        raise NotImplementedError(
            f"tensorplay.package cannot record tensors on device type {kind!r}"
        )
    if kind == tensorplay.DeviceType.CPU:
        return "cpu"
    if kind == tensorplay.DeviceType.CUDA:
        return f"cuda:{device.index or 0}"
    raise NotImplementedError(
        f"tensorplay.package cannot record tensors on device type {kind!r}"
    )


def storage_bytes(tensor, nbytes: int | None = None) -> bytes:
    """Read one complete backing storage as contiguous host-side bytes."""
    storage = tensor.untyped_storage()
    if nbytes is None:
        nbytes = storage_nbytes(storage)
    if nbytes == 0:
        return b""
    raw = tensorplay.empty((0,), dtype=tensorplay.uint8, device=tensor.device)
    raw.set_(storage, 0, [int(nbytes)], [1])
    if device_string(raw) != "cpu":
        raw = raw.cpu()
    try:
        return raw.numpy().tobytes()
    except ImportError:
        # NumPy is optional; a plain uint8 buffer can be copied one value at a
        # time when it is unavailable.
        return bytes(raw.tolist())


def contiguous_stride(size: Iterable[int]) -> list[int]:
    """Return the row-major strides for ``size``."""
    dims = [int(dim) for dim in size]
    stride = [0] * len(dims)
    running = 1
    for index in range(len(dims) - 1, -1, -1):
        stride[index] = running
        running *= dims[index]
    return stride


class StorageContext:
    """Assign record keys to the distinct storages seen by one exporter.

    The context also writes the payload record as soon as a storage is
    encountered, so the exporter does not retain tensor lifetimes longer than
    necessary.
    """

    def __init__(self, write_record) -> None:
        self._write_record = write_record
        self._keys: dict[tuple, str] = {}

    def add(self, tensor) -> "_StorageHandle":
        storage = tensor.untyped_storage()
        dtype_name = dtype_name_of(tensor)
        nbytes = storage_nbytes(storage)
        location = device_string(tensor)
        identity = (
            int(getattr(storage, "_cdata", 0) or 0),
            dtype_name,
            location,
        )
        if identity[0] == 0:
            identity = (id(storage), dtype_name, location)

        key = self._keys.get(identity)
        if key is None:
            key = str(len(self._keys))
            self._keys[identity] = key
            payload = storage_bytes(tensor, nbytes)
            self._write_record(f".data/{key}.storage", payload)
        itemsize = dtype_itemsize(dtype_name)
        if nbytes % itemsize:
            raise ValueError(
                f"storage size {nbytes} is not a multiple of the {dtype_name} "
                f"element size {itemsize}"
            )
        return _StorageHandle(key, dtype_name, location, nbytes // itemsize)


class _StorageHandle:
    """Reference emitted by the pickler for one backing storage."""

    __slots__ = ("key", "dtype_name", "location", "numel")

    def __init__(self, key: str, dtype_name: str, location: str, numel: int):
        self.key = key
        self.dtype_name = dtype_name
        self.location = location
        self.numel = int(numel)

    def __repr__(self) -> str:
        return (
            f"<storage {self.key} {self.dtype_name} {self.location} "
            f"numel={self.numel}>"
        )


# ---------------------------------------------------------------------------
# import side
# ---------------------------------------------------------------------------


def byteswap_storage_bytes(data: bytes, dtype_name: str) -> bytes:
    """Reverse the byte order of every component in ``data``."""
    group = _BYTESWAP_GROUP.get(dtype_name)
    if group is None:
        group = dtype_itemsize(dtype_name)
    if group <= 1:
        return data
    if len(data) % group:
        raise ValueError(
            f"storage payload of {len(data)} bytes is not a multiple of the "
            f"{group}-byte component size for {dtype_name!r}"
        )
    out = bytearray(len(data))
    for base in range(0, len(data), group):
        out[base : base + group] = data[base : base + group][::-1]
    return bytes(out)


def _flat_from_bytes(data: bytes, dtype_name: str):
    dtype = _dtype_object(dtype_name)
    itemsize = dtype_itemsize(dtype_name)
    if len(data) % itemsize:
        raise ValueError(
            f"storage payload of {len(data)} bytes is not a multiple of the "
            f"{dtype_name} element size {itemsize}"
        )
    numel = len(data) // itemsize
    if numel == 0:
        return tensorplay.empty((0,), dtype=dtype)
    return tensorplay.Tensor._from_bytes(data, [numel], dtype)


def _validate_storage_key(key) -> str:
    """Validate the key that addresses one storage record."""
    if not isinstance(key, str):
        raise TypeError(
            f"storage key must be a string, got {type(key).__name__}"
        )
    if not key or key in (".", ".."):
        raise ValueError(f"invalid storage key {key!r}")
    if any(char in key for char in ("/", "\\", "\x00")):
        raise ValueError(
            f"storage key {key!r} must not contain path separators"
        )
    return key


def _validate_location(location) -> str:
    """Validate the device location recorded for a storage."""
    if not isinstance(location, str):
        raise TypeError(
            f"storage location must be a string, got {type(location).__name__}"
        )
    if location == "cpu":
        return location
    prefix, _, index = location.partition(":")
    if prefix == "cuda" and index.isdigit():
        return location
    raise ValueError(
        f"storage location {location!r} is not a supported device; expected "
        "'cpu' or 'cuda:<index>'"
    )


def _validate_numel(numel) -> int:
    """Validate the element count recorded for a storage."""
    if isinstance(numel, bool) or not isinstance(numel, int):
        raise TypeError(
            f"storage element count must be an integer, got {type(numel).__name__}"
        )
    if numel < 0:
        raise ValueError(
            f"storage element count must not be negative, got {numel}"
        )
    return numel


def _validate_int(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"tensor {label} must contain integers, got {type(value).__name__}"
        )
    return value


class PackedStorage:
    """A single storage record, materialized on first use.

    ``materialize`` returns a one-dimensional tensor that owns the payload.
    ``rebuild_tensor`` then applies the tensor's shape and strides to it.
    """

    def __init__(
        self,
        reader,
        key: str,
        dtype_name: str,
        location: str,
        numel: int,
        *,
        swap_bytes: bool = False,
        map_location=None,
        nbytes: int | None = None,
    ) -> None:
        self._reader = reader
        self.key = _validate_storage_key(key)
        self.dtype_name = dtype_name_from_value(dtype_name)
        self.location = _validate_location(location)
        self.numel = _validate_numel(numel)
        self.swap_bytes = bool(swap_bytes)
        self.map_location = map_location
        self._nbytes = nbytes
        self._flat = None

    @property
    def signature(self) -> tuple[str, str, int]:
        """The metadata every reference to this key must agree on."""
        return (self.dtype_name, self.location, self.numel)

    @property
    def nbytes(self) -> int:
        if self._nbytes is None:
            self._nbytes = self.numel * dtype_itemsize(self.dtype_name)
        return self._nbytes

    @property
    def record_name(self) -> str:
        return f".data/{self.key}.storage"

    def materialize(self):
        if self._flat is not None:
            return self._flat

        expected = self.nbytes
        try:
            data = self._reader.get_record(self.record_name)
        except KeyError:
            raise KeyError(
                f"package archive is missing storage record "
                f"{self.record_name!r} referenced by a pickled tensor"
            ) from None
        if len(data) != expected:
            raise ValueError(
                f"storage record {self.record_name!r} holds {len(data)} bytes, "
                f"but the pickle expects {expected}"
            )
        if self.swap_bytes:
            data = byteswap_storage_bytes(data, self.dtype_name)

        flat = _flat_from_bytes(data, self.dtype_name)
        self._flat = _restore_location(
            flat, self.map_location, self.location, expected
        )
        return self._flat


def _restore_location(flat, map_location, location: str, nbytes: int):
    """Move ``flat`` according to a checkpoint-style ``map_location`` value."""
    if map_location is None and location == "cpu":
        return flat
    # Reuse the device selection rules of the serialization layer so package
    # loading accepts the same map_location forms as tensorplay.load.
    from tensorplay.serialization.common import (
        _apply_location,
        resolve_restore_location,
    )

    resolved = resolve_restore_location(map_location, location, nbytes)
    return _apply_location(flat, resolved)


def rebuild_tensor(
    storage: PackedStorage,
    storage_offset,
    size,
    stride,
    requires_grad,
    backward_hooks,
):
    """Rebuild a tensor from a storage record and view metadata.

    This function is referenced by packaged pickles, so it must stay
    importable from :mod:`tensorplay.package._storage`.
    """
    flat = storage.materialize()
    dims = [_validate_int(dim, "shape") for dim in size]
    steps = [_validate_int(step, "stride") for step in stride]
    offset = _validate_int(storage_offset, "storage offset")
    if len(dims) != len(steps):
        raise ValueError(
            "tensor shape and stride must have the same length, got "
            f"{len(dims)} and {len(steps)}"
        )
    if offset < 0 or any(dim < 0 for dim in dims) or any(step < 0 for step in steps):
        raise ValueError("negative tensor dimensions, strides and offsets are invalid")

    numel = 1
    for dim in dims:
        numel *= dim
    if numel:
        if steps == contiguous_stride(dims):
            span = offset + numel - 1
        else:
            span = offset + sum(
                (dim - 1) * step for dim, step in zip(dims, steps)
            )
        if span >= flat.numel():
            raise ValueError(
                "tensor view exceeds its storage: the highest element index is "
                f"{span}, but the storage holds {flat.numel()} elements"
            )
    elif offset > flat.numel():
        raise ValueError(
            f"storage offset {offset} exceeds the {flat.numel()} elements held "
            "by the storage"
        )

    if numel == 0:
        tensor = tensorplay.empty(dims, dtype=flat.dtype, device=flat.device)
    elif offset == 0 and steps == contiguous_stride(dims) and flat.numel() == numel:
        tensor = flat.reshape(dims) if dims else flat.reshape([])
    else:
        tensor = flat.as_strided(dims, steps, offset)

    if requires_grad and hasattr(tensor, "requires_grad_"):
        try:
            tensor.requires_grad_(True)
        except (RuntimeError, TypeError):
            pass
    return tensor
