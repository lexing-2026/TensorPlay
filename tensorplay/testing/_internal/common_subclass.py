"""Tensor-subclass test helpers.

A *subclass* test checks that an operation behaves the same when its inputs
are instances of a ``Tensor`` subclass rather than the base class.  This
module provides small, self-contained subclass fixtures plus a registry so
that a test can iterate over them.

The subclasses here are deliberately simple: they exercise construction,
attribute forwarding and ``as_subclass`` round-trips.  The base tensor type
does not yet expose a dispatch hook, so arithmetic on a subclass returns a
plain tensor; :meth:`NonWrapperTensor.attach` is the supported way to
re-attach a class tag after an operation.
"""

from dataclasses import dataclass, field
from typing import Any, Callable

import tensorplay as tp

__all__ = [
    "SubclassInfo",
    "SubclassWithTensorFactory",
    "NonWrapperTensor",
    "all_subclasses",
    "get_subclass",
]


@dataclass
class SubclassInfo:
    """Describes one tensor subclass fixture.

    Attributes:
        name: Human-readable identifier used in test names.
        create_fn: Callable returning a fresh subclass instance.
        test_ops: Names of operations that are meaningful for the fixture.
        kwargs: Extra keyword arguments forwarded to ``create_fn``.
    """

    name: str
    create_fn: Callable[..., "tp.Tensor"]
    test_ops: tuple[str, ...] = ()
    kwargs: dict[str, Any] = field(default_factory=dict)

    def create(self) -> "tp.Tensor":
        return self.create_fn(**self.kwargs)


class NonWrapperTensor(tp.Tensor):
    """A plain Python subclass that adds metadata but no dispatch.

    Because the class has no custom dispatch, operations return base tensors;
    use :meth:`attach` to re-wrap a result when the class tag matters.
    """

    @classmethod
    def wrap(cls, elem):
        """Returns ``elem`` re-tagged as this subclass."""
        return elem.as_subclass(cls)

    def attach(self, elem):
        """Re-tags ``elem`` as this subclass."""
        return elem.as_subclass(type(self))


class SubclassWithTensorFactory(NonWrapperTensor):
    """A subclass created through a factory function.

    The class counter records how many instances were built so that tests can
    verify a factory is invoked exactly once.
    """

    tensor_factory_calls = 0
    default_shape = (2, 3)

    @classmethod
    def make(cls, shape=None, dtype=tp.float32, device="cpu"):
        shape = cls.default_shape if shape is None else shape
        cls.tensor_factory_calls += 1
        return cls.wrap(tp.rand(*shape, dtype=dtype, device=device))

    def __repr__(self):
        return f"SubclassWithTensorFactory({self.shape})"


def get_subclass(tensor, cls):
    """Returns ``tensor`` tagged with ``cls``."""
    return tensor.as_subclass(cls)


def all_subclasses():
    """Returns the registered subclass fixtures.

    Each entry can be created with :meth:`SubclassInfo.create` and used by a
    parametrized test.  The list is intentionally small and deterministic.
    """
    return [
        SubclassInfo(
            name="non_wrapper",
            create_fn=lambda: NonWrapperTensor.wrap(tp.rand(2, 3)),
            test_ops=("add", "mul", "sum", "as_subclass"),
        ),
        SubclassInfo(
            name="tensor_factory",
            create_fn=SubclassWithTensorFactory.make,
            test_ops=("add", "mul", "sum", "as_subclass"),
        ),
    ]
