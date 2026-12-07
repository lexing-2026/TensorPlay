"""Parameterized test infrastructure.

Provides the ``parametrize`` decorator and ``instantiate_parametrized_tests``
class decorator, which together turn a single generic test function into a
family of concrete tests — one per combination of parameter values.

    class TestAdd(TestCase):
        @parametrize("op", [tp.add, tp.mul])
        def test_commutative(self, op):
            self.assertEqual(op(1, 2), op(2, 1))

    instantiate_parametrized_tests(TestAdd)

The decorator is composable: stacking two ``@parametrize`` decorators yields
the Cartesian product of their parameter sets.
"""

import inspect
import unittest
from functools import wraps
from typing import Any, Callable, Iterable

__all__ = [
    "parametrize",
    "instantiate_parametrized_tests",
    "reparametrize",
    "decorateIf",
    "validate_test_name",
    "subtest",
    "_TestParametrizer",
]


def validate_test_name(name: str) -> None:
    """Rejects generated test names containing ``.``.

    ``unittest.TestLoader.loadTestsFromName`` splits on ``.``, so a dotted
    name is discoverable in a full-suite run but breaks any attempt to load
    the test by name (``python test_foo.py TestClass.test_name``).
    """
    if "." in name:
        raise RuntimeError(
            f'Test name "{name}" is invalid: it contains a "." character, '
            "which breaks loading the test by name. Use dtype_name() for "
            "dtypes, or sanitize the generated name."
        )


class subtest:
    """Explicit subtest marker for use with ``parametrize``.

    Wraps a tuple of arg values and an optional name / decorator list so that
    ``parametrize`` can name the generated test and apply extra decorators.
    """

    __slots__ = ["arg_values", "name", "decorators"]

    def __init__(self, arg_values, name=None, decorators=None):
        self.arg_values = arg_values
        self.name = name
        self.decorators = decorators if decorators is not None else []


def _is_subtest(value) -> bool:
    return isinstance(value, subtest)


def _format_value(value: Any) -> str:
    """Returns a test-name-safe string for a parameter value."""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        # Avoid scientific notation and trailing zeros for common values.
        text = f"{value:g}"
        return text.replace(".", "_").replace("-", "neg").replace("e", "e")
    if isinstance(value, type):
        return value.__name__
    text = str(value)
    # Replace characters that are unsafe in test method names.
    for ch in (".", "-", " ", "[", "]", "(", ")", ","):
        text = text.replace(ch, "_")
    return text


def _make_name_fn(param_names, arg_values, provided_names):
    """Returns a function that maps one parameter tuple to a test suffix."""
    if provided_names is not None:
        return lambda params: provided_names

    def name_fn(params):
        parts = []
        for name, value in zip(param_names, params):
            parts.append(f"{name}_{_format_value(value)}")
        return "_".join(parts)

    return name_fn


def _expand_arg_values(arg_values, param_names):
    """Normalizes ``arg_values`` to a list of tuples aligned with ``param_names``."""
    if len(param_names) == 1:
        # Allow a flat list of scalar values for a single parameter.
        return [(value,) for value in arg_values]
    return [tuple(args) for args in arg_values]


class _TestParametrizer:
    """Base class for parametrizers that generate test variants on demand.

    A subclass implements :meth:`_parametrize_test` to yield
    ``(test, suffix, kwargs, decorator_fns)`` tuples.  Instances are used as
    decorators; the resulting function carries a ``parametrize_fn`` attribute
    that :func:`instantiate_parametrized_tests` consumes.

    This is the extension point used by the optimizer and module registries,
    which need to expand one generic test over a dynamic collection.
    """

    def _parametrize_test(self, test, generic_cls, device_cls=None):
        raise NotImplementedError(
            f"{type(self).__name__} must implement _parametrize_test"
        )

    def __call__(self, fn):
        own = self._parametrize_test
        inherited = getattr(fn, "parametrize_fn", None)

        def parametrize_fn(test, generic_cls, device_cls=None):
            if inherited is None:
                for result in own(test, generic_cls, device_cls):
                    yield result
                return
            for (old_test, old_name, old_kwargs, old_decs) in inherited(
                test, generic_cls, device_cls
            ):
                for (new_test, new_name, new_kwargs, new_decs) in own(
                    old_test, generic_cls, device_cls
                ):
                    merged_name = (
                        f"{new_name}_{old_name}"
                        if old_name and new_name
                        else old_name or new_name
                    )
                    yield (
                        new_test,
                        merged_name,
                        {**old_kwargs, **new_kwargs},
                        list(old_decs) + list(new_decs),
                    )

        fn.parametrize_fn = parametrize_fn
        return fn


def parametrize(*args, **options):
    """Decorator that parametrizes a test function over the given values.

    Args:
        args: Parameter name string (e.g. ``"dtype"`` or ``"x,y"``) optionally
            followed by an iterable of values.
        options:
            ``values`` — iterable of values or tuples of values (required
                if not passed positionally).
            ``name_fn`` — callable mapping one parameter tuple to a suffix.
            ``ids`` — explicit list of test-name suffixes.

    Usage::

        @parametrize("dtype", [tp.float32, tp.int64])
        def test_foo(self, dtype):
            ...

        @parametrize("x,y", [(1, 2), (3, 4)])
        def test_bar(self, x, y):
            ...
    """
    # Parse positional args: first is the name string, second (optional)
    # is the values iterable.
    if len(args) == 0:
        raise TypeError("parametrize() missing required 'name' argument")
    if len(args) == 1:
        name_str = args[0]
        values = options.pop("values", None)
    elif len(args) == 2:
        name_str = args[0]
        values = args[1]
        if "values" in options:
            raise TypeError("values given both positionally and as keyword")
    else:
        raise TypeError(
            f"parametrize() takes 1 or 2 positional arguments, "
            f"got {len(args)}"
        )

    names = [n.strip() for n in name_str.split(",")]

    name_fn = options.pop("name_fn", None)
    ids = options.pop("ids", None)
    if options:
        raise TypeError(f"unexpected keyword arguments: {list(options)}")

    if values is None:
        raise TypeError("parametrize() missing required 'values' argument")

    def decorator(fn):
        if not hasattr(fn, "parametrize_fn"):
            fn.parametrize_fn = _make_parametrize_fn(
                fn, names, values, name_fn, ids
            )
        else:
            # Compose with the product of args.
            old_fn = fn.parametrize_fn
            fn.parametrize_fn = _compose(
                old_fn,
                _make_parametrize_fn(fn, names, values, name_fn, ids),
            )
        return fn

    return decorator


def _make_parametrize_fn(fn, param_names, values, name_fn, ids):
    arg_lists = _expand_arg_values(values, param_names)

    def parametrize_fn(test, generic_cls, device_cls=None):
        for index, args in enumerate(arg_lists):
            if ids is not None:
                suffix = ids[index]
            elif name_fn is not None:
                suffix = name_fn(args)
            else:
                suffix = "_".join(
                    f"{n}_{_format_value(v)}" for n, v in zip(param_names, args)
                )
            validate_test_name(f"{test.__name__}_{suffix}")

            kwargs = dict(zip(param_names, args))
            yield test, suffix, kwargs, []

    return parametrize_fn


def _compose(old_fn, new_fn):
    """Returns a parametrize_fn spanning the product of two parametrizations."""

    def composite(test, generic_cls, device_cls=None):
        old_results = list(old_fn(test, generic_cls, device_cls))
        for (old_test, old_name, old_kwargs, old_decs) in old_results:
            for (new_test, new_name, new_kwargs, new_decs) in new_fn(
                old_test, generic_cls, device_cls
            ):
                overlap = set(old_kwargs) & set(new_kwargs)
                if overlap:
                    raise RuntimeError(
                        f"Parametrization over the same parameter by multiple "
                        f"decorators is not supported for test "
                        f'"{test.__name__}": {overlap}'
                    )
                merged_kwargs = {**old_kwargs, **new_kwargs}
                merged_name = (
                    f"{new_name}_{old_name}"
                    if old_name and new_name
                    else old_name or new_name
                )
                merged_decs = list(old_decs) + list(new_decs)
                yield new_test, merged_name, merged_kwargs, merged_decs

    return composite


def instantiate_parametrized_tests(generic_cls):
    """Class decorator that materializes ``@parametrize``-decorated methods.

    Scans the class for methods carrying a ``parametrize_fn`` attribute,
    replaces each generic method with one concrete method per parameter
    combination, and names them ``<original>_<suffix>``.
    """
    for attr_name in tuple(dir(generic_cls)):
        class_attr = getattr(generic_cls, attr_name)
        if not hasattr(class_attr, "parametrize_fn"):
            continue

        delattr(generic_cls, attr_name)

        for (test, suffix, param_kwargs, decorator_fns) in class_attr.parametrize_fn(
            class_attr, generic_cls=generic_cls, device_cls=None
        ):
            full_name = f"{test.__name__}_{suffix}"
            validate_test_name(full_name)

            def instantiated(self, param_kwargs=param_kwargs, _test=test):
                _test(self, **param_kwargs)

            instantiated.__name__ = full_name
            instantiated.__doc__ = (
                f"{test.__name__} with {param_kwargs}"
            )
            instantiated.__wrapped__ = test

            for dec_fn in decorator_fns:
                instantiated = dec_fn(instantiated)

            setattr(generic_cls, full_name, instantiated)

    return generic_cls


def reparametrize(*param_names, **options):
    """Like ``parametrize`` but replaces an existing parametrization.

    Useful when a subclass wants to override the parameter set of a
    parametrized test inherited from a base class.
    """
    decorator = parametrize(*param_names, **options)

    def wrapper(fn):
        fn.parametrize_fn = None  # drop inherited parametrization
        return decorator(fn)

    return wrapper


def decorateIf(condition, decorator):
    """Applies ``decorator`` to a test only when ``condition`` is true.

    Args:
        condition: Callable taking the test function and returning a bool,
            or a plain bool.
        decorator: Callable that takes a test function and returns a wrapped
            version (e.g. ``unittest.skip`` or ``unittest.expectedFailure``).
    """
    def wrapper(fn):
        if callable(condition):
            apply = condition(fn)
        else:
            apply = condition
        if apply:
            return decorator(fn)
        return fn

    return wrapper
