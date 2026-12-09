"""Generated remote-module templates for scriptable interfaces."""

import importlib.util
import sys

import pytest

from tensorplay.distributed.nn.jit import instantiator
from tensorplay.distributed.nn.jit.templates.remote_module_template import (
    get_remote_module_template,
)


def make_interface(name, source):
    namespace = {}
    exec(
        "class {}(object):\n"
        "    __tensorplay_interface__ = True\n"
        "    def forward(self{}):\n"
        "        pass\n".format(name, source),
        namespace,
    )
    return namespace[name]


# --- source loader ---------------------------------------------------------

def test_the_loader_serves_its_source():
    loader = instantiator._StringLoader("value = 1\n")

    assert loader.get_source("x") == "value = 1\n"
    assert loader.get_data("x") == b"value = 1\n"
    assert loader.get_filename("x") == "<x>.py"


def test_the_loader_has_no_file_statistics():
    loader = instantiator._StringLoader("")

    with pytest.raises(OSError, match="no filesystem"):
        loader.path_stats("x")


def test_the_loader_executes_the_source():
    loader = instantiator._StringLoader("VALUE = 7\n")
    spec = importlib.util.spec_from_loader("_generated_test_module", loader)
    module = importlib.util.module_from_spec(spec)

    loader.exec_module(module)

    assert module.VALUE == 7


# --- interface inspection --------------------------------------------------

def test_a_marked_interface_exposes_its_call_signature():
    interface = make_interface("_Iface", ", a, b=1")

    signature = instantiator._interface_method(interface)

    assert list(signature.parameters) == ["a", "b"]


def test_an_unmarked_interface_is_rejected():
    class Plain:
        pass

    with pytest.raises(AssertionError, match="interface marker"):
        instantiator._interface_method(Plain)


def test_an_interface_without_forward_is_rejected():
    class NoForward:
        __tensorplay_interface__ = True

    with pytest.raises(AssertionError, match="define forward"):
        instantiator._interface_method(NoForward)


def test_forward_must_accept_self():
    class NoSelf:
        __tensorplay_interface__ = True
        forward = staticmethod(lambda: 1)

    with pytest.raises(AssertionError, match="self first"):
        instantiator._interface_method(NoSelf)


# --- generated call plumbing ----------------------------------------------

def test_positional_parameters_become_a_tuple():
    interface = make_interface("_Pos", ", a, b")

    assert instantiator.get_arg_return_types_from_interface(interface) == (
        "a, b",
        "tuple([a, b])",
        "dict()",
    )


def test_default_parameters_keep_their_declaration():
    interface = make_interface("_Defaults", ", a, b=1, c='x'")

    assert instantiator.get_arg_return_types_from_interface(interface) == (
        "a, b=1, c='x'",
        "tuple([a, b, c])",
        "dict()",
    )


def test_varargs_are_appended_to_the_tuple():
    interface = make_interface("_VarArgs", ", a, *args")

    assert instantiator.get_arg_return_types_from_interface(interface) == (
        "a, *args",
        "tuple([a]) + tuple(args)",
        "dict()",
    )


def test_varkwargs_are_merged_into_the_keyword_dict():
    interface = make_interface("_VarKwargs", ", a, **kw")

    assert instantiator.get_arg_return_types_from_interface(interface) == (
        "a, **kw",
        "tuple([a])",
        "dict(dict(), **kw)",
    )


def test_keyword_only_parameters_are_collected():
    interface = make_interface("_KeywordOnly", ", a, *, b")

    assert instantiator.get_arg_return_types_from_interface(interface) == (
        "a, *, b",
        "tuple([a])",
        "{'b': b}",
    )


def test_keyword_only_parameters_after_varargs_need_no_separator():
    interface = make_interface("_Mixed", ", a, *args, b")

    assert instantiator.get_arg_return_types_from_interface(interface) == (
        "a, *args, b",
        "tuple([a]) + tuple(args)",
        "{'b': b}",
    )


def test_keyword_only_and_varkwargs_are_combined():
    interface = make_interface("_Both", ", a, *, b, **kw")

    assert instantiator.get_arg_return_types_from_interface(interface) == (
        "a, *, b, **kw",
        "tuple([a])",
        "dict({'b': b}, **kw)",
    )


def test_an_empty_signature_produces_empty_containers():
    interface = make_interface("_Empty", "")

    assert instantiator.get_arg_return_types_from_interface(interface) == (
        "",
        "tuple()",
        "dict()",
    )


# --- template instantiation ------------------------------------------------

def test_the_template_exposes_forward_methods():
    source = get_remote_module_template(True)

    assert "def forward_async(self" in source
    assert "def forward(self" in source
    assert "_generated_methods = [forward_async, forward]" in source


def test_the_non_scriptable_template_is_cached():
    first = instantiator.instantiate_non_scriptable_remote_module_template()
    second = instantiator.instantiate_non_scriptable_remote_module_template()

    assert first is second
    assert first.__name__ == "_remote_module_non_scriptable"
    assert callable(first.forward)
    assert callable(first.forward_async)


def test_a_scriptable_template_is_generated_and_cached():
    interface = make_interface("_Generated", ", a, b=1")

    first = instantiator.instantiate_scriptable_remote_module_template(interface)
    second = instantiator.instantiate_scriptable_remote_module_template(interface)

    assert first is second
    assert first.__name__.startswith("_remote_module_")
    assert callable(first.forward)
    assert callable(first.forward_async)


def test_generated_modules_are_registered_in_sys_modules():
    interface = make_interface("_Registered", ", value")

    module = instantiator.instantiate_scriptable_remote_module_template(interface)

    assert sys.modules[module.__name__] is module


def test_an_interface_name_identifies_the_generated_module():
    interface = make_interface("_Named", ", value")

    module = instantiator.instantiate_scriptable_remote_module_template(interface)

    assert "_Named" in module.__name__
    assert "." not in module.__name__
