"""Schema inspection and variant registration for single-dimension rules.

The helpers operate on duck-typed schema descriptions, so the checks use small
stand-ins for operator schemas and overload packets.
"""

from types import SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed.tensor._dtensor_spec import TensorMeta
from tensorplay.distributed.tensor._op_schema import RuntimeSchemaInfo
from tensorplay.distributed.tensor._ops import autogen as module
from tensorplay.distributed.tensor._ops.autogen import (
    _canonical_variant_base_name,
    _clone_schema_info,
    _clone_strategy_info,
    _count_tensor_meta_values,
    _find_foreach_variants,
    _find_functional_variant_overloads,
    _find_inplace_variant_overloads,
    _find_out_variant_overloads,
    _functional_variant_tensor_output_count,
    _get_overload_packet,
    _get_packet_overload,
    _is_explicit_out_arg,
    _is_foreach_like_op_name,
    _is_write_arg,
    _iter_packet_overloads,
    _make_functional_variant_strategy_fn,
    _make_out_variant_strategy_fn,
    _make_same_schema_variant_strategy_fn,
    _normalize_schema_type,
    _operation_name,
    _resolve_foreach_elementwise_overload,
    _schema_args_are_same,
    _schema_args_match,
    _schema_arguments,
    _schema_non_alias_tensor_output_indices,
    _schema_returns,
    _schema_tensor_output_count,
    _schema_type,
    _schema_written_tensor_arg_count,
    _strip_output_args_for_base_call,
    _tensor_schema_count,
    auto_register_op_variants,
)
from tensorplay.distributed.tensor._ops.single_dim_strategy import (
    _SingleDimStrategyInfo,
)

# --- fixtures -------------------------------------------------------------


class Alias:
    def __init__(self, write=False):
        self.is_write = write


class Arg:
    def __init__(self, name="x", type="Tensor", kwarg_only=False, out=False, alias=None):
        self.name = name
        self.type = type
        self.kwarg_only = kwarg_only
        self.is_out = out
        self.alias_info = alias


class Ret:
    def __init__(self, type="Tensor", alias=None):
        self.type = type
        self.alias_info = alias


class Schema:
    def __init__(self, arguments=(), returns=(), mutable=False):
        self.arguments = list(arguments)
        self.returns = list(returns)
        self.is_mutable = mutable


class Op:
    def __init__(
        self,
        name,
        schema=None,
        packets=None,
        overloadpacket=None,
        namespace=None,
        base_operation=None,
    ):
        self.name = name
        if schema is not None:
            self._schema = schema
        if packets is not None:
            self._variant_packets = packets
        if overloadpacket is not None:
            self.overloadpacket = overloadpacket
        if namespace is not None:
            self.namespace = namespace
        if base_operation is not None:
            self.base_operation = base_operation


def meta(shape=(2,)):
    stride = []
    running = 1
    for size in reversed(tuple(shape)):
        stride.append(running)
        running *= int(size)
    return TensorMeta(tuple(shape), tuple(reversed(stride)), tp.float32)


# --- schema access ---------------------------------------------------------


def test_schema_arguments_and_returns_default_to_empty():
    assert tuple(_schema_arguments(SimpleNamespace())) == ()
    assert tuple(_schema_returns(SimpleNamespace())) == ()


def test_schema_arguments_and_returns_read_the_schema():
    op = Op("x", Schema([Arg("a")], [Ret()]))

    assert [arg.name for arg in _schema_arguments(op)] == ["a"]
    assert len(_schema_returns(op)) == 1


def test_schema_type_prefers_declared_types():
    assert _schema_type(Arg(type="Tensor")) == "Tensor"
    assert _schema_type("int") == "int"


def test_tensor_counts_match_declared_types():
    values = [Arg(), Arg(type="int"), Ret()]

    assert _tensor_schema_count(values) == 2
    assert _schema_tensor_output_count(Op("x", Schema([], [Ret(), Ret(type="int")]))) == 1


def test_write_arguments_are_detected_by_alias_information():
    assert _is_write_arg(Arg(alias=Alias(write=True))) is True
    assert _is_write_arg(Arg(alias=Alias(write=False))) is False
    assert _is_write_arg(Arg()) is False


def test_operation_names_accept_callables():
    assert _operation_name(SimpleNamespace(name=lambda: "ns::op")) == "ns::op"
    assert _operation_name(SimpleNamespace(name="ns::op.default")) == "ns::op.default"


def test_operation_names_fall_back_to_attributes_and_text():
    assert _operation_name(SimpleNamespace(__name__="plain")) == "plain"
    assert _operation_name(SimpleNamespace()) == "namespace()"


def test_foreach_like_names_cover_known_prefixes():
    assert _is_foreach_like_op_name("ns::_foreach_add.default") is True
    assert _is_foreach_like_op_name("ns::_amp_foreach_add") is True
    assert _is_foreach_like_op_name("ns::_fused_add") is True
    assert _is_foreach_like_op_name("ns::add.default") is False


def test_schema_types_can_be_normalized():
    assert _normalize_schema_type(SimpleNamespace(type="Tensor!")) == "Tensor"
    assert _normalize_schema_type(SimpleNamespace(type="Tensor?")) == "Tensor"
    assert _normalize_schema_type(SimpleNamespace(type="Tensor")) == "Tensor"


def test_argument_matching_compares_names_types_and_flags():
    base = Arg("a", "Tensor!", kwarg_only=False)
    candidate = Arg("a", "Tensor?", kwarg_only=False)

    assert _schema_args_match([base], [candidate]) is True
    assert _schema_args_match([base], [Arg("b")]) is False
    assert _schema_args_match([base], [Arg("a", kwarg_only=True)]) is False
    assert _schema_args_match([base], [base, base]) is False


def test_argument_matching_is_reused_by_the_equality_alias():
    base = Arg("a")
    candidate = Arg("a")

    assert _schema_args_are_same([base], [candidate]) is True


def test_explicit_output_arguments_are_detected():
    assert _is_explicit_out_arg(Arg(out=True)) is True
    assert _is_explicit_out_arg(Arg()) is False


def test_non_alias_output_indices_skip_aliased_returns():
    op = Op(
        "x",
        Schema([], [Ret(alias=Alias()), Ret(), Ret(type="int"), Ret()]),
    )

    assert _schema_non_alias_tensor_output_indices(op) == [1, 3]


def test_written_tensor_argument_count():
    op = Op(
        "x",
        Schema([Arg("a", alias=Alias(write=True)), Arg("b"), Arg("c", alias=Alias(write=True))]),
    )

    assert _schema_written_tensor_arg_count(op) == 2


def test_functional_output_count_adds_written_arguments():
    op = Op(
        "x",
        Schema([Arg("a", alias=Alias(write=True)), Arg("b")], [Ret()]),
    )

    assert _functional_variant_tensor_output_count(op) == 2


# --- overload packet lookup ------------------------------------------------


def test_overload_packets_come_from_the_variant_table():
    candidate = SimpleNamespace(name="add_.Tensor")

    assert (
        _get_overload_packet(
            SimpleNamespace(_variant_packets={"add_": {"Tensor": candidate}}), "add_"
        )
        is not None
    )


def test_overload_packets_come_from_the_packet_attribute():
    packet = SimpleNamespace(add_="packet")

    assert _get_overload_packet(SimpleNamespace(overloadpacket=packet), "add_") == "packet"


def test_overload_packets_come_from_the_namespace():
    namespace = SimpleNamespace(get_overload_packet=lambda name: f"packet:{name}")

    assert _get_overload_packet(SimpleNamespace(namespace=namespace), "add_") == "packet:add_"


def test_missing_overload_packets_are_absent():
    assert _get_overload_packet(SimpleNamespace(), "add_") is None


def test_packet_overload_lookup():
    candidate = SimpleNamespace(name="candidate")

    assert _get_packet_overload({"add": candidate}, "add") is candidate
    assert _get_packet_overload({"add": candidate}, "mul") is None
    assert _get_packet_overload(SimpleNamespace(add=candidate), "add") is candidate
    assert _get_packet_overload(SimpleNamespace(get_overload=lambda name: name), "x") == "x"


def test_packet_overload_iteration_of_absent_packets():
    assert _iter_packet_overloads(None) == []


def test_packet_overload_iteration_of_mappings():
    candidate = SimpleNamespace(name="candidate")
    packet = {"add": candidate, "missing": None}

    assert _iter_packet_overloads(packet) == [candidate]


def test_packet_overload_iteration_of_overload_lists():
    packet = SimpleNamespace(
        overloads=lambda: ["add", "mul"],
        get_overload=lambda name: SimpleNamespace(name=name),
    )

    assert [value.name for value in _iter_packet_overloads(packet)] == ["add", "mul"]


# --- metadata counting and cloning ----------------------------------------


def test_tensor_metadata_counting_walks_containers():
    assert _count_tensor_meta_values(meta()) == 1
    assert _count_tensor_meta_values([meta(), (meta(), 2)]) == 2
    assert _count_tensor_meta_values(5) == 0


def test_schema_info_cloning_of_absent_information():
    assert _clone_schema_info(None) is None
    created = _clone_schema_info(None, needs_pytree=True)

    assert isinstance(created, RuntimeSchemaInfo)
    assert created.needs_pytree is True


def test_schema_info_cloning_preserves_fields():
    original = RuntimeSchemaInfo(2, ["dim"], False)
    clone = _clone_schema_info(original)

    assert clone is not original
    assert clone.static_argnum == 2
    assert clone.static_kwargkey == ["dim"]
    assert clone.static_kwargkey is not original.static_kwargkey
    assert clone.needs_pytree is False


def test_schema_info_cloning_can_override_pytree_needs():
    original = RuntimeSchemaInfo(2, None, False)

    assert _clone_schema_info(original, needs_pytree=True).needs_pytree is True


def test_strategy_info_cloning_copies_optional_fields():
    function = lambda *args: []  # noqa: E731
    original = _SingleDimStrategyInfo(
        function,
        allow_unbacked_sharding=True,
        allow_uneven_sharding=True,
        full_mesh_strategy_filter="filter",
        different_mesh_args=[1, 2],
    )
    clone = _clone_strategy_info(original, function)

    assert clone.func is function
    assert clone.allow_unbacked_sharding is True
    assert clone.allow_uneven_sharding is True
    assert clone.full_mesh_strategy_filter == "filter"
    assert clone.different_mesh_args == [1, 2]
    assert clone.different_mesh_args is not original.different_mesh_args


def test_strategy_info_cloning_keeps_absent_optional_fields():
    function = lambda *args: []  # noqa: E731
    clone = _clone_strategy_info(_SingleDimStrategyInfo(function), function)

    assert clone.different_mesh_args is None


# --- canonical names -------------------------------------------------------


def test_canonical_names_split_the_namespace():
    assert _canonical_variant_base_name(Op("ns::add.default", Schema())) == ("ns", "add")


def test_canonical_names_without_a_namespace():
    assert _canonical_variant_base_name(Op("add.default", Schema())) == ("", "add")


def test_canonical_names_strip_the_functional_suffix():
    assert _canonical_variant_base_name(Op("ns::add_functional.default", Schema())) == (
        "ns",
        "add",
    )


def test_canonical_names_strip_inplace_suffixes_only_for_mutable_schemas():
    assert _canonical_variant_base_name(Op("ns::add_.default", Schema(mutable=True))) == (
        "ns",
        "add",
    )
    assert _canonical_variant_base_name(Op("ns::add_.default", Schema(mutable=False))) == (
        "ns",
        "add_",
    )


def test_output_arguments_are_stripped_for_base_calls():
    out_op = Op(
        "add.out",
        Schema([Arg("a"), Arg("b"), Arg("out", out=True)], mutable=True),
    )

    assert _strip_output_args_for_base_call(
        out_op, {"out"}, (1, 2, 3), {"out": 9, "keep": 1}
    ) == ((1, 2), {"keep": 1})


def test_output_argument_stripping_stops_when_arguments_run_out():
    out_op = Op("add.out", Schema([Arg("a"), Arg("out", out=True)]))

    assert _strip_output_args_for_base_call(out_op, {"out"}, (1,), {}) == ((1,), {})


# --- inplace variants ------------------------------------------------------


def _inplace_base(candidate=None):
    base = Op("ns::add.default", Schema([Arg("a"), Arg("b")], [Ret()]), packets={})
    if candidate is not None:
        base._variant_packets = {"add_": {"Tensor": candidate}}
    return base


def test_inplace_variants_match_mutable_overloads():
    candidate = Op("ns::add_.Tensor", Schema([Arg("a"), Arg("b")], [Ret()], mutable=True))

    assert _find_inplace_variant_overloads(_inplace_base(candidate)) == [candidate]


def test_inplace_variants_skip_mutable_base_operations():
    base = Op("ns::add.default", Schema([Arg("a")], [Ret()], mutable=True), packets={})

    assert _find_inplace_variant_overloads(base) == []


def test_inplace_variants_skip_foreach_operations():
    base = Op("ns::_foreach_add.default", Schema([Arg("a")], [Ret()]), packets={})

    assert _find_inplace_variant_overloads(base) == []


def test_inplace_variants_skip_operations_with_output_arguments():
    base = Op(
        "ns::add.default", Schema([Arg("a"), Arg("out", out=True)], [Ret()]), packets={}
    )

    assert _find_inplace_variant_overloads(base) == []


def test_inplace_variants_require_a_schema():
    assert _find_inplace_variant_overloads(SimpleNamespace()) == []


def test_inplace_variants_require_matching_schemas():
    candidate = Op("ns::add_.Tensor", Schema([Arg("a")], [Ret()], mutable=True))

    assert _find_inplace_variant_overloads(_inplace_base(candidate)) == []


# --- out variants ----------------------------------------------------------


def _out_base(candidate, args=("a", "b")):
    base = Op(
        "ns::add.default",
        Schema([Arg(name) for name in args], [Ret()]),
        packets={"add": {"out": candidate}},
    )
    return base


def test_out_variants_match_writable_output_arguments():
    candidate = Op(
        "ns::add.out",
        Schema([Arg("a"), Arg("b"), Arg("out", out=True)], [Ret()], mutable=True),
    )

    assert _find_out_variant_overloads(_out_base(candidate)) == [(candidate, ("out",))]


def test_out_variants_accept_keyword_only_outputs():
    candidate = Op(
        "ns::add.out",
        Schema([Arg("a"), Arg("out", out=True, kwarg_only=True)], [Ret()], mutable=True),
    )

    assert _find_out_variant_overloads(_out_base(candidate, args=("a",))) == [
        (candidate, ("out",))
    ]


def test_out_variants_skip_functional_base_names():
    base = Op(
        "ns::add_functional.default",
        Schema([Arg("a")], [Ret()]),
        packets={"add": {"out": None}},
    )

    assert _find_out_variant_overloads(base) == []


def test_out_variants_require_one_output_argument_per_result():
    candidate = Op(
        "ns::add.out",
        Schema([Arg("a"), Arg("b")], [Ret()], mutable=True),
    )

    assert _find_out_variant_overloads(_out_base(candidate)) == []


def test_out_variants_require_a_tensor_result():
    base = Op("ns::add.default", Schema([Arg("a")], []), packets={"add": {}})

    assert _find_out_variant_overloads(base) == []


# --- functional variants ---------------------------------------------------


def _functional_base(candidate=None):
    base = Op(
        "ns::foo.default",
        Schema([Arg("a", alias=Alias(write=True)), Arg("b")], [Ret()]),
        packets={},
    )
    if candidate is not None:
        base._variant_packets = {"foo_functional": {"x": candidate}}
    return base


def test_functional_variants_match_non_mutable_overloads():
    candidate = Op(
        "ns::foo_functional.default",
        Schema([Arg("a", alias=Alias(write=True)), Arg("b")], [Ret(), Ret()]),
    )

    assert _find_functional_variant_overloads(_functional_base(candidate)) == [candidate]


def test_functional_variants_require_written_arguments():
    base = Op("ns::foo.default", Schema([Arg("a")], [Ret()]), packets={})

    assert _find_functional_variant_overloads(base) == []


def test_functional_variants_skip_foreach_operations():
    base = Op(
        "ns::_foreach_foo.default",
        Schema([Arg("a", alias=Alias(write=True))], [Ret()]),
        packets={},
    )

    assert _find_functional_variant_overloads(base) == []


def test_functional_variants_require_the_extra_return_values():
    candidate = Op(
        "ns::foo_functional.default",
        Schema([Arg("a", alias=Alias(write=True)), Arg("b")], [Ret()]),
    )

    assert _find_functional_variant_overloads(_functional_base(candidate)) == []


# --- foreach variants ------------------------------------------------------


def test_foreach_elementwise_operation_resolution():
    assert _resolve_foreach_elementwise_overload(SimpleNamespace(base_operation=1)) == 1
    assert _resolve_foreach_elementwise_overload(SimpleNamespace(_base_operation=2)) == 2
    assert _resolve_foreach_elementwise_overload(SimpleNamespace()) is None


def test_foreach_variants_match_the_base_operation():
    base = Op("ns::foo.default", Schema([Arg("a")], [Ret()]), packets={})
    candidate = Op(
        "ns::_foreach_foo.Tensor",
        Schema([Arg("a")], [Ret()]),
        base_operation=base,
    )
    base._variant_packets = {"_foreach_foo": {"Tensor": candidate}}

    assert _find_foreach_variants(base) == [candidate]


def test_foreach_variants_skip_out_overloads():
    base = Op("ns::foo.default", Schema([Arg("a")], [Ret()]), packets={})
    candidate = Op(
        "ns::_foreach_foo.out",
        Schema([Arg("a")], [Ret()]),
        base_operation=base,
    )
    base._variant_packets = {"_foreach_foo": {"out": candidate}}

    assert _find_foreach_variants(base) == []


def test_foreach_variants_skip_mutable_and_resultless_operations():
    mutable = Op("ns::foo.default", Schema([Arg("a")], [Ret()], mutable=True), packets={})
    resultless = Op("ns::foo.default", Schema([Arg("a")], []), packets={})

    assert _find_foreach_variants(mutable) == []
    assert _find_foreach_variants(resultless) == []


# --- strategy wrappers ----------------------------------------------------


def test_same_schema_wrapper_reuses_the_base_function():
    base = Op("ns::foo.default", Schema([Arg("a")], [Ret()]))
    calls = []

    def base_function(op, args, kwargs):
        calls.append((op, args, kwargs))
        return [["rule"]]

    wrapper = _make_same_schema_variant_strategy_fn(base_function, base)

    assert wrapper("variant", (1,), {"k": 2}) == [["rule"]]
    assert calls == [(base, (1,), {"k": 2})]


def test_out_wrapper_appends_output_placements():
    base = Op("ns::foo.default", Schema([Arg("a"), Arg("b")], [Ret(), Ret()]))
    out_op = Op(
        "ns::foo.out",
        Schema([Arg("a"), Arg("b"), Arg("out"), Arg("out2", out=True)], [Ret(), Ret()]),
    )

    def base_function(op, args, kwargs):
        return [["r0", "r1"]]

    wrapper = _make_out_variant_strategy_fn(base_function, base, out_op, ("out", "out2"))

    assert wrapper("variant", (meta(), meta(), meta(), meta()), {}) == [
        ["r0", "r1", "r0", "r1"]
    ]


def test_out_wrapper_reads_output_placements_from_keywords():
    base = Op("ns::foo.default", Schema([Arg("a"), Arg("b")], [Ret(), Ret()]))
    out_op = Op(
        "ns::foo.out",
        Schema([Arg("a"), Arg("b"), Arg("out"), Arg("out2", out=True)], [Ret(), Ret()]),
    )

    wrapper = _make_out_variant_strategy_fn(
        lambda op, args, kwargs: [["r0", "r1"]], base, out_op, ("out", "out2")
    )

    assert wrapper("variant", (meta(), meta()), {"out": meta(), "out2": meta()}) == [
        ["r0", "r1", "r0", "r1"]
    ]


def test_out_wrapper_ignores_absent_output_values():
    base = Op("ns::foo.default", Schema([Arg("a"), Arg("b")], [Ret(), Ret()]))
    out_op = Op(
        "ns::foo.out",
        Schema([Arg("a"), Arg("b"), Arg("out", out=True)], [Ret(), Ret()]),
    )

    wrapper = _make_out_variant_strategy_fn(
        lambda op, args, kwargs: [["r0", "r1"]], base, out_op, ("out",)
    )

    assert wrapper("variant", (meta(), meta()), {}) == [["r0", "r1"]]


def test_out_wrapper_expands_single_output_arguments_holding_many_tensors():
    base = Op("ns::foo.default", Schema([Arg("a")], [Ret(), Ret()]))
    out_op = Op(
        "ns::foo.out",
        Schema([Arg("a"), Arg("out", out=True)], [Ret(), Ret()]),
    )

    wrapper = _make_out_variant_strategy_fn(
        lambda op, args, kwargs: [["r0", "r1"]], base, out_op, ("out",)
    )

    assert wrapper("variant", (meta(), [meta(), meta()]), {}) == [
        ["r0", "r1", "r0", "r1"]
    ]


def test_functional_wrapper_reorders_written_inputs():
    base = Op(
        "ns::foo.default",
        Schema([Arg("a", alias=Alias(write=True)), Arg("b")], [Ret()], mutable=True),
    )

    def base_function(op, args, kwargs):
        return [["output", "input-a", "input-b"]]

    wrapper = _make_functional_variant_strategy_fn(base_function, base)

    assert wrapper("variant", (meta(), meta()), {}) == [
        ["output", "input-a", "input-a", "input-b"]
    ]


def test_functional_wrapper_reads_keyword_inputs():
    base = Op(
        "ns::foo.default",
        Schema([Arg("a", alias=Alias(write=True)), Arg("b")], [Ret()], mutable=True),
    )

    wrapper = _make_functional_variant_strategy_fn(
        lambda op, args, kwargs: [["output", "input-a", "input-b"]], base
    )

    assert wrapper("variant", (), {"a": meta(), "b": meta()}) == [
        ["output", "input-a", "input-a", "input-b"]
    ]


# --- automatic registration -----------------------------------------------


def _variant_family():
    inplace = Op("ns::foo_.x", Schema([Arg("a")], [Ret()], mutable=True))
    out = Op(
        "ns::foo.out", Schema([Arg("a"), Arg("out", out=True)], [Ret()], mutable=True)
    )
    functional = Op(
        "ns::foo_functional.x",
        Schema([Arg("a", alias=Alias(write=True))], [Ret(), Ret()]),
    )
    foreach = Op(
        "ns::_foreach_foo.x",
        Schema([Arg("a")], [Ret()]),
        base_operation=Op("ns::foo.default"),
    )
    base = Op(
        "ns::foo.default",
        Schema([Arg("a", alias=Alias(write=True))], [Ret()]),
        packets={
            "foo_": {"x": inplace},
            "foo": {"out": out},
            "foo_functional": {"x": functional},
            "_foreach_foo": {"x": foreach},
        },
    )
    return base, [inplace, out, functional, foreach]


def _install_dispatcher(monkeypatch, registry, schema_infos, register):
    propagator = SimpleNamespace(
        op_single_dim_strategy_funcs=registry,
        op_to_schema_info_for_single_dim_strategy=schema_infos,
        register_single_dim_op_strategy=register,
    )

    class FakeDTensor:
        _op_dispatcher = SimpleNamespace(sharding_propagator=propagator)

    monkeypatch.setattr("tensorplay.distributed.tensor._api.DTensor", FakeDTensor)


def test_auto_registration_adds_all_variant_kinds(monkeypatch):
    base, variants = _variant_family()
    information = _SingleDimStrategyInfo(
        lambda *args: [], allow_unbacked_sharding=True, allow_uneven_sharding=True
    )
    registry = {base: information}
    schema_infos = {base: RuntimeSchemaInfo(1, ["dim"], False)}
    registered = []

    def register(operation, info, schema_info):
        registered.append((operation, info, schema_info))
        registry[operation] = info

    _install_dispatcher(monkeypatch, registry, schema_infos, register)
    auto_register_op_variants()

    assert [operation for operation, _, _ in registered] == variants
    assert all(info is not information for _, info, _ in registered[:3])
    assert registered[3][1] is information
    assert all(info.allow_unbacked_sharding for _, info, _ in registered)
    assert [schema.needs_pytree for _, _, schema in registered] == [
        False,
        False,
        False,
        True,
    ]
    assert [schema.static_kwargkey for _, _, schema in registered] == [
        ["dim"],
        ["dim"],
        ["dim"],
        ["dim"],
    ]


def test_auto_registration_is_idempotent(monkeypatch):
    base, _ = _variant_family()
    registry = {base: _SingleDimStrategyInfo(lambda *args: [])}
    registered = []

    def register(operation, info, schema_info):
        registered.append(operation)
        registry[operation] = info

    _install_dispatcher(monkeypatch, registry, {}, register)
    auto_register_op_variants()
    count = len(registered)
    auto_register_op_variants()

    assert len(registered) == count == 4


def test_auto_registration_skips_schema_less_registrations(monkeypatch):
    class NoSchema:
        pass

    base = NoSchema()
    registry = {base: _SingleDimStrategyInfo(lambda *args: [])}
    registered = []

    _install_dispatcher(
        monkeypatch, registry, {}, lambda operation, info, schema: registered.append(operation)
    )
    auto_register_op_variants()

    assert registered == []
