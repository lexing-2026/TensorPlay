"""Layout-aware local function wrappers for distributed tensors."""

import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import pytest

import tensorplay as tp
from tensorplay.distributed._functional_collectives import AsyncCollectiveTensor
from tensorplay.distributed.tensor.experimental import _func_map as func_map
from tensorplay.distributed.tensor.placement_types import Partial, Replicate, Shard


class _FakeDTensor:
    """Minimal stand-in that records layout conversions."""

    created = []
    redistributed = []

    def __init__(self, local, mesh, placements, grad_placements=None):
        self.local = local
        self.device_mesh = mesh
        self.placements = tuple(placements)
        self.grad_placements = grad_placements
        self.requested_grads = None

    def to_local(self, grad_placements=None):
        self.requested_grads = grad_placements
        return self.local

    def redistribute(self, placements=None):
        self.__class__.redistributed.append(tuple(placements))
        return self.__class__(self.local, self.device_mesh, placements)

    @classmethod
    def from_local(cls, value, mesh, placements, run_check=True, grad_placements=None):
        result = cls(value, mesh, placements, grad_placements)
        cls.created.append(result)
        return result


@pytest.fixture
def fake_dtensor(monkeypatch):
    _FakeDTensor.created = []
    _FakeDTensor.redistributed = []
    monkeypatch.setattr(func_map, "DTensor", _FakeDTensor)
    return _FakeDTensor


def _distributed(value, mesh="mesh", placements=(Replicate(),)):
    return _FakeDTensor(value, mesh, placements)


# --- wrapper construction -------------------------------------------------


def test_local_map_supports_decorator_syntax(fake_dtensor):
    wrapped = func_map.local_map(out_placements=[Replicate()], device_mesh="mesh")

    assert callable(wrapped)

    def double(value):
        return value * 2

    assert wrapped(double)(1) == 2


def test_plain_values_are_returned_unchanged(fake_dtensor):
    wrapped = func_map.local_map(lambda value: value + 1, [Replicate()])

    assert wrapped(2) == 3

    doubled = func_map.local_map(lambda value: value * 2, [Replicate()])
    assert doubled(4) == 8


def test_containers_are_flattened_and_rebuilt(fake_dtensor):
    wrapped = func_map.local_map(
        lambda first, second: (first + second, first - second),
        ([Replicate()], [Replicate()]),
    )
    first = _distributed(tp.tensor([1.0, 2.0]))
    second = _distributed(tp.tensor([3.0, 4.0]))

    left, right = wrapped(first, second)

    assert left.local.tolist() == [4.0, 6.0]
    assert right.local.tolist() == [-2.0, -2.0]


# --- input validation -----------------------------------------------------


def test_input_placement_count_must_match(fake_dtensor):
    wrapped = func_map.local_map(
        lambda first, second: first,
        [Replicate()],
        in_placements=([Replicate()],),
    )

    with pytest.raises(AssertionError, match="in_placements length"):
        wrapped(_distributed(tp.zeros(2)), 1)


def test_input_gradient_placement_count_must_match(fake_dtensor):
    wrapped = func_map.local_map(
        lambda first, second: first,
        [Replicate()],
        in_grad_placements=([Replicate()],),
    )

    with pytest.raises(AssertionError, match="in_grad_placements length"):
        wrapped(_distributed(tp.zeros(2)), 1)


def test_distributed_inputs_need_an_explicit_placement(fake_dtensor):
    wrapped = func_map.local_map(
        lambda value: value, [Replicate()], in_placements=(None,)
    )

    with pytest.raises(AssertionError, match="expects an input placement"):
        wrapped(_distributed(tp.zeros(2)))


def test_non_tensor_inputs_need_a_missing_placement(fake_dtensor):
    wrapped = func_map.local_map(
        lambda value, other: value,
        [Replicate()],
        in_placements=([Replicate()], [Replicate()]),
    )

    with pytest.raises(AssertionError, match="requires a None placement"):
        wrapped(_distributed(tp.zeros(2)), 5)


def test_mismatched_input_layouts_are_rejected(fake_dtensor):
    wrapped = func_map.local_map(
        lambda value: value, [Replicate()], in_placements=([Shard(0)],)
    )

    with pytest.raises(ValueError, match="set redistribute_inputs=True"):
        wrapped(_distributed(tp.zeros(4)))


def test_inputs_can_be_redistributed_on_request(fake_dtensor):
    wrapped = func_map.local_map(
        lambda value: value,
        [Replicate()],
        in_placements=([Shard(0)],),
        redistribute_inputs=True,
    )

    result = wrapped(_distributed(tp.zeros(4)))

    assert _FakeDTensor.redistributed == [(Shard(0),)]
    assert result.local.tolist() == [0.0, 0.0, 0.0, 0.0]


def test_gradient_layouts_are_forwarded_to_the_local_view(fake_dtensor):
    value = _distributed(tp.zeros(4), placements=(Shard(0),))
    wrapped = func_map.local_map(
        lambda local: local,
        [Shard(0)],
        in_placements=([Shard(0)],),
        in_grad_placements=([Replicate()],),
    )

    wrapped(value)

    assert value.requested_grads == (Replicate(),)


def test_pending_collectives_are_waited_on(fake_dtensor):
    class _Work:
        def wait(self, timeout=None):
            return True

    pending = AsyncCollectiveTensor(tp.tensor([1.0, 2.0]), _Work())
    assert isinstance(pending, AsyncCollectiveTensor)

    value = _distributed(pending)
    wrapped = func_map.local_map(lambda local: local * 3, [Replicate()])

    result = wrapped(value)

    assert type(pending) is tp.Tensor
    assert result.local.tolist() == [3.0, 6.0]


# --- output handling ------------------------------------------------------


def test_the_input_mesh_is_used_when_none_is_given(fake_dtensor):
    mesh = SimpleNamespace(name="mesh")

    result = func_map.local_map(lambda value: value, [Replicate()])(
        _distributed(tp.zeros(2), mesh=mesh)
    )

    assert result.device_mesh is mesh


def test_outputs_require_one_placement_each(fake_dtensor):
    wrapped = func_map.local_map(lambda value: (value, value), [Replicate()])

    with pytest.raises(AssertionError, match="one output placement"):
        wrapped(_distributed(tp.zeros(2)))


def test_multiple_outputs_keep_their_own_layouts(fake_dtensor):
    wrapped = func_map.local_map(
        lambda value: (value + 1, value - 1),
        ([Replicate()], [Shard(0)]),
    )

    first, second = wrapped(_distributed(tp.zeros(2)))

    assert first.placements == (Replicate(),)
    assert second.placements == (Shard(0),)


def test_non_tensor_outputs_need_a_missing_placement(fake_dtensor):
    wrapped = func_map.local_map(lambda value: 5, [Replicate()])

    with pytest.raises(AssertionError, match="requires a None placement"):
        wrapped(_distributed(tp.zeros(2)))


def test_non_tensor_outputs_pass_through(fake_dtensor):
    wrapped = func_map.local_map(
        lambda value: (value, "label"), ([Replicate()], None)
    )

    held, label = wrapped(_distributed(tp.zeros(2)))

    assert held.placements == (Replicate(),)
    assert label == "label"


def test_distributed_outputs_must_already_be_local(fake_dtensor, monkeypatch):
    class _FakeTensor:
        pass

    class _DistributedOutput(_FakeTensor, _FakeDTensor):
        def __init__(self):
            pass

    monkeypatch.setattr(func_map, "tensorplay", SimpleNamespace(Tensor=_FakeTensor))
    wrapped = func_map.local_map(lambda value: _DistributedOutput(), [Replicate()])

    with pytest.raises(AssertionError, match="must be local"):
        wrapped(_distributed(tp.zeros(2)))


# --- spmd type helpers ----------------------------------------------------


class _SpmdType:
    def __init__(self, name, backward=None):
        self.name = name
        self._backward = backward

    def backward_type(self):
        return self._backward or self

    def __repr__(self):
        return f"spmd.{self.name}"


class _Axis:
    def __init__(self, group):
        self.group = group

    def __eq__(self, other):
        return isinstance(other, _Axis) and other.group == self.group

    def __hash__(self):
        return hash(self.group)

    def __repr__(self):
        return f"axis({self.group})"


class _FakeSpmd:
    def __init__(self):
        self.V = _SpmdType("V")
        self.R = _SpmdType("R")
        self.I = _SpmdType("I")
        self.P = _SpmdType("P")
        self.V._backward = self.V
        self.R._backward = self.R
        self.I._backward = self.R
        self.P._backward = self.I
        self.MeshAxis = SimpleNamespace(of=lambda group: _Axis(group))
        self.asserted = []
        self.events = []
        self.local_types = {}
        self._placement_types = {
            self.V: Shard(0),
            self.R: Replicate(),
            self.I: Replicate(),
            self.P: Partial(),
        }

    def assert_type(self, value, mapping):
        self.asserted.append((value, mapping))

    def spmd_type_to_dtensor_placement(self, local_type):
        return self._placement_types.get(local_type)

    def get_local_type(self, value):
        return getattr(value, "spmd_local_type", None)

    def set_current_mesh(self, mesh):
        return self._entered("mesh", mesh)

    def typecheck(self, **kwargs):
        return self._entered("typecheck", kwargs)

    def _entered(self, name, value):
        owner = self

        class _Context:
            def __enter__(self):
                owner.events.append((name, value))

            def __exit__(self, *args):
                return False

        return _Context()


@pytest.fixture
def fake_spmd(monkeypatch):
    spmd = _FakeSpmd()
    package = ModuleType("spmd_types")
    package.__path__ = []
    checker = ModuleType("spmd_types._checker")
    checker.typecheck = spmd.typecheck
    monkeypatch.setitem(sys.modules, "spmd_types", package)
    monkeypatch.setitem(sys.modules, "spmd_types._checker", checker)
    monkeypatch.setattr(func_map, "spmd", spmd)
    return spmd


def test_spmd_forward_types_mirror_placements(fake_spmd):
    mesh = SimpleNamespace(get_group=lambda index: f"group{index}")

    assert func_map._placements_to_spmd_type([Shard(0)], None, mesh) == {
        _Axis("group0"): fake_spmd.V
    }
    assert func_map._placements_to_spmd_type([Partial()], None, mesh) == {
        _Axis("group0"): fake_spmd.P
    }
    assert func_map._placements_to_spmd_type([Replicate()], None, mesh) == {
        _Axis("group0"): fake_spmd.R
    }


def test_replicated_forward_types_follow_gradient_layouts(fake_spmd):
    mesh = SimpleNamespace(get_group=lambda index: f"group{index}")

    assert func_map._placements_to_spmd_type([Replicate()], [Replicate()], mesh) == {
        _Axis("group0"): fake_spmd.I
    }


def test_unknown_placement_types_are_rejected(fake_spmd):
    mesh = SimpleNamespace(get_group=lambda index: f"group{index}")

    with pytest.raises(ValueError, match="does not support placement type"):
        func_map._placements_to_spmd_type(["shard"], None, mesh)


def test_incompatible_forward_and_gradient_types_are_rejected(fake_spmd):
    mesh = SimpleNamespace(get_group=lambda index: f"group{index}")

    with pytest.raises(ValueError, match="cannot represent"):
        func_map._placements_to_spmd_type([Replicate()], [Shard(0)], mesh)


def test_sharded_local_types_accept_shard_and_partial(fake_spmd):
    assert func_map._dtensor_placement_if_compatible(fake_spmd.V, Shard(0)) == Shard(0)
    assert func_map._dtensor_placement_if_compatible(fake_spmd.V, Partial()) == Partial()
    assert func_map._dtensor_placement_if_compatible(fake_spmd.V, Replicate()) is None


def test_other_local_types_use_the_placement_table(fake_spmd):
    assert func_map._dtensor_placement_if_compatible(
        fake_spmd.R, Replicate()
    ) == Replicate()
    assert func_map._dtensor_placement_if_compatible(fake_spmd.P, Partial()) == Partial()


def test_valid_gradient_layouts_are_described(fake_spmd):
    assert func_map._valid_grad_placements(Shard(0)) == "Shard"
    assert func_map._valid_grad_placements(Replicate()) == "Partial or Replicate"
    assert func_map._valid_grad_placements(Partial()) == "Replicate"

    with pytest.raises(ValueError, match="does not support placement type"):
        func_map._valid_grad_placements("shard")


def test_spmd_helpers_require_the_package(monkeypatch):
    monkeypatch.setattr(func_map, "spmd", None)
    mesh = SimpleNamespace(get_group=lambda index: f"group{index}")

    with pytest.raises(RuntimeError, match="requires the spmd_types package"):
        func_map._placements_to_spmd_type([Shard(0)], None, mesh)
    with pytest.raises(RuntimeError, match="requires the spmd_types package"):
        func_map._dtensor_placement_if_compatible(None, Shard(0))
    with pytest.raises(RuntimeError, match="requires the spmd_types package"):
        func_map._annotate_spmd_types([], None, None, mesh)
    with pytest.raises(RuntimeError, match="requires the spmd_types package"):
        func_map._out_spmd_types_to_grad_placements([], (), mesh)


def test_local_tensors_are_annotated_with_their_layouts(fake_spmd):
    mesh = SimpleNamespace(get_group=lambda index: f"group{index}")
    tensor = tp.zeros(2)

    func_map._annotate_spmd_types(
        [tensor, 5, "text"],
        [[Shard(0)], None, [Replicate()]],
        None,
        mesh,
    )

    assert fake_spmd.asserted == [(tensor, {_Axis("group0"): fake_spmd.V})]


def test_outputs_derive_gradient_layouts_from_their_types(fake_spmd):
    mesh = SimpleNamespace(get_group=lambda index: f"group{index}")

    def output(local_type):
        value = tp.zeros(2)
        value.spmd_local_type = {_Axis("group0"): local_type}
        return value

    assert func_map._out_spmd_types_to_grad_placements(
        [output(fake_spmd.V)], ([Shard(0)],), mesh
    ) == ((Shard(0),),)
    assert func_map._out_spmd_types_to_grad_placements(
        [output(fake_spmd.R)], ([Replicate()],), mesh
    ) == ((Replicate(),),)
    assert func_map._out_spmd_types_to_grad_placements(
        [output(fake_spmd.P)], ([Partial()],), mesh
    ) == ((Replicate(),),)
    assert func_map._out_spmd_types_to_grad_placements(
        [5], (None,), mesh
    ) == (None,)


def test_output_types_must_match_the_requested_layout(fake_spmd):
    mesh = SimpleNamespace(get_group=lambda index: f"group{index}")
    value = tp.zeros(2)
    value.spmd_local_type = {_Axis("group0"): fake_spmd.V}

    with pytest.raises(ValueError, match="placement mismatch"):
        func_map._out_spmd_types_to_grad_placements(
            [value], ([Replicate()],), mesh
        )


def test_outputs_need_type_annotations(fake_spmd):
    mesh = SimpleNamespace(get_group=lambda index: f"group{index}")

    with pytest.raises(ValueError, match="no spmd_types annotation"):
        func_map._out_spmd_types_to_grad_placements(
            [tp.zeros(2)], ([Replicate()],), mesh
        )


def test_outputs_need_annotations_on_every_mesh_dimension(fake_spmd):
    mesh = SimpleNamespace(get_group=lambda index: f"group{index}")
    value = tp.zeros(2)
    value.spmd_local_type = {_Axis("other"): fake_spmd.V}

    with pytest.raises(ValueError, match="no spmd_types annotation on mesh dimension"):
        func_map._out_spmd_types_to_grad_placements(
            [value], ([Replicate()],), mesh
        )


def test_tensor_outputs_cannot_omit_placements(fake_spmd):
    mesh = SimpleNamespace(get_group=lambda index: f"group{index}")

    with pytest.raises(ValueError, match="cannot be None for a Tensor output"):
        func_map._out_spmd_types_to_grad_placements([tp.zeros(2)], (None,), mesh)


def test_non_tensor_outputs_cannot_request_placements(fake_spmd):
    mesh = SimpleNamespace(get_group=lambda index: f"group{index}")

    with pytest.raises(ValueError, match="not a Tensor"):
        func_map._out_spmd_types_to_grad_placements([5], ([Replicate()],), mesh)


# --- spmd aware local_map ------------------------------------------------


def test_spmd_local_map_checks_annotations_inside_a_mesh(fake_dtensor, fake_spmd):
    mesh = SimpleNamespace(get_group=lambda index: f"group{index}")

    def operation(local):
        result = local + 1
        result.spmd_local_type = {_Axis("group0"): fake_spmd.V}
        return result

    wrapped = func_map.local_map(
        operation,
        [Shard(0)],
        in_placements=([Replicate()],),
        in_grad_placements=([Replicate()],),
        spmd_types=True,
    )

    result = wrapped(_distributed(tp.tensor([1.0, 2.0]), mesh=mesh))

    assert [name for name, _ in fake_spmd.events] == ["mesh", "typecheck"]
    assert fake_spmd.events[1][1] == {"strict_mode": "strict"}
    assert result.grad_placements == (Shard(0),)
    assert fake_spmd.asserted[0][1] == {_Axis("group0"): fake_spmd.I}


def test_spmd_local_map_requires_the_spmd_package(fake_dtensor, monkeypatch):
    monkeypatch.setattr(func_map, "spmd", None)
    wrapped = func_map.local_map(lambda value: value, [Replicate()], spmd_types=True)

    with pytest.raises(RuntimeError, match="requires the spmd_types package"):
        wrapped(_distributed(tp.zeros(2)))


def test_spmd_local_map_requires_a_mesh(fake_dtensor, fake_spmd):
    wrapped = func_map.local_map(lambda value: value, [Replicate()], spmd_types=True)

    with pytest.raises(AssertionError, match="device mesh is required"):
        wrapped(_distributed(tp.zeros(2), mesh=None))


def test_spmd_local_map_still_handles_plain_calls(fake_dtensor, monkeypatch):
    monkeypatch.setattr(func_map, "spmd", None)

    assert func_map.local_map(lambda value: value + 1, spmd_types=True)(1) == 2
