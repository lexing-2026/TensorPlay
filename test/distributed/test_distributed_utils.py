"""Argument packing, container traversal and module state synchronisation.

The helpers move nested values between call forms and devices, so the tests
check structure preservation and the one-rank synchronisation no-ops.
"""

import dataclasses
from collections import OrderedDict, namedtuple

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.distributed import utils


@pytest.fixture(autouse=True)
def _process_group(single_rank_group):
    return single_rank_group


@dataclasses.dataclass
class _Point:
    x: object
    y: object


_Pair = namedtuple("_Pair", "left right")


# --- argument packing ------------------------------------------------------


def test_packed_arguments_round_trip():
    flat, keys = utils._pack_kwargs(1, 2, a=3, b=4)

    assert flat == (1, 2, 3, 4)
    assert keys == ("a", "b")
    assert utils._unpack_kwargs(flat, keys) == ((1, 2), {"a": 3, "b": 4})


def test_keyword_order_is_preserved():
    flat, keys = utils._pack_kwargs(z=1, a=2)

    assert flat == (1, 2)
    assert keys == ("z", "a")
    assert utils._unpack_kwargs(flat, keys)[1] == {"z": 1, "a": 2}


def test_positional_only_arguments_need_no_keys():
    assert utils._unpack_kwargs((1, 2), ()) == ((1, 2), {})


def test_unpacking_rejects_more_keys_than_values():
    with pytest.raises(AssertionError, match="too many keys"):
        utils._unpack_kwargs((1,), ("a", "b"))


# --- input casting ---------------------------------------------------------


def test_casting_without_a_dtype_keeps_the_arguments():
    tensor = tp.tensor([1.0, 2.0])

    args, kwargs = utils._cast_forward_inputs(None, tensor)

    assert args == (tensor,)
    assert kwargs == {}


def test_floating_tensors_are_cast_and_other_dtypes_are_kept():
    floating = tp.tensor([1.0, 2.0], dtype=tp.float32)
    integer = tp.tensor([1, 2], dtype=tp.int64)

    args, kwargs = utils._cast_forward_inputs(tp.float64, floating, integer)

    assert args[0].dtype == tp.float64
    assert args[1] is integer
    assert kwargs == {}


def test_casting_walks_nested_containers():
    tensor = tp.tensor([1.0, 2.0], dtype=tp.float32)

    args, kwargs = utils._cast_forward_inputs(
        tp.float64, tensor, nested=[tensor], mapping={"value": tensor}
    )

    assert args[0].dtype == tp.float64
    assert kwargs["nested"][0].dtype == tp.float64
    assert kwargs["mapping"]["value"].dtype == tp.float64


def test_casting_keeps_the_gradient_flag():
    tensor = tp.tensor([1.0], dtype=tp.float32, requires_grad=True)

    args, _ = utils._cast_forward_inputs(tp.float64, tensor)

    assert args[0].requires_grad is True


# --- recursive moves -------------------------------------------------------


def test_a_tensor_on_the_target_device_keeps_its_identity():
    tensor = tp.tensor([1.0, 2.0])

    moved = utils._recursive_to([tensor], "cpu", False)

    assert moved[0][0] is tensor


def test_recursive_moves_walk_dicts_and_tuples():
    tensor = tp.tensor([1.0, 2.0])

    moved = utils._recursive_to({"value": tensor, "count": 1}, "cpu", False)

    assert moved[0]["value"] is tensor
    assert moved[0]["count"] == 1


def test_empty_and_plain_values_are_wrapped_once():
    assert utils._recursive_to([], "cpu", False) == [[]]
    assert utils._recursive_to({}, "cpu", False) == [{}]
    assert utils._recursive_to(3, "cpu", False) == [3]


# --- assertions ------------------------------------------------------------


def test_a_truthy_assertion_is_silent(capsys):
    utils._p_assert(True, "should not appear")

    assert capsys.readouterr().out == ""


def test_a_false_assertion_prints_and_raises(capsys):
    with pytest.raises(AssertionError, match="failed"):
        utils._p_assert(False, "failed")

    assert "failed" in capsys.readouterr().out


def test_a_false_assertion_can_only_print(capsys):
    utils._p_assert(False, "reported", raise_assertion_error=False)

    assert "reported" in capsys.readouterr().out


# --- tensor traversal ------------------------------------------------------


def test_tensors_are_mapped_inside_every_container_type():
    tensor = tp.tensor([1.0, 2.0])

    mapped = utils._apply_to_tensors(
        lambda value: value + 1,
        {
            "list": [tensor],
            "tuple": (tensor,),
            "set": {tensor},
            "ordered": OrderedDict(value=tensor),
            "dataclass": _Point(tensor, tensor),
            "namedtuple": _Pair(tensor, tensor),
            "plain": 3,
        },
    )

    assert mapped["list"][0].tolist() == [2.0, 3.0]
    assert mapped["tuple"][0].tolist() == [2.0, 3.0]
    assert isinstance(mapped["set"], set)
    assert list(mapped["set"])[0].tolist() == [2.0, 3.0]
    assert isinstance(mapped["ordered"], OrderedDict)
    assert mapped["ordered"]["value"].tolist() == [2.0, 3.0]
    assert isinstance(mapped["dataclass"], _Point)
    assert mapped["dataclass"].x.tolist() == [2.0, 3.0]
    assert isinstance(mapped["namedtuple"], _Pair)
    assert mapped["namedtuple"].left.tolist() == [2.0, 3.0]
    assert mapped["plain"] == 3


def test_a_bare_tensor_is_mapped_directly():
    assert utils._apply_to_tensors(lambda value: value * 2, tp.tensor([1.0])).tolist() == [
        2.0
    ]


# --- keyword moves ---------------------------------------------------------


def test_inputs_and_keywords_are_moved_per_device():
    tensor = tp.tensor([1.0, 2.0])

    moved_args, moved_kwargs = utils._to_kwargs(
        (tensor,), {"value": tensor}, "cpu", False
    )

    assert len(moved_args) == 1
    assert len(moved_kwargs) == 1
    assert moved_args[0][0] is tensor
    assert moved_kwargs[0]["value"] is tensor


def test_empty_inputs_produce_empty_moves():
    assert utils._to_kwargs((), None, "cpu", False) == ((), ())


# --- state dict keys -------------------------------------------------------


def test_key_prefixes_are_replaced_in_place():
    state = {"layer.weight": 1, "other": 2, "layer.": 3}

    utils._replace_by_prefix(state, "layer.", "module.layer.")

    assert state == {
        "module.layer.weight": 1,
        "other": 2,
        "module.layer.": 3,
    }


def test_identical_prefixes_are_rejected():
    with pytest.raises(ValueError, match="must be distinct"):
        utils._replace_by_prefix({}, "layer.", "layer.")


# --- module selection ------------------------------------------------------


def test_only_modules_without_a_listed_parent_are_root():
    linear = tp.nn.Linear(2, 2)
    sequential = tp.nn.Sequential(linear, tp.nn.ReLU())

    assert utils._get_root_modules([sequential, linear]) == [sequential]
    assert utils._get_root_modules([linear]) == [linear]


def test_siblings_are_both_root():
    first = tp.nn.Linear(2, 2)
    second = tp.nn.Linear(2, 2)

    assert utils._get_root_modules([first, second]) == [first, second]


# --- synchronisation -------------------------------------------------------


def test_parameter_shapes_are_verified_on_one_rank():
    module = tp.nn.Linear(2, 2)

    assert utils._verify_param_shape_across_processes(
        dist.group.WORLD, [module.weight]
    ) is True


def test_module_states_are_broadcast_without_changing_values():
    module = tp.nn.Linear(2, 2)
    before = module.weight.tolist()

    utils._sync_module_states(module, dist.group.WORLD, 1024, 0, ())

    assert module.weight.tolist() == before


def test_ignored_names_and_disabled_buffers_are_skipped():
    module = tp.nn.Linear(2, 2)
    before = module.weight.tolist()

    utils._sync_module_states(
        module,
        dist.group.WORLD,
        1024,
        0,
        {"weight"},
        broadcast_buffers=False,
    )

    assert module.weight.tolist() == before


def test_an_empty_state_list_is_a_no_op():
    utils._sync_params_and_buffers(dist.group.WORLD, [], 1024, 0)
