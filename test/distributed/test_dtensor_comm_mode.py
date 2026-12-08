"""Collective and operator accounting for distributed modules."""

import json

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.distributed import _functional_collectives as funcol
from tensorplay.distributed.device_mesh import init_device_mesh
from tensorplay.distributed.tensor import distribute_tensor
from tensorplay.distributed.tensor.debug import _comm_mode
from tensorplay.distributed.tensor.placement_types import Replicate, Shard


@pytest.fixture(autouse=True)
def _mesh(single_rank_group):
    return init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))


def mesh():
    return init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))


def model():
    return tp.nn.Sequential(tp.nn.Linear(3, 2), tp.nn.ReLU())


# --- generic helpers -------------------------------------------------------


def test_walking_flattens_nested_containers():
    assert list(_comm_mode._walk({"a": [1, (2,)], "b": 3})) == [1, 2, 3]


def test_a_callable_reports_its_name():
    assert _comm_mode._operation_name(tp.add) == "add"


def test_a_qualified_string_keeps_only_the_last_component():
    assert _comm_mode._operation_name("namespace.add") == "add"


# --- counters --------------------------------------------------------------


def test_a_new_mode_starts_empty():
    mode = _comm_mode.CommDebugMode()

    assert mode.get_total_counts() == 0
    assert mode.get_comm_counts() == {}
    assert mode.get_operation_counts() == {}
    assert mode._module_name == "Global"
    assert mode._active is False


def test_recording_a_collective_updates_counts():
    mode = _comm_mode.CommDebugMode()

    mode.record_collective("all_reduce", 2)

    assert mode.get_comm_counts() == {"all_reduce": 2}
    assert mode.get_total_counts() == 2


def test_recording_an_operation_counts_by_name():
    mode = _comm_mode.CommDebugMode()

    mode.record_operation("add", 3)

    assert mode.get_operation_counts() == {"add": 3}


def test_a_collective_is_also_attributed_to_parent_modules():
    mode = _comm_mode.CommDebugMode()
    mode.advanced_module_tracker.module_parents_dict["child"] = {"parent"}

    mode._record_collective_impl("all_reduce", module_name="child")

    assert mode.comm_module_counts["child"]["forward"]["all_reduce"] == 1
    assert mode.comm_module_counts["parent"]["forward"]["all_reduce"] == 1


def test_a_backward_phase_is_recorded_separately():
    mode = _comm_mode.CommDebugMode()
    mode.advanced_module_tracker._is_bw = True

    mode._record_collective_impl("all_reduce", module_name="Global")

    assert mode.comm_module_counts["Global"]["backward"]["all_reduce"] == 1


# --- operation records -----------------------------------------------------


def test_a_plain_operation_has_no_distributed_metadata():
    mode = _comm_mode.CommDebugMode()
    value = tp.ones(2)

    record = mode._record_operation_impl(tp.add, (value, value), {})

    assert record["name"] is tp.add
    assert record["input_shape"] == []
    assert record["input_sharding"] == []
    assert record["device_mesh"] == ""
    assert record["is_bw"] is False
    assert record["is_activation_checkpointing"] is False
    assert mode.get_operation_counts() == {"add": 1}


def test_a_distributed_operation_keeps_its_layout():
    mode = _comm_mode.CommDebugMode()
    sharded = distribute_tensor(tp.ones(4, 4), mesh(), [Shard(0)])

    record = mode._record_operation_impl(tp.clone, (sharded,), {})

    assert record["input_shape"] == [(4, 4)]
    assert record["input_sharding"] == [(Shard(0),)]
    assert record["device_mesh"] != ""
    assert record["name"] is tp.clone


def test_tensor_arguments_are_found_through_containers():
    mode = _comm_mode.CommDebugMode()
    value = tp.ones(2)

    assert mode._tensor_inputs((value, {"key": value}), {}) == [value, value]


def test_operations_are_split_by_phase():
    mode = _comm_mode.CommDebugMode()
    records = {
        "operations_list": [
            {"is_bw": False, "is_activation_checkpointing": False},
            {"is_bw": True, "is_activation_checkpointing": False},
            {"is_bw": True, "is_activation_checkpointing": True},
        ]
    }

    forward, backward, checkpointing = mode._get_operations_list(records)

    assert forward == [{"is_bw": False, "is_activation_checkpointing": False}]
    assert backward == [{"is_bw": True, "is_activation_checkpointing": False}]
    assert checkpointing == [{"is_bw": True, "is_activation_checkpointing": True}]


def test_noise_levels_switch_groups_on_and_off():
    mode = _comm_mode.CommDebugMode()

    assert mode._set_noise_parameters(0) == (False, False, False, False)
    assert mode._set_noise_parameters(1) == (True, True, False, False)
    assert mode._set_noise_parameters(2) == (True, True, True, False)
    assert mode._set_noise_parameters(3) == (True, True, True, True)


# --- context manager -------------------------------------------------------


def test_entering_clears_the_counts_and_leaves_cleanly():
    mode = _comm_mode.CommDebugMode()
    mode.record_collective("all_reduce")

    with mode as entered:
        assert entered is mode
        assert mode._active is True
        assert mode.get_total_counts() == 0
        assert mode._patched_collectives

    assert mode._active is False
    assert mode._patched_collectives == {}


def test_collectives_are_counted_inside_the_context():
    mode = _comm_mode.CommDebugMode()

    with mode:
        result = funcol.all_reduce(
            tp.ones(2), reduce_op="sum", group=dist.group.WORLD
        )

    assert result.tolist() == [1.0, 1.0]
    assert mode.get_comm_counts() == {"all_reduce": 1}


def test_collective_originals_are_restored_afterwards():
    mode = _comm_mode.CommDebugMode()
    original = funcol.all_reduce

    with mode:
        assert funcol.all_reduce is not original

    assert funcol.all_reduce is original


def test_the_mode_executes_plain_operations_directly():
    mode = _comm_mode.CommDebugMode()

    result = mode.__tensorplay_function__(
        tp.add, (), (tp.ones(2), tp.ones(2)), {}
    )

    assert result.tolist() == [2.0, 2.0]
    assert mode.get_operation_counts() == {"add": 1}


def test_distributed_arguments_are_left_to_the_dispatcher():
    mode = _comm_mode.CommDebugMode()
    sharded = distribute_tensor(tp.ones(2), mesh(), [Replicate()])

    result = mode.__tensorplay_function__(tp.clone, (), (sharded,), {})

    assert result is NotImplemented


def test_the_repr_reports_the_total():
    mode = _comm_mode.CommDebugMode()
    mode.record_collective("all_reduce")

    assert repr(mode) == "CommDebugMode(get_total_counts()=1)"


# --- module tracking -------------------------------------------------------


def test_a_forward_collects_modules_parameters_and_parents():
    mode = _comm_mode.CommDebugMode()

    with mode:
        model()(tp.randn(2, 3))

    helpers = mode.advanced_module_tracker.module_helper_dict
    assert helpers["Sequential"]["module_type"] == "Sequential"
    assert helpers["Sequential.0"]["module_type"] == "Linear"
    assert helpers["Sequential.1"]["depth"] == 1
    assert list(mode.get_parameter_info()) == [
        "Sequential",
        "Sequential.0",
        "Sequential.1",
    ]
    assert mode.advanced_module_tracker.parent_dict["Global"] == ["Sequential"]
    assert mode.get_sharding_info() == {}


def test_the_tracing_table_lists_module_details():
    mode = _comm_mode.CommDebugMode()

    with mode:
        model()(tp.randn(2, 3))

    table = mode.generate_comm_debug_tracing_table(noise_level=3)

    assert "Sequential" in table
    assert "*module type: Linear" in table
    assert "FORWARD PASS" in table
    assert "**linear" in table


def test_a_noisy_free_table_only_lists_module_names():
    mode = _comm_mode.CommDebugMode()

    with mode:
        model()(tp.randn(2, 3))

    table = mode.generate_comm_debug_tracing_table(noise_level=0)

    assert "Sequential.0" in table
    assert "FORWARD PASS" not in table


def test_the_tracing_table_can_be_written_to_a_file(tmp_path):
    mode = _comm_mode.CommDebugMode()

    with mode:
        model()(tp.randn(2, 3))

    target = tmp_path / "trace.txt"
    mode.log_comm_debug_tracing_table_to_file(str(target))

    assert target.read_text(encoding="utf-8") == (
        mode.generate_comm_debug_tracing_table()
    )


def test_a_json_dump_records_the_module_tree(tmp_path):
    mode = _comm_mode.CommDebugMode()

    with mode:
        model()(tp.randn(2, 3))

    target = tmp_path / "log.json"
    data = mode.generate_json_dump(str(target), noise_level=3)
    written = json.loads(target.read_text(encoding="utf-8"))

    assert data["fqn"] == "Global"
    assert [child["fqn"] for child in data["children"]] == ["Sequential"]
    assert written["children"][0]["children"][0]["fqn"] == "Sequential.0"
    assert written["children"][0]["module_type"] == "Sequential"


def test_a_quiet_json_dump_omits_module_and_operation_details(tmp_path):
    mode = _comm_mode.CommDebugMode()

    with mode:
        model()(tp.randn(2, 3))

    data = mode.generate_json_dump(str(tmp_path / "quiet.json"), noise_level=0)

    assert data["module_type"] == ""
    assert data["parameters"] == []
    assert data["operations_forward"] == []


def test_parameter_and_sharding_printouts_are_supported(capsys):
    tracker = _comm_mode._CommModeModuleTracker()
    tracker.module_parameters_dict["Module"] = {"weight": 1}

    tracker.print_paramater_info()
    tracker.print_sharding_info()

    output = capsys.readouterr().out
    assert "Module" in output
