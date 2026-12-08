"""Collective counting and sharding visualisation for distributed debugging.

``CommDebugMode`` records the collectives and dispatch operations that run
inside its context, together with the module that triggered them. A one-rank
mesh is enough to observe the counters, the tracing table and the JSON dump.
"""

import json

import pytest

import tensorplay as tp
from tensorplay.distributed import _functional_collectives as funcol
from tensorplay.distributed.device_mesh import init_device_mesh
from tensorplay.distributed.tensor import Replicate, Shard, distribute_tensor
from tensorplay.distributed.tensor.debug import CommDebugMode, visualize_sharding


@pytest.fixture(autouse=True)
def _process_group(single_rank_group):
    return single_rank_group


def tp_mesh():
    return init_device_mesh("cpu", (1,))


class _Reduce(tp.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.mesh = tp_mesh()
        self.linear = tp.nn.Linear(size, size)

    def forward(self, value):
        reduced = funcol.all_reduce(value, "sum", self.mesh)
        return self.linear(reduced)


# --- counters --------------------------------------------------------------


def test_a_new_mode_starts_empty():
    mode = CommDebugMode()

    assert mode.get_total_counts() == 0
    assert mode.get_comm_counts() == {}
    assert mode.get_operation_counts() == {}
    assert repr(mode) == "CommDebugMode(get_total_counts()=0)"


def test_the_context_yields_the_mode():
    mode = CommDebugMode()

    with mode as current:
        assert current is mode


def test_a_collective_is_counted_by_name():
    mode = CommDebugMode()
    value = tp.ones(4)

    with mode:
        funcol.all_reduce(value, "sum", tp_mesh())

    assert mode.get_comm_counts() == {"all_reduce": 1}
    assert mode.get_total_counts() == 1
    assert repr(mode) == "CommDebugMode(get_total_counts()=1)"


def test_repeated_collectives_accumulate():
    mode = CommDebugMode()
    value = tp.ones(4)
    mesh = tp_mesh()

    with mode:
        funcol.all_reduce(value, "sum", mesh)
        funcol.all_reduce(value, "sum", mesh)

    assert mode.get_comm_counts()["all_reduce"] == 2
    assert mode.get_total_counts() == 2


def test_dispatch_operations_are_counted():
    mode = CommDebugMode()

    with mode:
        tp.randn(2, 3)

    assert mode.get_operation_counts()["randn"] == 1


def test_counters_can_be_updated_manually():
    mode = CommDebugMode()

    mode.record_collective("broadcast", count=2)
    mode.record_operation("mm", count=3)

    assert mode.get_comm_counts() == {"broadcast": 2}
    assert mode.get_operation_counts() == {"mm": 3}
    assert mode.get_total_counts() == 2


def test_entering_again_clears_the_previous_counts():
    mode = CommDebugMode()

    with mode:
        funcol.all_reduce(tp.ones(2), "sum", tp_mesh())

    with mode:
        funcol.all_reduce(tp.ones(2), "sum", tp_mesh())

    assert mode.get_total_counts() == 1


# --- module attribution ----------------------------------------------------


def test_collectives_are_attributed_to_their_module():
    module = _Reduce(4)
    mode = CommDebugMode()

    with mode:
        module(tp.randn(2, 4))

    assert mode.comm_module_counts["Global"]["forward"]["all_reduce"] == 1
    assert mode.comm_module_counts["_Reduce"]["forward"]["all_reduce"] >= 1
    assert "_Reduce.linear" in mode.advanced_module_tracker.module_helper_dict


def test_parameter_information_is_collected_per_module():
    module = _Reduce(4)
    mode = CommDebugMode()

    with mode:
        module(tp.randn(2, 4))

    info = mode.get_parameter_info()

    assert sorted(info["_Reduce.linear"]) == ["bias", "weight"]
    assert tp.equal(info["_Reduce.linear"]["weight"], module.linear.weight.data)


def test_sharding_information_is_a_mapping():
    module = _Reduce(4)
    mode = CommDebugMode()

    with mode:
        module(tp.randn(2, 4))

    # Placements are recorded for module parameters that expose them on their
    # ``data`` view; locally replicated modules therefore report no entries.
    assert mode.get_sharding_info() == {}


# --- tracing table ---------------------------------------------------------


def test_the_tracing_table_reports_the_counters():
    mode = CommDebugMode()
    with mode:
        mode.record_collective("all_reduce", count=2)

    table = mode.generate_comm_debug_tracing_table()

    assert table.startswith("Global\n")
    assert "FORWARD PASS" in table
    assert "*all_reduce: 2" in table


def test_the_tracing_table_describes_the_module_tree():
    module = _Reduce(4)
    mode = CommDebugMode()

    with mode:
        module(tp.randn(2, 4))

    table = mode.generate_comm_debug_tracing_table()

    assert "_Reduce" in table
    assert "*module type: _Reduce" in table
    assert "*module type: Linear" in table
    assert "**linear" in table


def test_the_noise_level_hides_module_and_operation_details():
    module = _Reduce(4)
    mode = CommDebugMode()

    with mode:
        module(tp.randn(2, 4))

    quiet = mode.generate_comm_debug_tracing_table(noise_level=0)
    modules_only = mode.generate_comm_debug_tracing_table(noise_level=1)

    assert "FORWARD PASS" in quiet
    assert "*module type" not in quiet
    assert "**linear" not in quiet
    assert "*module type: _Reduce" in modules_only
    assert "**linear" not in modules_only


def test_a_mode_outside_its_context_has_no_entries():
    assert CommDebugMode().generate_comm_debug_tracing_table() == ""


def test_the_tracing_table_can_be_written_to_a_file(tmp_path):
    module = _Reduce(4)
    mode = CommDebugMode()
    with mode:
        module(tp.randn(2, 4))
    expected = mode.generate_comm_debug_tracing_table()

    mode.log_comm_debug_tracing_table_to_file(tmp_path / "trace.txt")

    assert (tmp_path / "trace.txt").read_text() == expected


# --- JSON dump -------------------------------------------------------------


def test_the_json_dump_describes_the_module_tree(tmp_path):
    module = _Reduce(4)
    mode = CommDebugMode()
    with mode:
        module(tp.randn(2, 4))

    data = mode.generate_json_dump(tmp_path / "dump.json")

    assert data["fqn"] == "Global"
    assert [child["fqn"] for child in data["children"]] == ["_Reduce"]
    assert data["children"][0]["children"][0]["fqn"] == "_Reduce.linear"
    assert [list(item) for item in data["collectives_forward"]] == [
        ["all_reduce", 1]
    ]


def test_the_json_dump_is_written_to_disk(tmp_path):
    mode = CommDebugMode()
    mode.record_collective("broadcast")

    data = mode.generate_json_dump(tmp_path / "dump.json")

    stored = json.loads((tmp_path / "dump.json").read_text())
    assert stored == json.loads(json.dumps(data, default=str))


def test_a_quiet_json_dump_omits_module_and_operation_details(tmp_path):
    module = _Reduce(4)
    mode = CommDebugMode()
    with mode:
        module(tp.randn(2, 4))

    data = mode.generate_json_dump(tmp_path / "dump.json", noise_level=0)
    child = data["children"][0]

    assert child["module_type"] == ""
    assert child["parameters"] == []
    assert child["operations_forward"] == []
    names = [name for name, _ in child["collectives_forward"]]
    assert names == ["all_reduce"]


def test_the_json_dump_reports_operations_with_their_shapes(tmp_path):
    module = _Reduce(4)
    mode = CommDebugMode()
    with mode:
        module(tp.randn(2, 4))

    data = mode.generate_json_dump(tmp_path / "dump.json")
    linear = data["children"][0]["children"][0]

    assert [operation["name"] for operation in linear["operations_forward"]] == [
        "linear"
    ]


# --- sharding visualisation ------------------------------------------------


def test_visualize_sharding_prints_a_row_per_shard(capsys):
    value = distribute_tensor(tp.ones(4, 4), tp_mesh(), [Shard(0)])

    visualize_sharding(value, header="shard-0")

    output = capsys.readouterr().out
    assert output.startswith("shard-0\n")
    assert "Row 0-3" in output
    assert "Col 0-3" in output
    assert "cpu:0" in output


def test_visualize_sharding_accepts_one_dimensional_values(capsys):
    value = distribute_tensor(tp.ones(6), tp_mesh(), [Shard(0)])

    visualize_sharding(value)

    output = capsys.readouterr().out
    assert "Row 0-5" in output
    assert "Col 0-0" in output


def test_visualize_sharding_prints_a_replicated_value(capsys):
    value = distribute_tensor(tp.ones(4, 4), tp_mesh(), [Replicate()])

    visualize_sharding(value)

    assert "cpu:0" in capsys.readouterr().out


def test_visualize_sharding_skips_empty_values(capsys):
    value = distribute_tensor(tp.zeros(0), tp_mesh(), [Shard(0)])

    visualize_sharding(value, header="empty")

    assert capsys.readouterr().out == ""


def test_visualize_sharding_rejects_higher_dimensions():
    value = distribute_tensor(tp.ones(2, 2, 2), tp_mesh(), [Replicate()])

    with pytest.raises(RuntimeError, match="only 1D or 2D"):
        visualize_sharding(value)
