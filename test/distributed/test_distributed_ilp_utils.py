"""Module statistics aggregation and the module dependency graph."""

from collections import OrderedDict

import pytest

import tensorplay as tp
from tensorplay.distributed._tools import ilp_utils


class _Stat:
    def __init__(self, fqn, parameter=0, input_mem=0, output_mem=0):
        self.mod_fqn = fqn
        self.parameter_mem = parameter
        self.input_mem = input_mem
        self.output_mem = output_mem


class _Sac:
    def __init__(self, **fields):
        self.sac_runtime = fields.get("runtime", 0.0)
        self.sac_memory = fields.get("memory", 0)
        self.n_segments = fields.get("segments", 0)
        self.slopes = fields.get("slopes", [])
        self.intercepts = fields.get("intercepts", [])
        self.fit_breaks = fields.get("breaks", [])
        self.tradeoff_curve = fields.get("curve", OrderedDict())


class _Tracker:
    def __init__(self, stats):
        self.memory_tracking = stats


class _Runtimes:
    def __init__(self, runtimes):
        self.mod_runtimes = runtimes
        self.mod_fw_pre_order = ["a", "b"]
        self.mod_bw_pre_order = ["b", "a"]
        self.mod_fw_post_order = ["a", "b"]
        self.mod_bw_post_order = ["b", "a"]


class _SacEstimator:
    def __init__(self, stats):
        self.sac_mod_tradeoff_stats = stats


# --- aggregation -----------------------------------------------------------

def test_module_statistics_are_aggregated_per_module():
    model = tp.nn.Sequential(tp.nn.Linear(2, 2), tp.nn.ReLU())
    linear = model[0]
    tracker = _Tracker(
        {linear: _Stat("0", parameter=8, input_mem=16, output_mem=24)}
    )
    runtimes = _Runtimes({"0": {"fw": 1.5, "bw": 2.5}})
    sacrifice = _SacEstimator(
        {"0": _Sac(runtime=3.0, memory=64, segments=2, breaks=[1.0])}
    )

    info = ilp_utils.aggregate_stats(
        model, tracker, runtimes, sacrifice, dev=None
    )

    assert info["mod_order"] == {
        "fw_pre_order": ["a", "b"],
        "bw_pre_order": ["b", "a"],
        "fw_post_order": ["a", "b"],
        "bw_post_order": ["b", "a"],
    }
    assert len(info["mod_stats"]) == 1
    stat = info["mod_stats"][0]
    assert stat["fqn"] == "0"
    assert stat["param_per_module"] == 8
    assert stat["act_fw_per_module"] == 24
    assert stat["input_per_module"] == 16
    assert stat["output_per_module"] == 24
    assert stat["act_grad_per_module"] == 0
    assert stat["fw_runtime_per_module"] == 1.5
    assert stat["bw_runtime_per_module"] == 2.5
    assert stat["is_leaf"] is True
    assert stat["sac_runtime"] == 3.0
    assert stat["sac_memory"] == 64
    assert stat["n_segments"] == 2
    assert stat["breakpoints"] == [1.0]


def test_modules_without_tracking_are_skipped():
    model = tp.nn.Sequential(tp.nn.Linear(2, 2))

    info = ilp_utils.aggregate_stats(
        model, _Tracker({}), _Runtimes({}), _SacEstimator({}), dev=None
    )

    assert info["mod_stats"] == []


def test_missing_runtime_and_tradeoff_fields_use_defaults():
    model = tp.nn.Linear(2, 2)
    tracker = _Tracker({model: _Stat("root", parameter=4)})

    info = ilp_utils.aggregate_stats(
        model, tracker, _Runtimes({}), _SacEstimator({}), dev=None
    )

    stat = info["mod_stats"][0]
    assert stat["fw_runtime_per_module"] == 0.0
    assert stat["bw_runtime_per_module"] == 0.0
    assert stat["sac_runtime"] == 0.0
    assert stat["slopes"] == []
    assert stat["tradeoff_curve"] == OrderedDict()


def test_leaf_detection_sees_child_modules():
    model = tp.nn.Sequential(tp.nn.Linear(2, 2))
    tracker = _Tracker({model: _Stat("root")})

    info = ilp_utils.aggregate_stats(
        model, tracker, _Runtimes({}), _SacEstimator({}), dev=None
    )

    assert info["mod_stats"][0]["is_leaf"] is False


# --- name relations --------------------------------------------------------

def test_the_same_name_is_its_own_submodule():
    assert ilp_utils.is_self_or_submodule("a", "a") is True
    assert ilp_utils.is_submodule("a", "a") is False


def test_dotted_descendants_are_submodules():
    assert ilp_utils.is_self_or_submodule("a.b", "a") is True
    assert ilp_utils.is_submodule("a.b", "a") is True


def test_a_shared_prefix_is_not_a_submodule():
    assert ilp_utils.is_self_or_submodule("ab", "a") is False
    assert ilp_utils.is_submodule("ab", "a") is False


def test_an_ancestor_is_not_a_submodule_of_its_descendant():
    assert ilp_utils.is_self_or_submodule("a", "a.b") is False


# --- graph construction ----------------------------------------------------

def test_a_graph_records_nodes_by_name():
    graph = ilp_utils.Graph(2)
    node = {"fqn": "a", "index": 0}

    graph.add_node(node)

    assert graph.nodes == [node]
    assert graph.name2node["a"] is node
    assert graph.ad_matrix == [[0, 0], [0, 0]]


def test_module_info_is_parsed_into_a_graph():
    info = {
        "mod_order": {
            "fw_pre_order": ["a", "a.b", "a.c"],
            "bw_pre_order": [],
            "fw_post_order": ["a.c", "a.b", "a"],
            "bw_post_order": [],
        },
        "mod_stats": [
            {"fqn": "a.c"},
            {"fqn": "a"},
            {"fqn": "a.b"},
        ],
    }

    graph = ilp_utils.parse_module_info(info)

    assert [node["fqn"] for node in graph.nodes] == ["a", "a.b", "a.c"]
    assert [(node["index"], node["pos_fw_post_order"]) for node in graph.nodes] == [
        (0, 2),
        (1, 1),
        (2, 0),
    ]
    assert graph.fw_post_order == ["a.c", "a.b", "a"]
    assert graph.ad_matrix == [
        [1, 1, 1],
        [0, 1, 0],
        [0, 0, 1],
    ]


def test_an_order_length_mismatch_is_rejected():
    info = {
        "mod_order": {
            "fw_pre_order": ["a"],
            "bw_pre_order": [],
            "fw_post_order": [],
            "bw_post_order": [],
        },
        "mod_stats": [{"fqn": "a"}, {"fqn": "b"}],
    }

    with pytest.raises(AssertionError, match="different lengths"):
        ilp_utils.parse_module_info(info)


def test_a_name_missing_from_the_post_order_falls_back_to_its_index():
    info = {
        "mod_order": {
            "fw_pre_order": ["a", "b"],
            "bw_pre_order": [],
            "fw_post_order": ["a"],
            "bw_post_order": [],
        },
        "mod_stats": [{"fqn": "a"}, {"fqn": "b"}],
    }

    graph = ilp_utils.parse_module_info(info)

    assert graph.nodes[1]["pos_fw_post_order"] == 1


# --- formatting and baseline ----------------------------------------------

def test_bytes_are_formatted_in_the_requested_unit():
    assert ilp_utils.display_bytes(1024) == "0.00 MiB"
    assert ilp_utils.display_bytes(2**20) == "1.00 MiB"
    assert ilp_utils.display_bytes(2**30, "GiB") == "1.00 GiB"
    assert ilp_utils.display_bytes(5, "B") == "5.00 B"


def test_an_unsupported_unit_is_rejected():
    with pytest.raises(ValueError, match="unsupported memory unit"):
        ilp_utils.display_bytes(1, "TiB")


def test_the_baseline_is_the_largest_residency_sum():
    graph = ilp_utils.Graph(2)
    graph.add_node(
        {
            "fqn": "a",
            "act_total": 10,
            "param_per_module": 5,
            "fw_runtime_per_module": 1.5,
        }
    )
    graph.add_node(
        {
            "fqn": "b",
            "act_total": 3,
            "param_per_module": 20,
            "fw_runtime_per_module": 2.0,
        }
    )

    peak, runtime = ilp_utils.get_peak_memory_runtime_baseline(graph)

    assert peak == 23
    assert runtime == 3.5


def test_an_empty_graph_has_no_baseline():
    assert ilp_utils.get_peak_memory_runtime_baseline(
        ilp_utils.Graph(0)
    ) == (0, 0.0)
