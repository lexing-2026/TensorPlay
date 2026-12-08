"""Backend selection, reduction handles, option records and group metadata.

These checks do not launch collectives, so they run in a plain process and
describe the configuration surface that every collective builds on.
"""

import datetime

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.distributed import Backend, BackendConfig, ReduceOp


def _destroy_if_needed():
    if dist.is_initialized():
        dist.destroy_process_group()


@pytest.fixture(autouse=True)
def _isolate_process_group():
    _destroy_if_needed()
    yield
    _destroy_if_needed()


def test_reduce_op_values_are_the_documented_constants():
    assert ReduceOp.SUM == 0
    assert ReduceOp.AVG == 1
    assert ReduceOp.PRODUCT == 2
    assert ReduceOp.MIN == 3
    assert ReduceOp.MAX == 4
    assert ReduceOp.BAND == 5
    assert ReduceOp.BOR == 6
    assert ReduceOp.BXOR == 7


def test_product_has_a_short_alias():
    assert ReduceOp.PROD == ReduceOp.PRODUCT


@pytest.mark.parametrize(
    "name, supported",
    [("SUM", True), ("AVG", True), ("PRODUCT", False), ("MIN", False), ("MAX", False)],
)
def test_supports_complex_only_for_additive_reductions(name, supported):
    assert dist.supports_complex(getattr(ReduceOp, name)) is supported


@pytest.mark.parametrize(
    "name",
    [
        "gloo",
        "nccl",
        "mpi",
    ],
)
def test_is_backend_available_accepts_case_insensitive_names(name):
    assert dist.is_backend_available(name) is True
    assert dist.is_backend_available(name.upper()) is True


def test_is_backend_available_rejects_unknown_names():
    assert dist.is_backend_available("does-not-exist") is False


def test_is_available_reports_the_package_was_built_with_distributed():
    assert dist.is_available() is True


def test_backend_normalizes_names_to_lower_case():
    assert str(Backend("gloo")) == "gloo"
    assert str(Backend("GLOO")) == "gloo"
    assert str(Backend("NcCl")) == "nccl"


def test_backend_accepts_a_registered_plugin_name_verbatim():
    assert str(Backend("custom_transport")) == "custom_transport"


def test_backend_rejects_non_string_arguments():
    with pytest.raises(ValueError):
        Backend(3)


def test_backend_tables_describe_capabilities():
    assert Backend.backend_list == ["undefined", "gloo", "nccl", "mpi"]
    assert Backend.backend_capability == {
        "gloo": ["cpu"],
        "nccl": ["cuda"],
        "mpi": ["cpu"],
    }
    assert Backend.default_device_backend_map == {"cpu": "gloo", "cuda": "nccl"}


def test_get_default_backend_for_device():
    assert dist.get_default_backend_for_device("cpu") == "gloo"

    with pytest.raises(ValueError, match="not registered"):
        dist.get_default_backend_for_device("tpu")


@pytest.mark.parametrize(
    "name",
    ["", "a:b", "a,b"],
)
def test_register_backend_rejects_malformed_names(name):
    with pytest.raises(ValueError):
        Backend.register_backend(name, lambda: None)


def test_register_backend_requires_a_callable_creator():
    with pytest.raises(TypeError):
        Backend.register_backend("brand-new", object())


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("gloo", {"cpu": "gloo"}),
        ("GLOO", {"cpu": "gloo"}),
        ("nccl", {"cuda": "nccl"}),
        ("cpu:gloo", {"cpu": "gloo"}),
        ("cpu:gloo,cuda:nccl", {"cpu": "gloo", "cuda": "nccl"}),
    ],
)
def test_backend_config_parses_specs(spec, expected):
    assert BackendConfig(spec).get_device_backend_map() == expected


def test_backend_config_undefined_uses_the_device_default():
    mapping = BackendConfig("undefined").get_device_backend_map()

    assert mapping in ({"cpu": "gloo"}, {"cuda": "nccl"})


def test_backend_config_repr_lists_the_pairs():
    assert repr(BackendConfig("cpu:gloo,cuda:nccl")) == "cpu:gloo,cuda:nccl"


def test_get_device_backend_map_returns_a_copy():
    config = BackendConfig("gloo")

    mapping = config.get_device_backend_map()
    mapping["cpu"] = "changed"

    assert config.get_device_backend_map() == {"cpu": "gloo"}


@pytest.mark.parametrize(
    "spec, message",
    [
        ("bogus", "Unknown backend"),
        ("cpu:bogus", "Unknown backend"),
        ("cpu:gloo:cuda:nccl", "pairs"),
        ("cpu:", "pairs"),
        ("cpu:gloo,cpu:mpi", "Duplicate device"),
    ],
)
def test_backend_config_rejects_bad_specs(spec, message):
    with pytest.raises(ValueError, match=message):
        BackendConfig(spec)


def test_broadcast_options_defaults():
    options = dist.BroadcastOptions()

    assert options.rootRank == 0
    assert options.rootTensor == 0
    assert options.asyncOp is True


def test_allreduce_options_defaults():
    options = dist.AllreduceOptions()

    assert int(options.reduceOp) == ReduceOp.SUM
    assert options.asyncOp is True
    assert options.sparseIndices is None


def test_reduce_options_carry_a_root_and_a_reduction():
    options = dist.ReduceOptions()

    assert int(options.reduceOp) == ReduceOp.SUM
    assert options.rootRank == 0
    assert options.rootTensor == 0


@pytest.mark.parametrize(
    "name",
    ["AllgatherOptions", "AllToAllOptions"],
)
def test_collectives_without_roots_have_no_root_field(name):
    options = getattr(dist, name)()

    assert not hasattr(options, "rootRank")
    assert options.asyncOp is True


@pytest.mark.parametrize(
    "name",
    ["GatherOptions", "ScatterOptions"],
)
def test_rooted_collectives_start_at_rank_zero(name):
    options = getattr(dist, name)()

    assert options.rootRank == 0
    assert options.asyncOp is True


def test_reduce_scatter_options_default_to_sum():
    options = dist.ReduceScatterOptions()

    assert int(options.reduceOp) == ReduceOp.SUM


def test_barrier_options_have_no_root_but_carry_devices():
    options = dist.BarrierOptions()

    assert options.device_ids == []
    assert options.device is None


def test_default_timeouts():
    assert dist.default_pg_timeout == datetime.timedelta(minutes=30)
    assert dist.default_pg_nccl_timeout is None


def test_shrink_constants_are_distinct():
    assert dist.SHRINK_ABORT != dist.SHRINK_DEFAULT
    assert {dist.SHRINK_ABORT, dist.SHRINK_DEFAULT} == {1, 0}


@pytest.mark.parametrize(
    "call",
    [
        lambda: dist.get_rank(),
        lambda: dist.get_world_size(),
        lambda: dist.get_backend(),
        lambda: dist.get_backend_config(),
        lambda: dist.get_process_group_ranks(dist.group.WORLD),
        lambda: dist.barrier(),
        lambda: dist.all_reduce(tp.ones(1)),
        lambda: dist.set_timeout(datetime.timedelta(seconds=1)),
    ],
)
def test_group_operations_require_initialisation(call):
    with pytest.raises(RuntimeError, match="not been initialized"):
        call()


def test_destroy_without_initialisation_is_a_no_op():
    dist.destroy_process_group()


def test_initialising_twice_is_rejected(tmp_path):
    store = dist.FileStore(str(tmp_path / "store"))
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{tmp_path / 'first'}",
        world_size=1,
        rank=0,
        store=store,
    )
    try:
        with pytest.raises(RuntimeError, match="twice"):
            dist.init_process_group(
                backend="gloo",
                init_method=f"file://{tmp_path / 'second'}",
                world_size=1,
                rank=0,
                store=store,
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "world_size, rank, error",
    [
        (0, 0, ValueError),
        (2, 3, ValueError),
    ],
)
def test_rank_outside_the_declared_world_is_rejected(
    tmp_path, world_size, rank, error
):
    store = dist.FileStore(str(tmp_path / "store"))

    with pytest.raises(error):
        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{tmp_path / 'rendezvous'}",
            world_size=world_size,
            rank=rank,
            store=store,
        )


@pytest.mark.parametrize("world_size, rank", [(-1, 0), (2, -1)])
def test_negative_rank_or_world_size_is_rejected(tmp_path, world_size, rank):
    store = dist.FileStore(str(tmp_path / "store"))

    with pytest.raises(RuntimeError, match="rank and world_size"):
        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{tmp_path / 'rendezvous'}",
            world_size=world_size,
            rank=rank,
            store=store,
        )


def test_unknown_backend_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unknown backend"):
        dist.init_process_group(
            backend="not-a-backend",
            init_method=f"file://{tmp_path / 'rendezvous'}",
            world_size=1,
            rank=0,
        )


def test_group_metadata_after_initialisation(single_rank_group):
    group = single_rank_group

    assert group.get_rank() == 0
    assert group.get_world_size() == 1
    assert group.get_backend() == "gloo"
    assert group.get_backend_config() == "cpu:gloo"
    assert group.get_process_group_ranks(group.group.WORLD) == [0]
    assert group.get_global_rank(group.group.WORLD, 0) == 0
    assert group.get_group_rank(group.group.WORLD, 0) == 0


def test_subgroup_metadata(single_rank_group):
    group = single_rank_group

    subgroup = group.new_group(ranks=[0])

    assert group.get_rank(subgroup) == 0
    assert group.get_world_size(subgroup) == 1
    assert group.get_backend(subgroup) == "gloo"
    assert group.get_process_group_ranks(subgroup) == [0]


def test_new_group_rejects_ranks_outside_the_world(single_rank_group):
    with pytest.raises(ValueError):
        single_rank_group.new_group(ranks=[7])
