"""RPC device options, backend registry and async markers."""

import pytest

from tensorplay.distributed.rpc import backend_registry, constants, functions
from tensorplay.distributed.rpc import options


# --- device parsing --------------------------------------------------------


def test_an_integer_names_a_cuda_device():
    assert options._parse_device(2) == options._Device("cuda", 2)


def test_a_plain_name_has_no_index():
    assert options._parse_device("cuda") == options._Device("cuda")
    assert options._parse_device("cpu") == options._Device("cpu")


def test_an_indexed_name_is_split():
    assert options._parse_device("cuda:3") == options._Device("cuda", 3)


def test_an_existing_device_is_returned_unchanged():
    device = options._Device("cuda", 1)

    assert options._parse_device(device) is device


@pytest.mark.parametrize("value", ["cuda:x", ":3", "cuda:"])
def test_a_malformed_indexed_name_is_rejected(value):
    with pytest.raises(ValueError, match="invalid device specification"):
        options._parse_device(value)


def test_a_device_renders_with_and_without_an_index():
    assert str(options._Device("cuda", 1)) == "cuda:1"
    assert str(options._Device("cpu")) == "cpu"
    assert repr(options._Device("cuda", 1)) == "device(type='cuda', index=1)"


def test_devices_compare_by_name_then_index():
    assert options._Device("cuda", 0) < options._Device("cuda", 1)


def test_device_maps_only_accept_cuda():
    with pytest.raises(ValueError, match="expects CUDA devices"):
        options._to_device("cpu")

    assert options._to_device(0) == options._Device("cuda", 0)


# --- device maps -----------------------------------------------------------


def test_a_device_map_is_normalized():
    mapping = options._to_device_map({0: "cuda:1", "cuda:2": "cuda:3"})

    assert mapping == {
        options._Device("cuda", 0): options._Device("cuda", 1),
        options._Device("cuda", 2): options._Device("cuda", 3),
    }


def test_two_sources_cannot_target_one_device():
    with pytest.raises(ValueError, match="one-to-one mapping"):
        options._to_device_map({0: 1, 2: 1})


def test_a_device_list_is_normalized():
    assert options._to_device_list([0, "cuda:1"]) == [
        options._Device("cuda", 0),
        options._Device("cuda", 1),
    ]


# --- backend options -------------------------------------------------------


def test_default_options_come_from_the_constants():
    opts = options.TensorPipeRpcBackendOptions()

    assert opts.num_worker_threads == constants.DEFAULT_NUM_WORKER_THREADS
    assert opts.rpc_timeout == constants.DEFAULT_RPC_TIMEOUT_SEC
    assert opts.init_method == constants.DEFAULT_INIT_METHOD
    assert opts.device_maps == {}
    assert opts.devices == []
    assert opts._transports is None
    assert opts._channels is None


def test_the_worker_thread_count_must_be_positive():
    with pytest.raises(ValueError, match="num_worker_threads must be positive"):
        options.TensorPipeRpcBackendOptions(num_worker_threads=0)


def test_the_timeout_must_be_non_negative():
    with pytest.raises(ValueError, match="rpc_timeout must be non-negative"):
        options.TensorPipeRpcBackendOptions(rpc_timeout=-1)


def test_options_accept_device_maps_and_lists():
    opts = options.TensorPipeRpcBackendOptions(
        device_maps={"worker": {0: 1}},
        devices=[0, 1],
        _transports=["t"],
        _channels=["c"],
    )

    assert opts.device_maps == {
        "worker": {options._Device("cuda", 0): options._Device("cuda", 1)}
    }
    assert opts.devices == [options._Device("cuda", 0), options._Device("cuda", 1)]
    assert opts._transports == ["t"]
    assert opts._channels == ["c"]


def test_a_device_map_can_be_extended():
    opts = options.TensorPipeRpcBackendOptions(device_maps={"worker": {0: 1}})

    opts.set_device_map("worker", {2: 3})

    assert opts.device_maps["worker"] == {
        options._Device("cuda", 0): options._Device("cuda", 1),
        options._Device("cuda", 2): options._Device("cuda", 3),
    }


def test_reusing_a_source_with_a_new_target_is_rejected():
    opts = options.TensorPipeRpcBackendOptions(device_maps={"worker": {0: 1}})

    with pytest.raises(ValueError, match="already has a different target"):
        opts.set_device_map("worker", {0: 2})


def test_reusing_a_target_is_rejected():
    opts = options.TensorPipeRpcBackendOptions(device_maps={"worker": {0: 1}})

    with pytest.raises(ValueError, match="is already mapped"):
        opts.set_device_map("worker", {2: 1})


def test_repeating_the_same_mapping_is_allowed():
    opts = options.TensorPipeRpcBackendOptions(device_maps={"worker": {0: 1}})

    opts.set_device_map("worker", {0: 1})

    assert opts.device_maps["worker"] == {
        options._Device("cuda", 0): options._Device("cuda", 1)
    }


def test_the_device_list_can_be_replaced():
    opts = options.TensorPipeRpcBackendOptions()

    opts.set_devices([2, 0])

    assert opts.devices == [
        options._Device("cuda", 2),
        options._Device("cuda", 0),
    ]


# --- constants -------------------------------------------------------------


def test_the_documented_defaults_are_stable():
    assert constants.DEFAULT_RPC_TIMEOUT_SEC == 60.0
    assert constants.DEFAULT_INIT_METHOD == "env://"
    assert constants.DEFAULT_NUM_WORKER_THREADS == 16
    assert constants.UNSET_RPC_TIMEOUT == -1.0
    assert constants.DEFAULT_SHUTDOWN_TIMEOUT == 0.0


# --- async marker ----------------------------------------------------------


def test_an_async_function_keeps_its_wrapped_target():
    def work(value):
        return value + 1

    wrapped = functions.async_execution(work)

    assert wrapped(1) == 2
    assert wrapped._wrapped_async_rpc_function is work
    assert wrapped.__name__ == "work"


# --- backend registry ------------------------------------------------------


def test_a_registered_backend_name_is_recognized():
    assert backend_registry.backend_registered("TENSORPIPE") is True
    assert backend_registry.backend_registered("missing") is False


def test_a_backend_name_is_case_sensitive():
    assert backend_registry.backend_registered("tensorpipe") is False


def test_a_backend_enum_renders_with_its_module_prefix():
    assert repr(backend_registry.BackendType.TENSORPIPE) == "BackendType.TENSORPIPE"


def test_a_backend_is_coerced_from_its_name():
    assert backend_registry._coerce_backend("TENSORPIPE") is backend_registry.BackendType.TENSORPIPE


def test_a_backend_enum_passes_through():
    backend = backend_registry.BackendType.TENSORPIPE

    assert backend_registry._coerce_backend(backend) is backend


def test_an_unknown_backend_name_is_rejected():
    with pytest.raises(ValueError, match="unknown RPC backend"):
        backend_registry._coerce_backend("missing")


def test_an_unsupported_backend_type_is_rejected():
    with pytest.raises(TypeError, match="must be a BackendType or string"):
        backend_registry._coerce_backend(3)


def test_a_backend_name_can_only_be_registered_once():
    with pytest.raises(RuntimeError, match="already registered"):
        backend_registry.register_backend("TENSORPIPE", None, None)


def test_a_new_backend_can_be_registered(monkeypatch):
    monkeypatch.setattr(
        backend_registry, "BackendType", backend_registry.BackendType
    )
    seen = []

    def construct(timeout, init_method, **kwargs):
        seen.append(("construct", timeout, init_method))
        return "options"

    def init(*args, **kwargs):
        seen.append(("init", args, kwargs))
        return "agent"

    member = backend_registry.register_backend("CUSTOM", construct, init)

    assert member.name == "CUSTOM"
    assert backend_registry.backend_registered("CUSTOM") is True
    assert backend_registry.construct_rpc_backend_options(
        "CUSTOM", rpc_timeout=5, init_method="tcp://x"
    ) == "options"
    assert backend_registry.init_backend("CUSTOM", 1, 2, role="r") == "agent"
    assert seen == [
        ("construct", 5, "tcp://x"),
        ("init", (1, 2), {"role": "r"}),
    ]


def test_tensorpipe_options_are_built_from_keyword_arguments():
    opts = backend_registry.construct_rpc_backend_options(
        "TENSORPIPE",
        rpc_timeout=5,
        init_method="tcp://host:1",
        num_worker_threads=3,
        unknown_argument=99,
    )

    assert isinstance(opts, options.TensorPipeRpcBackendOptions)
    assert opts.rpc_timeout == 5.0
    assert opts.init_method == "tcp://host:1"
    assert opts.num_worker_threads == 3
    assert not hasattr(opts, "unknown_argument")


def test_tensorpipe_initialization_requires_matching_options():
    with pytest.raises(TypeError, match="TensorPipeRpcBackendOptions"):
        backend_registry.init_backend("TENSORPIPE", None, "worker", 0, 1, object())


# --- device validation -----------------------------------------------------


def test_cpu_and_indexed_cuda_devices_are_valid():
    assert backend_registry._tensorpipe_validate_devices(["cpu", "cuda:0"], 2) is True


def test_an_out_of_range_gpu_is_invalid():
    assert backend_registry._tensorpipe_validate_devices(["cuda:2"], 2) is False


def test_a_cuda_device_needs_an_index():
    assert backend_registry._tensorpipe_validate_devices(["cuda"], 2) is False


def test_an_unknown_device_kind_is_invalid():
    assert backend_registry._tensorpipe_validate_devices(["xpu:0"], 2) is False


def test_a_reverse_map_is_built_for_the_local_worker():
    reverse = backend_registry._create_reverse_mapping(
        "me",
        ["a", "b"],
        {
            "a": {"me": {options._Device("cuda", 0): options._Device("cuda", 1)}},
            "b": {},
        },
    )

    assert reverse == {
        "a": {options._Device("cuda", 1): options._Device("cuda", 0)}
    }


def test_an_empty_device_list_is_derived_from_the_maps():
    devices = backend_registry._create_device_list(
        [],
        {"w": {options._Device("cuda", 1): options._Device("cuda", 0)}},
        {"o": {options._Device("cuda", 2): options._Device("cuda", 3)}},
    )

    assert devices == [
        options._Device("cuda", 1),
        options._Device("cuda", 2),
    ]


def test_cpu_devices_are_dropped_from_a_derived_list():
    # Derivation collects the sources of the forward maps; cpu entries are
    # filtered out rather than replaced by their targets.
    devices = backend_registry._create_device_list(
        [],
        {"w": {options._Device("cpu"): options._Device("cuda", 0)}},
        {},
    )

    assert devices == []


def test_a_listed_device_order_is_normalized():
    devices = backend_registry._create_device_list(
        [options._Device("cuda", 2), options._Device("cuda", 0)],
        {},
        {},
    )

    assert devices == [
        options._Device("cuda", 0),
        options._Device("cuda", 2),
    ]


def test_duplicated_devices_are_rejected():
    with pytest.raises(ValueError, match="duplicated devices"):
        backend_registry._validate_device_maps(
            ["a"], {"a": 2}, {"a": {}}, {"a": ["cuda:0", "cuda:0"]}
        )


def test_an_invalid_device_listing_is_rejected():
    with pytest.raises(ValueError, match="invalid devices"):
        backend_registry._validate_device_maps(
            ["a"], {"a": 2}, {"a": {}}, {"a": ["cuda:5"]}
        )


def test_a_static_group_rejects_unknown_map_targets():
    with pytest.raises(ValueError, match="unknown map target"):
        backend_registry._validate_device_maps(
            ["a"],
            {"a": 2},
            {"a": {"missing": {}}},
            {"a": [options._Device("cuda", 0)]},
        )


def test_two_sources_cannot_map_to_one_target():
    with pytest.raises(ValueError, match="maps multiple devices to one target"):
        backend_registry._validate_device_maps(
            ["a"],
            {"a": 3},
            {
                "a": {
                    "a": {
                        options._Device("cuda", 0): options._Device("cuda", 1),
                        options._Device("cuda", 2): options._Device("cuda", 1),
                    }
                }
            },
            {"a": [options._Device("cuda", 0), options._Device("cuda", 1), options._Device("cuda", 2)]},
        )


def test_a_source_must_be_a_listed_device():
    with pytest.raises(ValueError, match="maps an unlisted source device"):
        backend_registry._validate_device_maps(
            ["a"],
            {"a": 2},
            {"a": {"a": {options._Device("cuda", 1): options._Device("cuda", 0)}}},
            {"a": [options._Device("cuda", 0)]},
        )


def test_a_target_must_be_a_listed_device():
    with pytest.raises(ValueError, match="maps to an unlisted target device"):
        backend_registry._validate_device_maps(
            ["a"],
            {"a": 2},
            {"a": {"a": {options._Device("cuda", 0): options._Device("cuda", 1)}}},
            {"a": [options._Device("cuda", 0)]},
        )


def test_a_consistent_mapping_is_accepted():
    backend_registry._validate_device_maps(
        ["a", "b"],
        {"a": 2, "b": 2},
        {
            "a": {"b": {options._Device("cuda", 0): options._Device("cuda", 1)}},
            "b": {},
        },
        {
            "a": [options._Device("cuda", 0)],
            "b": [options._Device("cuda", 1)],
        },
    )
