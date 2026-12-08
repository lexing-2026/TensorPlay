"""RPC payload serialization, remote execution and profiling keys."""

import pytest

import tensorplay as tp
from tensorplay.distributed.rpc import internal


# --- execution modes -------------------------------------------------------


def test_the_execution_modes_are_named_for_the_wire():
    assert [mode.value for mode in internal.RPCExecMode] == [
        "sync",
        "async",
        "async_jit",
        "remote",
    ]


def test_a_python_udf_groups_callable_and_arguments():
    udf = internal.PythonUDF(len, ([1, 2],), {})

    assert udf.func is len
    assert udf.args == ([1, 2],)
    assert udf.kwargs == {}


# --- serialization ---------------------------------------------------------


def test_plain_values_round_trip():
    payload, tensors = internal.serialize({"a": 1, "b": [2, 3]})

    assert tensors == []
    assert internal.deserialize(payload, tensors) == {"a": 1, "b": [2, 3]}


def test_tensors_travel_out_of_band():
    tensor = tp.arange(4).reshape(2, 2)

    payload, tensors = internal.serialize({"weight": tensor})

    assert len(tensors) == 1
    assert tensors[0] is tensor

    restored = internal.deserialize(payload, tensors)
    assert restored["weight"].tolist() == tensor.tolist()


def test_nested_tensors_are_collected_in_order():
    left = tp.ones(2)
    right = tp.zeros(3)

    _, tensors = internal.serialize([left, {"right": right}])

    assert tensors == [left, right]


def test_a_repeated_tensor_is_placed_once():
    # The pickler memoizes the second reference, so only one entry is sent.
    tensor = tp.ones(2)

    _, tensors = internal.serialize([tensor, tensor])

    assert len(tensors) == 1
    assert tensors[0] is tensor


def test_an_inactive_reducer_is_rejected():
    with pytest.raises(RuntimeError, match="only active during serialization"):
        internal._internal_rpc_pickler._tensor_reducer(tp.ones(1))


def test_the_send_table_is_cleared_after_serialization():
    internal.serialize([tp.ones(1)])

    assert not hasattr(internal._thread_local_tensor_tables, "send_tables")


def test_a_serialized_pickle_without_tensors_deserializes_directly():
    import pickle

    payload = pickle.dumps(5)

    assert internal.deserialize(payload, []) == 5


# --- remote function execution ---------------------------------------------


def test_a_udf_is_invoked_with_its_arguments():
    udf = internal.PythonUDF(lambda a, b=0: a + b, (1,), {"b": 4})

    assert internal._run_function(udf) == 5


def test_a_failure_becomes_a_remote_exception():
    udf = internal.PythonUDF(lambda: 1 / 0, (), {})

    result = internal._run_function(udf)

    assert isinstance(result, internal.RemoteException)
    assert result.exception_type is ZeroDivisionError
    assert "ZeroDivisionError" in result.msg
    assert "Traceback" in result.msg


def test_an_unresolved_callable_is_raised():
    result = internal._run_function(AttributeError("missing function"))

    assert isinstance(result, internal.RemoteException)
    assert result.exception_type is AttributeError


def test_an_ordinary_result_passes_through():
    assert internal._handle_exception(5) is None


def test_a_remote_exception_is_recreated():
    with pytest.raises(ValueError, match="remote problem"):
        internal._handle_exception(
            internal.RemoteException("remote problem", ValueError)
        )


def test_an_unreconstructable_exception_is_wrapped():
    class _Broken(Exception):
        def __init__(self, message):
            raise RuntimeError("cannot build")

    with pytest.raises(RuntimeError, match="unable to recreate remote exception"):
        internal._handle_exception(
            internal.RemoteException("message", _Broken)
        )


# --- profiling -------------------------------------------------------------


def test_a_profiling_key_names_the_mode_endpoints_and_function():
    key = internal._build_rpc_profiling_key(
        internal.RPCExecMode.SYNC, "run", "worker-a", "worker-b"
    )

    assert key == "rpc_sync#run(worker-a -> worker-b)"


def test_a_plain_mode_string_is_accepted():
    key = internal._build_rpc_profiling_key("remote", "run", "a", "b")

    assert key == "rpc_remote#run(a -> b)"


def test_a_record_starts_and_ends_once():
    record = internal._start_record_function(
        internal.RPCExecMode.ASYNC, "run", "a", "b"
    )

    assert record.key == "rpc_async#run(a -> b)"
    assert record.end is None

    with record as entered:
        assert entered is record
        assert record.end is None

    end = record.end
    assert end is not None

    record.end_record()
    assert record.end == end


def test_the_context_manager_does_not_swallow_errors():
    record = internal._RecordFunction("key")

    with pytest.raises(RuntimeError, match="boom"):
        with record:
            raise RuntimeError("boom")

    assert record.end is not None
