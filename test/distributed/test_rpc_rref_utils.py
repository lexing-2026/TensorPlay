"""RPC group membership tokens and remote-reference proxies."""

import pytest

from tensorplay.distributed.rpc import _utils, rref_proxy
from tensorplay.distributed.rpc.constants import UNSET_RPC_TIMEOUT


# --- group membership token ------------------------------------------------


class _Store:
    def __init__(self, replies=None):
        self._replies = list(replies or [])
        self.compare_calls = []
        self.sets = []
        self.waits = []

    def compare_set(self, key, expected, desired):
        self.compare_calls.append((key, expected, desired))
        return self._replies.pop(0) if self._replies else ""

    def set(self, key, value):
        self.sets.append((key, value))

    def wait(self, keys):
        self.waits.append(list(keys))


def test_an_unclaimed_token_is_taken():
    store = _Store([""])

    with _utils._group_membership_management(store, "worker", True):
        pass

    assert store.compare_calls == [
        ("RpcGroupManagementToken", "", "Token_for_worker_join")
    ]
    assert store.sets == [
        ("RpcGroupManagementToken", ""),
        ("Token_for_worker_join", "Done"),
    ]


def test_a_byte_reply_is_decoded():
    store = _Store([b"Token_for_worker_join"])

    with _utils._group_membership_management(store, "worker", True):
        pass

    assert store.sets[-1] == ("Token_for_worker_join", "Done")


def test_a_contended_token_waits_then_retries():
    store = _Store(["other", ""])

    with _utils._group_membership_management(store, "worker", False):
        pass

    assert store.waits == [["other"]]
    assert store.sets[-1] == ("Token_for_worker_leave", "Done")


def test_a_body_error_still_releases_the_token():
    store = _Store([""])

    with pytest.raises(ValueError, match="boom"):
        with _utils._group_membership_management(store, "worker", True):
            raise ValueError("boom")

    assert store.sets == [
        ("RpcGroupManagementToken", ""),
        ("Token_for_worker_join", "Done"),
    ]


def test_a_wait_error_is_propagated():
    store = _Store(["other"])

    def broken_wait(keys):
        raise ConnectionError("store gone")

    store.wait = broken_wait

    with pytest.raises(ConnectionError, match="store gone"):
        with _utils._group_membership_management(store, "worker", True):
            pass


# --- device membership bookkeeping ----------------------------------------


class _WorkerInfo:
    name = "worker"


def test_an_agent_hook_receives_the_membership_change(monkeypatch):
    from tensorplay.distributed.rpc import api

    class _Agent:
        def __init__(self):
            self.calls = []

        def _update_group_membership(self, *args):
            self.calls.append(args)
            return "updated"

    agent = _Agent()
    monkeypatch.setattr(api, "_get_current_rpc_agent", lambda: agent)
    info = _WorkerInfo()

    result = _utils._update_group_membership(
        info, ["cuda:0"], {"cuda:0": "cuda:1"}, True
    )

    assert result == "updated"
    assert len(agent.calls) == 1
    assert agent.calls[0][0] is info
    assert agent.calls[0][1:] == (
        ["cuda:0"],
        {"cuda:0": "cuda:1"},
        True,
    )


def test_a_plain_agent_keeps_a_membership_mapping(monkeypatch):
    from tensorplay.distributed.rpc import api

    class _Agent:
        pass

    agent = _Agent()
    monkeypatch.setattr(api, "_get_current_rpc_agent", lambda: agent)

    assert _utils._update_group_membership(
        _WorkerInfo(), ["cuda:0"], {"cuda:0": "cuda:1"}, True
    ) is None
    assert agent.group_membership == {
        "worker": {
            "devices": ["cuda:0"],
            "reverse_device_map": {"cuda:0": "cuda:1"},
        }
    }


def test_leaving_removes_the_mapping(monkeypatch):
    from tensorplay.distributed.rpc import api

    class _Agent:
        pass

    agent = _Agent()
    monkeypatch.setattr(api, "_get_current_rpc_agent", lambda: agent)

    _utils._update_group_membership(
        _WorkerInfo(), ["cuda:0"], {"cuda:0": "cuda:1"}, True
    )

    assert _utils._update_group_membership(_WorkerInfo(), [], {}, False) is None
    assert agent.group_membership == {}


def test_leaving_an_unknown_worker_is_a_no_op(monkeypatch):
    from tensorplay.distributed.rpc import api

    class _Agent:
        group_membership = {}

    agent = _Agent()
    monkeypatch.setattr(api, "_get_current_rpc_agent", lambda: agent)

    assert _utils._update_group_membership(_WorkerInfo(), [], {}, False) is None
    assert agent.group_membership == {}


# --- reference proxy -------------------------------------------------------


class _Object:
    def add(self, left, right=0):
        return left + right


class _Reference:
    def __init__(self, value, owner="owner"):
        self._value = value
        self._owner = owner

    def local_value(self):
        return self._value

    def owner(self):
        return self._owner

    def _get_type(self, timeout, blocking):
        if self._value is None:
            raise ValueError("reference is not materialized")
        return _Ready(self._value.__class__)


class _Ready:
    """A future that is already resolved."""

    def __init__(self, value):
        self._value = value
        self.waited = False
        self.callbacks = []

    def wait(self):
        self.waited = True

    def value(self):
        return self._value

    def then(self, callback):
        self.callbacks.append(callback)
        callback(self)
        return self


class _RemoteOperation:
    def __init__(self, value=None, error=None):
        self._value = value
        self._error = error
        self.callbacks = []

    def then(self, callback):
        self.callbacks.append(callback)
        callback(self)
        return self

    def value(self):
        if self._error is not None:
            raise self._error
        return self._value


def test_a_local_reference_call_reaches_the_value():
    reference = _Reference(_Object())

    assert rref_proxy._local_invoke(reference, "add", (2,), {"right": 3}) == 5


def test_an_async_local_reference_call_still_returns_the_value():
    reference = _Reference(_Object())

    result = rref_proxy._local_invoke_async_execution(
        reference, "add", (2,), {"right": 3}
    )

    assert result == 5


def test_a_synchronous_invocation_waits_for_the_type():
    reference = _Reference(_Object())
    calls = []

    def rpc_api(owner, function, args, timeout):
        calls.append((owner, timeout, args[1]))
        return function(*args)

    result = rref_proxy._invoke_rpc(reference, rpc_api, "add", 4, 2, right=3)

    assert result == 5
    assert calls == [("owner", 4, "add")]


def test_an_async_invocation_returns_a_pending_future(monkeypatch):
    reference = _Reference(_Object())
    calls = []

    def rpc_api(owner, function, args, timeout):
        calls.append((owner, timeout, args[1]))
        return _RemoteOperation(function(*args))

    monkeypatch.setattr(rref_proxy, "rpc_async", rpc_api)

    result = rref_proxy._invoke_rpc(reference, rpc_api, "add", 6, 2, right=3)

    assert type(result).__name__ == "_Future"
    assert result.value() == 5
    assert calls == [("owner", 6, "add")]


def test_a_plain_return_value_completes_the_future(monkeypatch):
    reference = _Reference(_Object())

    def rpc_api(owner, function, args, timeout):
        return 11

    monkeypatch.setattr(rref_proxy, "rpc_async", rpc_api)

    result = rref_proxy._invoke_rpc(reference, rpc_api, "add", 1, 2)

    assert result.value() == 11


def test_a_remote_error_completes_the_future_with_an_error(monkeypatch):
    reference = _Reference(_Object())

    def rpc_api(owner, function, args, timeout):
        return _RemoteOperation(error=RuntimeError("remote failed"))

    monkeypatch.setattr(rref_proxy, "rpc_async", rpc_api)

    result = rref_proxy._invoke_rpc(reference, rpc_api, "add", 1, 2)

    with pytest.raises(RuntimeError, match="remote failed"):
        result.value()


def test_a_type_lookup_error_is_raised():
    reference = _Reference(None)

    def rpc_api(owner, function, args, timeout):
        return 0

    with pytest.raises(ValueError, match="not materialized"):
        rref_proxy._invoke_rpc(reference, rpc_api, "add", 1, 2)


def test_the_proxy_forwards_attribute_names_to_rpc():
    reference = _Reference(_Object())
    calls = []

    def rpc_api(owner, function, args, timeout):
        calls.append((owner, timeout, args[1]))
        return function(*args)

    proxy = rref_proxy.RRefProxy(reference, rpc_api, timeout=9)

    assert proxy.add(2, right=3) == 5
    assert proxy.rref is reference
    assert proxy.rpc_api is rpc_api
    assert proxy.rpc_timeout == 9
    assert calls == [("owner", 9, "add")]


def test_the_proxy_defaults_to_an_unset_timeout():
    proxy = rref_proxy.RRefProxy(_Reference(_Object()), lambda *args, **kwargs: 0)

    assert proxy.rpc_timeout == UNSET_RPC_TIMEOUT
