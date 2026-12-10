"""Device guards avoid redundant switches and restore the prior device."""

import re

import numpy as np
import pytest
import tensorplay as tp
from tensorplay.compiler.backends.stax.codegen.common import (
    CudaDeviceOpOverrides,
    DeviceOpOverrides,
)


def test_device_exchange_only_switches_when_needed(monkeypatch):
    state = {"device": 0, "calls": []}
    monkeypatch.setattr(tp.cuda, "current_device", lambda: state["device"])

    def switch(device):
        state["calls"].append(device)
        state["device"] = device

    monkeypatch.setattr(tp.cuda._lcuda, "set_device", switch)
    assert tp.cuda._exchange_device(-1) == -1
    assert tp.cuda._exchange_device(0) == 0
    assert state["calls"] == []
    assert tp.cuda._exchange_device(1) == 0
    assert tp.cuda._maybe_exchange_device(0) == 1
    assert state["calls"] == [1, 0]


def test_generated_guard_uses_an_integer_device():
    assert CudaDeviceOpOverrides().device_guard(0) == "tp.cuda._DeviceGuard(0)"
    assert CudaDeviceOpOverrides().set_device(0) == "tp.cuda._lcuda.set_device(0)"


def test_a_guard_that_sets_its_device_is_not_followed_by_a_call_that_names_it():
    assert CudaDeviceOpOverrides().device_guard_sets_device()


def test_a_guard_that_only_opens_a_scope_still_has_its_device_named():
    # The wrapper writes the device name inside the guard unless the device
    # says entering the guard was already what made it current, so a device
    # that opens a plain scope keeps the call it needs.
    assert not DeviceOpOverrides().device_guard_sets_device()


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA is unavailable")
def test_generated_wrapper_does_not_name_the_device_inside_the_guard(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("TP_CACHE_DIR", str(tmp_path))
    x = tp.tensor(np.random.randn(8, 8).astype("float32")).cuda()
    cf = tp.compile(lambda a: a * 2, fullgraph=True)
    cf(x)
    guarded = []
    for path in tmp_path.rglob("*.py"):
        source = path.read_text()
        if "_DeviceGuard" in source and "def call" in source:
            guarded.append(source)
    assert guarded, "no generated wrapper entered a device guard"
    for source in guarded:
        assert not re.search(
            r"with tp\.cuda\._DeviceGuard\(\d+\):\n\s+tp\.cuda\._lcuda\.set_device\(",
            source,
        )


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA is unavailable")
def test_nested_device_guards_restore_after_an_exception():
    original = tp.cuda.current_device()
    other = (original + 1) % tp.cuda.device_count()
    with pytest.raises(RuntimeError, match="inside"):
        with tp.cuda._DeviceGuard(other):
            assert tp.cuda.current_device() == other
            with tp.cuda._DeviceGuard(original):
                assert tp.cuda.current_device() == original
            assert tp.cuda.current_device() == other
            raise RuntimeError("inside")
    assert tp.cuda.current_device() == original
