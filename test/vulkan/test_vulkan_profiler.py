"""Profiler coverage for the Vulkan backend.

The Vulkan device reports per-operation device time through GPU timestamp
queries recorded around each dispatch.  These checks pin that the activity is
advertised and that a profiled session actually fills the device-time fields.
"""

import pytest

import tensorplay as tp
from tensorplay import profiler as tp_prof


def _vulkan_available():
    try:
        return tp.is_vulkan_available()
    except NotImplementedError:
        return False


pytestmark = pytest.mark.skipif(
    not _vulkan_available(), reason="Vulkan is not available"
)


class TestVulkanProfiler:
    def test_supported_activities_includes_vulkan(self):
        assert tp_prof.ProfilerActivity.Vulkan in tp_prof.supported_activities()

    def test_device_time_recorded_per_op(self):
        a = tp.randn([512, 512], device="vulkan")
        b = tp.randn([512, 512], device="vulkan")
        # Warm up so command buffers, pipelines and the allocator exist before
        # the measured region (the first op of a process pays their setup).
        for _ in range(3):
            a = a + b
        with tp_prof.profile(
            activities=[
                tp_prof.ProfilerActivity.CPU,
                tp_prof.ProfilerActivity.Vulkan,
            ]
        ) as prof:
            for _ in range(5):
                c = a + b
                c = c * 2.0

        events = list(prof.events)
        device_ms = [
            event[8]
            for event in events
            if len(event) > 8 and event[8] is not None and event[8] >= 0
        ]
        assert device_ms, "no Vulkan op reported a device duration"
        assert any(value > 0 for value in device_ms), device_ms

        # The aggregate view sums the same durations into a device column that
        # is titled after the device it measured.
        rows = list(prof.key_averages())
        assert rows
        assert any(row.device_time_total > 0 for row in rows)
        assert any(getattr(row, "use_device", None) == "vulkan" for row in rows)

    def test_no_device_time_without_vulkan_activity(self):
        # A CPU-only session must not pay for or report Vulkan device time even
        # when the workload runs on the Vulkan device.
        a = tp.randn([64, 64], device="vulkan")
        b = tp.randn([64, 64], device="vulkan")
        with tp_prof.profile(
            activities=[tp_prof.ProfilerActivity.CPU]
        ) as prof:
            a = a + b

        events = list(prof.events)
        # The op span is still recorded (host time), but nothing carries a
        # device duration for a non-Vulkan session.
        assert any(event[1] == "o" for event in events)
        assert all(
            not (len(event) > 8 and event[8] is not None and event[8] >= 0)
            for event in events
        )
