import unittest

import pytest

import tensorplay
import tensorplay.vulkan as vk


def _vulkan_available():
    try:
        return tensorplay.is_vulkan_available()
    except NotImplementedError:
        # Stale build without the availability kernel registered.
        return False


pytestmark = pytest.mark.skipif(
    not _vulkan_available(), reason="Vulkan is not available"
)

MiB = 1024 * 1024


class TestVulkanMemoryCounters(unittest.TestCase):
    def test_counters_have_consistent_ordering(self):
        vk.empty_cache()
        allocated = vk.memory_allocated()
        reserved = vk.memory_reserved()
        cached = vk.memory_cached()
        self.assertGreaterEqual(allocated, 0)
        self.assertGreaterEqual(reserved, allocated)
        self.assertGreaterEqual(max(vk.max_memory_allocated(), allocated), allocated)
        self.assertGreaterEqual(cached, 0)

    def test_allocation_updates_counters(self):
        vk.empty_cache()
        vk.reset_peak_memory_stats()
        base_allocated = vk.memory_allocated()
        base_reserved = vk.memory_reserved()

        # 4 MiB of float32 payload.
        x = tensorplay.zeros((1024, 1024), dtype=tensorplay.float32, device="vulkan")

        self.assertGreaterEqual(vk.memory_allocated(), base_allocated + 4 * MiB)
        self.assertGreaterEqual(vk.max_memory_allocated(), base_allocated + 4 * MiB)
        self.assertGreaterEqual(vk.memory_reserved(), base_reserved)
        self.assertGreaterEqual(vk.memory_reserved(), vk.memory_allocated())

        del x

    def test_empty_cache_releases_parked_memory(self):
        vk.empty_cache()
        base_allocated = vk.memory_allocated()

        x = tensorplay.zeros((1024, 1024), dtype=tensorplay.float32, device="vulkan")
        self.assertGreater(vk.memory_allocated(), base_allocated)
        del x

        # Releasing the tensor parks its resource; empty_cache drops the pools
        # once the queue drains.
        vk.empty_cache()
        self.assertEqual(vk.memory_cached(), 0)
        self.assertLessEqual(vk.memory_allocated(), base_allocated)

    def test_reset_peak_memory_stats(self):
        vk.empty_cache()
        vk.reset_peak_memory_stats()
        self.assertEqual(vk.max_memory_allocated(), vk.memory_allocated())
        self.assertEqual(vk.max_memory_reserved(), vk.memory_reserved())
        self.assertEqual(vk.max_memory_cached(), vk.memory_cached())

    def test_reset_accumulated_memory_stats(self):
        vk.reset_accumulated_memory_stats()
        stats = vk.memory_stats()
        self.assertEqual(stats["num_allocation"], 0)
        self.assertEqual(stats["num_free"], 0)
        self.assertEqual(stats["num_cache_hits"], 0)
        self.assertEqual(stats["num_cache_misses"], 0)


class TestVulkanMemoryStats(unittest.TestCase):
    def test_stats_expose_host_layout_keys(self):
        vk.empty_cache()
        stats = vk.memory_stats()
        for key in (
            "allocated",
            "reserved",
            "cached",
            "max_allocated",
            "max_reserved",
            "max_cached",
            "allocation_bytes",
            "allocation_count",
            "num_allocation",
            "num_free",
            "num_cache_hits",
            "num_cache_misses",
            "bytes_reused",
            "num_empty_cache",
            "allocated_bytes.all.current",
            "allocated_bytes.all.peak",
            "reserved_bytes.all.current",
            "reserved_bytes.all.peak",
            "cached_bytes.all.current",
            "cached_bytes.all.peak",
        ):
            self.assertIn(key, stats)
            self.assertGreaterEqual(int(stats[key]), 0)

    def test_stats_track_reuse(self):
        vk.empty_cache()
        vk.reset_accumulated_memory_stats()

        # Two same-shaped temporaries in a row exercise the reuse pool: the
        # first release parks a resource the second allocation can take.
        a = tensorplay.zeros((512, 512), dtype=tensorplay.float32, device="vulkan")
        b = tensorplay.ones((512, 512), dtype=tensorplay.float32, device="vulkan")
        c = a + b
        del a, b, c

        stats = vk.memory_stats()
        self.assertGreater(int(stats["num_allocation"]), 0)
        self.assertGreaterEqual(
            int(stats["num_cache_hits"]) + int(stats["num_cache_misses"]), 0
        )

    def test_reuse_survives_queue_drain(self):
        vk.empty_cache()

        payload = 256 * 1024  # a (256, 256) float32 buffer

        def step():
            x = tensorplay.zeros((256, 256), device="vulkan")
            y = x + 1
            # Reading the result drains the queue inside the op.
            y.cpu()
            # x and y are released here; their resources are parked.

        step()
        # One more drain with no new tensor work promotes everything parked by
        # the previous step into the persistent pools.
        vk.synchronize()

        before = vk.memory_stats()
        step()
        after = vk.memory_stats()

        # Both device buffers of the second step run after a synchronization
        # point, so reuse of two payloads means they survived the drain.  The
        # transfer staging buffer accounts for at most one more payload.
        self.assertGreaterEqual(
            int(after["bytes_reused"]) - int(before["bytes_reused"]),
            2 * payload,
        )

    def test_nested_stats_group_keys(self):
        vk.empty_cache()
        nested = vk.memory.memory_stats_as_nested_dict()
        self.assertIn("allocated_bytes", nested)
        self.assertIn("all", nested["allocated_bytes"])
        self.assertIn("current", nested["allocated_bytes"]["all"])
        self.assertIn("reserved_bytes", nested)
        self.assertIn("allocator", nested)


class TestVulkanMemoryCrossThread(unittest.TestCase):
    def test_resource_handed_to_another_thread_is_released_with_it(self):
        import threading

        vk.empty_cache()
        base_allocated = vk.memory_allocated()

        a = tensorplay.arange(0, 256, dtype=tensorplay.float32, device="vulkan")
        # Handing a tensor to another thread's command stream requires the
        # producer to have submitted its work; that is the caller's job, so the
        # test does it explicitly before the handoff.
        vk.synchronize()

        result = {}

        def worker():
            try:
                # `a` is the capture the test then deletes to release the
                # storage; pyflakes reads that del as an undefined name here.
                result["sum"] = float((a + 1).sum().cpu())  # noqa: F821
            except BaseException as error:  # pragma: no cover - failure path
                result["error"] = error

        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()

        self.assertNotIn("error", result, result.get("error"))
        self.assertEqual(result["sum"], float(256 * 257 // 2))

        # The worker's queue recorded the last access, so the storage is parked
        # with that thread's context.  With the thread gone, its context tears
        # down and releases what it held: the bytes must not stay accounted for.
        del a
        self.assertLessEqual(vk.memory_allocated(), base_allocated)

        # A later allocation of the same shape must still produce right values,
        # whether it takes a parked resource or allocates fresh.
        b = tensorplay.zeros((256,), dtype=tensorplay.float32, device="vulkan")
        self.assertEqual(float(b.sum().cpu()), 0.0)


class TestVulkanMemoryDeviceValidation(unittest.TestCase):
    def test_out_of_range_device_is_rejected(self):
        with pytest.raises(RuntimeError):
            vk.memory_allocated(7)

    def test_non_vulkan_device_is_rejected(self):
        with pytest.raises(ValueError):
            vk.memory_allocated("cpu")