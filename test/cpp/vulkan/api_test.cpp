#include "test_utils.h"

#include <gtest/gtest.h>

#include "Tensor.h"
#include "tensorplay/ops/TPXOpsGenerated.h"
#include "VulkanRuntime.h"
#include "vulkan/Context.h"
#include "backend/vulkan/api/Context.h"
#include "backend/vulkan/api/QueryPool.h"

#include <cstdint>
#include <memory>

namespace {

using namespace tensorplay;
namespace tpx_ops = tensorplay::tpx::ops;

Tensor tpx_ops_test_zeros() {
  return tpx_ops::zeros({2, 3}, DType::Float32, Device(DeviceType::Vulkan));
}

class VulkanRuntimeTest : public ::testing::Test {
 protected:
  void SetUp() override { vulkan_test::skip_if_no_vulkan(); }
};

TEST_F(VulkanRuntimeTest, AvailabilityProbeMatchesRuntime) {
  EXPECT_TRUE(ops::is_vulkan_available());
  EXPECT_TRUE(vulkan::is_available());
}

TEST_F(VulkanRuntimeTest, DeviceCountIsPositive) {
  EXPECT_GE(vulkan::device_count(), 1);
}

TEST_F(VulkanRuntimeTest, DeviceNameIsNonEmpty) {
  EXPECT_FALSE(vulkan::device_name(0).empty());
}

TEST_F(VulkanRuntimeTest, ApiVersionIsReported) {
  // Vulkan API versions pack (major << 22) | (minor << 12) | patch.
  EXPECT_GE(vulkan::device_api_version(0), 1u << 22u);
}

TEST_F(VulkanRuntimeTest, TotalMemoryIsReported) {
  EXPECT_GT(vulkan::device_total_memory(0), 0u);
}

TEST_F(VulkanRuntimeTest, SynchronizeIsSafeWithoutWork) {
  EXPECT_NO_THROW(vulkan::synchronize(0));
}

TEST_F(VulkanRuntimeTest, TensorIsVulkanProperty) {
  Tensor t = tpx_ops_test_zeros();
  EXPECT_TRUE(t.device().is_vulkan());
  EXPECT_FALSE(t.to(Device(DeviceType::CPU)).device().is_vulkan());
}

TEST_F(VulkanRuntimeTest, TimestampQueryRoundtrip) {
  auto* context = tensorplay::vulkan::api::context();
  if (!context->adapter_ptr()->has_timestamps()) {
    GTEST_SKIP() << "Device does not report timestamp support";
  }

  constexpr uint64_t kUnset = ~uint64_t{0};
  const uint32_t valid = context->timestamp_valid_bits();
  const uint64_t mask = (valid >= 64u) ? kUnset : ((uint64_t{1} << valid) - 1u);

  // A recorded timestamp resolves into the caller's sink once the recording
  // submission completes; flush() runs the queue to idle and harvests it.
  auto first = std::make_shared<uint64_t>(kUnset);
  ASSERT_TRUE(context->write_timestamp(first));
  context->flush();
  EXPECT_NE(*first, kUnset);

  // The query pool recycles at flush, so the next timestamp reuses a slot and
  // resolves into its own sink; the masked GPU clock is monotonic.
  auto second = std::make_shared<uint64_t>(kUnset);
  ASSERT_TRUE(context->write_timestamp(second));
  context->flush();
  EXPECT_NE(*second, kUnset);
  EXPECT_GE(*second & mask, *first & mask);
}

} // namespace
