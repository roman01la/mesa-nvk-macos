/* SPDX-License-Identifier: MIT */
/* Host-only tests. Never create a GPU device or touch live dispatch tables. */
#include "vk_frame_pacer.c"
#include "nvk_low_latency.c"
#include "nvk_optical_flow.c"
#include <stdio.h>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "fail at %d\n", __LINE__); return 1; } } while (0)

VkResult vk_device_get_timestamp(struct vk_device *device, VkTimeDomainKHR domain, uint64_t *timestamp)
{
   *timestamp = 123;
   return VK_SUCCESS;
}

static void *fail_alloc(void *data, size_t size, size_t align, VkSystemAllocationScope scope)
{
   return NULL;
}

static int rollback_test(void)
{
   struct vk_device device = { .alloc = { .pfnAllocation = fail_alloc } };
   struct vk_queue queue = { .base = { .device = &device, .type = VK_OBJECT_TYPE_QUEUE } };
   struct vk_frame_pacer pacer = { .device = &device, .enabled = true };
   device.frame_pacer = &pacer;
   _mesa_pointer_hash_table_init(&pacer.queues, NULL);
   ringbuffer_init(pacer.frames);
   pacer.active_frame = ringbuffer_alloc(pacer.frames);
   queue_context ctx = {0};
   ringbuffer_init(ctx.queries);
   ctx.queries.head = ctx.queries.tail = MAX_QUERIES - 2;
   ctx.signal_value[0] = ctx.semaphore_value = 10;
   _mesa_hash_table_insert(&pacer.queues, &queue, &ctx);
   const VkCommandBufferSubmitInfo command = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
   const VkSubmitInfo2 submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .commandBufferInfoCount = 1,
      .pCommandBufferInfos = &command,
   };
   VkResult result = frame_pacer_QueueSubmit2(vk_queue_to_handle(&queue), 1, &submit, VK_NULL_HANDLE);
   CHECK(result == VK_ERROR_OUT_OF_HOST_MEMORY);
   CHECK(!ctx.queries.size && ctx.queries.head == MAX_QUERIES - 2);
   CHECK(!ctx.num_submits[0] && ctx.signal_value[0] == 10);
   _mesa_hash_table_fini(&pacer.queues, NULL);
   simple_mtx_destroy(&ctx.queries.mtx);
   simple_mtx_destroy(&pacer.frames.mtx);
   return 0;
}

int main(void)
{
   struct vk_frame_pacer pacer = {
      .calibration = {
         .base_device_ts = 2000, .base_host_ts = 20000, .timestamp_period = 2.5f,
      },
   };
   CHECK(frame_pacer_host_ns(&pacer, 1000) == 17500);
   CHECK(frame_pacer_host_ns(&pacer, 3000) == 22500);
   struct gpu_interval intervals[] = {{300, 500}, {200, 400}, {1000, 1100}};
   CHECK(union_length(intervals, 3) == 400);

   struct nvk_low_latency_data data = {0};
   const VkSwapchainKHR a = (VkSwapchainKHR)(uintptr_t)0x10;
   const VkSwapchainKHR b = (VkSwapchainKHR)(uintptr_t)0x20;
   VkLatencyTimingsFrameReportNV *ar = nvk_ll2_find_or_alloc_report(&data, a, 2);
   VkLatencyTimingsFrameReportNV *br = nvk_ll2_find_or_alloc_report(&data, b, 2);
   CHECK(ar != br && data.report_count == 2);
   ar->simStartTimeUs = 19;
   struct vk_frame_time_info info = {
      .swapchain = a, .present_id = 2, .gpu_start_ns = 20999, .gpu_end_ns = 34099,
   };
   nvk_ll2_frame_time_cb(&info, &data);
   CHECK(ar->gpuRenderStartTimeUs == 20 && ar->gpuRenderEndTimeUs == 34);
   CHECK(ar->simStartTimeUs == 19 && !br->gpuRenderStartTimeUs && !ar->driverStartTimeUs);
   info.present_id = 0;
   nvk_ll2_frame_time_cb(&info, &data);
   CHECK(data.report_count == 2);
   for (unsigned id = 3; id < 300; id++)
      nvk_ll2_find_or_alloc_report(&data, a, id);
   CHECK(data.report_count == 64);
   CHECK(nvk_ll2_find_or_alloc_report(&data, a, 2)->gpuRenderStartTimeUs == 0);

   uint32_t count = 0;
   VkOpticalFlowImageFormatInfoNV query = {
      .sType = VK_STRUCTURE_TYPE_OPTICAL_FLOW_IMAGE_FORMAT_INFO_NV,
      .usage = VK_OPTICAL_FLOW_USAGE_INPUT_BIT_NV,
   };
   CHECK(nvk_GetPhysicalDeviceOpticalFlowImageFormatsNV(NULL, &query, &count, NULL) == VK_SUCCESS);
   CHECK(count == 3);
   VkOpticalFlowImageFormatPropertiesNV out = {
      .sType = VK_STRUCTURE_TYPE_OPTICAL_FLOW_IMAGE_FORMAT_PROPERTIES_NV,
   };
   count = 1;
   CHECK(nvk_GetPhysicalDeviceOpticalFlowImageFormatsNV(NULL, &query, &count, &out) == VK_INCOMPLETE);
   query.usage = VK_OPTICAL_FLOW_USAGE_HINT_BIT_NV | VK_OPTICAL_FLOW_USAGE_OUTPUT_BIT_NV;
   count = 1;
   CHECK(nvk_GetPhysicalDeviceOpticalFlowImageFormatsNV(NULL, &query, &count, &out) == VK_SUCCESS);
   CHECK(count == 1 && out.format == VK_FORMAT_R16G16_SINT);
   query.usage |= VK_OPTICAL_FLOW_USAGE_COST_BIT_NV;
   CHECK(nvk_GetPhysicalDeviceOpticalFlowImageFormatsNV(NULL, &query, &count, NULL) == VK_SUCCESS);
   CHECK(count == 0);
   CHECK(!rollback_test());
   puts("rollback, calibration, report attribution and optical flow format tests passed");
}
