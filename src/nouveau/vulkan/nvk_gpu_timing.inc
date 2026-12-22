/* SPDX-License-Identifier: MIT
 * Opt-in driver-side timestamp capture. Included only by nvk_device.c.
 */
#include "nvk_gpu_timing.h"
#include "util/os_misc.h"
#include "util/os_time.h"
#include "wsi_common_entrypoints.h"
#include <inttypes.h>

#define NVK_TIME_PASSES 255

struct nvk_timed_device {
   struct nvk_device base;
   uint64_t id;
   uint32_t frame, serial;
   bool passes;
};

struct nvk_timing_pass {
   const char *kind;
   uint32_t x, y, z;
   char label[64];
};

struct nvk_timing_record {
   VkQueryPool pool;
   uint32_t serial, frame, family, index;
   unsigned count, skipped, rendering_depth;
   bool open, timed_render;
   struct nvk_timing_pass pass[];
};

static struct nvk_timed_device *
timed_device(struct vk_device *dev)
{
   return container_of((struct nvk_device *)dev, struct nvk_timed_device, base);
}

static struct nvk_timing_record *
timing_record(VkCommandBuffer cb)
{
   return nvk_timed_cmd(nvk_cmd_buffer_from_handle(cb))->record;
}

/* The device advertises 64 valid bits at one nanosecond per tick.
 * Pull asynchronously produced data only at a Vulkan-guaranteed reuse point.
 * Never wait for missing reports. Unsubmitted recordings have serial zero.
 */
static void
timing_collect(struct nvk_cmd_buffer *cmd, struct nvk_timing_record *r)
{
   if (!r->serial)
      return;

   struct nvk_timed_device *d = timed_device(cmd->vk.base.device);
   uint64_t ns[2 * (1 + NVK_TIME_PASSES)] = {0};
   VkResult result = nvk_GetQueryPoolResults(nvk_device_to_handle(&d->base),
      r->pool, 0, 2 * (1 + r->count), sizeof(ns), ns, sizeof(ns[0]),
      VK_QUERY_RESULT_64_BIT);
   if (result == VK_SUCCESS) {
      for (unsigned i = 0; i < r->count; ++i) {
         const struct nvk_timing_pass *p = &r->pass[i];
         fprintf(stderr, "NVK_TS\t%" PRIu64 "\t%u\tpass\t%u\t%u\t%s\t%u\t%u\t%u"
                 "\t%" PRIu64 "\t%" PRIu64 "\t%s\n",
                 d->id, r->frame, r->serial, i, p->kind, p->x, p->y, p->z,
                 ns[2 * i + 2], ns[2 * i + 3], p->label);
      }
   }
   fprintf(stderr, "NVK_TS\t%" PRIu64 "\t%u\tcb\t%u\t%u.%u\t%d"
           "\t%" PRIu64 "\t%" PRIu64 "\t%u\t%u\n",
           d->id, r->frame, r->serial, r->family, r->index, result,
           ns[0], ns[1], r->count, r->skipped);
   r->serial = 0;
}

void
nvk_timing_reset(struct nvk_cmd_buffer *cmd, bool release)
{
   struct nvk_timing_record *r = nvk_timed_cmd(cmd)->record;
   timing_collect(cmd, r);
   if (!release) {
      /* Retain the pool for the next recording. Avoid reallocating GPU memory
       * every frame in applications that recycle command buffers.
       */
      *r = (struct nvk_timing_record){ .pool = r->pool };
      return;
   }
   nvk_DestroyQueryPool(nvk_device_to_handle(nvk_cmd_buffer_device(cmd)),
                        r->pool, NULL);
   free(r);
   nvk_timed_cmd(cmd)->record = NULL;
}

static VkResult VKAPI_CALL
timing_begin(VkCommandBuffer cb, const VkCommandBufferBeginInfo *info)
{
   VkResult result = nvk_BeginCommandBuffer(cb, info);
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, cb);
   struct nvk_timing_record *r = timing_record(cb);
   if (result != VK_SUCCESS || cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       (info->flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT) ||
       !(nvk_cmd_buffer_queue_flags(cmd) &
         (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT))) {
      if (r)
         nvk_timing_reset(cmd, true);
      return result;
   }

   if (!r) {
      struct nvk_timed_device *d = timed_device(cmd->vk.base.device);
      unsigned limit = d->passes ? NVK_TIME_PASSES : 0;
      r = calloc(1, sizeof(*r) + limit * sizeof(r->pass[0]));
      if (!r)
         return result;

      VkQueryPoolCreateInfo pool = {
         .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
         .queryType = VK_QUERY_TYPE_TIMESTAMP,
         .queryCount = 2 * (1 + limit),
      };
      if (nvk_CreateQueryPool(nvk_device_to_handle(&d->base), &pool,
                              NULL, &r->pool) != VK_SUCCESS) {
         free(r);
         return result;
      }
      nvk_timed_cmd(cmd)->record = r;
   }
   nvk_CmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, r->pool, 0);
   return result;
}

static VkResult VKAPI_CALL
timing_end(VkCommandBuffer cb)
{
   struct nvk_timing_record *r = timing_record(cb);
   if (r)
      nvk_CmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, r->pool, 1);
   return nvk_EndCommandBuffer(cb);
}

static bool
timing_start_pass(VkCommandBuffer cb, const char *kind,
                  uint32_t x, uint32_t y, uint32_t z)
{
   struct nvk_timing_record *r = timing_record(cb);
   if (!r || r->open)
      return false;

   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, cb);
   /* Never allocate adjacent timestamps inside a multiview render pass. */
   if (r->count == NVK_TIME_PASSES || cmd->state.gfx.render.view_mask) {
      ++r->skipped;
      return false;
   }

   struct nvk_timing_pass *p = &r->pass[r->count];
   *p = (struct nvk_timing_pass){ .kind = kind, .x = x, .y = y, .z = z };
   if (cmd->vk.labels.size) {
      const char *s = util_dynarray_top_ptr(&cmd->vk.labels,
                                            VkDebugUtilsLabelEXT)->pLabelName;
      for (unsigned i = 0; s && s[i] && i + 1 < sizeof(p->label); i++)
         p->label[i] = s[i] >= ' ' && s[i] <= '~' ? s[i] : '_';
   }
   r->open = true;
   nvk_CmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                          r->pool, 2 + 2 * r->count);
   return true;
}

static void
timing_stop_pass(VkCommandBuffer cb)
{
   struct nvk_timing_record *r = timing_record(cb);
   nvk_CmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                          r->pool, 3 + 2 * r->count);
   ++r->count;
   r->open = false;
}

static void VKAPI_CALL
timing_render(VkCommandBuffer cb, const VkRenderingInfo *info)
{
   struct nvk_timing_record *r = timing_record(cb);
   if (r && r->rendering_depth++ == 0)
      r->timed_render = timing_start_pass(cb,
                                         !info->colorAttachmentCount && info->pDepthAttachment &&
                                         info->pDepthAttachment->imageView ? "depth" : "render",
                                         info->renderArea.extent.width,
                                         info->renderArea.extent.height,
                                         info->colorAttachmentCount);
   nvk_CmdBeginRendering(cb, info);
}

static void VKAPI_CALL
timing_end_render(VkCommandBuffer cb, const VkRenderingEndInfoKHR *info)
{
   nvk_CmdEndRendering2KHR(cb, info);
   struct nvk_timing_record *r = timing_record(cb);
   if (r && r->rendering_depth && --r->rendering_depth == 0 && r->timed_render) {
      r->timed_render = false;
      timing_stop_pass(cb);
   }
}

static void VKAPI_CALL
timing_dispatch(VkCommandBuffer cb, uint32_t bx, uint32_t by, uint32_t bz,
                uint32_t x, uint32_t y, uint32_t z)
{
   bool active = timing_start_pass(cb, "compute", x, y, z);
   nvk_CmdDispatchBase(cb, bx, by, bz, x, y, z);
   if (active)
      timing_stop_pass(cb);
}

static void VKAPI_CALL
timing_dispatch_indirect(VkCommandBuffer cb, const VkDispatchIndirect2InfoKHR *info)
{
   bool active = timing_start_pass(cb, "compute-indirect", 0, 0, 0);
   nvk_CmdDispatchIndirect2KHR(cb, info);
   if (active)
      timing_stop_pass(cb);
}

static void VKAPI_CALL
timing_build(VkCommandBuffer cb, uint32_t count,
             const VkAccelerationStructureBuildGeometryInfoKHR *infos,
             const VkAccelerationStructureBuildRangeInfoKHR *const *ranges)
{
   /* The outer interval includes the NVK internal compute dispatches. */
   uint32_t top = 0, updates = 0;
   for (uint32_t i = 0; i < count; i++) {
      top += infos[i].type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
      updates += infos[i].mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
   }
   bool active = timing_start_pass(cb, "as-build", count, top, updates);
   nvk_CmdBuildAccelerationStructuresKHR(cb, count, infos, ranges);
   if (active)
      timing_stop_pass(cb);
}

static void VKAPI_CALL
timing_rays(VkCommandBuffer cb, const VkStridedDeviceAddressRegionKHR *gen,
            const VkStridedDeviceAddressRegionKHR *miss,
            const VkStridedDeviceAddressRegionKHR *hit,
            const VkStridedDeviceAddressRegionKHR *call,
            uint32_t x, uint32_t y, uint32_t z)
{
   bool active = timing_start_pass(cb, "rays", x, y, z);
   nvk_CmdTraceRaysKHR(cb, gen, miss, hit, call, x, y, z);
   if (active)
      timing_stop_pass(cb);
}

static void VKAPI_CALL
timing_rays_indirect(VkCommandBuffer cb, const VkStridedDeviceAddressRegionKHR *gen,
                     const VkStridedDeviceAddressRegionKHR *miss,
                     const VkStridedDeviceAddressRegionKHR *hit,
                     const VkStridedDeviceAddressRegionKHR *call, VkDeviceAddress addr)
{
   bool active = timing_start_pass(cb, "rays-indirect", 0, 0, 0);
   nvk_CmdTraceRaysIndirectKHR(cb, gen, miss, hit, call, addr);
   if (active)
      timing_stop_pass(cb);
}

static uint32_t
timing_bytes_to_kb(uint64_t bytes)
{
   uint64_t kb = (bytes + 1023ULL) / 1024ULL;
   return kb > UINT32_MAX ? UINT32_MAX : (uint32_t)kb;
}

static void VKAPI_CALL
timing_copy_mem(VkCommandBuffer cb, const VkCopyDeviceMemoryInfoKHR *info)
{
   uint64_t total = 0;
   for (uint32_t i = 0; i < info->regionCount; i++)
      total += info->pRegions[i].srcRange.size;
   bool active = timing_start_pass(cb, "copy-buf", info->regionCount,
                                   timing_bytes_to_kb(total), 0);
   nvk_CmdCopyMemoryKHR(cb, info);
   if (active)
      timing_stop_pass(cb);
}

static void VKAPI_CALL
timing_copy_mem_to_img(VkCommandBuffer cb, const VkCopyDeviceMemoryImageInfoKHR *info)
{
   uint32_t w = 0, h = 0;
   if (info->regionCount > 0) {
      w = info->pRegions[0].imageExtent.width;
      h = info->pRegions[0].imageExtent.height;
   }
   bool active = timing_start_pass(cb, "copy-buf2img", w, h, info->regionCount);
   nvk_CmdCopyMemoryToImageKHR(cb, info);
   if (active)
      timing_stop_pass(cb);
}

static void VKAPI_CALL
timing_copy_img_to_mem(VkCommandBuffer cb, const VkCopyDeviceMemoryImageInfoKHR *info)
{
   uint32_t w = 0, h = 0;
   if (info->regionCount > 0) {
      w = info->pRegions[0].imageExtent.width;
      h = info->pRegions[0].imageExtent.height;
   }
   bool active = timing_start_pass(cb, "copy-img2buf", w, h, info->regionCount);
   nvk_CmdCopyImageToMemoryKHR(cb, info);
   if (active)
      timing_stop_pass(cb);
}

static void VKAPI_CALL
timing_copy_img(VkCommandBuffer cb, const VkCopyImageInfo2 *info)
{
   uint32_t w = 0, h = 0;
   if (info->regionCount > 0) {
      w = info->pRegions[0].extent.width;
      h = info->pRegions[0].extent.height;
   }
   bool active = timing_start_pass(cb, "copy-img", w, h, info->regionCount);
   nvk_CmdCopyImage2(cb, info);
   if (active)
      timing_stop_pass(cb);
}

static void VKAPI_CALL
timing_fill_mem(VkCommandBuffer cb, const VkDeviceAddressRangeKHR *dst,
                VkAddressCommandFlagsKHR flags, uint32_t data)
{
   bool active = timing_start_pass(cb, "fill-buf",
                                   timing_bytes_to_kb(dst->size), 0, 0);
   nvk_CmdFillMemoryKHR(cb, dst, flags, data);
   if (active)
      timing_stop_pass(cb);
}

static void VKAPI_CALL
timing_update_mem(VkCommandBuffer cb, const VkDeviceAddressRangeKHR *dst,
                  VkAddressCommandFlagsKHR flags, VkDeviceSize dataSize,
                  const void *pData)
{
   bool active = timing_start_pass(cb, "upd-buf",
                                   timing_bytes_to_kb(dataSize), 0, 0);
   nvk_CmdUpdateMemoryKHR(cb, dst, flags, dataSize, pData);
   if (active)
      timing_stop_pass(cb);
}

static void VKAPI_CALL
timing_clear_color(VkCommandBuffer cb, VkImage image, VkImageLayout layout,
                   const VkClearColorValue *color, uint32_t count,
                   const VkImageSubresourceRange *ranges)
{
   bool active = timing_start_pass(cb, "clear-img", count, 0, 0);
   nvk_CmdClearColorImage(cb, image, layout, color, count, ranges);
   if (active)
      timing_stop_pass(cb);
}

static void VKAPI_CALL
timing_clear_ds(VkCommandBuffer cb, VkImage image, VkImageLayout layout,
                const VkClearDepthStencilValue *ds, uint32_t count,
                const VkImageSubresourceRange *ranges)
{
   bool active = timing_start_pass(cb, "clear-img", count, 1, 0);
   nvk_CmdClearDepthStencilImage(cb, image, layout, ds, count, ranges);
   if (active)
      timing_stop_pass(cb);
}

static void VKAPI_CALL
timing_blit_img(VkCommandBuffer cb, const VkBlitImageInfo2 *info)
{
   uint32_t w = 0, h = 0;
   if (info->regionCount > 0) {
      int32_t dx = info->pRegions[0].dstOffsets[1].x - info->pRegions[0].dstOffsets[0].x;
      int32_t dy = info->pRegions[0].dstOffsets[1].y - info->pRegions[0].dstOffsets[0].y;
      w = (uint32_t)(dx < 0 ? -dx : dx);
      h = (uint32_t)(dy < 0 ? -dy : dy);
   }
   bool active = timing_start_pass(cb, "blit-img", w, h, info->regionCount);
   nvk_CmdBlitImage2(cb, info);
   if (active)
      timing_stop_pass(cb);
}

static VkResult VKAPI_CALL
timing_submit(VkQueue handle, uint32_t count, const VkSubmitInfo2 *infos, VkFence fence)
{
   VK_FROM_HANDLE(vk_queue, q, handle);
   struct nvk_timed_device *d = timed_device(q->base.device);
   uint32_t frame = p_atomic_read(&d->frame);
   unsigned recorded = 0, skipped = 0;
   for (uint32_t i = 0; i < count; i++) {
      for (uint32_t j = 0; j < infos[i].commandBufferInfoCount; j++) {
         VkCommandBuffer cb = infos[i].pCommandBufferInfos[j].commandBuffer;
         struct nvk_timing_record *r = timing_record(cb);
         if (!r) {
            skipped++;
            continue;
         }
         /* Non-simultaneous reuse implies all prior executions have finished.
          * Reset on the host before handing work to Mesa's submit threads.
          */
         timing_collect(nvk_cmd_buffer_from_handle(cb), r);
         nvk_ResetQueryPool(nvk_device_to_handle(&d->base), r->pool, 0,
                            2 * (1 + r->count));
         r->serial = p_atomic_inc_return(&d->serial);
         r->frame = frame;
         r->family = q->queue_family_index;
         r->index = q->index_in_family;
         recorded++;
      }
   }
   VkResult result = vk_common_QueueSubmit2(handle, count, infos, fence);
   if (recorded || skipped)
      fprintf(stderr, "NVK_TS\t%" PRIu64 "\t%u\tsubmit\t%u\t%u\t%d\n",
              d->id, frame, recorded, skipped, result);
   return result;
}

static VkResult VKAPI_CALL
timing_present(VkQueue handle, const VkPresentInfoKHR *info)
{
   VK_FROM_HANDLE(vk_queue, q, handle);
   struct nvk_timed_device *d = timed_device(q->base.device);
   VkResult result = wsi_QueuePresentKHR(handle, info);
   uint32_t frame = p_atomic_inc_return(&d->frame) - 1;
   fprintf(stderr, "NVK_TS\t%" PRIu64 "\t%u\tpresent\t%d\t%" PRId64 "\n",
           d->id, frame, result, (int64_t)os_time_get_nano());
   return result;
}

static void
nvk_timing_init(struct nvk_device *dev)
{
   const char *opt = os_get_option("NVK_GPU_TIMING");
   if (!opt || (strcmp(opt, "frames") && strcmp(opt, "passes")))
      return;

   struct nvk_timed_device *d = timed_device(&dev->vk);
   d->id = os_time_get_nano();
   d->frame = 1;
   d->passes = !strcmp(opt, "passes");
   struct vk_device_dispatch_table *t = &dev->vk.dispatch_table;
   /* Preserve any application-specific dispatch overrides. */
   if (t->BeginCommandBuffer != nvk_BeginCommandBuffer ||
       t->EndCommandBuffer != nvk_EndCommandBuffer ||
       t->QueueSubmit2 != vk_common_QueueSubmit2)
      return;

   t->BeginCommandBuffer = timing_begin;
   t->EndCommandBuffer = timing_end;
   t->QueueSubmit2 = timing_submit;
   if (t->QueuePresentKHR && t->QueuePresentKHR == wsi_QueuePresentKHR)
      t->QueuePresentKHR = timing_present;
   if (d->passes) {
      if (t->CmdBeginRendering == nvk_CmdBeginRendering &&
          t->CmdEndRendering2KHR == nvk_CmdEndRendering2KHR) {
         t->CmdBeginRendering = timing_render;
         t->CmdEndRendering2KHR = timing_end_render;
      }
      if (t->CmdDispatchBase == nvk_CmdDispatchBase)
         t->CmdDispatchBase = timing_dispatch;
      if (t->CmdDispatchIndirect2KHR == nvk_CmdDispatchIndirect2KHR)
         t->CmdDispatchIndirect2KHR = timing_dispatch_indirect;
      if (t->CmdBuildAccelerationStructuresKHR == nvk_CmdBuildAccelerationStructuresKHR)
         t->CmdBuildAccelerationStructuresKHR = timing_build;
      if (t->CmdTraceRaysKHR == nvk_CmdTraceRaysKHR)
         t->CmdTraceRaysKHR = timing_rays;
      if (t->CmdTraceRaysIndirectKHR == nvk_CmdTraceRaysIndirectKHR)
         t->CmdTraceRaysIndirectKHR = timing_rays_indirect;
      if (t->CmdCopyMemoryKHR == nvk_CmdCopyMemoryKHR)
         t->CmdCopyMemoryKHR = timing_copy_mem;
      if (t->CmdCopyMemoryToImageKHR == nvk_CmdCopyMemoryToImageKHR)
         t->CmdCopyMemoryToImageKHR = timing_copy_mem_to_img;
      if (t->CmdCopyImageToMemoryKHR == nvk_CmdCopyImageToMemoryKHR)
         t->CmdCopyImageToMemoryKHR = timing_copy_img_to_mem;
      if (t->CmdCopyImage2 == nvk_CmdCopyImage2)
         t->CmdCopyImage2 = timing_copy_img;
      if (t->CmdFillMemoryKHR == nvk_CmdFillMemoryKHR)
         t->CmdFillMemoryKHR = timing_fill_mem;
      if (t->CmdUpdateMemoryKHR == nvk_CmdUpdateMemoryKHR)
         t->CmdUpdateMemoryKHR = timing_update_mem;
      if (t->CmdClearColorImage == nvk_CmdClearColorImage)
         t->CmdClearColorImage = timing_clear_color;
      if (t->CmdClearDepthStencilImage == nvk_CmdClearDepthStencilImage)
         t->CmdClearDepthStencilImage = timing_clear_ds;
      if (t->CmdBlitImage2 == nvk_CmdBlitImage2)
         t->CmdBlitImage2 = timing_blit_img;
   }
}
