/*
 * Copyright © 2024 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#include "nvk_upload_queue.h"

#include "nvk_device.h"
#include "nvk_physical_device.h"
#include "nvkmd/nvkmd.h"
#include "vk_alloc.h"
#include "util/os_time.h"

#include "nv_push.h"
#include "nv_push_cl90b5.h"

#include <stdlib.h>

static void
nvk_upload_queue_reset_hazards(struct nvk_upload_queue *queue)
{
   memset(queue->dirty_bloom, 0, sizeof(queue->dirty_bloom));
   queue->dirty_all = false;
}

static bool
nvk_upload_queue_check_and_mark_hazard(struct nvk_upload_queue *queue,
                                       uint64_t dst_addr, uint64_t size)
{
   if (queue->disable_pipeline)
      return true;
   if (size == 0)
      return false;

   const uint64_t g0 = dst_addr >> 4;
   const uint64_t g1 = (dst_addr + size - 1) >> 4;
   const bool large = (g1 - g0) >= 64;

   bool hazard = queue->dirty_all;
   if (!hazard) {
      if (large) {
         hazard = queue->last_launch_dma_dw != NULL;
      } else {
         for (uint64_t g = g0; g <= g1; g++) {
            const uint32_t bit = (uint32_t)((g ^ (g >> 14)) & 16383u);
            if (queue->dirty_bloom[bit >> 6] & (1ULL << (bit & 63))) {
               hazard = true;
               break;
            }
         }
      }
   }

   if (hazard)
      nvk_upload_queue_reset_hazards(queue);

   if (large) {
      queue->dirty_all = true;
   } else {
      for (uint64_t g = g0; g <= g1; g++) {
         const uint32_t bit = (uint32_t)((g ^ (g >> 14)) & 16383u);
         queue->dirty_bloom[bit >> 6] |= 1ULL << (bit & 63);
      }
   }

   return hazard;
}

VkResult
nvk_upload_queue_init(struct nvk_device *dev,
                      struct nvk_upload_queue *queue)
{
   VkResult result;

   memset(queue, 0, sizeof(*queue));

   const char *no_pipe = getenv("NVK_UPLOAD_NO_PIPELINE");
   queue->disable_pipeline = no_pipe != NULL && no_pipe[0] == '1' && no_pipe[1] == '\0';

   simple_mtx_init(&queue->mutex, mtx_plain);

   enum nvkmd_engines ctx_engines = NVKMD_ENGINE_COPY;
#ifdef __APPLE__
   ctx_engines |= NVKMD_ENGINE_NO_L2_COH;
#endif
   result = nvkmd_dev_create_ctx(dev->nvkmd, &dev->vk.base,
                                 ctx_engines, &queue->ctx);
   if (result != VK_SUCCESS)
      goto fail_mutex;

   result = nvk_mem_stream_init(dev, &queue->stream);
   if (result != VK_SUCCESS)
      goto fail_ctx;

   nv_push_init(&queue->push, queue->push_data, ARRAY_SIZE(queue->push_data),
                nvk_queue_subchannels_from_engines(NVKMD_ENGINE_COPY));

   return VK_SUCCESS;

fail_ctx:
   nvkmd_ctx_destroy(queue->ctx);
fail_mutex:
   simple_mtx_destroy(&queue->mutex);

   return result;
}

void
nvk_upload_queue_finish(struct nvk_device *dev,
                        struct nvk_upload_queue *queue)
{
   nvk_mem_stream_finish(dev, &queue->stream);
   nvkmd_ctx_destroy(queue->ctx);
   simple_mtx_destroy(&queue->mutex);
}

static VkResult
nvk_upload_queue_flush_locked(struct nvk_device *dev,
                              struct nvk_upload_queue *queue,
                              uint64_t *time_point_out)
{
   VkResult result;

   if (vk_device_is_lost(&dev->vk))
      return VK_ERROR_DEVICE_LOST;

   if (time_point_out != NULL)
      *time_point_out = queue->last_time_point;

   if (nv_push_dw_count(&queue->push) == 0)
      return VK_SUCCESS;

   if (queue->last_launch_dma_dw != NULL) {
      uint32_t val = queue->last_launch_dma_val;
      val = NVDEF_SET(val, NV90B5, LAUNCH_DMA, DATA_TRANSFER_TYPE, NON_PIPELINED);
      val = NVDEF_SET(val, NV90B5, LAUNCH_DMA, FLUSH_ENABLE, TRUE);
      assert(!(val & ~0x1fff));
      *queue->last_launch_dma_dw =
         NVC0_FIFO_PKHDR_IL(SUBC_NV90B5, NV90B5_LAUNCH_DMA, val);
   }

   /* nvk_mem_stream_flush() will not update last_time_point if it fails.  If
    * we do fail and lose the device, nvk_upload_queue_sync won't wait forever
    * on a time point that will never signal.
    */
   result = nvk_mem_stream_push(dev, &queue->stream, queue->ctx,
                                queue->push_data,
                                nv_push_dw_count(&queue->push),
                                &queue->last_time_point);
   if (result != VK_SUCCESS)
      return result;

   nv_push_init(&queue->push, queue->push_data, ARRAY_SIZE(queue->push_data),
                nvk_queue_subchannels_from_engines(NVKMD_ENGINE_COPY));
   queue->last_launch_dma_dw = NULL;
   queue->last_launch_dma_val = 0;
   queue->disjoint_unflushed_B = 0;
   queue->shadow_disjoint_batch = false;
   nvk_upload_queue_reset_hazards(queue);

   if (time_point_out != NULL)
      *time_point_out = queue->last_time_point;

   return VK_SUCCESS;
}

VkResult
nvk_upload_queue_flush(struct nvk_device *dev,
                       struct nvk_upload_queue *queue,
                       uint64_t *time_point_out)
{
   VkResult result;

   simple_mtx_lock(&queue->mutex);
   result = nvk_upload_queue_flush_locked(dev, queue, time_point_out);
   simple_mtx_unlock(&queue->mutex);

   return result;
}

static VkResult
nvk_upload_queue_sync_locked(struct nvk_device *dev,
                             struct nvk_upload_queue *queue)
{
   VkResult result;

   result = nvk_upload_queue_flush_locked(dev, queue, NULL);
   if (result != VK_SUCCESS)
      return result;

   if (queue->last_time_point == 0)
      return VK_SUCCESS;

#ifdef __APPLE__
   /* The private upload channel never waits for an application signal.
    * Give a slow batch a bounded channel drain before declaring loss.
    * A completed drain alone does not prove the original signal landed. */
   const uint64_t deadline = os_time_get_absolute_timeout(5000000000ull);
   result = vk_sync_wait(&dev->vk, queue->stream.sync, queue->last_time_point,
                         VK_SYNC_WAIT_COMPLETE, deadline);
   if (result != VK_TIMEOUT)
      return result;

   if (nvkmd_ctx_sync(queue->ctx, &dev->vk.base) == VK_SUCCESS &&
       vk_sync_wait(&dev->vk, queue->stream.sync, queue->last_time_point,
                    VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS)
      return VK_SUCCESS;

   return vk_device_set_lost(&dev->vk, "upload timeline stalled at target %llu",
                             (unsigned long long)queue->last_time_point);
#else
   return vk_sync_wait(&dev->vk, queue->stream.sync, queue->last_time_point,
                       VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
#endif
}

VkResult
nvk_upload_queue_sync(struct nvk_device *dev,
                      struct nvk_upload_queue *queue)
{
   VkResult result;

   simple_mtx_lock(&queue->mutex);
   result = nvk_upload_queue_sync_locked(dev, queue);
   simple_mtx_unlock(&queue->mutex);

   return result;
}

static uint32_t
nvk_shadow_kick_bytes(void)
{
   static int32_t s_kick_B = -1;
   if (unlikely(s_kick_B < 0)) {
      const char *v = getenv("NVK_SHADOW_KICK_KB");
      if (v && v[0] != '\0') {
         char *end = NULL;
         unsigned long kb = strtoul(v, &end, 10);
         s_kick_B = (end != v) ? (int32_t)MIN2(kb << 10, (unsigned long)(16U << 20))
                               : 0;
      } else {
         s_kick_B = 0;
      }
   }
   return (uint32_t)s_kick_B;
}

static VkResult
nvk_upload_queue_upload_locked(struct nvk_device *dev,
                               struct nvk_upload_queue *queue,
                               uint64_t dst_addr,
                               const void *src, size_t size,
                               bool disjoint)
{
   VkResult result;

   if (vk_device_is_lost(&dev->vk))
      return VK_ERROR_DEVICE_LOST;

   assert(dst_addr % 4 == 0);
   assert(size % 4 == 0);

   bool first_need_sync;
   if (disjoint) {
      if (!queue->shadow_disjoint_batch) {
         first_need_sync = queue->disable_pipeline ||
                           (queue->last_launch_dma_dw != NULL);
         queue->dirty_all = true;
         queue->shadow_disjoint_batch = true;
      } else {
         first_need_sync = queue->disable_pipeline;
      }
   } else {
      queue->shadow_disjoint_batch = false;
      first_need_sync = nvk_upload_queue_check_and_mark_hazard(queue, dst_addr, size);
   }

   while (size > 0) {
      const uint32_t cmd_size_dw = 12;
      if (queue->push.end + cmd_size_dw > queue->push.limit) {
         result = nvk_upload_queue_flush_locked(dev, queue, NULL);
         if (result != VK_SUCCESS)
            return result;
         if (disjoint) {
            queue->dirty_all = true;
            queue->shadow_disjoint_batch = true;
         }
         first_need_sync = queue->disable_pipeline;
      }
      struct nv_push *p = &queue->push;

      const uint32_t data_size = MIN2(size, NVK_MEM_STREAM_MAX_ALLOC_SIZE);

      uint64_t data_addr;
      void *data_map;
      result = nvk_mem_stream_alloc(dev, &queue->stream, data_size, 4,
                                    &data_addr, &data_map);
      if (result != VK_SUCCESS)
         return result;

      memcpy(data_map, src, data_size);

      assert(data_size <= (1 << 17));

      P_MTHD(p, NV90B5, OFFSET_IN_UPPER);
      P_NV90B5_OFFSET_IN_UPPER(p, data_addr >> 32);
      P_NV90B5_OFFSET_IN_LOWER(p, data_addr & 0xffffffff);
      P_NV90B5_OFFSET_OUT_UPPER(p, dst_addr >> 32);
      P_NV90B5_OFFSET_OUT_LOWER(p, dst_addr & 0xffffffff);
      P_NV90B5_PITCH_IN(p, data_size);
      P_NV90B5_PITCH_OUT(p, data_size);
      P_NV90B5_LINE_LENGTH_IN(p, data_size);
      P_NV90B5_LINE_COUNT(p, 1);

      const bool need_sync = first_need_sync;
      first_need_sync = queue->disable_pipeline;
      uint32_t launch_val;
      VA_NV90B5_LAUNCH_DMA(launch_val, {
         .data_transfer_type = need_sync ? DATA_TRANSFER_TYPE_NON_PIPELINED
                                         : DATA_TRANSFER_TYPE_PIPELINED,
         .multi_line_enable = MULTI_LINE_ENABLE_FALSE,
         .flush_enable = queue->disable_pipeline ? FLUSH_ENABLE_TRUE
                                                 : FLUSH_ENABLE_FALSE,
         .src_memory_layout = SRC_MEMORY_LAYOUT_PITCH,
         .dst_memory_layout = DST_MEMORY_LAYOUT_PITCH,
      });
      assert(!(launch_val & ~0x1fff));
      __push_immd(p, SUBC_NV90B5, NV90B5_LAUNCH_DMA, launch_val);
      queue->last_launch_dma_dw = p->end - 1;
      queue->last_launch_dma_val = launch_val;

      dst_addr += data_size;
      src += data_size;
      size -= data_size;

      if (disjoint) {
         queue->disjoint_unflushed_B += data_size;
         const uint32_t kick_B = nvk_shadow_kick_bytes();
         if (kick_B > 0 && queue->disjoint_unflushed_B >= kick_B) {
            result = nvk_upload_queue_flush_locked(dev, queue, NULL);
            if (result != VK_SUCCESS)
               return result;
            queue->dirty_all = true;
            queue->shadow_disjoint_batch = true;
            first_need_sync = queue->disable_pipeline;
         }
      }
   }

   return VK_SUCCESS;
}

VkResult
nvk_upload_queue_upload(struct nvk_device *dev,
                        struct nvk_upload_queue *queue,
                        uint64_t dst_addr,
                        const void *src, size_t size)
{
   VkResult result;

   simple_mtx_lock(&queue->mutex);
   result = nvk_upload_queue_upload_locked(dev, queue, dst_addr, src, size, false);
   simple_mtx_unlock(&queue->mutex);

   return result;
}

VkResult
nvk_upload_queue_upload_disjoint(struct nvk_device *dev,
                                 struct nvk_upload_queue *queue,
                                 uint64_t dst_addr,
                                 const void *src, size_t size)
{
   VkResult result;

   simple_mtx_lock(&queue->mutex);
   result = nvk_upload_queue_upload_locked(dev, queue, dst_addr, src, size, true);
   simple_mtx_unlock(&queue->mutex);

   return result;
}

static VkResult
nvk_upload_queue_fill_locked(struct nvk_device *dev,
                             struct nvk_upload_queue *queue,
                             uint64_t dst_addr, uint32_t data, size_t size)
{
   VkResult result;

   if (vk_device_is_lost(&dev->vk))
      return VK_ERROR_DEVICE_LOST;

   assert(dst_addr % 4 == 0);
   assert(size % 4 == 0);
   queue->shadow_disjoint_batch = false;

   while (size > 0) {
      const uint32_t cmd_size_dw = 14;
      if (queue->push.end + cmd_size_dw > queue->push.limit) {
         result = nvk_upload_queue_flush_locked(dev, queue, NULL);
         if (result != VK_SUCCESS)
            return result;
      }
      struct nv_push *p = &queue->push;

      const uint32_t max_dim = 1 << 17;
      uint32_t width_B, height;
      if (size > max_dim) {
         width_B = max_dim;
         height = MIN2(max_dim, size / width_B);
      } else {
         width_B = size;
         height = 1;
      }
      const uint64_t fill_B = (uint64_t)width_B * height;
      assert(fill_B <= size);

      P_MTHD(p, NV90B5, OFFSET_OUT_UPPER);
      P_NV90B5_OFFSET_OUT_UPPER(p, dst_addr >> 32);
      P_NV90B5_OFFSET_OUT_LOWER(p, dst_addr & 0xffffffff);
      P_NV90B5_PITCH_IN(p, width_B);
      P_NV90B5_PITCH_OUT(p, width_B);
      P_NV90B5_LINE_LENGTH_IN(p, width_B / 4);
      P_NV90B5_LINE_COUNT(p, height);

      P_IMMD(p, NV90B5, SET_REMAP_CONST_A, data);
      P_IMMD(p, NV90B5, SET_REMAP_COMPONENTS, {
         .dst_x = DST_X_CONST_A,
         .dst_y = DST_Y_CONST_A,
         .dst_z = DST_Z_CONST_A,
         .dst_w = DST_W_CONST_A,
         .component_size = COMPONENT_SIZE_FOUR,
         .num_src_components = NUM_SRC_COMPONENTS_ONE,
         .num_dst_components = NUM_DST_COMPONENTS_ONE,
      });

      const bool need_sync =
         nvk_upload_queue_check_and_mark_hazard(queue, dst_addr, fill_B);
      uint32_t launch_val;
      VA_NV90B5_LAUNCH_DMA(launch_val, {
         .data_transfer_type = need_sync ? DATA_TRANSFER_TYPE_NON_PIPELINED
                                         : DATA_TRANSFER_TYPE_PIPELINED,
         .multi_line_enable = height > 1,
         .flush_enable = queue->disable_pipeline ? FLUSH_ENABLE_TRUE
                                                 : FLUSH_ENABLE_FALSE,
         .src_memory_layout = SRC_MEMORY_LAYOUT_PITCH,
         .dst_memory_layout = DST_MEMORY_LAYOUT_PITCH,
         .remap_enable = REMAP_ENABLE_TRUE,
      });
      assert(!(launch_val & ~0x1fff));
      __push_immd(p, SUBC_NV90B5, NV90B5_LAUNCH_DMA, launch_val);
      queue->last_launch_dma_dw = p->end - 1;
      queue->last_launch_dma_val = launch_val;

      dst_addr += fill_B;
      size -= fill_B;
   }

   return VK_SUCCESS;
}

VkResult
nvk_upload_queue_fill(struct nvk_device *dev,
                      struct nvk_upload_queue *queue,
                      uint64_t dst_addr, uint32_t data, size_t size)
{
   VkResult result;

   simple_mtx_lock(&queue->mutex);
   result = nvk_upload_queue_fill_locked(dev, queue, dst_addr, data, size);
   simple_mtx_unlock(&queue->mutex);

   return result;
}

VkResult
nvk_upload_queue_copy_va(struct nvk_device *dev,
                         struct nvk_upload_queue *queue,
                         uint64_t dst_addr, uint64_t src_addr,
                         size_t size, bool disjoint)
{
   VkResult result = VK_SUCCESS;

   simple_mtx_lock(&queue->mutex);
   if (vk_device_is_lost(&dev->vk)) {
      result = VK_ERROR_DEVICE_LOST;
      goto out;
   }
   assert(dst_addr % 4 == 0);
   assert(src_addr % 4 == 0);
   assert(size % 4 == 0);

   bool first_need_sync;
   if (disjoint) {
      if (!queue->shadow_disjoint_batch) {
         first_need_sync = queue->disable_pipeline ? true : (queue->last_launch_dma_dw != NULL);
         queue->shadow_disjoint_batch = true;
         queue->dirty_all = true;
      } else {
         first_need_sync = queue->disable_pipeline;
      }
   } else {
      queue->shadow_disjoint_batch = false;
      first_need_sync = nvk_upload_queue_check_and_mark_hazard(queue, dst_addr, size);
   }
   while (size > 0) {
      const uint32_t cmd_size_dw = 12;
      if (queue->push.end + cmd_size_dw > queue->push.limit) {
         result = nvk_upload_queue_flush_locked(dev, queue, NULL);
         if (result != VK_SUCCESS)
            goto out;
         first_need_sync = queue->disable_pipeline;
      }
      struct nv_push *p = &queue->push;
      const uint32_t data_size = (uint32_t)MIN2(size, (size_t)(1U << 17));

      P_MTHD(p, NV90B5, OFFSET_IN_UPPER);
      P_NV90B5_OFFSET_IN_UPPER(p, src_addr >> 32);
      P_NV90B5_OFFSET_IN_LOWER(p, src_addr & 0xffffffff);
      P_NV90B5_OFFSET_OUT_UPPER(p, dst_addr >> 32);
      P_NV90B5_OFFSET_OUT_LOWER(p, dst_addr & 0xffffffff);
      P_NV90B5_PITCH_IN(p, data_size);
      P_NV90B5_PITCH_OUT(p, data_size);
      P_NV90B5_LINE_LENGTH_IN(p, data_size);
      P_NV90B5_LINE_COUNT(p, 1);

      const bool need_sync = first_need_sync;
      first_need_sync = queue->disable_pipeline;
      uint32_t launch_val;
      VA_NV90B5_LAUNCH_DMA(launch_val, {
         .data_transfer_type = need_sync ? DATA_TRANSFER_TYPE_NON_PIPELINED
                                         : DATA_TRANSFER_TYPE_PIPELINED,
         .multi_line_enable = MULTI_LINE_ENABLE_FALSE,
         .flush_enable = queue->disable_pipeline ? FLUSH_ENABLE_TRUE
                                                 : FLUSH_ENABLE_FALSE,
         .src_memory_layout = SRC_MEMORY_LAYOUT_PITCH,
         .dst_memory_layout = DST_MEMORY_LAYOUT_PITCH,
      });
      assert(!(launch_val & ~0x1fff));
      __push_immd(p, SUBC_NV90B5, NV90B5_LAUNCH_DMA, launch_val);
      queue->last_launch_dma_dw = p->end - 1;
      queue->last_launch_dma_val = launch_val;

      src_addr += data_size;
      dst_addr += data_size;
      size -= data_size;
   }

out:
   simple_mtx_unlock(&queue->mutex);
   return result;
}
