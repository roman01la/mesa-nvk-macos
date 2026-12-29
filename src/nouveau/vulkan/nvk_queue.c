/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "nvk_queue.h"

#include "nvk_buffer.h"
#include "nvk_cmd_buffer.h"
#include "nvk_device.h"
#include "nvk_image.h"
#include "nvk_physical_device.h"
#include "nvk_rust.h"
#ifdef __APPLE__
#include "nvkmd/nvgpu/nvkmd_nvgpu.h"
#endif
#include "vk_sync.h"
#include "util/os_time.h"
#include "util/u_memory.h"
#include "nv_push.h"

#include "nv_push_cl9039.h"
#include "nv_push_cl9097.h"
#include "nv_push_cl90b5.h"
#include "nv_push_cla097.h"
#include "nv_push_cla0c0.h"
#include "cla1c0.h"
#include "nv_push_clc3c0.h"
#include "nv_push_clc397.h"

static VkResult
nvk_queue_push(struct nvk_queue *queue, const struct nv_push *push);

static void
nvk_queue_heap_state_init(struct nvk_queue_heap_state *qhs)
{
   memset(qhs, 0, sizeof(*qhs));
}

static void
nvk_queue_heap_state_finish(struct nvk_device *dev,
                            struct nvk_queue_heap_state *qhs)
{ }

static VkResult
nvk_queue_heap_state_bind_image_heap(struct nvk_queue *queue,
                                     struct nvk_queue_heap_state *qhs,
                                     uint64_t image_heap_addr,
                                     uint32_t image_count,
                                     enum nvk_cmd_push_bind_types bind_type)
{
   /* We can't actually set a size of 0 but we can set a NULL address */
   if (image_heap_addr == 0 || image_count == 0) {
      image_heap_addr = 0;
      image_count = 1;
   }

   const bool need_compute_bind = qhs->cs.image_heap_addr != image_heap_addr ||
                                  qhs->cs.image_count != image_count;
   const bool need_gfx_bind = qhs->gfx.image_heap_addr != image_heap_addr ||
                              qhs->gfx.image_count != image_count;

   /* If the heap is already bound, there's nothing to do */
   if (!need_compute_bind && !need_gfx_bind)
      return VK_SUCCESS;

   /* If we do not have 3D or Compute, there is also nothing to do */
   if (!(queue->engines & (NVKMD_ENGINE_3D | NVKMD_ENGINE_COMPUTE)))
      return VK_SUCCESS;

   uint32_t push_data[16];
   struct nv_push push;
   nv_push_init(&push, push_data, 16,
                nvk_queue_subchannels_from_engines(queue->engines));
   struct nv_push *p = &push;

   if (queue->engines & NVKMD_ENGINE_COMPUTE &&
       bind_type & NVK_CMD_PUSH_BIND_COMPUTE && need_compute_bind) {
      P_MTHD(p, NVA0C0, SET_TEX_HEADER_POOL_A);
      P_NVA0C0_SET_TEX_HEADER_POOL_A(p, image_heap_addr >> 32);
      P_NVA0C0_SET_TEX_HEADER_POOL_B(p, image_heap_addr);
      P_NVA0C0_SET_TEX_HEADER_POOL_C(p, image_count - 1);
      P_IMMD(p, NVA0C0, INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, {
         .lines = LINES_ALL
      });

      qhs->cs.image_heap_addr = image_heap_addr;
      qhs->cs.image_count = image_count;
   }

   if (queue->engines & NVKMD_ENGINE_3D &&
       bind_type & NVK_CMD_PUSH_BIND_GRAPHICS && need_gfx_bind) {
      P_MTHD(p, NV9097, SET_TEX_HEADER_POOL_A);
      P_NV9097_SET_TEX_HEADER_POOL_A(p, image_heap_addr >> 32);
      P_NV9097_SET_TEX_HEADER_POOL_B(p, image_heap_addr);
      P_NV9097_SET_TEX_HEADER_POOL_C(p, image_count - 1);
      P_IMMD(p, NV9097, INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, {
         .lines = LINES_ALL
      });

      qhs->gfx.image_heap_addr = image_heap_addr;
      qhs->gfx.image_count = image_count;
   }

   return nvk_queue_push(queue, p);
}

static VkResult
nvk_queue_heap_state_bind_sampler_heap(struct nvk_queue *queue,
                                       struct nvk_queue_heap_state *qhs,
                                       uint64_t sampler_heap_addr,
                                       uint32_t sampler_count,
                                       enum nvk_cmd_push_bind_types bind_type)
{
   /* We can't actually set a size of 0 but we can set a NULL address */
   if (sampler_heap_addr == 0 || sampler_count == 0) {
      sampler_heap_addr = 0;
      sampler_count = 1;
   }

   const bool need_compute_bind = qhs->cs.sampler_heap_addr != sampler_heap_addr ||
                                  qhs->cs.sampler_count != sampler_count;

   const bool need_gfx_bind = qhs->gfx.sampler_heap_addr != sampler_heap_addr ||
                              qhs->gfx.sampler_count != sampler_count;

   /* If the heap is already bound, there's nothing to do */
   if (!need_compute_bind && !need_gfx_bind)
      return VK_SUCCESS;

   /* If we do not have 3D or Compute, there is also nothing to do */
   if (!(queue->engines & (NVKMD_ENGINE_3D | NVKMD_ENGINE_COMPUTE)))
      return VK_SUCCESS;

   uint32_t push_data[16];
   struct nv_push push;
   nv_push_init(&push, push_data, 16,
                nvk_queue_subchannels_from_engines(queue->engines));
   struct nv_push *p = &push;

   if (queue->engines & NVKMD_ENGINE_COMPUTE &&
       bind_type & NVK_CMD_PUSH_BIND_COMPUTE && need_compute_bind) {
      P_MTHD(p, NVA0C0, SET_TEX_SAMPLER_POOL_A);
      P_NVA0C0_SET_TEX_SAMPLER_POOL_A(p, sampler_heap_addr >> 32);
      P_NVA0C0_SET_TEX_SAMPLER_POOL_B(p, sampler_heap_addr);
      P_NVA0C0_SET_TEX_SAMPLER_POOL_C(p, sampler_count - 1);
      P_IMMD(p, NVA0C0, INVALIDATE_SAMPLER_CACHE_NO_WFI, {
         .lines = LINES_ALL
      });

      qhs->cs.sampler_heap_addr = sampler_heap_addr;
      qhs->cs.sampler_count = sampler_count;
   }

   if (queue->engines & NVKMD_ENGINE_3D &&
       bind_type & NVK_CMD_PUSH_BIND_GRAPHICS && need_gfx_bind) {
      P_MTHD(p, NV9097, SET_TEX_SAMPLER_POOL_A);
      P_NV9097_SET_TEX_SAMPLER_POOL_A(p, sampler_heap_addr >> 32);
      P_NV9097_SET_TEX_SAMPLER_POOL_B(p, sampler_heap_addr);
      P_NV9097_SET_TEX_SAMPLER_POOL_C(p, sampler_count - 1);
      P_IMMD(p, NV9097, INVALIDATE_SAMPLER_CACHE_NO_WFI, {
         .lines = LINES_ALL
      });

      qhs->gfx.sampler_heap_addr = sampler_heap_addr;
      qhs->gfx.sampler_count = sampler_count;
   }

   return nvk_queue_push(queue, p);
}

static VkResult
nvk_queue_heap_state_bind_dev_heaps(struct nvk_queue *queue,
                                    enum nvk_cmd_push_bind_types bind_type)
{
   struct nvk_device *dev = nvk_queue_device(queue);
   VkResult result;

   const uint64_t image_heap_addr =
      nvk_descriptor_table_base_address(&dev->images);
   const uint32_t image_count =
      nvk_descriptor_table_alloc_count(&dev->images);

   const uint64_t sampler_heap_addr =
      nvk_descriptor_table_base_address(&dev->samplers);
   const uint32_t sampler_count =
      nvk_descriptor_table_alloc_count(&dev->samplers);

   result = nvk_queue_heap_state_bind_image_heap(queue,
                                                 &queue->heap_state,
                                                 image_heap_addr,
                                                 image_count,
                                                 bind_type);
   if (result != VK_SUCCESS)
      return result;

   result = nvk_queue_heap_state_bind_sampler_heap(queue,
                                                   &queue->heap_state,
                                                   sampler_heap_addr,
                                                   sampler_count,
                                                   bind_type);
   if (result != VK_SUCCESS)
      return result;

   return VK_SUCCESS;
}

/* macOS unmaps a BO immediately at its last unref. Keep the previous
 * scratch allocation mapped until this queue has executed its replacement
 * state. Independent queues can switch at different points in time. */
struct nvk_retired_slm {
   struct nvk_retired_slm *next;
   struct nvkmd_mem *mem;
   uint64_t point;
};

static void
nvk_queue_slm_reap(struct nvk_queue_slm_state *qss, uint64_t completed)
{
   struct nvk_retired_slm **link = &qss->retired;
   while (*link) {
      struct nvk_retired_slm *old = *link;
      if (old->point > completed) {
         link = &old->next;
         continue;
      }
      *link = old->next;
      nvkmd_mem_unref(old->mem);
      FREE(old);
   }
}

static void
nvk_queue_slm_state_init(struct nvk_queue_slm_state *qss)
{
   memset(qss, 0, sizeof(*qss));

   /* Set something bogus to force it to flush on the first set */
   qss->bytes_per_warp = -1;
   qss->bytes_per_tpc = -1;
}

static void
nvk_queue_slm_state_finish(struct nvk_device *dev,
                           struct nvk_queue_slm_state *qss)
{
   nvk_queue_slm_reap(qss, UINT64_MAX);
   if (qss->mem)
      nvkmd_mem_unref(qss->mem);
}

static VkResult
nvk_queue_slm_state_update(struct nvk_queue *queue,
                           struct nvk_queue_slm_state *qss)
{
   struct nvk_device *dev = nvk_queue_device(queue);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);

   struct nvkmd_mem *mem;
   uint32_t bytes_per_warp, bytes_per_tpc;
   if (qss->retired) {
      uint64_t completed;
      VkResult result = vk_sync_get_value(&dev->vk, queue->push_stream.sync, &completed);
      if (result != VK_SUCCESS)
         return result;
      nvk_queue_slm_reap(qss, completed);
   }

   mem = nvk_slm_area_get_mem_ref(&dev->slm, &bytes_per_warp, &bytes_per_tpc);
   if (qss->mem == mem &&
       qss->bytes_per_warp == bytes_per_warp &&
       qss->bytes_per_tpc == bytes_per_tpc) {
      /* No change */
      if (mem)
         nvkmd_mem_unref(mem);
      return VK_SUCCESS;
   }

   if (qss->mem) {
#ifdef __APPLE__
      struct nvk_retired_slm *old = CALLOC_STRUCT(nvk_retired_slm);
      if (!old) {
         if (mem)
            nvkmd_mem_unref(mem);
         return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      old->mem = qss->mem;
      old->point = queue->push_stream.next_time_point;
      old->next = qss->retired;
      qss->retired = old;
      if (getenv("NVGPU_TRACE_SLM"))
         fprintf(stderr, "[slm] queue=%u replace=%llu size=%llu point=%llu\n",
                 queue->vk.queue_family_index, (unsigned long long)qss->mem->size_B,
                 (unsigned long long)(mem ? mem->size_B : 0), (unsigned long long)old->point);
#else
      nvkmd_mem_unref(qss->mem);
#endif
   }
   qss->mem = mem;
   qss->bytes_per_warp = bytes_per_warp;
   qss->bytes_per_tpc = bytes_per_tpc;

   uint32_t push_data[64];
   struct nv_push push;
   nv_push_init(&push, push_data, 64,
                nvk_queue_subchannels_from_engines(queue->engines));
   struct nv_push *p = &push;

   if (qss->mem) {
      const uint64_t slm_addr = qss->mem->va->addr;
      const uint64_t slm_size = qss->mem->size_B;
      const uint64_t slm_per_warp = qss->bytes_per_warp;
      const uint64_t slm_per_tpc = qss->bytes_per_tpc;
      assert(!(slm_per_tpc & 0x7fff));

      if (queue->engines & NVKMD_ENGINE_COMPUTE) {
         P_MTHD(p, NVA0C0, SET_SHADER_LOCAL_MEMORY_A);
         P_NVA0C0_SET_SHADER_LOCAL_MEMORY_A(p, slm_addr >> 32);
         P_NVA0C0_SET_SHADER_LOCAL_MEMORY_B(p, slm_addr);

         P_MTHD(p, NVA0C0, SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A);
         P_NVA0C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A(p, slm_per_tpc >> 32);
         P_NVA0C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_B(p, slm_per_tpc);
         P_NVA0C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_C(p, 0xff);

         if (pdev->info.cls_compute < VOLTA_COMPUTE_A) {
            P_MTHD(p, NVA0C0, SET_SHADER_LOCAL_MEMORY_THROTTLED_A);
            P_NVA0C0_SET_SHADER_LOCAL_MEMORY_THROTTLED_A(p, slm_per_tpc >> 32);
            P_NVA0C0_SET_SHADER_LOCAL_MEMORY_THROTTLED_B(p, slm_per_tpc);
            P_NVA0C0_SET_SHADER_LOCAL_MEMORY_THROTTLED_C(p, 0xff);
         }
      }

      if (queue->engines & NVKMD_ENGINE_3D) {
         P_MTHD(p, NV9097, SET_SHADER_LOCAL_MEMORY_A);
         P_NV9097_SET_SHADER_LOCAL_MEMORY_A(p, slm_addr >> 32);
         P_NV9097_SET_SHADER_LOCAL_MEMORY_B(p, slm_addr);
         P_NV9097_SET_SHADER_LOCAL_MEMORY_C(p, slm_size >> 32);
         P_NV9097_SET_SHADER_LOCAL_MEMORY_D(p, slm_size);
         P_NV9097_SET_SHADER_LOCAL_MEMORY_E(p, slm_per_warp);
      }
   }

   return nvk_queue_push(queue, p);
}

static VkResult
nvk_queue_submit_bind(struct nvk_queue *queue,
                      struct vk_queue_submit *submit)
{
   VkResult result;

   result = nvkmd_ctx_wait(queue->bind_ctx, &queue->vk.base,
                           submit->wait_count, submit->waits);
   if (result != VK_SUCCESS)
      return result;

   for (uint32_t i = 0; i < submit->buffer_bind_count; i++) {
      result = nvk_queue_buffer_bind(queue, &submit->buffer_binds[i]);
      if (result != VK_SUCCESS)
         return result;
   }

   for (uint32_t i = 0; i < submit->image_bind_count; i++) {
      result = nvk_queue_image_bind(queue, &submit->image_binds[i]);
      if (result != VK_SUCCESS)
         return result;
   }

   for (uint32_t i = 0; i < submit->image_opaque_bind_count; i++) {
      result = nvk_queue_image_opaque_bind(queue, &submit->image_opaque_binds[i]);
      if (result != VK_SUCCESS)
         return result;
   }

   result = nvkmd_ctx_signal(queue->bind_ctx, &queue->vk.base,
                             submit->signal_count, submit->signals);
   if (result != VK_SUCCESS)
      return result;

   return VK_SUCCESS;
}

static VkResult
nvk_queue_exec_cmd_buffer(struct nvk_queue *queue,
                          struct nvk_cmd_buffer *cmd
#ifdef __APPLE__
                          , bool *need_push_sync
#endif
                          )
{
   VkResult result = VK_SUCCESS;

   const uint32_t max_execs =
      util_dynarray_num_elements(&cmd->pushes, struct nvk_cmd_push);
   STACK_ARRAY(struct nvkmd_ctx_exec, execs, max_execs);
   uint32_t exec_count = 0;
#ifdef __APPLE__
   uint64_t push_pb_bytes = 0;
#endif

   util_dynarray_foreach(&cmd->pushes, struct nvk_cmd_push, push) {
      /* If the next nvk_cmd_push isn't an actual push, flush out the
       * currently queued execs.
       */
      if (push->type != NVK_CMD_PUSH_PUSH && exec_count > 0) {
         result = nvkmd_ctx_exec(queue->exec_ctx, &queue->vk.base,
                                 exec_count, execs);
         if (result != VK_SUCCESS)
            goto fail;

         exec_count = 0;
      }

      switch (push->type) {
      case NVK_CMD_PUSH_PUSH:
         if (push->range > 0) {
            bool no_prefetch = push->no_prefetch;
#ifdef __APPLE__
            push_pb_bytes += push->range;
            if (need_push_sync && *need_push_sync) {
               no_prefetch = true;
               *need_push_sync = false;
            }
#endif
            execs[exec_count++] = (struct nvkmd_ctx_exec) {
               .addr = push->addr,
               .size_B = push->range,
               .incomplete = push->incomplete,
               .no_prefetch = no_prefetch,
            };
         }
         break;

      case NVK_CMD_PUSH_BIND_DEVICE_HEAPS:
         result = nvk_queue_heap_state_bind_dev_heaps(queue, push->bind_type);
         if (result != VK_SUCCESS)
            goto fail;
         break;

      case NVK_CMD_PUSH_BIND_IMAGE_HEAP:
         result = nvk_queue_heap_state_bind_image_heap(
            queue, &queue->heap_state, push->addr,
            push->range / NVK_TEXTURE_HEADER_SIZE, push->bind_type);
         if (result != VK_SUCCESS)
            goto fail;
         break;

      case NVK_CMD_PUSH_BIND_SAMPLER_HEAP:
         result = nvk_queue_heap_state_bind_sampler_heap(
            queue, &queue->heap_state, push->addr,
            push->range / NVK_SAMPLER_HEADER_SIZE, push->bind_type);
         if (result != VK_SUCCESS)
            goto fail;
         break;

      default:
         UNREACHABLE("Invalid push type");
      }
   }

   if (exec_count > 0) {
      result = nvkmd_ctx_exec(queue->exec_ctx, &queue->vk.base,
                              exec_count, execs);
   }

#ifdef __APPLE__
   if (push_pb_bytes > 0 && !nvk_cmd_push_vram_enabled())
      nvkmd_nvgpu_diag_record_push_pb(push_pb_bytes);
#endif

fail:
   STACK_ARRAY_FINISH(execs);
   return result;
}

#ifdef __APPLE__
static int s_q_prof_submit = -1;
static inline bool q_prof_submit_on(void) {
   if (unlikely(s_q_prof_submit < 0)) {
      const char *v = getenv("NVK_PROFILE_SUBMIT");
      s_q_prof_submit = (v && v[0] == '1') ? 1 : 0;
   }
   return s_q_prof_submit != 0;
}
static simple_mtx_t g_q_prof_mtx = SIMPLE_MTX_INITIALIZER;
static int64_t g_q_prof_t0;
static uint64_t g_q_prof_submits, g_q_prof_cbs;
static uint64_t g_q_prof_promo_ns, g_q_prof_shadow_ns, g_q_prof_desc_ns;
static uint64_t g_q_prof_cmdup_ns, g_q_prof_upflush_ns, g_q_prof_waitup_ns;
static uint64_t g_q_prof_waitapp_ns, g_q_prof_exec_ns, g_q_prof_sig_ns;

static VkResult
nvk_shadow_upload_cb(void *ctx, uint64_t dst_gpu_va,
                     const void *src_host_ptr, size_t size_B)
{
   struct nvk_device *dev = ctx;
   return nvk_upload_queue_upload_disjoint(dev, &dev->upload, dst_gpu_va, src_host_ptr, size_B);
}

static VkResult
nvk_shadow_sync_cb(void *ctx)
{
   struct nvk_device *dev = ctx;
   return nvk_upload_queue_sync(dev, &dev->upload);
}

struct nvk_promote_cb_ctx {
   struct nvk_device *dev;
   struct nvk_queue *queue;
};

static VkResult
nvk_promote_queue_sync_cb(void *ctx)
{
   struct nvk_promote_cb_ctx *p = ctx;
   struct nvk_queue *others[16];
   uint32_t other_cnt = 0;

   simple_mtx_lock(&p->dev->wsi_blit_queue_mtx);
   list_for_each_entry(struct vk_queue, iter, &p->dev->vk.queues, link) {
      struct nvk_queue *q = container_of(iter, struct nvk_queue, vk);
      if (q == p->queue)
         continue;
      if (other_cnt >= ARRAY_SIZE(others)) {
         simple_mtx_unlock(&p->dev->wsi_blit_queue_mtx);
         return VK_NOT_READY;
      }
      others[other_cnt++] = q;
   }
   simple_mtx_unlock(&p->dev->wsi_blit_queue_mtx);

   for (uint32_t i = 0; i < other_cnt; i++) {
      if (others[i]->exec_ctx) {
         VkResult r = nvkmd_nvgpu_ctx_wait_idle_timeout(others[i]->exec_ctx, 2U);
         if (r != VK_SUCCESS)
            return r;
      }
      if (others[i]->bind_ctx) {
         VkResult r = nvkmd_nvgpu_ctx_wait_idle_timeout(others[i]->bind_ctx, 0U);
         if (r != VK_SUCCESS)
            return r;
      }
   }

   VkResult r = nvkmd_ctx_sync(p->queue->exec_ctx, &p->queue->vk.base);
   if (r != VK_SUCCESS)
      return r;

   return nvk_upload_queue_sync(p->dev, &p->dev->upload);
}

static VkResult
nvk_promote_upload_cb(void *ctx, uint64_t dst_va,
                      const void *src, size_t sz)
{
   struct nvk_promote_cb_ctx *p = ctx;
   return nvk_upload_queue_upload_disjoint(p->dev, &p->dev->upload, dst_va, src, sz);
}

static VkResult
nvk_promote_sync_cb(void *ctx)
{
   struct nvk_promote_cb_ctx *p = ctx;
   return nvk_upload_queue_sync(p->dev, &p->dev->upload);
}
#endif

static VkResult
nvk_queue_submit_exec_locked(struct nvk_queue *queue,
                             struct vk_queue_submit *submit
#ifdef __APPLE__
                             , uint64_t d_promo
#endif
                             )
{
   struct nvk_device *dev = nvk_queue_device(queue);
   VkResult result;
#ifdef __APPLE__
   const bool prof = q_prof_submit_on();
   int64_t t_a = 0, t_b = 0;
   uint64_t d_shadow = 0, d_desc = 0, d_cmdup = 0;
   uint64_t d_upflush = 0, d_waitup = 0, d_waitapp = 0, d_exec = 0, d_sig = 0;
#endif

#ifdef __APPLE__
   bool need_push_sync = false;
   bool ring_batched = false;
#endif
   if (submit->command_buffer_count > 0) {
      nvk_descriptor_table_flush_map(dev, &dev->images);
      nvk_descriptor_table_flush_map(dev, &dev->samplers);
      nvk_heap_flush_maps(dev, &dev->shader_heap);
      assert(dev->event_heap.arena.mem_flags & NVKMD_MEM_COHERENT);

      result = nvk_queue_slm_state_update(queue, &queue->slm_state);
      if (result != VK_SUCCESS)
         return result;

#ifdef __APPLE__
      nvkmd_nvgpu_note_queue_submit(dev->nvkmd);

      const bool is_wsi_blit = (queue == dev->wsi_blit_queue);
      bool uploaded_any_cmd_mem = false;
      bool uploaded_push_vram = false;
      if (!is_wsi_blit) {
         if (prof) t_a = os_time_get_nano();
         result = nvkmd_nvgpu_sync_shadow_buffers(dev->nvkmd,
                                                  nvk_shadow_upload_cb,
                                                  nvk_shadow_sync_cb,
                                                  dev);
         if (prof) d_shadow = (uint64_t)(os_time_get_nano() - t_a);
         if (result != VK_SUCCESS)
            return result;

         if (prof) t_a = os_time_get_nano();
         result = nvk_device_flush_vram_desc_pools(dev);
         if (prof) d_desc = (uint64_t)(os_time_get_nano() - t_a);
         if (result != VK_SUCCESS)
            return result;
      }

      if (nvk_cmd_upload_vram_enabled() || nvk_cmd_push_vram_enabled()) {
         if (prof) t_a = os_time_get_nano();
         for (unsigned i = 0; i < submit->command_buffer_count; i++) {
            struct nvk_cmd_buffer *cmd =
               container_of(submit->command_buffers[i], struct nvk_cmd_buffer, vk);
            util_dynarray_foreach(&cmd->upload_mems, struct nvk_cmd_mem *, pcm) {
               struct nvk_cmd_mem *cm = *pcm;
               if (cm && cm->staging_mem != NULL && cm->used_B > cm->synced_B) {
                  const uint32_t off = cm->synced_B & ~15U;
                  const uint32_t end = MIN2((uint32_t)NVK_CMD_MEM_SIZE, align(cm->used_B, 16));
                  if (end > off) {
                     result = nvk_upload_queue_copy_va(dev, &dev->upload,
                                                       cm->mem->va->addr + cm->mem_offset_B + off,
                                                       cm->staging_mem->va->addr + cm->mem_offset_B + off,
                                                       end - off, true);
                     if (result != VK_SUCCESS)
                        return result;
                     if (cm->is_push) {
                        nvkmd_nvgpu_diag_record_push_up(end - off);
                        uploaded_push_vram = true;
                     } else {
                        nvkmd_nvgpu_diag_record_cmd_up(end - off);
                     }
                     uploaded_any_cmd_mem = true;
                     cm->synced_B = cm->used_B;
                  }
               }
            }
         }
         if (prof) d_cmdup = (uint64_t)(os_time_get_nano() - t_a);
      }

      if (!is_wsi_blit || uploaded_any_cmd_mem) {
         if (prof) t_a = os_time_get_nano();
         if (!is_wsi_blit) {
            nvkmd_nvgpu_ring_batch_begin(dev->nvkmd);
            ring_batched = true;
         }
#endif
      uint64_t upload_time_point;
      result = nvk_upload_queue_flush(dev, &dev->upload, &upload_time_point);
#ifdef __APPLE__
         if (prof) d_upflush = (uint64_t)(os_time_get_nano() - t_a);
#endif
      if (result != VK_SUCCESS) {
#ifdef __APPLE__
         if (ring_batched)
            nvkmd_nvgpu_ring_batch_end(dev->nvkmd);
#endif
         return result;
      }

      if (upload_time_point > 0
#ifdef __APPLE__
          && upload_time_point > queue->last_waited_upload_tp
#endif
          ) {
#ifdef __APPLE__
         if (prof) t_a = os_time_get_nano();
#endif
         struct vk_sync_wait wait = {
            .sync = dev->upload.stream.sync,
            .stage_mask = ~0,
            .wait_value = upload_time_point,
         };
         result = nvkmd_ctx_wait(queue->exec_ctx, &queue->vk.base, 1, &wait);
#ifdef __APPLE__
         if (prof) d_waitup = (uint64_t)(os_time_get_nano() - t_a);
         if (result == VK_SUCCESS) {
            queue->last_waited_upload_tp = upload_time_point;
            if (uploaded_push_vram)
               need_push_sync = true;
         }
#endif
         if (result != VK_SUCCESS) {
#ifdef __APPLE__
            if (ring_batched)
               nvkmd_nvgpu_ring_batch_end(dev->nvkmd);
#endif
            return result;
         }
      }
#ifdef __APPLE__
      }
#endif
   }

#ifdef __APPLE__
   if (prof) t_a = os_time_get_nano();
#endif
   result = nvkmd_ctx_wait(queue->exec_ctx, &queue->vk.base,
                           submit->wait_count, submit->waits);
#ifdef __APPLE__
   if (prof) d_waitapp = (uint64_t)(os_time_get_nano() - t_a);
#endif
   if (result != VK_SUCCESS) {
#ifdef __APPLE__
      if (ring_batched)
         nvkmd_nvgpu_ring_batch_end(dev->nvkmd);
#endif
      return result;
   }

#ifdef __APPLE__
   if (prof) t_a = os_time_get_nano();
#endif
   if (submit->command_buffer_count > 0 &&
       (queue->engines & (NVKMD_ENGINE_3D | NVKMD_ENGINE_COMPUTE))) {
      const uint64_t cur_sh_gen =
         __atomic_load_n(&dev->shader_heap.dirty_gen, __ATOMIC_ACQUIRE);
      if (unlikely(cur_sh_gen != queue->last_shader_heap_gen)) {
         uint32_t sh_push_data[6];
         struct nv_push sh_push;
         nv_push_init(&sh_push, sh_push_data, ARRAY_SIZE(sh_push_data),
                      nvk_queue_subchannels_from_engines(queue->engines));
         struct nv_push *sp = &sh_push;
         if (queue->engines & NVKMD_ENGINE_COMPUTE) {
            P_IMMD(sp, NVA0C0, INVALIDATE_SHADER_CACHES, {
               .instruction = INSTRUCTION_TRUE,
               .constant = CONSTANT_TRUE,
            });
         } else {
            P_IMMD(sp, NVA097, INVALIDATE_SHADER_CACHES, {
               .instruction = INSTRUCTION_TRUE,
               .constant = CONSTANT_TRUE,
            });
         }
         result = nvk_queue_push(queue, sp);
         if (result != VK_SUCCESS) {
#ifdef __APPLE__
            if (ring_batched)
               nvkmd_nvgpu_ring_batch_end(dev->nvkmd);
#endif
            return result;
         }
         queue->last_shader_heap_gen = cur_sh_gen;
      }
   }

   if (submit->command_buffer_count > 0 && nvk_opt_lazy_cb_inv_enabled() &&
       (queue->engines & (NVKMD_ENGINE_3D | NVKMD_ENGINE_COMPUTE))) {
      const uint64_t cur_img_gen =
         __atomic_load_n(&dev->images.dirty_gen, __ATOMIC_ACQUIRE);
      const uint64_t cur_smp_gen =
         __atomic_load_n(&dev->samplers.dirty_gen, __ATOMIC_ACQUIRE);
      const uint64_t dev_img_va = nvk_descriptor_table_base_address(&dev->images);
      const uint64_t dev_smp_va = nvk_descriptor_table_base_address(&dev->samplers);

      const bool cs_dirty =
         (queue->engines & NVKMD_ENGINE_COMPUTE) &&
         (cur_img_gen != queue->last_cs_images_gen ||
          cur_smp_gen != queue->last_cs_samplers_gen ||
          (queue->heap_state.cs.image_heap_addr != 0 &&
           queue->heap_state.cs.image_heap_addr != dev_img_va) ||
          (queue->heap_state.cs.sampler_heap_addr != 0 &&
           queue->heap_state.cs.sampler_heap_addr != dev_smp_va));
      const bool gfx_dirty =
         (queue->engines & NVKMD_ENGINE_3D) &&
         (cur_img_gen != queue->last_gfx_images_gen ||
          cur_smp_gen != queue->last_gfx_samplers_gen ||
          (queue->heap_state.gfx.image_heap_addr != 0 &&
           queue->heap_state.gfx.image_heap_addr != dev_img_va) ||
          (queue->heap_state.gfx.sampler_heap_addr != 0 &&
           queue->heap_state.gfx.sampler_heap_addr != dev_smp_va));

      if (unlikely(cs_dirty || gfx_dirty)) {
         bool any_cs = false, any_gfx = false;
         for (unsigned i = 0; i < submit->command_buffer_count; i++) {
            struct nvk_cmd_buffer *cmd =
               container_of(submit->command_buffers[i], struct nvk_cmd_buffer, vk);
            if (cmd->used_compute) any_cs = true;
            if (cmd->used_graphics) any_gfx = true;
         }
         uint32_t push_data[12];
         struct nv_push push;
         nv_push_init(&push, push_data, ARRAY_SIZE(push_data),
                      nvk_queue_subchannels_from_engines(queue->engines));
         struct nv_push *p = &push;

         if (any_cs && cs_dirty) {
            const bool custom_img = queue->heap_state.cs.image_heap_addr != 0 &&
                                    queue->heap_state.cs.image_heap_addr != dev_img_va;
            const bool custom_smp = queue->heap_state.cs.sampler_heap_addr != 0 &&
                                    queue->heap_state.cs.sampler_heap_addr != dev_smp_va;
            if (cur_smp_gen != queue->last_cs_samplers_gen || custom_smp) {
               P_IMMD(p, NVA0C0, INVALIDATE_SAMPLER_CACHE_NO_WFI, {
                  .lines = LINES_ALL,
               });
               queue->last_cs_samplers_gen = cur_smp_gen;
            }
            if (cur_img_gen != queue->last_cs_images_gen || custom_img) {
               P_IMMD(p, NVA0C0, INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, {
                  .lines = LINES_ALL,
               });
               queue->last_cs_images_gen = cur_img_gen;
            }
         }
         if (any_gfx && gfx_dirty) {
            const bool custom_img = queue->heap_state.gfx.image_heap_addr != 0 &&
                                    queue->heap_state.gfx.image_heap_addr != dev_img_va;
            const bool custom_smp = queue->heap_state.gfx.sampler_heap_addr != 0 &&
                                    queue->heap_state.gfx.sampler_heap_addr != dev_smp_va;
            if (cur_smp_gen != queue->last_gfx_samplers_gen || custom_smp) {
               P_IMMD(p, NV9097, INVALIDATE_SAMPLER_CACHE_NO_WFI, {
                  .lines = LINES_ALL,
               });
               queue->last_gfx_samplers_gen = cur_smp_gen;
            }
            if (cur_img_gen != queue->last_gfx_images_gen || custom_img) {
               P_IMMD(p, NV9097, INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, {
                  .lines = LINES_ALL,
               });
               queue->last_gfx_images_gen = cur_img_gen;
            }
         }
         if (nv_push_dw_count(p) > 0) {
            result = nvk_queue_push(queue, p);
            if (result != VK_SUCCESS) {
#ifdef __APPLE__
               if (ring_batched)
                  nvkmd_nvgpu_ring_batch_end(dev->nvkmd);
#endif
               return result;
            }
         }
      }
   }
   for (unsigned i = 0; i < submit->command_buffer_count; i++) {
      struct nvk_cmd_buffer *cmd =
         container_of(submit->command_buffers[i], struct nvk_cmd_buffer, vk);
      result = nvk_queue_exec_cmd_buffer(queue, cmd
#ifdef __APPLE__
                                         , &need_push_sync
#endif
                                         );
      if (result != VK_SUCCESS) {
#ifdef __APPLE__
         if (ring_batched)
            nvkmd_nvgpu_ring_batch_end(dev->nvkmd);
#endif
         return result;
      }
   }
#ifdef __APPLE__
   if (prof) d_exec = (uint64_t)(os_time_get_nano() - t_a);
   if (prof) t_a = os_time_get_nano();
#endif

   result = nvkmd_ctx_signal(queue->exec_ctx, &queue->vk.base,
                             submit->signal_count, submit->signals);
#ifdef __APPLE__
   if (ring_batched)
      nvkmd_nvgpu_ring_batch_end(dev->nvkmd);
   if (prof) {
      t_b = os_time_get_nano();
      d_sig = (uint64_t)(t_b - t_a);
      simple_mtx_lock(&g_q_prof_mtx);
      if (g_q_prof_t0 == 0) g_q_prof_t0 = t_b;
      g_q_prof_submits++;
      g_q_prof_cbs += submit->command_buffer_count;
      g_q_prof_promo_ns += d_promo;
      g_q_prof_shadow_ns += d_shadow;
      g_q_prof_desc_ns += d_desc;
      g_q_prof_cmdup_ns += d_cmdup;
      g_q_prof_upflush_ns += d_upflush;
      g_q_prof_waitup_ns += d_waitup;
      g_q_prof_waitapp_ns += d_waitapp;
      g_q_prof_exec_ns += d_exec;
      g_q_prof_sig_ns += d_sig;
      int64_t dt = t_b - g_q_prof_t0;
      if (dt >= 5000000000LL) {
         struct nvkmd_shadow_prof_stats sp;
         nvkmd_nvgpu_prof_shadow_take(&sp);
         double dt_s = (double)dt / 1e9;
         double tot_ms = (double)(g_q_prof_promo_ns + g_q_prof_shadow_ns + g_q_prof_desc_ns +
                                  g_q_prof_cmdup_ns + g_q_prof_upflush_ns + g_q_prof_waitup_ns +
                                  g_q_prof_waitapp_ns + g_q_prof_exec_ns + g_q_prof_sig_ns) / 1e6;
         fprintf(stderr,
                 "[nvk-prof-submit dt=%.2fs] sub=%llu cb=%llu tot=%.1fms (%.1f%% wall) | "
                 "sh=%.1fms(diff=%.1f m1=%.1f up=%.1f mpr=%.1f[%llu] sync=%.1f sp=%llu %.1fMiB sc=%.1fM par=%llu flt=%llu) "
                 "desc=%.1f cmdup=%.1f upfl=%.1f wup=%.1f wapp=%.1f exec=%.1f sig=%.1f promo=%.1f\n",
                 dt_s, (unsigned long long)g_q_prof_submits, (unsigned long long)g_q_prof_cbs,
                 tot_ms, 100.0 * tot_ms / (dt_s * 1000.0),
                 g_q_prof_shadow_ns / 1e6, sp.diff_ns / 1e6, sp.memcpy1_ns / 1e6,
                 sp.upload_fn_ns / 1e6, sp.mprotect_ns / 1e6, (unsigned long long)sp.mprotect_calls,
                 sp.sync_fn_ns / 1e6, (unsigned long long)sp.spans,
                 sp.bytes / (1024.0 * 1024.0),
                 (sp.diff_chunks * (double)nvkmd_nvgpu_shadow_chunk_kb()) / 1024.0,
                 (unsigned long long)sp.par_calls, (unsigned long long)sp.faults,
                 g_q_prof_desc_ns / 1e6, g_q_prof_cmdup_ns / 1e6, g_q_prof_upflush_ns / 1e6,
                 g_q_prof_waitup_ns / 1e6, g_q_prof_waitapp_ns / 1e6,
                 g_q_prof_exec_ns / 1e6, g_q_prof_sig_ns / 1e6, g_q_prof_promo_ns / 1e6);
         fprintf(stderr,
                 "[nvk-prof-gart] local_map=%.1fM small=%.1fM large=%.1fM promoted=%.1fM shared=%.1fM\n",
                 sp.gart_local_map_B / (1024.0 * 1024.0),
                 sp.gart_small_B / (1024.0 * 1024.0),
                 sp.gart_large_B / (1024.0 * 1024.0),
                 sp.gart_promoted_B / (1024.0 * 1024.0),
                 sp.gart_shared_B / (1024.0 * 1024.0));
         fflush(stderr);
         g_q_prof_t0 = t_b;
         g_q_prof_submits = g_q_prof_cbs = 0;
         g_q_prof_promo_ns = g_q_prof_shadow_ns = g_q_prof_desc_ns = 0;
         g_q_prof_cmdup_ns = g_q_prof_upflush_ns = g_q_prof_waitup_ns = 0;
         g_q_prof_waitapp_ns = g_q_prof_exec_ns = g_q_prof_sig_ns = 0;
      }
      simple_mtx_unlock(&g_q_prof_mtx);
   }
#endif
   if (result != VK_SUCCESS)
      return result;

   return VK_SUCCESS;
}

static VkResult
nvk_queue_submit_exec(struct nvk_queue *queue,
                      struct vk_queue_submit *submit)
{
#ifdef __APPLE__
   struct nvk_device *dev = nvk_queue_device(queue);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   uint64_t d_promo = 0;

   if (submit->command_buffer_count > 0 &&
       queue != dev->wsi_blit_queue &&
       (pdev->queue_families[queue->vk.queue_family_index].queue_flags &
        VK_QUEUE_GRAPHICS_BIT) != 0 &&
       nvkmd_nvgpu_has_pending_vram_promotions()) {
      pthread_rwlock_wrlock(&dev->promo_rwlock);
      VkResult result = VK_SUCCESS;
      if (nvkmd_nvgpu_has_pending_vram_promotions()) {
         const bool prof = q_prof_submit_on();
         int64_t t_a = prof ? os_time_get_nano() : 0;
         struct nvk_promote_cb_ctx pctx = { .dev = dev, .queue = queue };
         result = nvkmd_nvgpu_promote_pending_vram_shadow(dev->nvkmd,
                                                          nvk_promote_queue_sync_cb,
                                                          nvk_promote_upload_cb,
                                                          nvk_promote_sync_cb,
                                                          &pctx);
         if (prof) d_promo = (uint64_t)(os_time_get_nano() - t_a);
      }
      pthread_rwlock_unlock(&dev->promo_rwlock);
      if (result != VK_SUCCESS)
         return result;
   }

   pthread_rwlock_rdlock(&dev->promo_rwlock);
   VkResult result = nvk_queue_submit_exec_locked(queue, submit, d_promo);
   pthread_rwlock_unlock(&dev->promo_rwlock);
   return result;
#else
   return nvk_queue_submit_exec_locked(queue, submit);
#endif
}

static VkResult
nvk_queue_submit(struct vk_queue *vk_queue,
                 struct vk_queue_submit *submit)
{
   struct nvk_queue *queue = container_of(vk_queue, struct nvk_queue, vk);
   VkResult result;

   if (vk_queue_is_lost(&queue->vk))
      return VK_ERROR_DEVICE_LOST;

   if (submit->buffer_bind_count > 0 ||
       submit->image_bind_count > 0  ||
       submit->image_opaque_bind_count > 0) {
      assert(submit->command_buffer_count == 0);
#ifdef __APPLE__
      struct nvk_device *dev = nvk_queue_device(queue);
      pthread_rwlock_rdlock(&dev->promo_rwlock);
      result = nvk_queue_submit_bind(queue, submit);
      pthread_rwlock_unlock(&dev->promo_rwlock);
#else
      result = nvk_queue_submit_bind(queue, submit);
#endif
      if (result != VK_SUCCESS)
         return vk_queue_set_lost(&queue->vk, "Bind operation failed");
   } else {
      result = nvk_queue_submit_exec(queue, submit);
      if (result != VK_SUCCESS)
         return vk_queue_set_lost(&queue->vk, "Submit failed");
   }

   return VK_SUCCESS;
}

static VkResult
nvk_queue_push(struct nvk_queue *queue, const struct nv_push *push)
{
   struct nvk_device *dev = nvk_queue_device(queue);

   if (vk_queue_is_lost(&queue->vk))
      return VK_ERROR_DEVICE_LOST;

   if (nv_push_dw_count(push) == 0)
      return VK_SUCCESS;

   return nvk_mem_stream_push(dev, &queue->push_stream, queue->exec_ctx,
                              push->start, nv_push_dw_count(push), NULL);
}

static VkResult
nvk_queue_init_context_state(struct nvk_queue *queue)
{
   struct nvk_device *dev = nvk_queue_device(queue);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   VkResult result;

   uint32_t push_data[4096 + 1024];
   struct nv_push push;
   nv_push_init(&push, push_data, ARRAY_SIZE(push_data),
                nvk_queue_subchannels_from_engines(queue->engines));
   struct nv_push *p = &push;

   /* M2MF state */
   if (pdev->info.cls_m2mf <= FERMI_MEMORY_TO_MEMORY_FORMAT_A) {
      /* we absolutely do not support Fermi, but if somebody wants to toy
       * around with it, this is a must
       */
      P_MTHD(p, NV9039, SET_OBJECT);
      P_NV9039_SET_OBJECT(p, {
         .class_id = pdev->info.cls_m2mf,
         .engine_id = 0,
      });
   }

   if (queue->engines & NVKMD_ENGINE_3D) {
      result = nvk_push_draw_state_init(queue, p);
      if (result != VK_SUCCESS)
         return result;
   }

   if (queue->engines & NVKMD_ENGINE_COMPUTE) {
      result = nvk_push_dispatch_state_init(queue, p);
      if (result != VK_SUCCESS)
         return result;
   }

   if (queue->engines & NVKMD_ENGINE_VDEC) {
      result = nvk_push_video_decode_state_init(queue, p);
      if (result != VK_SUCCESS)
         return result;
   }
   /* On macOS Blackwell, libnvgpu_compute pre-binds NVENC0 (0xCFB7) on subch 4. */

   return nvk_queue_push(queue, &push);
}

static VkQueueGlobalPriority
get_queue_global_priority(const VkDeviceQueueCreateInfo *pCreateInfo)
{
   const VkDeviceQueueGlobalPriorityCreateInfo *priority_info =
      vk_find_struct_const(pCreateInfo->pNext,
                           DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO);
   if (priority_info == NULL)
      return VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;

   return priority_info->globalPriority;
}

VkResult
nvk_queue_create(struct nvk_device *dev,
                 const VkDeviceQueueCreateInfo *pCreateInfo,
                 uint32_t index_in_family)
{
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   VkResult result;

   assert(pCreateInfo->queueFamilyIndex < pdev->queue_family_count);
   const struct nvk_queue_family *queue_family =
      &pdev->queue_families[pCreateInfo->queueFamilyIndex];

   const VkQueueGlobalPriority global_priority =
      get_queue_global_priority(pCreateInfo);

   /* From the Vulkan 1.3.295 spec:
    *
    *    "If the globalPriorityQuery feature is enabled and the requested
    *    global priority is not reported via
    *    VkQueueFamilyGlobalPriorityPropertiesKHR, the driver implementation
    *    must fail the queue creation. In this scenario,
    *    VK_ERROR_INITIALIZATION_FAILED is returned."
    */
   if (dev->vk.enabled_features.globalPriorityQuery &&
       global_priority != VK_QUEUE_GLOBAL_PRIORITY_MEDIUM)
      return VK_ERROR_INITIALIZATION_FAILED;

   if (global_priority > VK_QUEUE_GLOBAL_PRIORITY_MEDIUM)
      return VK_ERROR_NOT_PERMITTED;

   struct nvk_queue *queue = vk_zalloc(&dev->vk.alloc, sizeof(struct nvk_queue),
                                       8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!queue)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   result = vk_queue_init(&queue->vk, &dev->vk, pCreateInfo, index_in_family);
   if (result != VK_SUCCESS)
      goto fail_alloc;

   nvk_queue_heap_state_init(&queue->heap_state);
   nvk_queue_slm_state_init(&queue->slm_state);

   queue->engines =
      nvk_queue_engines_from_queue_flags(queue_family->queue_flags);

   if (queue_family->queue_flags & VK_QUEUE_VIDEO_DECODE_BIT_KHR)
      queue->engines |= NVKMD_ENGINE_VDEC;

   if (queue_family->queue_flags & VK_QUEUE_VIDEO_ENCODE_BIT_KHR)
      queue->engines |= NVKMD_ENGINE_VENC;

   if (queue->engines) {
      enum nvkmd_engines ctx_engines = queue->engines;
#ifdef __APPLE__
      /* Private WSI blit queue (index_in_family >= queue_count) only blits
       * VRAM swapchain images -> uncached coherent (PCF=0x19) Metal staging buffers. */
      if (index_in_family >= queue_family->queue_count &&
          queue->engines == NVKMD_ENGINE_COPY)
         ctx_engines |= NVKMD_ENGINE_NO_L2_COH;
#endif
      result = nvkmd_dev_create_ctx(dev->nvkmd, &dev->vk.base,
                                    ctx_engines, &queue->exec_ctx);
      if (result != VK_SUCCESS)
         goto fail_init;

      result = nvkmd_dev_alloc_mem(dev->nvkmd, &dev->vk.base,
                                   4096, 0, NVKMD_MEM_LOCAL,
                                   &queue->draw_cb0);
      if (result != VK_SUCCESS)
         goto fail_exec_ctx;
   }

   if (queue_family->queue_flags & VK_QUEUE_SPARSE_BINDING_BIT) {
      result = nvkmd_dev_create_ctx(dev->nvkmd, &dev->vk.base,
                                    NVKMD_ENGINE_BIND, &queue->bind_ctx);
      if (result != VK_SUCCESS)
         goto fail_draw_cb0;
   }

   result = nvk_mem_stream_init(dev, &queue->push_stream);
   if (result != VK_SUCCESS)
      goto fail_bind_ctx;

   result = nvk_queue_init_context_state(queue);
   if (result != VK_SUCCESS)
      goto fail_push_stream;

   result = nvk_queue_heap_state_bind_dev_heaps(
      queue, NVK_CMD_PUSH_BIND_COMPUTE | NVK_CMD_PUSH_BIND_GRAPHICS);
   if (result != VK_SUCCESS)
      goto fail_push_stream;

   queue->vk.driver_submit = nvk_queue_submit;

   return VK_SUCCESS;

fail_push_stream:
   nvk_mem_stream_sync(dev, &queue->push_stream, queue->exec_ctx);
   nvk_mem_stream_finish(dev, &queue->push_stream);
fail_bind_ctx:
   if (queue->bind_ctx != NULL)
      nvkmd_ctx_destroy(queue->bind_ctx);
fail_draw_cb0:
   if (queue->draw_cb0 != NULL)
      nvkmd_mem_unref(queue->draw_cb0);
fail_exec_ctx:
   if (queue->exec_ctx != NULL)
      nvkmd_ctx_destroy(queue->exec_ctx);
fail_init:
   nvk_queue_slm_state_finish(dev, &queue->slm_state);
   nvk_queue_heap_state_finish(dev, &queue->heap_state);
   vk_queue_finish(&queue->vk);
fail_alloc:
   vk_free(&dev->vk.alloc, queue);

   return result;
}

void
nvk_queue_destroy(struct nvk_device *dev, struct nvk_queue *queue)
{
   vk_queue_stop_submit_thread(&queue->vk);
   nvk_mem_stream_sync(dev, &queue->push_stream, queue->exec_ctx);
   nvk_mem_stream_finish(dev, &queue->push_stream);
   if (queue->draw_cb0 != NULL) {
      nvk_upload_queue_sync(dev, &dev->upload);
      nvkmd_mem_unref(queue->draw_cb0);
   }
   nvk_queue_slm_state_finish(dev, &queue->slm_state);
   nvk_queue_heap_state_finish(dev, &queue->heap_state);
   if (queue->bind_ctx != NULL)
      nvkmd_ctx_destroy(queue->bind_ctx);
   if (queue->exec_ctx != NULL)
      nvkmd_ctx_destroy(queue->exec_ctx);
   vk_queue_finish(&queue->vk);
   vk_free(&dev->vk.alloc, queue);
}
