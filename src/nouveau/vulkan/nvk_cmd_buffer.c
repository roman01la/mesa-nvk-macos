/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "nvk_cmd_buffer.h"

#include "nvk_buffer.h"
#include "nvk_cmd_pool.h"
#include "nvk_descriptor_set_layout.h"
#include "nvk_device.h"
#include "nvk_device_memory.h"
#include "nvk_entrypoints.h"
#include "nvk_event.h"
#include "nvk_gpu_timing.h"
#include "nvk_mme.h"
#include "nvk_physical_device.h"
#include "nvk_rust.h"
#include "nvk_shader.h"
#include "nvkmd/nvkmd.h"

#include "vk_pipeline_layout.h"
#include "vk_synchronization.h"
#include "util/compiler.h"

#include "clb097.h"
#include "clb197.h"
#include "clc7c0.h"
#include "clcb97.h"
#include "nv_push_cl906f.h"
#include "nv_push_cla16f.h"
#include "nv_push_cl9097.h"
#include "nv_push_cl90b5.h"
#include "nv_push_cla097.h"
#include "nv_push_cla0c0.h"
#include "nv_push_clb06f.h"
#include "nv_push_clb1c0.h"
#include "nv_push_clc3b5.h"
#include "nv_push_clc597.h"
#include "nv_push_clc86f.h"

bool
nvk_lazy_subc_begin_enabled(void)
{
   static int cached = -1;
   if (cached < 0) {
      const char *env = getenv("NVK_LAZY_SUBC_BEGIN");
      cached = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
   }
   return cached != 0;
}

bool
nvk_opt_lazy_cb_inv_enabled(void)
{
   static int cached = -1;
   if (cached < 0) {
      const char *env = getenv("NVK_OPT_LAZY_CB_INV");
      cached = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
   }
   return cached != 0;
}

static bool
nvk_opt_barrier_fast_enabled(void)
{
   static int cached = -1;
   if (cached < 0) {
      const char *env = getenv("NVK_OPT_BARRIER_FAST");
      cached = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
   }
   return cached != 0;
}

static bool
nvk_opt_barrier_fold_const_enabled(void)
{
   static int cached = -1;
   if (cached < 0) {
      const char *env = getenv("NVK_OPT_BARRIER_FOLD_CONST");
      cached = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
   }
   return cached != 0;
}

static bool
nvk_opt_no_flush_data_enabled(void)
{
   static int cached = -1;
   if (cached < 0) {
      const char *env = getenv("NVK_OPT_NO_FLUSH_DATA");
      cached = (env && env[0] == '1' && env[1] == '\0') ? 1 : 0;
   }
   return cached != 0;
}

bool
nvk_diag_barriers_enabled(void)
{
   static int cached = -1;
   if (cached < 0) {
      const char *env = getenv("NVK_DIAG_BARRIERS");
      cached = (env && env[0] == '1' && env[1] == '\0') ? 1 : 0;
   }
   return cached != 0;
}

static struct {
   uint64_t total;
   uint64_t same_pos;
   uint64_t elided;
   uint64_t flush_shader_data;
   uint64_t wfi_only;
   uint64_t mme_data;
   uint64_t qmd_data;
   uint64_t inv_const;
   uint64_t inv_tex;
   uint64_t inv_shader_data;
   uint64_t stripped_shader_data;
   uint64_t disp_direct;
   uint64_t disp_indirect;
   uint64_t root_hit;
   uint64_t root_miss;
   uint64_t root_only_gc_diff;
   uint64_t push_desc_count;
   uint64_t push_desc_hits;
   uint64_t push_desc_bytes;
   uint64_t cmdup_root_bytes;
   uint64_t cmdup_qmd_bytes;
   uint64_t cmdup_pad_bytes;
   uint64_t cmdup_alloc_bytes;
} g_diag_bar;

static void
nvk_diag_barriers_maybe_dump(uint64_t total)
{
   if (total == 0 || (total % 20000ULL) != 0ULL)
      return;
   fprintf(stderr,
           "[nvk-diag-barriers] n=%llu same_pos=%llu elided=%llu "
           "flush_sd=%llu wfi=%llu mme=%llu qmd=%llu const=%llu tex=%llu "
           "sd=%llu strip_sd=%llu | disp dir=%llu ind=%llu | "
           "push_desc=%llu hit=%llu (%.1f MiB) | cmdup root=%.1f qmd=%.1f pad=%.1f tot=%.1f MiB\n",
           (unsigned long long)total,
           (unsigned long long)__atomic_load_n(&g_diag_bar.same_pos, __ATOMIC_RELAXED),
           (unsigned long long)__atomic_load_n(&g_diag_bar.elided, __ATOMIC_RELAXED),
           (unsigned long long)__atomic_load_n(&g_diag_bar.flush_shader_data, __ATOMIC_RELAXED),
           (unsigned long long)__atomic_load_n(&g_diag_bar.wfi_only, __ATOMIC_RELAXED),
           (unsigned long long)__atomic_load_n(&g_diag_bar.mme_data, __ATOMIC_RELAXED),
           (unsigned long long)__atomic_load_n(&g_diag_bar.qmd_data, __ATOMIC_RELAXED),
           (unsigned long long)__atomic_load_n(&g_diag_bar.inv_const, __ATOMIC_RELAXED),
           (unsigned long long)__atomic_load_n(&g_diag_bar.inv_tex, __ATOMIC_RELAXED),
           (unsigned long long)__atomic_load_n(&g_diag_bar.inv_shader_data, __ATOMIC_RELAXED),
           (unsigned long long)__atomic_load_n(&g_diag_bar.stripped_shader_data, __ATOMIC_RELAXED),
           (unsigned long long)__atomic_load_n(&g_diag_bar.disp_direct, __ATOMIC_RELAXED),
           (unsigned long long)__atomic_load_n(&g_diag_bar.disp_indirect, __ATOMIC_RELAXED),
           (unsigned long long)__atomic_load_n(&g_diag_bar.push_desc_count, __ATOMIC_RELAXED),
           (unsigned long long)__atomic_load_n(&g_diag_bar.push_desc_hits, __ATOMIC_RELAXED),
           __atomic_load_n(&g_diag_bar.push_desc_bytes, __ATOMIC_RELAXED) / (1024.0 * 1024.0),
           __atomic_load_n(&g_diag_bar.cmdup_root_bytes, __ATOMIC_RELAXED) / (1024.0 * 1024.0),
           __atomic_load_n(&g_diag_bar.cmdup_qmd_bytes, __ATOMIC_RELAXED) / (1024.0 * 1024.0),
           __atomic_load_n(&g_diag_bar.cmdup_pad_bytes, __ATOMIC_RELAXED) / (1024.0 * 1024.0),
           __atomic_load_n(&g_diag_bar.cmdup_alloc_bytes, __ATOMIC_RELAXED) / (1024.0 * 1024.0));
   fflush(stderr);
}

void
nvk_diag_barriers_record_dispatch(bool indirect, bool root_hit, bool root_only_gc_diff)
{
   if (indirect)
      __atomic_fetch_add(&g_diag_bar.disp_indirect, 1ULL, __ATOMIC_RELAXED);
   else
      __atomic_fetch_add(&g_diag_bar.disp_direct, 1ULL, __ATOMIC_RELAXED);
   if (root_hit)
      __atomic_fetch_add(&g_diag_bar.root_hit, 1ULL, __ATOMIC_RELAXED);
   else if (!indirect)
      __atomic_fetch_add(&g_diag_bar.root_miss, 1ULL, __ATOMIC_RELAXED);
   if (root_only_gc_diff)
      __atomic_fetch_add(&g_diag_bar.root_only_gc_diff, 1ULL, __ATOMIC_RELAXED);
}

void
nvk_diag_barriers_record_push_desc(uint32_t bytes, bool dedup_hit)
{
   __atomic_fetch_add(&g_diag_bar.push_desc_count, 1ULL, __ATOMIC_RELAXED);
   if (dedup_hit)
      __atomic_fetch_add(&g_diag_bar.push_desc_hits, 1ULL, __ATOMIC_RELAXED);
   else
      __atomic_fetch_add(&g_diag_bar.push_desc_bytes, (uint64_t)bytes, __ATOMIC_RELAXED);
}

void
nvk_diag_barriers_record_cmdup_cat(uint32_t cat, uint32_t bytes)
{
   if (cat == 0)
      __atomic_fetch_add(&g_diag_bar.cmdup_root_bytes, (uint64_t)bytes, __ATOMIC_RELAXED);
   else if (cat == 1)
      __atomic_fetch_add(&g_diag_bar.cmdup_qmd_bytes, (uint64_t)bytes, __ATOMIC_RELAXED);
   else if (cat == 2)
      __atomic_fetch_add(&g_diag_bar.cmdup_pad_bytes, (uint64_t)bytes, __ATOMIC_RELAXED);
   else
      __atomic_fetch_add(&g_diag_bar.cmdup_alloc_bytes, (uint64_t)bytes, __ATOMIC_RELAXED);
}

static uint8_t
nvk_cmd_buffer_subchannel_mask(struct nvk_cmd_buffer *cmd);

void
nvk_descriptor_state_fini(struct nvk_cmd_buffer *cmd,
                          struct nvk_descriptor_state *desc)
{
   struct nvk_cmd_pool *pool = nvk_cmd_buffer_pool(cmd);

   for (unsigned i = 0; i < NVK_MAX_SETS; i++) {
      vk_free(&pool->vk.alloc, desc->sets[i].push);
      desc->sets[i].push = NULL;
   }
}

static void
nvk_destroy_cmd_buffer(struct vk_command_buffer *vk_cmd_buffer)
{
   struct nvk_cmd_buffer *cmd =
      container_of(vk_cmd_buffer, struct nvk_cmd_buffer, vk);
   struct nvk_cmd_pool *pool = nvk_cmd_buffer_pool(cmd);

   if (nvk_timed_cmd(cmd)->record)
      nvk_timing_reset(cmd, true);
   nvk_descriptor_state_fini(cmd, &cmd->state.gfx.descriptors);
   nvk_descriptor_state_fini(cmd, &cmd->state.cs.descriptors);
   nvk_descriptor_state_fini(cmd, &cmd->state.rt.descriptors);

   nvk_cmd_pool_free_mem_list(pool, &cmd->owned_mem);
   nvk_cmd_pool_free_gart_mem_list(pool, &cmd->owned_gart_mem);
   nvk_cmd_pool_free_qmd_list(pool, &cmd->owned_qmd);
   util_dynarray_fini(&cmd->pushes);
   util_dynarray_fini(&cmd->copy_memory_indirect_temps);
#ifdef __APPLE__
   util_dynarray_fini(&cmd->upload_mems);
#endif
   vk_command_buffer_finish(&cmd->vk);
   vk_free(&pool->vk.alloc, cmd);
}

static VkResult
nvk_create_cmd_buffer(struct vk_command_pool *vk_pool,
                      VkCommandBufferLevel level,
                      struct vk_command_buffer **cmd_buffer_out)
{
   struct nvk_cmd_pool *pool = container_of(vk_pool, struct nvk_cmd_pool, vk);
   struct nvk_device *dev = nvk_cmd_pool_device(pool);
   struct nvk_cmd_buffer *cmd;
   VkResult result;

   cmd = vk_zalloc(&pool->vk.alloc, sizeof(struct nvk_timed_cmd), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (cmd == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = vk_command_buffer_init(&pool->vk, &cmd->vk,
                                   &nvk_cmd_buffer_ops, level);
   if (result != VK_SUCCESS) {
      vk_free(&pool->vk.alloc, cmd);
      return result;
   }

   cmd->vk.dynamic_graphics_state.vi = &cmd->state.gfx._dynamic_vi;
   cmd->vk.dynamic_graphics_state.ms.sample_locations =
      &cmd->state.gfx._dynamic_sl;

   list_inithead(&cmd->owned_mem);
   list_inithead(&cmd->owned_gart_mem);
   list_inithead(&cmd->owned_qmd);
   cmd->pushes = UTIL_DYNARRAY_INIT;
   cmd->copy_memory_indirect_temps = UTIL_DYNARRAY_INIT;
#ifdef __APPLE__
   cmd->upload_mems = UTIL_DYNARRAY_INIT;
#endif

   cmd->prev_subc = ffs(nvk_cmd_buffer_subchannel_mask(cmd)) - 1;

   *cmd_buffer_out = &cmd->vk;

   return VK_SUCCESS;
}

static void
nvk_reset_cmd_buffer(struct vk_command_buffer *vk_cmd_buffer,
                     VkCommandBufferResetFlags flags)
{
   struct nvk_cmd_buffer *cmd =
      container_of(vk_cmd_buffer, struct nvk_cmd_buffer, vk);
   struct nvk_cmd_pool *pool = nvk_cmd_buffer_pool(cmd);

   if (nvk_timed_cmd(cmd)->record)
      nvk_timing_reset(cmd, flags & VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT);
   vk_command_buffer_reset(&cmd->vk);

   nvk_descriptor_state_fini(cmd, &cmd->state.gfx.descriptors);
   nvk_descriptor_state_fini(cmd, &cmd->state.cs.descriptors);
   nvk_descriptor_state_fini(cmd, &cmd->state.rt.descriptors);

   nvk_cmd_pool_free_mem_list(pool, &cmd->owned_mem);
   nvk_cmd_pool_free_gart_mem_list(pool, &cmd->owned_gart_mem);
   nvk_cmd_pool_free_qmd_list(pool, &cmd->owned_qmd);
   cmd->upload_mem = NULL;
   cmd->push_mem = NULL;
   cmd->push_mem_limit = NULL;
   cmd->push = (struct nv_push) {0};
   cmd->cond_render_mem = NULL;

   util_dynarray_clear(&cmd->pushes);
   util_dynarray_clear(&cmd->copy_memory_indirect_temps);
#ifdef __APPLE__
   util_dynarray_clear(&cmd->upload_mems);
#endif

   memset(&cmd->state, 0, sizeof(cmd->state));
   cmd->need_compute_begin = false;
   cmd->need_graphics_begin = false;
   cmd->used_compute = false;
   cmd->used_graphics = false;
   cmd->last_barrier_push_ptr = NULL;
   cmd->last_barrier_pushes_cnt = 0;
   cmd->last_barrier_clean_mask = 0;
}

VkQueueFlags
nvk_cmd_buffer_queue_flags(struct nvk_cmd_buffer *cmd)
{
   const struct nvk_device *dev = nvk_cmd_buffer_device(cmd);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);

   uint32_t queue_family_index = cmd->vk.pool->queue_family_index;
   assert(queue_family_index < pdev->queue_family_count);
   const struct nvk_queue_family *queue_family =
      &pdev->queue_families[queue_family_index];

   return queue_family->queue_flags;
}

static uint8_t
nvk_cmd_buffer_subchannel_mask(struct nvk_cmd_buffer *cmd)
{
   VkQueueFlags queue_flags = nvk_cmd_buffer_queue_flags(cmd);
   enum nvkmd_engines engines =
      nvk_queue_engines_from_queue_flags(queue_flags);
   return nvk_queue_subchannels_from_engines(engines);
}

const struct vk_command_buffer_ops nvk_cmd_buffer_ops = {
   .create = nvk_create_cmd_buffer,
   .reset = nvk_reset_cmd_buffer,
   .destroy = nvk_destroy_cmd_buffer,
};

/* If we ever fail to allocate a push, we use this */
static uint32_t push_runout[NVK_CMD_BUFFER_MAX_PUSH];

VkResult
nvk_cmd_buffer_alloc_mem(struct nvk_cmd_buffer *cmd, bool force_gart,
                         struct nvk_cmd_mem **mem_out)
{
   VkResult result = nvk_cmd_pool_alloc_mem(nvk_cmd_buffer_pool(cmd),
                                            force_gart, mem_out);
   if (result != VK_SUCCESS)
      return result;

   if (force_gart) {
      list_addtail(&(*mem_out)->link, &cmd->owned_gart_mem);
   } else {
      list_addtail(&(*mem_out)->link, &cmd->owned_mem);
   }
#ifdef __APPLE__
   if ((*mem_out)->staging_mem != NULL)
      util_dynarray_append_typed(&cmd->upload_mems, struct nvk_cmd_mem *, *mem_out);
#endif

   return VK_SUCCESS;
}

#ifdef __APPLE__
static inline void *
nvk_cmd_mem_cpu_ptr(const struct nvk_cmd_mem *cm)
{
   if (cm->host_slab != NULL)
      return (char *)cm->host_slab->ptr + cm->mem_offset_B;
   if (cm->staging_mem != NULL)
      return (char *)cm->staging_mem->map + cm->mem_offset_B;
   return (char *)cm->mem->map + cm->mem_offset_B;
}
#endif

static void
nvk_cmd_buffer_flush_push(struct nvk_cmd_buffer *cmd, bool incomplete)
{
   if (likely(cmd->push_mem != NULL)) {
#ifdef __APPLE__
      void *cpu_base = nvk_cmd_mem_cpu_ptr(cmd->push_mem);
      const uint32_t chunk_off = (uint32_t)((char *)cmd->push.start - (char *)cpu_base);
      const uint32_t range = nv_push_dw_count(&cmd->push) * 4;
      const uint32_t end_off = chunk_off + range;
      if (end_off > cmd->push_mem->used_B)
         cmd->push_mem->used_B = end_off;

      struct nvk_cmd_push push = {
         .type = NVK_CMD_PUSH_PUSH,
         .map = cmd->push.start,
         .addr = cmd->push_mem->mem->va->addr + cmd->push_mem->mem_offset_B + chunk_off,
         .range = range,
         .incomplete = incomplete,
      };
#else
      const uint32_t mem_offset =
         (char *)cmd->push.start - (char *)cmd->push_mem->mem->map;

      struct nvk_cmd_push push = {
         .type = NVK_CMD_PUSH_PUSH,
         .map = cmd->push.start,
         .addr = cmd->push_mem->mem->va->addr + mem_offset,
         .range = nv_push_dw_count(&cmd->push) * 4,
         .incomplete = incomplete,
      };
#endif
      util_dynarray_append(&cmd->pushes, push);

      cmd->prev_subc = nvk_cmd_buffer_last_subchannel(cmd);
   }

   cmd->push.start = cmd->push.end;
}

void
nvk_cmd_buffer_new_push(struct nvk_cmd_buffer *cmd)
{
   nvk_cmd_buffer_flush_push(cmd, false);

   uint8_t subc_mask = nvk_cmd_buffer_subchannel_mask(cmd);

   /* Strictly speaking, pushbufs don't need to live in GART but the command
    * streamer is pretty efficient at pulling across PCI and command buffers tend
    * to be read-once so there's not much benefit to putting them in VRAM.
    */
   VkResult result = nvk_cmd_buffer_alloc_mem(cmd, true, &cmd->push_mem);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(&cmd->vk, result);
      STATIC_ASSERT(NVK_CMD_BUFFER_MAX_PUSH <= NVK_CMD_MEM_SIZE / 4);
      cmd->push_mem = NULL;
      nv_push_init(&cmd->push, push_runout, 0, subc_mask);
      cmd->push_mem_limit = &push_runout[NVK_CMD_BUFFER_MAX_PUSH];
   } else {
#ifdef __APPLE__
      void *base = nvk_cmd_mem_cpu_ptr(cmd->push_mem);
#else
      void *base = cmd->push_mem->mem->map;
#endif
      nv_push_init(&cmd->push, base, 0, subc_mask);
      cmd->push_mem_limit =
         (uint32_t *)((char *)base + NVK_CMD_MEM_SIZE);
   }
}

void
nvk_cmd_buffer_push_indirect(struct nvk_cmd_buffer *cmd,
                             uint64_t addr, uint32_t range)
{
   nvk_cmd_buffer_flush_push(cmd, true);

   struct nvk_cmd_push push = {
      .type = NVK_CMD_PUSH_PUSH,
      .addr = addr,
      .range = range,
      .no_prefetch = true,
   };

   util_dynarray_append(&cmd->pushes, push);
}

VkResult
nvk_cmd_buffer_upload_alloc(struct nvk_cmd_buffer *cmd,
                            uint32_t size, uint32_t alignment,
                            uint64_t *addr, void **ptr)
{
   assert(size % 4 == 0);
   assert(size <= NVK_CMD_MEM_SIZE);

   uint32_t prev_offset = cmd->upload_offset;
   uint32_t offset = prev_offset;
   if (alignment > 0)
      offset = align(offset, alignment);

   assert(offset <= NVK_CMD_MEM_SIZE);
   if (cmd->upload_mem != NULL && size <= NVK_CMD_MEM_SIZE - offset) {
      if (unlikely(nvk_diag_barriers_enabled())) {
         if (offset > prev_offset)
            nvk_diag_barriers_record_cmdup_cat(2, offset - prev_offset);
         nvk_diag_barriers_record_cmdup_cat(3, size);
      }
#ifdef __APPLE__
      *addr = cmd->upload_mem->mem->va->addr + cmd->upload_mem->mem_offset_B + offset;
      void *cpu_base = nvk_cmd_mem_cpu_ptr(cmd->upload_mem);
      *ptr = (char *)cpu_base + offset;
      cmd->upload_offset = offset + size;
      if (cmd->upload_offset > cmd->upload_mem->used_B)
         cmd->upload_mem->used_B = cmd->upload_offset;
#else
      *addr = cmd->upload_mem->mem->va->addr + offset;
      *ptr = (char *)cmd->upload_mem->mem->map + offset;
      cmd->upload_offset = offset + size;
#endif

      return VK_SUCCESS;
   }

   struct nvk_cmd_mem *mem;
   VkResult result = nvk_cmd_buffer_alloc_mem(cmd, false, &mem);
   if (unlikely(result != VK_SUCCESS))
      return result;

#ifdef __APPLE__
   *addr = mem->mem->va->addr + mem->mem_offset_B;
   *ptr = nvk_cmd_mem_cpu_ptr(mem);
   mem->used_B = size;
#else
   *addr = mem->mem->va->addr;
   *ptr = mem->mem->map;
#endif

   /* Pick whichever of the current upload BO and the new BO will have more
    * room left to be the BO for the next upload.  If our upload size is
    * bigger than the old offset, we're better off burning the whole new
    * upload BO on this one allocation and continuing on the current upload
    * BO.
    */
   if (cmd->upload_mem == NULL || size < cmd->upload_offset) {
      cmd->upload_mem = mem;
      cmd->upload_offset = size;
   }

   return VK_SUCCESS;
}

VkResult
nvk_cmd_buffer_upload_data(struct nvk_cmd_buffer *cmd,
                           const void *data, uint32_t size,
                           uint32_t alignment, uint64_t *addr)
{
   VkResult result;
   void *map;

   result = nvk_cmd_buffer_upload_alloc(cmd, size, alignment, addr, &map);
   if (unlikely(result != VK_SUCCESS))
      return result;

   memcpy(map, data, size);

   return VK_SUCCESS;
}

VkResult
nvk_cmd_buffer_alloc_qmd(struct nvk_cmd_buffer *cmd,
                         uint32_t size, uint32_t alignment,
                         uint64_t *addr, void **ptr)
{
   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);

   /* On Maxwell B and later, we have INVALIDATE_SKED_CACHES so we can just
    * allocate from wherever we want (the upload stream in this case).
    */
   if (pdev->info.cls_compute >= MAXWELL_COMPUTE_B)
      return nvk_cmd_buffer_upload_alloc(cmd, size, alignment, addr, ptr);

   /* The GPU compute scheduler (SKED) has a cache.  Maxwell B added the
    * INVALIDATE_SKED_CACHES instruction to manage the SKED cache.  We call
    * that at the top of every command buffer so that we always pick up
    * whatever QMDs we've written from the CPU fresh.  On Maxwell A and
    * earlier, the SKED cache still exists in some form but we have no way to
    * invalidate it.  If a compute shader has been dispatched from a QMD at an
    * address that's no longer valid, the SKED cache can fault.  To work
    * around this, we have a QMD heap on the device and we allocate QMDs from
    * that on Maxwell A and earlier.
    *
    * Prior to Maxwell B, the GPU doesn't seem to need any sort of SKED cache
    * invalidation to pick up new writes from the CPU.  However, we do still
    * have to worry about faults that may be caused by the SKED cache
    * containing a stale address.  Just allocating all QMDs from a central
    * heap which never throws memory away seems to be sufficient for this.
    */
   assert(size <= NVK_CMD_QMD_SIZE);
   assert(alignment <= NVK_CMD_QMD_SIZE);

   struct nvk_cmd_qmd *qmd;
   VkResult result = nvk_cmd_pool_alloc_qmd(nvk_cmd_buffer_pool(cmd), &qmd);
   if (unlikely(result != VK_SUCCESS))
      return result;

   list_addtail(&qmd->link, &cmd->owned_qmd);

   *addr = qmd->addr;
   *ptr = qmd->map;

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_BeginCommandBuffer(VkCommandBuffer commandBuffer,
                       const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   VkQueueFlags queue_flags = nvk_cmd_buffer_queue_flags(cmd);

   nvk_reset_cmd_buffer(&cmd->vk, 0);

   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY)
      cmd->state.inherited_pipeline_statistics =
         pBeginInfo->pInheritanceInfo->pipelineStatistics;

   if (queue_flags & VK_QUEUE_COMPUTE_BIT)
      nvk_cmd_buffer_begin_compute(cmd, pBeginInfo);

   if (queue_flags & VK_QUEUE_GRAPHICS_BIT)
      nvk_cmd_buffer_begin_graphics(cmd, pBeginInfo);

   if (queue_flags & VK_QUEUE_VIDEO_DECODE_BIT_KHR)
      nvk_cmd_buffer_begin_video_decode(cmd, pBeginInfo);

   return VK_SUCCESS;
}

static void
flush_mem_list(struct nvk_cmd_buffer *cmd, struct list_head *mem_list)
{
   list_for_each_entry_safe(struct nvk_cmd_mem, mem, mem_list, link) {
#ifdef __APPLE__
      if (mem->host_slab != NULL) {
         if (mem->used_B > mem->synced_B) {
            const uint32_t off = mem->synced_B & ~15U;
            const uint32_t end = MIN2((uint32_t)NVK_CMD_MEM_SIZE, align(mem->used_B, 16));
            if (end > off) {
               nvkmd_nvgpu_bar1_wc_write(
                  (uint8_t *)mem->mem->map + mem->mem_offset_B + off,
                  (const uint8_t *)mem->host_slab->ptr + mem->mem_offset_B + off,
                  end - off);
               nvkmd_nvgpu_diag_record_cmd_bar1(end - off);
               mem->synced_B = mem->used_B;
            }
         }
      } else if (mem->staging_mem != NULL) {
         if (mem->used_B > 0)
            nvkmd_mem_sync_map_to_gpu(mem->staging_mem, mem->mem_offset_B, mem->used_B);
      } else {
         nvkmd_mem_sync_map_to_gpu(mem->mem, mem->mem_offset_B, NVK_CMD_MEM_SIZE);
      }
#else
      nvkmd_mem_sync_map_to_gpu(mem->mem, 0, mem->mem->size_B);
#endif
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);

   nvk_cmd_buffer_flush_push(cmd, false);

   /* We only need to flush the memory objects we own because, if there are
    * secondaries, they will have been flushed in their EndCommandBuffer()
    * call.
    */
   flush_mem_list(cmd, &cmd->owned_mem);
   flush_mem_list(cmd, &cmd->owned_gart_mem);

   return vk_command_buffer_get_record_result(&cmd->vk);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdExecuteCommands(VkCommandBuffer commandBuffer,
                       uint32_t commandBufferCount,
                       const VkCommandBuffer *pCommandBuffers)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);

   if (commandBufferCount == 0)
      return;

   for (uint32_t i = 0; i < commandBufferCount; i++) {
      VK_FROM_HANDLE(nvk_cmd_buffer, other, pCommandBuffers[i]);
      if (other->used_compute)
         nvk_cmd_ensure_compute_begin(cmd);
      if (other->used_graphics)
         nvk_cmd_ensure_graphics_begin(cmd);
   }

   nvk_cmd_buffer_flush_push(cmd, false);

   for (uint32_t i = 0; i < commandBufferCount; i++) {
      VK_FROM_HANDLE(nvk_cmd_buffer, other, pCommandBuffers[i]);

      /* We only need to copy the pushes.  We do not copy the
       * nvk_cmd_buffer::bos because that tracks ownership.  Instead, we
       * depend on the app to not discard secondaries while they are used by a
       * primary.  The Vulkan 1.3.227 spec for vkFreeCommandBuffers() says:
       *
       *    "Any primary command buffer that is in the recording or executable
       *    state and has any element of pCommandBuffers recorded into it,
       *    becomes invalid."
       *
       * In other words, if the secondary command buffer ever goes away, this
       * command buffer is invalid and the only thing the client can validly
       * do with it is reset it.  vkResetCommandPool() has similar language.
       */
      util_dynarray_append_dynarray(&cmd->pushes, &other->pushes);
#ifdef __APPLE__
      util_dynarray_append_dynarray(&cmd->upload_mems, &other->upload_mems);
#endif

      cmd->prev_subc = nvk_cmd_buffer_last_subchannel(other);
   }

   /* From the Vulkan 1.3.275 spec:
    *
    *    "When secondary command buffer(s) are recorded to execute on a
    *    primary command buffer, the secondary command buffer inherits no
    *    state from the primary command buffer, and all state of the primary
    *    command buffer is undefined after an execute secondary command buffer
    *    command is recorded. There is one exception to this rule - if the
    *    primary command buffer is inside a render pass instance, then the
    *    render pass and subpass state is not disturbed by executing secondary
    *    command buffers. For state dependent commands (such as draws and
    *    dispatches), any state consumed by those commands must not be
    *    undefined."
    *
    * Therefore, it's the client's job to reset all the state in the primary
    * after the secondary executes.  However, if we're doing any internal
    * dirty tracking, we may miss the fact that a secondary has messed with
    * GPU state if we don't invalidate all our internal tracking.
    */
   nvk_cmd_invalidate_graphics_state(cmd);
   nvk_cmd_invalidate_compute_state(cmd);
   memset(&cmd->state.rt, 0, sizeof(cmd->state.rt));
   cmd->last_barrier_push_ptr = NULL;
   cmd->last_barrier_clean_mask = 0;
}

enum nvk_barrier {
   NVK_BARRIER_WFI                        = 1 << 0,
   NVK_BARRIER_FLUSH_SHADER_DATA          = 1 << 1,
   NVK_BARRIER_INVALIDATE_SHADER_DATA     = 1 << 2,
   NVK_BARRIER_INVALIDATE_TEX_DATA        = 1 << 3,
   NVK_BARRIER_INVALIDATE_CONSTANT        = 1 << 4,
   NVK_BARRIER_INVALIDATE_MME_DATA        = 1 << 5,
   NVK_BARRIER_INVALIDATE_QMD_DATA        = 1 << 6,
   NVK_BARRIER_INVALIDATE_RASTER_CACHE    = 1 << 7,
   NVK_BARRIER_HOST_WFI_INVALIDATE_SYSMEM = 1 << 8,
   NVK_BARRIER_HOST_WFI_FLUSH_SYSMEM      = 1 << 9,
   NVK_BARRIER_FLUSH_SHADER_CONST         = 1 << 10,
};

static enum nvk_barrier
nvk_barrier_flushes_waits(VkPipelineStageFlags2 stages,
                          VkAccessFlags2 access)
{
   stages = vk_expand_src_stage_flags2(stages);
   access = vk_filter_src_access_flags2(stages, access);

   enum nvk_barrier barriers = 0;

   if (stages &
       vk_expand_pipeline_stage_flags2(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT))
      barriers |= NVK_BARRIER_WFI;

   if (access & (VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                 VK_ACCESS_2_OPTICAL_FLOW_WRITE_BIT_NV |
                 VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR))
      barriers |= NVK_BARRIER_FLUSH_SHADER_DATA;

   if ((access & VK_ACCESS_2_TRANSFER_WRITE_BIT) &&
       (stages & (VK_PIPELINE_STAGE_2_COPY_BIT |
                  VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR)))
      barriers |= NVK_BARRIER_FLUSH_SHADER_DATA;

   if (access & VK_ACCESS_2_COMMAND_PREPROCESS_WRITE_BIT_EXT)
      barriers |= NVK_BARRIER_FLUSH_SHADER_DATA;

   if (access & VK_ACCESS_2_HOST_WRITE_BIT)
      barriers |= NVK_BARRIER_HOST_WFI_FLUSH_SYSMEM;

   return barriers;
}

static enum nvk_barrier
nvk_barrier_invalidates(VkPipelineStageFlags2 stages,
                        VkAccessFlags2 access,
                        bool skip_indirect_qmd_const)
{
   stages = vk_expand_dst_stage_flags2(stages);
   access = vk_filter_dst_access_flags2(stages, access);

   enum nvk_barrier barriers = 0;

   if (access & (VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                 VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_READ_BIT_EXT |
                 VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT |
                 VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT))
      barriers |= NVK_BARRIER_INVALIDATE_MME_DATA;

   if ((access & VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT) &&
       !skip_indirect_qmd_const)
      barriers |= NVK_BARRIER_INVALIDATE_CONSTANT |
                  NVK_BARRIER_INVALIDATE_QMD_DATA;

   if (access & (VK_ACCESS_2_UNIFORM_READ_BIT |
                 VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT |
                 VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR))
      barriers |= NVK_BARRIER_INVALIDATE_SHADER_DATA |
                  NVK_BARRIER_INVALIDATE_CONSTANT;

   if (access & (VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |
                 VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                 VK_ACCESS_2_OPTICAL_FLOW_READ_BIT_NV))
      barriers |= NVK_BARRIER_INVALIDATE_TEX_DATA;

   if (access & (VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                 VK_ACCESS_2_OPTICAL_FLOW_READ_BIT_NV |
                 VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR))
      barriers |= NVK_BARRIER_INVALIDATE_SHADER_DATA;

   if ((access & VK_ACCESS_2_TRANSFER_READ_BIT) &&
       (stages & (VK_PIPELINE_STAGE_2_RESOLVE_BIT |
                  VK_PIPELINE_STAGE_2_BLIT_BIT)))
      barriers |= NVK_BARRIER_INVALIDATE_TEX_DATA;

   if ((access & VK_ACCESS_2_TRANSFER_READ_BIT) &&
       (stages & (VK_PIPELINE_STAGE_2_COPY_BIT |
                  VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR)))
      barriers |= NVK_BARRIER_INVALIDATE_TEX_DATA |
                  NVK_BARRIER_INVALIDATE_SHADER_DATA;

   if (access & VK_ACCESS_2_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR)
      barriers |= NVK_BARRIER_INVALIDATE_RASTER_CACHE;

   if (access & (VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT))
      barriers |= NVK_BARRIER_HOST_WFI_FLUSH_SYSMEM;

   return barriers;
}

static enum nvk_barrier
nvk_compute_flush_wait_barriers(struct nvk_cmd_buffer *cmd,
                                const VkDependencyInfo *dep)
{
   VkQueueFlags queue_flags = nvk_cmd_buffer_queue_flags(cmd);
   enum nvkmd_engines engines =
      nvk_queue_engines_from_queue_flags(queue_flags);

   enum nvk_barrier barriers = 0;

   /* For asymmetric, we don't know what the access flags will be yet.
    * Handle this by setting access to everything.
    */
   if (dep->dependencyFlags & VK_DEPENDENCY_ASYMMETRIC_EVENT_BIT_KHR) {
      /* VUID-vkCmdSetEvent2-dependencyFlags-10785, 10786, 10787 */
      assert(dep->memoryBarrierCount == 1 &&
             dep->bufferMemoryBarrierCount == 0 &&
             dep->imageMemoryBarrierCount == 0);

      const VkMemoryBarrier2 *bar = &dep->pMemoryBarriers[0];
      barriers |= nvk_barrier_flushes_waits(bar->srcStageMask,
                                            VK_ACCESS_2_MEMORY_READ_BIT |
                                            VK_ACCESS_2_MEMORY_WRITE_BIT);
   }

   for (uint32_t i = 0; i < dep->memoryBarrierCount; i++) {
      const VkMemoryBarrier2 *bar = &dep->pMemoryBarriers[i];
      barriers |= nvk_barrier_flushes_waits(bar->srcStageMask,
                                            bar->srcAccessMask);
   }

   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; i++) {
      const VkBufferMemoryBarrier2 *bar = &dep->pBufferMemoryBarriers[i];
      barriers |= nvk_barrier_flushes_waits(bar->srcStageMask,
                                            bar->srcAccessMask);

      if (bar->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT)
         barriers |= NVK_BARRIER_HOST_WFI_INVALIDATE_SYSMEM;
   }

   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; i++) {
      const VkImageMemoryBarrier2 *bar = &dep->pImageMemoryBarriers[i];
      barriers |= nvk_barrier_flushes_waits(bar->srcStageMask,
                                            bar->srcAccessMask);

      if (bar->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT)
         barriers |= NVK_BARRIER_HOST_WFI_INVALIDATE_SYSMEM;
   }

   const VkMemoryRangeBarriersInfoKHR *mem_barriers_info =
      vk_find_struct_const(dep->pNext, MEMORY_RANGE_BARRIERS_INFO_KHR);
   if (mem_barriers_info) {
      for (uint32_t i = 0; i < mem_barriers_info->memoryRangeBarrierCount; i++) {
         const VkMemoryRangeBarrierKHR *bar = &mem_barriers_info->pMemoryRangeBarriers[i];
         barriers |= nvk_barrier_flushes_waits(bar->srcStageMask,
                                            bar->srcAccessMask);

         if (bar->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT)
            barriers |= NVK_BARRIER_HOST_WFI_INVALIDATE_SYSMEM;
      }
   }

   if (!(engines & (NVKMD_ENGINE_3D | NVKMD_ENGINE_COMPUTE)))
      barriers &= ~NVK_BARRIER_FLUSH_SHADER_DATA;

   return barriers;
}

static void
nvk_cmd_flush_wait_barriers(struct nvk_cmd_buffer *cmd,
                            enum nvk_barrier barriers,
                            bool wait)
{
   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);

   if (!barriers)
      return;

   if (barriers & NVK_BARRIER_FLUSH_SHADER_DATA) {
      struct nv_push *p = nvk_cmd_buffer_push(cmd, 2);
      const bool do_flush_data = !nvk_opt_no_flush_data_enabled();

      /* This is also implicitly a WFI */
      if (nvk_cmd_buffer_last_subchannel(cmd) == SUBC_NVA097) {
         P_IMMD(p, NVA097, INVALIDATE_SHADER_CACHES, {
            .data = DATA_TRUE,
            .flush_data = do_flush_data ? FLUSH_DATA_TRUE : FLUSH_DATA_FALSE,
            .constant = (barriers & NVK_BARRIER_FLUSH_SHADER_CONST) ? CONSTANT_TRUE : CONSTANT_FALSE,
         });
      } else {
         P_IMMD(p, NVA0C0, INVALIDATE_SHADER_CACHES, {
            .data = DATA_TRUE,
            .flush_data = do_flush_data ? FLUSH_DATA_TRUE : FLUSH_DATA_FALSE,
            .constant = (barriers & NVK_BARRIER_FLUSH_SHADER_CONST) ? CONSTANT_TRUE : CONSTANT_FALSE,
         });
      }
   } else if ((barriers & NVK_BARRIER_WFI) && wait) {
      /* If this comes from a vkCmdSetEvent, we don't need to wait
       *
       * We only need to WFI on a single channel. The others will implicitly get
       * a WFI from the channel switch.
       */
      switch (nvk_cmd_buffer_last_subchannel(cmd)) {
      case SUBC_NV9097: {
         struct nv_push *p = nvk_cmd_buffer_push(cmd, 2);
         P_IMMD(p, NV9097, WAIT_FOR_IDLE, 0);
         break;
      }
      case SUBC_NV90C0: {
         struct nv_push *p = nvk_cmd_buffer_push(cmd, 2);
         P_IMMD(p, NVA0C0, WAIT_FOR_IDLE, 0);
         break;
      }
      default:
         assert(!"Unknown subc");
         FALLTHROUGH;
      case SUBC_NV90B5: {
         if (nvk_cmd_buffer_queue_flags(cmd) & VK_QUEUE_VIDEO_DECODE_BIT_KHR) {
            struct nv_push *p = nvk_cmd_buffer_push(cmd, 2);
            __push_immd(p, SUBC_NV90B5, NVA16F_WFI, 0);
         } else {
            struct nv_push *p = nvk_cmd_buffer_push(cmd, 5);
            P_MTHD(p, NV90B5, LINE_LENGTH_IN);
            P_NV90B5_LINE_LENGTH_IN(p, 0);
            P_NV90B5_LINE_COUNT(p, 0);

            if (pdev->info.cls_copy >= VOLTA_DMA_COPY_A &&
                nvk_ce_flush_gl_enabled()) {
               P_IMMD(p, NVC3B5, LAUNCH_DMA, {
                  .data_transfer_type = DATA_TRANSFER_TYPE_NON_PIPELINED,
                  .multi_line_enable = false,
                  .flush_enable = FLUSH_ENABLE_TRUE,
                  .flush_type = FLUSH_TYPE_GL,
                  .src_memory_layout = SRC_MEMORY_LAYOUT_PITCH,
                  .dst_memory_layout = DST_MEMORY_LAYOUT_PITCH,
                  .remap_enable = REMAP_ENABLE_TRUE,
               });
            } else {
               P_IMMD(p, NV90B5, LAUNCH_DMA, {
                  .data_transfer_type = DATA_TRANSFER_TYPE_NON_PIPELINED,
                  .multi_line_enable = false,
                  .flush_enable = FLUSH_ENABLE_TRUE,
                  /* Note: FLUSH_TYPE=SYS implicitly for NVC3B5+ */
                  .src_memory_layout = SRC_MEMORY_LAYOUT_PITCH,
                  .dst_memory_layout = DST_MEMORY_LAYOUT_PITCH,
                  .remap_enable = REMAP_ENABLE_TRUE,
               });
            }
         }
         break;
      }
      }
   }

   if (barriers & NVK_BARRIER_HOST_WFI_INVALIDATE_SYSMEM) {
      struct nv_push *p = nvk_cmd_buffer_push(cmd, 8);
      uint32_t last_subchannel = nvk_cmd_buffer_last_subchannel(cmd);

      if (pdev->info.cls_eng3d >= HOPPER_A) {
         __push_immd(p, last_subchannel, NVC86F_WFI, 0);
         __push_mthd(p, last_subchannel, NVC86F_MEM_OP_A);
         P_NVC86F_MEM_OP_A(p, {});
         P_NVC86F_MEM_OP_B(p, 0);
         P_NVC86F_MEM_OP_C(p, { .membar_type = 0 });
         P_NVC86F_MEM_OP_D(p, { .operation = OPERATION_MEMBAR });
      } else {
         __push_immd(p, last_subchannel, NV906F_SET_REFERENCE, 0);
      }

      /* MEM_OP_D path is really usable starting with Maxwell B */
      if (pdev->info.cls_eng3d >= MAXWELL_B) {
         __push_mthd(p, last_subchannel, NVC86F_MEM_OP_D);
         P_NVC86F_MEM_OP_D(p, {.operation = OPERATION_L2_SYSMEM_INVALIDATE});
      } else {
         __push_mthd(p, last_subchannel, NV906F_MEM_OP_B);
         P_NV906F_MEM_OP_B(p, {.operation = OPERATION_L2_SYSMEM_INVALIDATE});
      }
   }
}

void
nvk_cmd_flush_wait_dep(struct nvk_cmd_buffer *cmd,
                       const VkDependencyInfo *dep,
                       bool wait)
{
   enum nvk_barrier barriers = nvk_compute_flush_wait_barriers(cmd, dep);
   nvk_cmd_flush_wait_barriers(cmd, barriers, wait);
}

static bool
nvk_local_mme_membar_enabled(void)
{
   static int cached = -1;
   if (cached < 0) {
      const char *env = getenv("NVK_LOCAL_MME_MEMBAR");
      cached = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
   }
   return cached != 0;
}

static bool
nvk_dedup_barrier_wfi_enabled(void)
{
   static int cached = -1;
   if (cached < 0) {
      const char *env = getenv("NVK_DEDUP_BARRIER_WFI");
      cached = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
   }
   return cached != 0;
}

static enum nvk_barrier
nvk_compute_invalidate_barriers(struct nvk_cmd_buffer *cmd,
                                uint32_t dep_count,
                                const VkDependencyInfo *deps)
{
   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   VkQueueFlags queue_flags = nvk_cmd_buffer_queue_flags(cmd);
   const bool skip_indirect_qmd_const =
      nvk_opt_barrier_fast_enabled() &&
      pdev->info.cls_compute >= AMPERE_COMPUTE_B &&
      nvk_mme_dispatch_indirect_enabled() &&
      (queue_flags & VK_QUEUE_GRAPHICS_BIT) != 0;

   enum nvk_barrier barriers = 0;

   for (uint32_t d = 0; d < dep_count; d++) {
      const VkDependencyInfo *dep = &deps[d];

      for (uint32_t i = 0; i < dep->memoryBarrierCount; i++) {
         const VkMemoryBarrier2 *bar = &dep->pMemoryBarriers[i];
         barriers |= nvk_barrier_invalidates(bar->dstStageMask,
                                             bar->dstAccessMask,
                                             skip_indirect_qmd_const);
      }

      for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; i++) {
         const VkBufferMemoryBarrier2 *bar = &dep->pBufferMemoryBarriers[i];
         barriers |= nvk_barrier_invalidates(bar->dstStageMask,
                                             bar->dstAccessMask,
                                             skip_indirect_qmd_const);

         if (bar->dstQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT)
            barriers |= NVK_BARRIER_HOST_WFI_FLUSH_SYSMEM;
      }

      for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; i++) {
         const VkImageMemoryBarrier2 *bar = &dep->pImageMemoryBarriers[i];
         barriers |= nvk_barrier_invalidates(bar->dstStageMask,
                                             bar->dstAccessMask,
                                             skip_indirect_qmd_const);

         if (bar->dstQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT)
            barriers |= NVK_BARRIER_HOST_WFI_FLUSH_SYSMEM;
      }

      const VkMemoryRangeBarriersInfoKHR *mem_barriers_info =
         vk_find_struct_const(dep->pNext, MEMORY_RANGE_BARRIERS_INFO_KHR);
      if (mem_barriers_info) {
         for (uint32_t i = 0; i < mem_barriers_info->memoryRangeBarrierCount; i++) {
            const VkMemoryRangeBarrierKHR *bar = &mem_barriers_info->pMemoryRangeBarriers[i];
            barriers |= nvk_barrier_invalidates(bar->dstStageMask,
                                                bar->dstAccessMask,
                                                skip_indirect_qmd_const);

            if (bar->dstQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT)
               barriers |= NVK_BARRIER_HOST_WFI_FLUSH_SYSMEM;
         }
      }
   }

   enum nvkmd_engines engines =
      nvk_queue_engines_from_queue_flags(queue_flags);

   if (!(engines & (NVKMD_ENGINE_3D | NVKMD_ENGINE_COMPUTE)))
      barriers &= ~(NVK_BARRIER_INVALIDATE_TEX_DATA |
                    NVK_BARRIER_INVALIDATE_RASTER_CACHE |
                    NVK_BARRIER_INVALIDATE_SHADER_DATA |
                    NVK_BARRIER_INVALIDATE_CONSTANT |
                    NVK_BARRIER_INVALIDATE_MME_DATA);

   if (!(engines & NVKMD_ENGINE_COMPUTE))
      barriers &= ~NVK_BARRIER_INVALIDATE_QMD_DATA;

   return barriers;
}

static void
nvk_emit_host_wfi_membar(struct nv_push *p,
                         struct nvk_cmd_buffer *cmd,
                         const struct nvk_physical_device *pdev,
                         enum nvk_barrier barriers)
{
   const bool need_host_flush =
      (barriers & NVK_BARRIER_HOST_WFI_FLUSH_SYSMEM) != 0;
   const bool need_mme =
      (barriers & NVK_BARRIER_INVALIDATE_MME_DATA) != 0;

   if (!need_host_flush && !need_mme)
      return;

   if (pdev->info.cls_eng3d >= HOPPER_A && nvk_dedup_barrier_wfi_enabled() &&
       need_host_flush && need_mme) {
      uint32_t last_subchannel = nvk_cmd_buffer_last_subchannel(cmd);
      __push_immd(p, last_subchannel, NVC86F_WFI, 0);
      __push_mthd(p, last_subchannel, NVC86F_MEM_OP_A);
      P_NVC86F_MEM_OP_A(p, {});
      P_NVC86F_MEM_OP_B(p, 0);
      P_NVC86F_MEM_OP_C(p, { .membar_type = MEMBAR_TYPE_SYS_MEMBAR });
      P_NVC86F_MEM_OP_D(p, { .operation = OPERATION_MEMBAR });
      return;
   }

   if (need_host_flush) {
      uint32_t last_subchannel = nvk_cmd_buffer_last_subchannel(cmd);
      if (pdev->info.cls_eng3d >= HOPPER_A) {
         __push_immd(p, last_subchannel, NVC86F_WFI, 0);
         __push_mthd(p, last_subchannel, NVC86F_MEM_OP_A);
         P_NVC86F_MEM_OP_A(p, {});
         P_NVC86F_MEM_OP_B(p, 0);
         P_NVC86F_MEM_OP_C(p, { .membar_type = 0 });
         P_NVC86F_MEM_OP_D(p, { .operation = OPERATION_MEMBAR });
      } else {
         __push_immd(p, last_subchannel, NV906F_SET_REFERENCE, 0);
      }
   }

   if (need_mme) {
      if (pdev->info.cls_eng3d >= HOPPER_A) {
         /* Keep WFI/MEM_OP on the active subchannel to avoid Compute -> 3D -> Compute drains. */
         uint32_t last_subchannel = nvk_cmd_buffer_last_subchannel(cmd);
         __push_immd(p, last_subchannel, NVC86F_WFI, 0);
         __push_mthd(p, last_subchannel, NVC86F_MEM_OP_A);
         P_NVC86F_MEM_OP_A(p, {});
         P_NVC86F_MEM_OP_B(p, 0);
         P_NVC86F_MEM_OP_C(p, {
            .membar_type = nvk_local_mme_membar_enabled() ? MEMBAR_TYPE_MEMBAR
                                                          : MEMBAR_TYPE_SYS_MEMBAR,
         });
         P_NVC86F_MEM_OP_D(p, { .operation = OPERATION_MEMBAR });

      } else {
         __push_immd(p, SUBC_NV9097, NV906F_SET_REFERENCE, 0);

         if (pdev->info.cls_eng3d >= TURING_A)
            P_IMMD(p, NVC597, MME_DMA_SYSMEMBAR, 0);
      }
   }
}

static void
nvk_cmd_invalidate_deps_internal(struct nvk_cmd_buffer *cmd,
                                 enum nvk_barrier barriers,
                                 bool emit_host_wfi_first)
{
   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);

   if (!barriers)
      return;

   struct nv_push *p = nvk_cmd_buffer_push(cmd, 24);

   if (emit_host_wfi_first)
      nvk_emit_host_wfi_membar(p, cmd, pdev, barriers);

   if (barriers & NVK_BARRIER_INVALIDATE_TEX_DATA) {
      if (pdev->info.cls_eng3d >= MAXWELL_A) {
         if (nvk_cmd_buffer_last_subchannel(cmd) == SUBC_NVA097) {
            P_IMMD(p, NVA097, INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI, {
               .lines = LINES_ALL,
            });
         } else {
            P_IMMD(p, NVA0C0, INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI, {
               .lines = LINES_ALL,
            });
         }
      } else {
         /* On Kepler, the _NO_WFI form doesn't appear to actually work
          * properly.  It exists in the headers but it doesn't fully
          * invalidate everything.  Even doing a full WFI before hand isn't
          * sufficient.
          */
         if (nvk_cmd_buffer_last_subchannel(cmd) == SUBC_NVA097) {
            P_IMMD(p, NVA097, INVALIDATE_TEXTURE_DATA_CACHE, {
               .lines = LINES_ALL,
            });
         } else {
            P_IMMD(p, NVA0C0, INVALIDATE_TEXTURE_DATA_CACHE, {
               .lines = LINES_ALL,
            });
         }
      }
   }

   if (barriers & NVK_BARRIER_INVALIDATE_RASTER_CACHE &&
       dev->vk.enabled_features.pipelineFragmentShadingRate)
      P_IMMD(p, NVC597, INVALIDATE_RASTER_CACHE_NO_WFI, 0);

   if (barriers & (NVK_BARRIER_INVALIDATE_SHADER_DATA |
                   NVK_BARRIER_INVALIDATE_CONSTANT)) {
      if (nvk_cmd_buffer_last_subchannel(cmd) == SUBC_NVA097) {
         P_IMMD(p, NVA097, INVALIDATE_SHADER_CACHES_NO_WFI, {
            .global_data = (barriers & NVK_BARRIER_INVALIDATE_SHADER_DATA) != 0,
            .constant = (barriers & NVK_BARRIER_INVALIDATE_CONSTANT) != 0,
         });
      } else {
         P_IMMD(p, NVA0C0, INVALIDATE_SHADER_CACHES_NO_WFI, {
            .global_data = (barriers & NVK_BARRIER_INVALIDATE_SHADER_DATA) != 0,
            .constant = (barriers & NVK_BARRIER_INVALIDATE_CONSTANT) != 0,
         });
      }
   }

   if (!emit_host_wfi_first)
      nvk_emit_host_wfi_membar(p, cmd, pdev, barriers);

   if ((barriers & NVK_BARRIER_INVALIDATE_QMD_DATA) &&
       pdev->info.cls_compute >= MAXWELL_COMPUTE_B &&
       (!nvk_lazy_subc_begin_enabled() ||
        pdev->info.cls_compute < AMPERE_COMPUTE_B ||
        nvk_cmd_buffer_last_subchannel(cmd) == SUBC_NV90C0))
      P_IMMD(p, NVB1C0, INVALIDATE_SKED_CACHES, 0);
}

void
nvk_cmd_invalidate_deps(struct nvk_cmd_buffer *cmd,
                        uint32_t dep_count,
                        const VkDependencyInfo *deps)
{
   enum nvk_barrier barriers =
      nvk_compute_invalidate_barriers(cmd, dep_count, deps);
   nvk_cmd_invalidate_deps_internal(cmd, barriers, false);
}

static bool
nvk_dep_has_zcull_transition(const VkDependencyInfo *dep)
{
   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; i++) {
      const VkImageMemoryBarrier2 *bar = &dep->pImageMemoryBarriers[i];
      if (bar->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
          bar->oldLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT) {
         VK_FROM_HANDLE(nvk_image, image, bar->image);
         if ((bar->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
              image->zcull_mem != NULL) &&
             bar->newLayout != VK_IMAGE_LAYOUT_UNDEFINED &&
             bar->newLayout != VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT &&
             image->zcull.nil.size_B > 0)
            return true;
      }
   }
   return false;
}

static void
nvk_cmd_image_layout_transition(struct nvk_cmd_buffer *cmd,
                                const VkDependencyInfo *dep)
{
   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; i++) {
      const VkImageMemoryBarrier2 *bar = &dep->pImageMemoryBarriers[i];
      if (bar->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
          bar->oldLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT) {
         VK_FROM_HANDLE(nvk_image, image, bar->image);
         /*
          * zcull hardware kills the context if we try to LOAD_ZCULL on garbage
          * data. Handle this by initializing the zcull data to zero.
          */
         if ((bar->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
              image->zcull_mem != NULL) &&
             bar->newLayout != VK_IMAGE_LAYOUT_UNDEFINED &&
             bar->newLayout != VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT &&
             image->zcull.nil.size_B > 0)
            nvk_cmd_fill_memory_ce(cmd, image->zcull.addr, image->zcull.nil.size_B, 0);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                        const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   const bool opt_fast = nvk_opt_barrier_fast_enabled();
   const bool diag_on = nvk_diag_barriers_enabled();

   enum nvk_barrier flush_barriers =
      nvk_compute_flush_wait_barriers(cmd, pDependencyInfo);
   enum nvk_barrier inv_barriers =
      nvk_compute_invalidate_barriers(cmd, 1, pDependencyInfo);
   const bool has_zcull = nvk_dep_has_zcull_transition(pDependencyInfo);

   uint32_t prev_clean = 0;
   bool same_pos = false;
   if (opt_fast && !has_zcull) {
      const uint32_t cur_pushes =
         util_dynarray_num_elements(&cmd->pushes, struct nvk_cmd_push);
      same_pos = cmd->last_barrier_push_ptr != NULL &&
                 cmd->push.end == cmd->last_barrier_push_ptr &&
                 cur_pushes == cmd->last_barrier_pushes_cnt;
      if (same_pos) {
         prev_clean = cmd->last_barrier_clean_mask;
         flush_barriers &= ~prev_clean;
         inv_barriers &= ~prev_clean;
      } else {
         cmd->last_barrier_clean_mask = 0;
      }
   }

   uint64_t diag_total = 0;
   if (diag_on) {
      diag_total = __atomic_fetch_add(&g_diag_bar.total, 1ULL, __ATOMIC_RELAXED) + 1ULL;
      if (same_pos)
         __atomic_fetch_add(&g_diag_bar.same_pos, 1ULL, __ATOMIC_RELAXED);
      if (same_pos && flush_barriers == 0 && inv_barriers == 0 && !has_zcull)
         __atomic_fetch_add(&g_diag_bar.elided, 1ULL, __ATOMIC_RELAXED);
   }

   if (opt_fast && !has_zcull && flush_barriers == 0 && inv_barriers == 0) {
      if (diag_on)
         nvk_diag_barriers_maybe_dump(diag_total);
      return;
   }

   if (diag_on) {
      if (flush_barriers & NVK_BARRIER_FLUSH_SHADER_DATA)
         __atomic_fetch_add(&g_diag_bar.flush_shader_data, 1ULL, __ATOMIC_RELAXED);
      else if (flush_barriers & NVK_BARRIER_WFI)
         __atomic_fetch_add(&g_diag_bar.wfi_only, 1ULL, __ATOMIC_RELAXED);
      if (inv_barriers & NVK_BARRIER_INVALIDATE_MME_DATA)
         __atomic_fetch_add(&g_diag_bar.mme_data, 1ULL, __ATOMIC_RELAXED);
      if (inv_barriers & NVK_BARRIER_INVALIDATE_QMD_DATA)
         __atomic_fetch_add(&g_diag_bar.qmd_data, 1ULL, __ATOMIC_RELAXED);
      if (inv_barriers & NVK_BARRIER_INVALIDATE_CONSTANT)
         __atomic_fetch_add(&g_diag_bar.inv_const, 1ULL, __ATOMIC_RELAXED);
      if (inv_barriers & NVK_BARRIER_INVALIDATE_TEX_DATA)
         __atomic_fetch_add(&g_diag_bar.inv_tex, 1ULL, __ATOMIC_RELAXED);
      if (inv_barriers & NVK_BARRIER_INVALIDATE_SHADER_DATA)
         __atomic_fetch_add(&g_diag_bar.inv_shader_data, 1ULL, __ATOMIC_RELAXED);
   }

   uint32_t emitted_clean = inv_barriers;
   if (flush_barriers & NVK_BARRIER_FLUSH_SHADER_DATA) {
      emitted_clean |= NVK_BARRIER_WFI |
                       NVK_BARRIER_FLUSH_SHADER_DATA |
                       NVK_BARRIER_INVALIDATE_SHADER_DATA;
   } else if (flush_barriers & NVK_BARRIER_WFI) {
      emitted_clean |= NVK_BARRIER_WFI;
   }
   if (flush_barriers & NVK_BARRIER_HOST_WFI_INVALIDATE_SYSMEM)
      emitted_clean |= NVK_BARRIER_HOST_WFI_INVALIDATE_SYSMEM;

   if (nvk_dedup_barrier_wfi_enabled() && pdev->info.cls_eng3d >= HOPPER_A) {
      uint32_t last_subc = nvk_cmd_buffer_last_subchannel(cmd);
      if (flush_barriers == NVK_BARRIER_WFI &&
          (last_subc == SUBC_NV9097 || last_subc == SUBC_NV90C0) &&
          (inv_barriers & (NVK_BARRIER_HOST_WFI_FLUSH_SYSMEM |
                           NVK_BARRIER_INVALIDATE_MME_DATA)) != 0 &&
          !has_zcull) {
         /* Host NVC86F_WFI drains GR to idle before MEM_OP and _NO_WFI
          * invalidates, replacing the redundant engine WAIT_FOR_IDLE.
          */
         nvk_cmd_invalidate_deps_internal(cmd, inv_barriers, true);
         if (opt_fast) {
            cmd->last_barrier_push_ptr = cmd->push.end;
            cmd->last_barrier_pushes_cnt =
               util_dynarray_num_elements(&cmd->pushes, struct nvk_cmd_push);
            cmd->last_barrier_clean_mask = prev_clean | emitted_clean;
         }
         if (diag_on)
            nvk_diag_barriers_maybe_dump(diag_total);
         return;
      }
   }

   if (opt_fast && !has_zcull &&
       (flush_barriers & NVK_BARRIER_FLUSH_SHADER_DATA) &&
       (inv_barriers & NVK_BARRIER_INVALIDATE_SHADER_DATA)) {
      inv_barriers &= ~NVK_BARRIER_INVALIDATE_SHADER_DATA;
      if (diag_on)
         __atomic_fetch_add(&g_diag_bar.stripped_shader_data, 1ULL, __ATOMIC_RELAXED);
   }

   if (opt_fast && nvk_opt_barrier_fold_const_enabled() && !has_zcull &&
       (flush_barriers & NVK_BARRIER_FLUSH_SHADER_DATA) &&
       (inv_barriers & NVK_BARRIER_INVALIDATE_CONSTANT)) {
      flush_barriers |= NVK_BARRIER_FLUSH_SHADER_CONST;
      inv_barriers &= ~NVK_BARRIER_INVALIDATE_CONSTANT;
   }

   nvk_cmd_flush_wait_barriers(cmd, flush_barriers, true);
   nvk_cmd_image_layout_transition(cmd, pDependencyInfo);
   nvk_cmd_invalidate_deps_internal(cmd, inv_barriers, false);

   if (has_zcull) {
      cmd->last_barrier_push_ptr = NULL;
      cmd->last_barrier_clean_mask = 0;
   } else if (opt_fast) {
      cmd->last_barrier_push_ptr = cmd->push.end;
      cmd->last_barrier_pushes_cnt =
         util_dynarray_num_elements(&cmd->pushes, struct nvk_cmd_push);
      cmd->last_barrier_clean_mask = prev_clean | emitted_clean;
   }

   if (diag_on)
      nvk_diag_barriers_maybe_dump(diag_total);
}

void
nvk_cmd_bind_shaders(struct vk_command_buffer *vk_cmd,
                     uint32_t stage_count,
                     const mesa_shader_stage *stages,
                     struct vk_shader ** const shaders)
{
   struct nvk_cmd_buffer *cmd = container_of(vk_cmd, struct nvk_cmd_buffer, vk);
   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);

   for (uint32_t i = 0; i < stage_count; i++) {
      struct nvk_shader *shader =
         container_of(shaders[i], struct nvk_shader, vk);

      if (shader != NULL) {
         nvk_device_ensure_slm(dev, shader->info.slm_size,
                                    shader->info.crs_size);
      }

      if (stages[i] == MESA_SHADER_COMPUTE ||
          stages[i] == MESA_SHADER_KERNEL)
         nvk_cmd_bind_compute_shader(cmd, shader);
      else
         nvk_cmd_bind_graphics_shader(cmd, stages[i], shader);
   }
}

void
nvk_cmd_bind_device_heaps(struct nvk_cmd_buffer *cmd)
{
   const bool needs_rebind =
      cmd->state.bound_image_heap != NVK_CMD_BOUND_HEAP_DEVICE ||
      cmd->state.bound_sampler_heap != NVK_CMD_BOUND_HEAP_DEVICE;

   if (!needs_rebind)
      return;

   /* Address and size are unused in case of NVK_CMD_BOUND_HEAP_DEVICE */
   cmd->state.bound_image_heap = NVK_CMD_BOUND_HEAP_DEVICE;
   cmd->state.resource_heap = (struct nvk_cmd_heap_state) {
      .addr = 0,
      .size = 0,
      .dirty = NVK_CMD_HEAP_DIRTY_GRAPHICS | NVK_CMD_HEAP_DIRTY_COMPUTE,
   };

   cmd->state.bound_sampler_heap = NVK_CMD_BOUND_HEAP_DEVICE;
   cmd->state.sampler_heap = (struct nvk_cmd_heap_state) {
      .addr = 0,
      .size = 0,
      .dirty = NVK_CMD_HEAP_DIRTY_GRAPHICS | NVK_CMD_HEAP_DIRTY_COMPUTE,
   };
}

void
nvk_cmd_flush_image_heap(struct nvk_cmd_buffer *cmd,
                         VkPipelineBindPoint bind_point)
{
   struct nvk_cmd_heap_state *heap_state = &cmd->state.resource_heap;

   assert(bind_point == VK_PIPELINE_BIND_POINT_COMPUTE ||
          bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS);

   const enum nvk_cmd_heap_dirty dirty_state =
      bind_point == VK_PIPELINE_BIND_POINT_COMPUTE
         ? heap_state->dirty & NVK_CMD_HEAP_DIRTY_COMPUTE
         : heap_state->dirty & NVK_CMD_HEAP_DIRTY_GRAPHICS;

   if (!dirty_state)
      return;

   /* Now we are about to bind, force split pushbuf */
   nvk_cmd_buffer_flush_push(cmd, false);

   const enum nvk_cmd_push_type push_type =
      cmd->state.bound_image_heap == NVK_CMD_BOUND_HEAP_DEVICE
         ? NVK_CMD_PUSH_BIND_DEVICE_HEAPS
         : NVK_CMD_PUSH_BIND_IMAGE_HEAP;

   if (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE) {
      struct nvk_cmd_push push = {
         .type = push_type,
         .bind_type = NVK_CMD_PUSH_BIND_COMPUTE,
         .addr = heap_state->addr,
         .range = heap_state->size,
      };
      util_dynarray_append(&cmd->pushes, push);
   }

   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      struct nvk_cmd_push push = {
         .type = push_type,
         .bind_type = NVK_CMD_PUSH_BIND_GRAPHICS,
         .addr = heap_state->addr,
         .range = heap_state->size,
      };
      util_dynarray_append(&cmd->pushes, push);
   }

   heap_state->dirty &= ~dirty_state;
}

void
nvk_cmd_flush_sampler_heap(struct nvk_cmd_buffer *cmd,
                           VkPipelineBindPoint bind_point)
{
   struct nvk_cmd_heap_state *heap_state = &cmd->state.sampler_heap;

   assert(bind_point == VK_PIPELINE_BIND_POINT_COMPUTE ||
          bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS);

   const enum nvk_cmd_heap_dirty dirty_state =
      bind_point == VK_PIPELINE_BIND_POINT_COMPUTE
         ? heap_state->dirty & NVK_CMD_HEAP_DIRTY_COMPUTE
         : heap_state->dirty & NVK_CMD_HEAP_DIRTY_GRAPHICS;

   if (!dirty_state)
      return;

   /* Now we are about to bind, force split pushbuf */
   nvk_cmd_buffer_flush_push(cmd, false);

   const enum nvk_cmd_push_type push_type =
      cmd->state.bound_sampler_heap == NVK_CMD_BOUND_HEAP_DEVICE
         ? NVK_CMD_PUSH_BIND_DEVICE_HEAPS
         : NVK_CMD_PUSH_BIND_SAMPLER_HEAP;

   if (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE) {
      struct nvk_cmd_push push = {
         .type = push_type,
         .bind_type = NVK_CMD_PUSH_BIND_COMPUTE,
         .addr = heap_state->addr,
         .range = heap_state->size,
      };
      util_dynarray_append(&cmd->pushes, push);
   }

   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      struct nvk_cmd_push push = {
         .type = push_type,
         .bind_type = NVK_CMD_PUSH_BIND_GRAPHICS,
         .addr = heap_state->addr,
         .range = heap_state->size,
      };
      util_dynarray_append(&cmd->pushes, push);
   }

   heap_state->dirty &= ~dirty_state;
}

#define NVK_VK_GRAPHICS_STAGE_BITS (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT)

void
nvk_cmd_dirty_cbufs_for_descriptors(struct nvk_cmd_buffer *cmd,
                                    VkShaderStageFlags stages,
                                    uint32_t sets_start, uint32_t sets_end)
{
   if (!(stages & NVK_VK_GRAPHICS_STAGE_BITS))
      return;

   const struct nvk_shader *mesh_shader =
      cmd->state.gfx.shaders[MESA_SHADER_MESH];
   const bool has_task_shader =
      mesh_shader != NULL && mesh_shader->info.mesh.has_task_shader;

   uint32_t groups = 0;
   u_foreach_bit(i, stages & NVK_VK_GRAPHICS_STAGE_BITS) {
      mesa_shader_stage stage = vk_to_mesa_shader_stage(1 << i);
      uint32_t g = nvk_cbuf_binding_for_stage(stage, has_task_shader);
      groups |= BITFIELD_BIT(g);
   }

   u_foreach_bit(g, groups) {
      struct nvk_cbuf_group *group = &cmd->state.gfx.cbuf_groups[g];

      for (uint32_t i = 0; i < ARRAY_SIZE(group->cbufs); i++) {
         const struct nvk_cbuf *cbuf = &group->cbufs[i];
         switch (cbuf->type) {
         case NVK_CBUF_TYPE_INVALID:
         case NVK_CBUF_TYPE_ROOT_DESC:
         case NVK_CBUF_TYPE_SHADER_DATA:
            break;

         case NVK_CBUF_TYPE_DESC_SET:
         case NVK_CBUF_TYPE_UBO_DESC:
         case NVK_CBUF_TYPE_DYNAMIC_UBO:
            if (cbuf->desc_set >= sets_start && cbuf->desc_set < sets_end)
               group->dirty |= BITFIELD_BIT(i);
            break;

         default:
            UNREACHABLE("Invalid cbuf type");
         }
      }
   }
}

static void
nvk_bind_descriptor_sets(struct nvk_cmd_buffer *cmd,
                         struct nvk_descriptor_state *desc,
                         const VkBindDescriptorSetsInfoKHR *info)
{
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, info->layout);
   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);

   uint32_t dynamic_buffers[4][NVK_MAX_DYNAMIC_BUFFERS];
   uint8_t set_dynamic_buffer_start[NVK_MAX_SETS];

   /* Read off the current dynamic buffer start array so we can use it to
    * determine where we should start binding dynamic buffers.
    */
   nvk_descriptor_state_get_root_array(desc, set_dynamic_buffer_start,
                                       0, NVK_MAX_SETS,
                                       set_dynamic_buffer_start);

   /* From the Vulkan 1.3.275 spec:
    *
    *    "When binding a descriptor set (see Descriptor Set Binding) to
    *    set number N...
    *
    *    If, additionally, the previously bound descriptor set for set
    *    N was bound using a pipeline layout not compatible for set N,
    *    then all bindings in sets numbered greater than N are
    *    disturbed."
    *
    * This means that, if some earlier set gets bound in such a way that
    * it changes set_dynamic_buffer_start[s], this binding is implicitly
    * invalidated.
    */
   const uint8_t dyn_buffer_start =
      pipeline_layout->dynamic_descriptor_offset[info->firstSet];
   uint8_t dyn_buffer_end = dyn_buffer_start;

   uint32_t next_dyn_offset = 0;
   for (uint32_t i = 0; i < info->descriptorSetCount; ++i) {
      unsigned s = i + info->firstSet;
      VK_FROM_HANDLE(nvk_descriptor_set, set, info->pDescriptorSets[i]);

      if (desc->sets[s].type != NVK_DESCRIPTOR_SET_TYPE_SET ||
          desc->sets[s].set != set) {
         struct nvk_buffer_address set_addr;
         if (set != NULL) {
            desc->sets[s].type = NVK_DESCRIPTOR_SET_TYPE_SET;
            desc->sets[s].set = set;
            set_addr = nvk_descriptor_set_addr(set);
         } else {
            desc->sets[s].type = NVK_DESCRIPTOR_SET_TYPE_NONE;
            desc->sets[s].set = NULL;
            set_addr = NVK_BUFFER_ADDRESS_NULL;
         }
         nvk_descriptor_state_set_root(cmd, desc, sets[s], set_addr);
      }

      set_dynamic_buffer_start[s] = dyn_buffer_end;

      if (pipeline_layout->set_layouts[s] != NULL) {
         const struct nvk_descriptor_set_layout *set_layout =
            vk_to_nvk_descriptor_set_layout(pipeline_layout->set_layouts[s]);

         if (set != NULL && set_layout->vk.dynamic_descriptor_count > 0) {
            for (uint32_t j = 0; j < set_layout->vk.dynamic_descriptor_count; j++) {
               union nvk_buffer_descriptor db = set->dynamic_buffers[j];
               uint32_t offset = info->pDynamicOffsets[next_dyn_offset + j];
               if (BITSET_TEST(set_layout->dynamic_ubos, j) &&
                   nvk_use_bindless_cbuf(&pdev->info)) {
                  assert((offset & 0xf) == 0);
                  if (nvk_use_bindless_cbuf_2(&pdev->info)) {
                     db.cbuf2.base_addr_shift_6 += offset >> 6;
                  } else {
                     db.cbuf.base_addr_shift_4 += offset >> 4;
                  }
               } else {
                  db.addr.base_addr += offset;
               }
               for (int k = 0; k < 4; k++)
                  dynamic_buffers[k][dyn_buffer_end + j] = db.values[k];
            }
            next_dyn_offset += set->layout->vk.dynamic_descriptor_count;
         }

         dyn_buffer_end += set_layout->vk.dynamic_descriptor_count;
      } else {
         assert(set == NULL);
      }
   }
   assert(dyn_buffer_end <= NVK_MAX_DYNAMIC_BUFFERS);
   assert(next_dyn_offset <= info->dynamicOffsetCount);

   if (dyn_buffer_end > dyn_buffer_start) {
      desc->has_dynamic_buffers = true;
      for (int i = 0; i < 4; i++)
         nvk_descriptor_state_set_root_array(cmd, desc, dynamic_buffers[i],
                                             dyn_buffer_start, dyn_buffer_end - dyn_buffer_start,
                                             &dynamic_buffers[i][dyn_buffer_start]);
   }

   /* We need to at least sync everything from first_set to NVK_MAX_SETS.
    * However, we only save anything if firstSet >= 4 so we may as well sync
    * everything just to be safe.
    */
   nvk_descriptor_state_set_root_array(cmd, desc, set_dynamic_buffer_start,
                                       0, NVK_MAX_SETS,
                                       set_dynamic_buffer_start);

   nvk_cmd_dirty_cbufs_for_descriptors(cmd, info->stageFlags, info->firstSet,
                                       info->firstSet + info->descriptorSetCount);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdBindDescriptorSets2KHR(VkCommandBuffer commandBuffer,
                              const VkBindDescriptorSetsInfoKHR *pBindDescriptorSetsInfo)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);

   nvk_cmd_bind_device_heaps(cmd);

   if (pBindDescriptorSetsInfo->stageFlags & NVK_VK_GRAPHICS_STAGE_BITS) {
      nvk_bind_descriptor_sets(cmd, &cmd->state.gfx.descriptors,
                               pBindDescriptorSetsInfo);
   }

   if (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      nvk_bind_descriptor_sets(cmd, &cmd->state.cs.descriptors,
                               pBindDescriptorSetsInfo);
   }

   if (pBindDescriptorSetsInfo->stageFlags & NVK_SHADER_STAGE_RT_BITS) {
      nvk_bind_descriptor_sets(cmd, &cmd->state.rt.descriptors,
                               pBindDescriptorSetsInfo);
   }
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdBindDescriptorBuffersEXT(VkCommandBuffer commandBuffer,
                                uint32_t bufferCount,
                                const VkDescriptorBufferBindingInfoEXT *pBindingInfos)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);

   nvk_cmd_bind_device_heaps(cmd);

   for (uint32_t i = 0; i < bufferCount; i++) {
      cmd->state.descriptor_buffers[i] = pBindingInfos[i].address;
#ifdef __APPLE__
      if (pBindingInfos[i].address != 0)
         nvkmd_nvgpu_record_bda_va(pBindingInfos[i].address, 8U);
#endif
   }
}

static void
nvk_set_descriptor_buffer_offsets(struct nvk_cmd_buffer *cmd,
                                  struct nvk_descriptor_state *desc,
                                  const VkSetDescriptorBufferOffsetsInfoEXT *info)
{
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, info->layout);

   for (uint32_t i = 0; i < info->setCount; ++i) {
      const uint32_t s = i + info->firstSet;

      desc->sets[s].type = NVK_DESCRIPTOR_SET_TYPE_BUFFER;
      desc->sets[s].set = NULL;

      struct nvk_buffer_address set_addr;
      if (pipeline_layout->set_layouts[s] != NULL) {
         const struct nvk_descriptor_set_layout *set_layout =
            vk_to_nvk_descriptor_set_layout(pipeline_layout->set_layouts[s]);
         assert(set_layout->flags &
                VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT);

         const uint64_t buffer_base_addr =
            cmd->state.descriptor_buffers[info->pBufferIndices[i]];

         set_addr = (struct nvk_buffer_address) {
            .base_addr = buffer_base_addr + info->pOffsets[i],
            .size = set_layout->max_buffer_size,
         };
      } else {
         set_addr = NVK_BUFFER_ADDRESS_NULL;
      }
      nvk_descriptor_state_set_root(cmd, desc, sets[s], set_addr);
   }

   nvk_cmd_dirty_cbufs_for_descriptors(cmd, info->stageFlags,
                                       info->firstSet,
                                       info->firstSet + info->setCount);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdSetDescriptorBufferOffsets2EXT(VkCommandBuffer commandBuffer,
                                      const VkSetDescriptorBufferOffsetsInfoEXT *pInfo)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);

   nvk_cmd_bind_device_heaps(cmd);

   if (pInfo->stageFlags & NVK_VK_GRAPHICS_STAGE_BITS) {
      nvk_set_descriptor_buffer_offsets(cmd, &cmd->state.gfx.descriptors,
                                        pInfo);
   }

   if (pInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      nvk_set_descriptor_buffer_offsets(cmd, &cmd->state.cs.descriptors,
                                        pInfo);
   }

   if (pInfo->stageFlags & NVK_SHADER_STAGE_RT_BITS) {
      nvk_set_descriptor_buffer_offsets(cmd, &cmd->state.rt.descriptors,
                                        pInfo);
   }
}

static void
nvk_bind_embedded_samplers(struct nvk_cmd_buffer *cmd,
                           struct nvk_descriptor_state *desc,
                           const VkBindDescriptorBufferEmbeddedSamplersInfoEXT *info)
{
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, info->layout);
   const struct nvk_descriptor_set_layout *set_layout =
      vk_to_nvk_descriptor_set_layout(pipeline_layout->set_layouts[info->set]);

   struct nvk_buffer_address set_addr = {
      .base_addr = set_layout->embedded_samplers_addr,
      .size = set_layout->non_variable_descriptor_buffer_size,
   };
   nvk_descriptor_state_set_root(cmd, desc, sets[info->set], set_addr);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdBindDescriptorBufferEmbeddedSamplers2EXT(
    VkCommandBuffer commandBuffer,
    const VkBindDescriptorBufferEmbeddedSamplersInfoEXT *pInfo)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);

   nvk_cmd_bind_device_heaps(cmd);

   if (pInfo->stageFlags & NVK_VK_GRAPHICS_STAGE_BITS) {
      nvk_bind_embedded_samplers(cmd, &cmd->state.gfx.descriptors, pInfo);
   }

   if (pInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      nvk_bind_embedded_samplers(cmd, &cmd->state.cs.descriptors, pInfo);
   }

   if (pInfo->stageFlags & NVK_SHADER_STAGE_RT_BITS) {
      nvk_bind_embedded_samplers(cmd, &cmd->state.rt.descriptors, pInfo);
   }
}

static void
nvk_push_constants(UNUSED struct nvk_cmd_buffer *cmd,
                   struct nvk_descriptor_state *desc,
                   const VkPushConstantsInfoKHR *info)
{
   nvk_descriptor_state_set_root_array(cmd, desc, push,
                                       info->offset, info->size,
                                       (char *)info->pValues);
}


VKAPI_ATTR void VKAPI_CALL
nvk_CmdPushConstants2KHR(VkCommandBuffer commandBuffer,
                         const VkPushConstantsInfoKHR *pPushConstantsInfo)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);

   nvk_cmd_bind_device_heaps(cmd);

   if (pPushConstantsInfo->stageFlags & NVK_VK_GRAPHICS_STAGE_BITS)
      nvk_push_constants(cmd, &cmd->state.gfx.descriptors, pPushConstantsInfo);

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
      nvk_push_constants(cmd, &cmd->state.cs.descriptors, pPushConstantsInfo);

   if (pPushConstantsInfo->stageFlags & NVK_SHADER_STAGE_RT_BITS)
      nvk_push_constants(cmd, &cmd->state.rt.descriptors, pPushConstantsInfo);
}

static struct nvk_push_descriptor_set *
nvk_cmd_push_descriptors(struct nvk_cmd_buffer *cmd,
                         struct nvk_descriptor_state *desc,
                         uint32_t set)
{
   assert(set < NVK_MAX_SETS);
   if (unlikely(desc->sets[set].push == NULL)) {
      desc->sets[set].push = vk_zalloc(&cmd->vk.pool->alloc,
                                       sizeof(*desc->sets[set].push), 8,
                                       VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (unlikely(desc->sets[set].push == NULL)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return NULL;
      }
   }

   /* Pushing descriptors replaces whatever sets are bound */
   desc->sets[set].type = NVK_DESCRIPTOR_SET_TYPE_PUSH;
   desc->sets[set].set = NULL;
   desc->push_dirty |= BITFIELD_BIT(set);

   return desc->sets[set].push;
}

static void
nvk_push_descriptor_set(struct nvk_cmd_buffer *cmd,
                        struct nvk_descriptor_state *desc,
                        const VkPushDescriptorSetInfoKHR *info)
{
   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, info->layout);

   struct nvk_push_descriptor_set *push_set =
      nvk_cmd_push_descriptors(cmd, desc, info->set);
   if (unlikely(push_set == NULL))
      return;

   struct nvk_descriptor_set_layout *set_layout =
      vk_to_nvk_descriptor_set_layout(pipeline_layout->set_layouts[info->set]);

   nvk_push_descriptor_set_update(dev, push_set, set_layout,
                                  info->descriptorWriteCount,
                                  info->pDescriptorWrites);

   nvk_cmd_dirty_cbufs_for_descriptors(cmd, info->stageFlags,
                                       info->set, info->set + 1);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdPushDescriptorSet2KHR(VkCommandBuffer commandBuffer,
                             const VkPushDescriptorSetInfoKHR *pPushDescriptorSetInfo)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);

   nvk_cmd_bind_device_heaps(cmd);

   if (pPushDescriptorSetInfo->stageFlags & NVK_VK_GRAPHICS_STAGE_BITS) {
      nvk_push_descriptor_set(cmd, &cmd->state.gfx.descriptors,
                              pPushDescriptorSetInfo);
   }

   if (pPushDescriptorSetInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      nvk_push_descriptor_set(cmd, &cmd->state.cs.descriptors,
                              pPushDescriptorSetInfo);
   }

   if (pPushDescriptorSetInfo->stageFlags & NVK_SHADER_STAGE_RT_BITS) {
      nvk_push_descriptor_set(cmd, &cmd->state.rt.descriptors,
                              pPushDescriptorSetInfo);
   }
}

void
nvk_cmd_buffer_flush_push_descriptors(struct nvk_cmd_buffer *cmd,
                                      struct nvk_descriptor_state *desc)
{
   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   const uint32_t min_cbuf_alignment = nvk_min_cbuf_alignment(&pdev->info);
   VkResult result;

   const bool diag_on = nvk_diag_barriers_enabled();

   u_foreach_bit(set_idx, desc->push_dirty) {
      if (desc->sets[set_idx].type != NVK_DESCRIPTOR_SET_TYPE_PUSH)
         continue;

      struct nvk_push_descriptor_set *push_set = desc->sets[set_idx].push;
      const uint32_t sz = push_set->max_buffer_size;
      uint64_t push_set_addr;
      result = nvk_cmd_buffer_upload_data(cmd, push_set->data, sz,
                                          min_cbuf_alignment,
                                          &push_set_addr);
      if (unlikely(result != VK_SUCCESS)) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }
      if (unlikely(diag_on))
         nvk_diag_barriers_record_push_desc(sz, false);

      struct nvk_buffer_address set_addr = {
         .base_addr = push_set_addr,
         .size = sz,
      };
      nvk_descriptor_state_set_root(cmd, desc, sets[set_idx], set_addr);
   }
   desc->push_dirty = 0;
}

void
nvk_cmd_buffer_flush_printf_buffer(struct nvk_cmd_buffer *cmd,
                                   struct nvk_descriptor_state *desc)
{
   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);

   if (!NAK_CAN_PRINTF)
      return;

   struct nvkmd_mem *bo = (struct nvkmd_mem *) dev->printf.bo;
   nvk_descriptor_state_set_root(cmd, desc, printf_buffer_addr,
                                 bo->va->addr);
}

bool
nvk_cmd_buffer_get_cbuf_addr(struct nvk_cmd_buffer *cmd,
                             const struct nvk_descriptor_state *desc,
                             const struct nvk_shader *shader,
                             const struct nvk_cbuf *cbuf,
                             struct nvk_buffer_address *addr_out)
{
   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);

   switch (cbuf->type) {
   case NVK_CBUF_TYPE_INVALID:
      *addr_out = (struct nvk_buffer_address) { .size = 0 };
      return true;

   case NVK_CBUF_TYPE_ROOT_DESC:
      UNREACHABLE("The caller should handle root descriptors");
      return false;

   case NVK_CBUF_TYPE_SHADER_DATA:
      *addr_out = (struct nvk_buffer_address) {
         .base_addr = shader->data_addr,
         .size = shader->data_size,
      };
      return true;

   case NVK_CBUF_TYPE_DESC_SET:
      nvk_descriptor_state_get_root(desc, sets[cbuf->desc_set], addr_out);
      return true;

   case NVK_CBUF_TYPE_DYNAMIC_UBO: {
      uint8_t dyn_idx;
      nvk_descriptor_state_get_root(
         desc, set_dynamic_buffer_start[cbuf->desc_set], &dyn_idx);
      dyn_idx += cbuf->dynamic_idx;
      union nvk_buffer_descriptor ubo_desc;
      for (int i = 0; i < 4; i++)
         nvk_descriptor_state_get_root(desc, dynamic_buffers[i][dyn_idx], &ubo_desc.values[i]);
      *addr_out = nvk_ubo_descriptor_addr(pdev, ubo_desc);
      return true;
   }

   case NVK_CBUF_TYPE_UBO_DESC: {
      if (desc->sets[cbuf->desc_set].type != NVK_DESCRIPTOR_SET_TYPE_PUSH)
         return false;

      struct nvk_push_descriptor_set *push = desc->sets[cbuf->desc_set].push;
      if (push == NULL)
         return false;

      assert(cbuf->desc_offset < NVK_PUSH_DESCRIPTOR_SET_SIZE);
      union nvk_buffer_descriptor desc;
      memcpy(&desc, &push->data[cbuf->desc_offset], sizeof(desc));
      *addr_out = nvk_ubo_descriptor_addr(pdev, desc);
      return true;
   }

   default:
      UNREACHABLE("Invalid cbuf type");
   }
}

uint64_t
nvk_cmd_buffer_get_cbuf_descriptor_addr(struct nvk_cmd_buffer *cmd,
                                        const struct nvk_descriptor_state *desc,
                                        const struct nvk_cbuf *cbuf)
{
   assert(cbuf->type == NVK_CBUF_TYPE_UBO_DESC);
   switch (desc->sets[cbuf->desc_set].type) {
   case NVK_DESCRIPTOR_SET_TYPE_SET:
   case NVK_DESCRIPTOR_SET_TYPE_BUFFER: {
      struct nvk_buffer_address set_addr;
      nvk_descriptor_state_get_root(desc, sets[cbuf->desc_set], &set_addr);

      assert(cbuf->desc_offset < set_addr.size);
      return set_addr.base_addr + cbuf->desc_offset;
   }

   default:
      UNREACHABLE("Unknown descriptor set type");
   }
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdPushDescriptorSetWithTemplate2KHR(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetWithTemplateInfoKHR *pPushDescriptorSetWithTemplateInfo)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);
   VK_FROM_HANDLE(vk_descriptor_update_template, template,
                  pPushDescriptorSetWithTemplateInfo->descriptorUpdateTemplate);
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout,
                  pPushDescriptorSetWithTemplateInfo->layout);
   const uint32_t set = pPushDescriptorSetWithTemplateInfo->set;

   nvk_cmd_bind_device_heaps(cmd);

   struct nvk_descriptor_state *desc =
      nvk_get_descriptors_state(cmd, template->bind_point);
   struct nvk_push_descriptor_set *push_set =
      nvk_cmd_push_descriptors(cmd, desc, set);
   if (unlikely(push_set == NULL))
      return;

   struct nvk_descriptor_set_layout *set_layout =
      vk_to_nvk_descriptor_set_layout(pipeline_layout->set_layouts[set]);

   nvk_push_descriptor_set_update_template(dev, push_set, set_layout, template,
                                           pPushDescriptorSetWithTemplateInfo->pData);

   /* We don't know the actual set of stages here so assume everything */
   nvk_cmd_dirty_cbufs_for_descriptors(cmd, NVK_VK_GRAPHICS_STAGE_BITS |
                                            VK_SHADER_STAGE_COMPUTE_BIT,
                                       set, set + 1);
}
