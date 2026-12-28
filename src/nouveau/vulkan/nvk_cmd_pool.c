/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "nvk_cmd_pool.h"

#include "nvk_device.h"
#include "nvk_entrypoints.h"
#include "nvk_physical_device.h"
#include "nvkmd/nvkmd.h"
#ifdef __APPLE__
#include <stdlib.h>

static bool
nvk_cmd_upload_bar1_enabled(void)
{
   static int cached = -1;
   if (cached < 0) {
      const char *e = getenv("NVK_CMD_UPLOAD_BAR1");
      cached = (e && e[0] == '1' && e[1] == '\0') ? 1 : 0;
   }
   return cached != 0;
}

bool
nvk_cmd_upload_vram_enabled(void)
{
   static int cached = -1;
   if (cached < 0) {
      const char *e = getenv("NVK_CMD_UPLOAD_VRAM");
      if (e && (e[0] == '0' || e[0] == 'n' || e[0] == 'N' || e[0] == 'f' || e[0] == 'F'))
         cached = 0;
      else
         cached = 1;
   }
   return cached != 0;
}

bool
nvk_cmd_push_vram_enabled(void)
{
   static int cached = -1;
   if (cached < 0) {
      const char *e = getenv("NVK_CMD_PUSH_VRAM");
      if (e && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y' || e[0] == 't' || e[0] == 'T'))
         cached = 1;
      else
         cached = 0; /* Opt-in only: SYNC_WAIT drains GR0 and adds +190 MB/s pex_drx */
   }
   return cached != 0;
}

static bool
nvk_cmd_upload_gart_ro_enabled(void)
{
   static int cached = -1;
   if (cached < 0) {
      const char *e = getenv("NVK_CMD_UPLOAD_GART_RO");
      if (e && (e[0] == '0' || e[0] == 'n' || e[0] == 'N' || e[0] == 'f' || e[0] == 'F')) {
         cached = 0;
      } else if (e && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y' || e[0] == 't' || e[0] == 'T')) {
         cached = 1;
      } else {
         const char *ev = getenv("NVK_CMD_UPLOAD_VRAM");
         if (ev && (ev[0] == '0' || ev[0] == 'n' || ev[0] == 'N' || ev[0] == 'f' || ev[0] == 'F'))
            cached = 1; /* Fall back to GART_RO when VRAM upload is explicitly disabled */
         else
            cached = 0; /* Default to VRAM upload slabs (proven +15-30% FPS vs GART_RO) */
      }
   }
   return cached != 0;
}

static bool
nvk_cmd_bar1_slab_enabled(void)
{
   static int cached = -1;
   if (cached < 0) {
      const char *e = getenv("NVK_CMD_BAR1_SLAB");
      if (e && (e[0] == '0' || e[0] == 'n' || e[0] == 'N' || e[0] == 'f' || e[0] == 'F')) {
         cached = 0;
      } else if (e && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y' || e[0] == 't' || e[0] == 'T')) {
         cached = 1;
      } else {
         cached = 0; /* Prefer 3 GB/s COPY5 VRAM slabs over BAR1 MMIO writes */
      }
   }
   return cached != 0;
}

static bool
nvk_cmd_push_bar1_enabled(void)
{
   static int cached = -1;
   if (cached < 0) {
      const char *e = getenv("NVK_CMD_PUSH_BAR1");
      if (e && (e[0] == '0' || e[0] == 'n' || e[0] == 'N' || e[0] == 'f' || e[0] == 'F'))
         cached = 0;
      else
         cached = 1;
   }
   return cached != 0;
}

static struct nvk_cmd_host_slab *
nvk_cmd_host_slab_create(size_t size)
{
   struct nvk_cmd_host_slab *slab = malloc(sizeof(*slab));
   if (!slab)
      return NULL;
   void *ptr = NULL;
   if (posix_memalign(&ptr, 4096, size) != 0 || !ptr) {
      free(slab);
      return NULL;
   }
   slab->refcnt = 1;
   slab->ptr = ptr;
   return slab;
}

static inline void
nvk_cmd_host_slab_ref(struct nvk_cmd_host_slab *slab)
{
   __atomic_add_fetch(&slab->refcnt, 1, __ATOMIC_RELAXED);
}

void
nvk_cmd_host_slab_unref(struct nvk_cmd_host_slab *slab)
{
   if (slab && __atomic_sub_fetch(&slab->refcnt, 1, __ATOMIC_ACQ_REL) == 0) {
      free(slab->ptr);
      free(slab);
   }
}

#define NVK_CMD_SLAB_SIZE (2U << 20) /* 2 MiB huge-page slab = 32 x 64 KiB chunks */

static VkResult
nvk_cmd_alloc_bar1_slab_chunk(struct nvk_device *dev,
                              struct vk_object_base *log_obj,
                              struct nvk_cmd_mem *mem,
                              bool is_push)
{
   VkResult result = VK_SUCCESS;
   simple_mtx_lock(&dev->cmd_slab_mtx);
   struct nvkmd_mem **slab_ptr = is_push ? &dev->cmd_push_bar1_slab : &dev->cmd_upload_bar1_slab;
   struct nvk_cmd_host_slab **host_ptr = is_push ? &dev->cmd_push_host_slab : &dev->cmd_upload_host_slab;
   uint32_t *used_ptr = is_push ? &dev->cmd_push_bar1_used_B : &dev->cmd_upload_bar1_used_B;

   if (*slab_ptr == NULL || *host_ptr == NULL ||
       *used_ptr + NVK_CMD_MEM_SIZE > NVK_CMD_SLAB_SIZE) {
      if (!nvkmd_nvgpu_bar1_has_headroom(dev->nvkmd, NVK_CMD_SLAB_SIZE)) {
         simple_mtx_unlock(&dev->cmd_slab_mtx);
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }
      struct nvkmd_mem *bar1_slab = NULL;
      result = nvkmd_dev_alloc_mapped_mem(dev->nvkmd, log_obj,
                                          NVK_CMD_SLAB_SIZE, NVK_CMD_SLAB_SIZE,
                                          NVKMD_MEM_VRAM, NVKMD_MEM_MAP_WR,
                                          &bar1_slab);
      if (result == VK_SUCCESS) {
         struct nvk_cmd_host_slab *host_slab = nvk_cmd_host_slab_create(NVK_CMD_SLAB_SIZE);
         if (!host_slab) {
            nvkmd_mem_unref(bar1_slab);
            result = VK_ERROR_OUT_OF_HOST_MEMORY;
         } else {
            if (*slab_ptr)
               nvkmd_mem_unref(*slab_ptr);
            if (*host_ptr)
               nvk_cmd_host_slab_unref(*host_ptr);
            *slab_ptr = bar1_slab;
            *host_ptr = host_slab;
            *used_ptr = 0;
         }
      }
   }
   if (result == VK_SUCCESS) {
      nvkmd_mem_ref(*slab_ptr);
      nvk_cmd_host_slab_ref(*host_ptr);
      mem->mem = *slab_ptr;
      mem->host_slab = *host_ptr;
      mem->staging_mem = NULL;
      mem->mem_offset_B = *used_ptr;
      *used_ptr += NVK_CMD_MEM_SIZE;
   }
   simple_mtx_unlock(&dev->cmd_slab_mtx);
   return result;
}

static VkResult
nvk_cmd_alloc_push_gart_slab_chunk(struct nvk_device *dev,
                                   struct vk_object_base *log_obj,
                                   struct nvk_cmd_mem *mem)
{
   VkResult result = VK_SUCCESS;
   simple_mtx_lock(&dev->cmd_slab_mtx);
   if (dev->cmd_push_gart_slab == NULL ||
       dev->cmd_push_slab_used_B + NVK_CMD_MEM_SIZE > NVK_CMD_SLAB_SIZE) {
      struct nvkmd_mem *slab = NULL;
      result = nvkmd_dev_alloc_mapped_mem(dev->nvkmd, log_obj,
                                          NVK_CMD_SLAB_SIZE, NVK_CMD_SLAB_SIZE,
                                          NVKMD_MEM_GART | NVKMD_MEM_COHERENT,
                                          NVKMD_MEM_MAP_WR, &slab);
      if (result == VK_SUCCESS) {
         if (dev->cmd_push_gart_slab)
            nvkmd_mem_unref(dev->cmd_push_gart_slab);
         dev->cmd_push_gart_slab = slab;
         dev->cmd_push_slab_used_B = 0;
      }
   }
   if (result == VK_SUCCESS) {
      nvkmd_mem_ref(dev->cmd_push_gart_slab);
      mem->mem = dev->cmd_push_gart_slab;
      mem->staging_mem = NULL;
      mem->mem_offset_B = dev->cmd_push_slab_used_B;
      dev->cmd_push_slab_used_B += NVK_CMD_MEM_SIZE;
   }
   simple_mtx_unlock(&dev->cmd_slab_mtx);
   return result;
}

static VkResult
nvk_cmd_alloc_upload_ro_slab_chunk(struct nvk_device *dev,
                                   struct vk_object_base *log_obj,
                                   struct nvk_cmd_mem *mem)
{
   VkResult result = VK_SUCCESS;
   simple_mtx_lock(&dev->cmd_slab_mtx);
   if (dev->cmd_upload_ro_slab == NULL ||
       dev->cmd_upload_ro_used_B + NVK_CMD_MEM_SIZE > NVK_CMD_SLAB_SIZE) {
      struct nvkmd_mem *slab = NULL;
      result = nvkmd_dev_alloc_mapped_mem(dev->nvkmd, log_obj,
                                          NVK_CMD_SLAB_SIZE, NVK_CMD_SLAB_SIZE,
                                          NVKMD_MEM_GART | NVKMD_MEM_GART_CACHED_RO,
                                          NVKMD_MEM_MAP_WR, &slab);
      if (result == VK_SUCCESS) {
         if (dev->cmd_upload_ro_slab)
            nvkmd_mem_unref(dev->cmd_upload_ro_slab);
         dev->cmd_upload_ro_slab = slab;
         dev->cmd_upload_ro_used_B = 0;
      }
   }
   if (result == VK_SUCCESS) {
      nvkmd_mem_ref(dev->cmd_upload_ro_slab);
      mem->mem = dev->cmd_upload_ro_slab;
      mem->staging_mem = NULL;
      mem->mem_offset_B = dev->cmd_upload_ro_used_B;
      dev->cmd_upload_ro_used_B += NVK_CMD_MEM_SIZE;
   }
   simple_mtx_unlock(&dev->cmd_slab_mtx);
   return result;
}

static VkResult
nvk_cmd_alloc_vram_slab_chunk(struct nvk_device *dev,
                              struct vk_object_base *log_obj,
                              struct nvk_cmd_mem *mem)
{
   VkResult result = VK_SUCCESS;
   simple_mtx_lock(&dev->cmd_slab_mtx);
   if (dev->cmd_vram_slab == NULL || dev->cmd_gart_slab == NULL ||
       dev->cmd_slab_used_B + NVK_CMD_MEM_SIZE > NVK_CMD_SLAB_SIZE) {
      struct nvkmd_mem *vram = NULL;
      struct nvkmd_mem *gart = NULL;
      result = nvkmd_dev_alloc_mem(dev->nvkmd, log_obj,
                                   NVK_CMD_SLAB_SIZE, NVK_CMD_SLAB_SIZE,
                                   NVKMD_MEM_LOCAL, &vram);
      if (result == VK_SUCCESS) {
         result = nvkmd_dev_alloc_mapped_mem(dev->nvkmd, log_obj,
                                             NVK_CMD_SLAB_SIZE, 0,
                                             NVKMD_MEM_GART | NVKMD_MEM_COHERENT,
                                             NVKMD_MEM_MAP_WR, &gart);
         if (result != VK_SUCCESS) {
            nvkmd_mem_unref(vram);
            vram = NULL;
         }
      }
      if (result == VK_SUCCESS) {
         if (dev->cmd_vram_slab)
            nvkmd_mem_unref(dev->cmd_vram_slab);
         if (dev->cmd_gart_slab)
            nvkmd_mem_unref(dev->cmd_gart_slab);
         dev->cmd_vram_slab = vram;
         dev->cmd_gart_slab = gart;
         dev->cmd_slab_used_B = 0;
      }
   }
   if (result == VK_SUCCESS) {
      nvkmd_mem_ref(dev->cmd_vram_slab);
      nvkmd_mem_ref(dev->cmd_gart_slab);
      mem->mem = dev->cmd_vram_slab;
      mem->staging_mem = dev->cmd_gart_slab;
      mem->mem_offset_B = dev->cmd_slab_used_B;
      dev->cmd_slab_used_B += NVK_CMD_MEM_SIZE;
   }
   simple_mtx_unlock(&dev->cmd_slab_mtx);
   return result;
}
#endif

static VkResult
nvk_cmd_mem_create(struct nvk_cmd_pool *pool, bool force_gart, struct nvk_cmd_mem **mem_out)
{
   struct nvk_device *dev = nvk_cmd_pool_device(pool);
   struct nvk_cmd_mem *mem;
   VkResult result = VK_ERROR_OUT_OF_DEVICE_MEMORY;

   mem = vk_zalloc(&pool->vk.alloc, sizeof(*mem), 8,
                  VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (mem == NULL)
      return vk_error(pool, VK_ERROR_OUT_OF_HOST_MEMORY);

#ifdef __APPLE__
   mem->is_push = force_gart;
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   const bool has_l2_inv =
      (pdev->queue_families[pool->vk.queue_family_index].queue_flags &
       (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) != 0;
   if (force_gart) {
      if (nvk_cmd_bar1_slab_enabled() && nvk_cmd_push_bar1_enabled())
         result = nvk_cmd_alloc_bar1_slab_chunk(dev, &pool->vk.base, mem, true);
      if (result != VK_SUCCESS && nvk_cmd_push_vram_enabled())
         result = nvk_cmd_alloc_vram_slab_chunk(dev, &pool->vk.base, mem);
      if (result != VK_SUCCESS)
         result = nvk_cmd_alloc_push_gart_slab_chunk(dev, &pool->vk.base, mem);
   } else {
      if (nvk_cmd_bar1_slab_enabled())
         result = nvk_cmd_alloc_bar1_slab_chunk(dev, &pool->vk.base, mem, false);
      else if (nvk_cmd_upload_bar1_enabled())
         result = nvkmd_dev_alloc_mapped_mem(dev->nvkmd, &pool->vk.base,
                                             NVK_CMD_MEM_SIZE, 0,
                                             NVKMD_MEM_VRAM, NVKMD_MEM_MAP_WR,
                                             &mem->mem);
      if (result != VK_SUCCESS && has_l2_inv && nvk_cmd_upload_gart_ro_enabled())
         result = nvk_cmd_alloc_upload_ro_slab_chunk(dev, &pool->vk.base, mem);
      if (result != VK_SUCCESS && nvk_cmd_upload_vram_enabled())
         result = nvk_cmd_alloc_vram_slab_chunk(dev, &pool->vk.base, mem);
   }
#endif
   if (result != VK_SUCCESS) {
      const uint32_t flags = force_gart ? NVKMD_MEM_GART
                                        : NVKMD_MEM_LOCAL;

      result = nvkmd_dev_alloc_mapped_mem(dev->nvkmd, &pool->vk.base,
                                          NVK_CMD_MEM_SIZE, 0,
                                          flags, NVKMD_MEM_MAP_WR,
                                          &mem->mem);
   }
   if (result != VK_SUCCESS) {
      vk_free(&pool->vk.alloc, mem);
      return result;
   }

   *mem_out = mem;
   return VK_SUCCESS;
}

static void
nvk_cmd_mem_destroy(struct nvk_cmd_pool *pool, struct nvk_cmd_mem *mem)
{
#ifdef __APPLE__
   if (mem->host_slab)
      nvk_cmd_host_slab_unref(mem->host_slab);
   if (mem->staging_mem)
      nvkmd_mem_unref(mem->staging_mem);
#endif
   nvkmd_mem_unref(mem->mem);
   vk_free(&pool->vk.alloc, mem);
}

static VkResult
nvk_cmd_qmd_create(struct nvk_cmd_pool *pool, struct nvk_cmd_qmd **qmd_out)
{
   struct nvk_device *dev = nvk_cmd_pool_device(pool);
   struct nvk_cmd_qmd *qmd;
   VkResult result;

   qmd = vk_zalloc(&pool->vk.alloc, sizeof(*qmd), 8,
                  VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (qmd == NULL)
      return vk_error(pool, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = nvk_heap_alloc(dev, &dev->qmd_heap,
                           NVK_CMD_QMD_SIZE, NVK_CMD_QMD_SIZE,
                           &qmd->addr, &qmd->map);
   if (result != VK_SUCCESS) {
      vk_free(&pool->vk.alloc, qmd);
      return result;
   }

   *qmd_out = qmd;
   return VK_SUCCESS;
}

static void
nvk_cmd_qmd_destroy(struct nvk_cmd_pool *pool, struct nvk_cmd_qmd *qmd)
{
   struct nvk_device *dev = nvk_cmd_pool_device(pool);

   nvk_heap_free(dev, &dev->qmd_heap, qmd->addr, NVK_CMD_QMD_SIZE);
   vk_free(&pool->vk.alloc, qmd);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateCommandPool(VkDevice _device,
                      const VkCommandPoolCreateInfo *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator,
                      VkCommandPool *pCmdPool)
{
   VK_FROM_HANDLE(nvk_device, device, _device);
   struct nvk_cmd_pool *pool;

   pool = vk_alloc2(&device->vk.alloc, pAllocator, sizeof(*pool), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (pool == NULL)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = vk_command_pool_init(&device->vk, &pool->vk,
                                          pCreateInfo, pAllocator);
   if (result != VK_SUCCESS) {
      vk_free2(&device->vk.alloc, pAllocator, pool);
      return result;
   }

   list_inithead(&pool->free_mem);
   list_inithead(&pool->free_gart_mem);
   list_inithead(&pool->free_qmd);

   *pCmdPool = nvk_cmd_pool_to_handle(pool);

   return VK_SUCCESS;
}

static void
nvk_cmd_pool_destroy_mem(struct nvk_cmd_pool *pool)
{
   list_for_each_entry_safe(struct nvk_cmd_mem, mem, &pool->free_mem, link)
      nvk_cmd_mem_destroy(pool, mem);

   list_inithead(&pool->free_mem);

   list_for_each_entry_safe(struct nvk_cmd_mem, mem, &pool->free_gart_mem, link)
      nvk_cmd_mem_destroy(pool, mem);

   list_inithead(&pool->free_gart_mem);

   list_for_each_entry_safe(struct nvk_cmd_qmd, qmd, &pool->free_qmd, link)
      nvk_cmd_qmd_destroy(pool, qmd);
   list_inithead(&pool->free_qmd);
}

VkResult
nvk_cmd_pool_alloc_mem(struct nvk_cmd_pool *pool, bool force_gart,
                       struct nvk_cmd_mem **mem_out)
{
   const struct nvk_device *dev = nvk_cmd_pool_device(pool);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   struct nvk_cmd_mem *mem = NULL;

   if (force_gart) {
      if (!list_is_empty(&pool->free_gart_mem))
         mem = list_first_entry(&pool->free_gart_mem, struct nvk_cmd_mem, link);
   } else {
      if (!list_is_empty(&pool->free_mem))
         mem = list_first_entry(&pool->free_mem, struct nvk_cmd_mem, link);
   }

   if (mem) {
      list_del(&mem->link);
   } else {
      VkResult result = nvk_cmd_mem_create(pool, force_gart, &mem);
      if (result != VK_SUCCESS)
         return result;
   }

#ifdef __APPLE__
   mem->used_B = 0;
   mem->synced_B = 0;
#endif
   if (unlikely(pdev->debug_flags & NVK_DEBUG_TRASH_MEMORY)) {
#ifdef __APPLE__
      void *dst = mem->host_slab ? ((char *)mem->host_slab->ptr + mem->mem_offset_B)
                                 : (mem->staging_mem ? ((char *)mem->staging_mem->map + mem->mem_offset_B)
                                                     : ((char *)mem->mem->map + mem->mem_offset_B));
      memset(dst, 0xF1, NVK_CMD_MEM_SIZE);
#else
      void *dst = mem->mem->map;
      memset(dst, 0xF1, mem->mem->size_B);
#endif
   }

   *mem_out = mem;
   return VK_SUCCESS;
}

VkResult
nvk_cmd_pool_alloc_qmd(struct nvk_cmd_pool *pool,
                       struct nvk_cmd_qmd **qmd_out)
{
   if (!list_is_empty(&pool->free_qmd)) {
      struct nvk_cmd_qmd *qmd =
         list_first_entry(&pool->free_qmd, struct nvk_cmd_qmd, link);
      list_del(&qmd->link);
      *qmd_out = qmd;
      return VK_SUCCESS;
   }

   return nvk_cmd_qmd_create(pool, qmd_out);
}

void
nvk_cmd_pool_free_mem_list(struct nvk_cmd_pool *pool,
                           struct list_head *mem_list)
{
   list_splicetail(mem_list, &pool->free_mem);
   list_inithead(mem_list);
}

void
nvk_cmd_pool_free_gart_mem_list(struct nvk_cmd_pool *pool,
                                struct list_head *mem_list)
{
   list_splicetail(mem_list, &pool->free_gart_mem);
   list_inithead(mem_list);
}

void
nvk_cmd_pool_free_qmd_list(struct nvk_cmd_pool *pool,
                           struct list_head *qmd_list)
{
   list_splicetail(qmd_list, &pool->free_qmd);
   list_inithead(qmd_list);
}

VKAPI_ATTR void VKAPI_CALL
nvk_DestroyCommandPool(VkDevice _device,
                       VkCommandPool commandPool,
                       const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(nvk_device, device, _device);
   VK_FROM_HANDLE(nvk_cmd_pool, pool, commandPool);

   if (!pool)
      return;

   vk_command_pool_finish(&pool->vk);
   nvk_cmd_pool_destroy_mem(pool);
   vk_free2(&device->vk.alloc, pAllocator, pool);
}

VKAPI_ATTR void VKAPI_CALL
nvk_TrimCommandPool(VkDevice device,
                    VkCommandPool commandPool,
                    VkCommandPoolTrimFlags flags)
{
   VK_FROM_HANDLE(nvk_cmd_pool, pool, commandPool);

   vk_command_pool_trim(&pool->vk, flags);
   nvk_cmd_pool_destroy_mem(pool);
}
