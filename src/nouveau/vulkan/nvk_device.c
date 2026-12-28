/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "nvk_device.h"

#include "nvk_cmd_buffer.h"
#include "nvk_cmd_pool.h"
#include "nvk_entrypoints.h"
#include "nvk_instance.h"
#include "nvk_physical_device.h"
#include "nvk_sampler.h"
#include "nvk_shader.h"
#include "nvkmd/nvkmd.h"

#include "vk_app_workarounds.h"
#include "vk_common_entrypoints.h"
#ifdef HAVE_LIBDRM
#include "vk_drm_syncobj.h"
#endif
#include "vk_pipeline_cache.h"
#include "vk_debug_utils.h"
#include "util/u_printf.h"
#include "vulkan/wsi/wsi_common.h"

#include "cl9097.h"
#include "clb097.h"
#include "clb197.h"
#include "clc397.h"

#include "nvk_gpu_timing.inc"

static void
nvk_slm_area_init(struct nvk_slm_area *area)
{
   memset(area, 0, sizeof(*area));
   simple_mtx_init(&area->mutex, mtx_plain);
}

static void
nvk_slm_area_finish(struct nvk_slm_area *area)
{
   simple_mtx_destroy(&area->mutex);
   if (area->mem)
      nvkmd_mem_unref(area->mem);
}

struct nvkmd_mem *
nvk_slm_area_get_mem_ref(struct nvk_slm_area *area,
                         uint32_t *bytes_per_warp_out,
                         uint32_t *bytes_per_tpc_out)
{
   simple_mtx_lock(&area->mutex);
   struct nvkmd_mem *mem = area->mem;
   if (mem)
      nvkmd_mem_ref(mem);
   *bytes_per_warp_out = area->bytes_per_warp;
   *bytes_per_tpc_out = area->bytes_per_tpc;
   simple_mtx_unlock(&area->mutex);

   return mem;
}

static VkResult
nvk_slm_area_ensure(struct nvk_device *dev,
                    struct nvk_slm_area *area,
                    uint32_t slm_bytes_per_lane,
                    uint32_t crs_bytes_per_warp)
{
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   VkResult result;

   assert(slm_bytes_per_lane < (1 << 24));
   assert(crs_bytes_per_warp <= (1 << 20));
   uint64_t bytes_per_warp = slm_bytes_per_lane * 32 + crs_bytes_per_warp;

   /* The hardware seems to require this alignment for
    * NV9097_SET_SHADER_LOCAL_MEMORY_E_DEFAULT_SIZE_PER_WARP
    */
   bytes_per_warp = align64(bytes_per_warp, 0x200);

   uint64_t bytes_per_mp = bytes_per_warp * pdev->info.max_warps_per_mp;
   uint64_t bytes_per_tpc = bytes_per_mp * pdev->info.mp_per_tpc;

   /* The hardware seems to require this alignment for
    * NVA0C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A_SIZE_LOWER.
    */
   bytes_per_tpc = align64(bytes_per_tpc, 0x8000);

   /* nvk_slm_area::bytes_per_mp only ever increases so we can check this
    * outside the lock and exit early in the common case.  We only need to
    * take the lock if we're actually going to resize.
    *
    * Also, we only care about bytes_per_mp and not bytes_per_warp because
    * they are integer multiples of each other.
    */
   if (likely(bytes_per_tpc <= area->bytes_per_tpc))
      return VK_SUCCESS;

   uint64_t size = bytes_per_tpc * pdev->info.tpc_count;

   /* The hardware seems to require this alignment for
    * NV9097_SET_SHADER_LOCAL_MEMORY_D_SIZE_LOWER.
    */
   size = align64(size, 0x20000);

   struct nvkmd_mem *mem;
   result = nvkmd_dev_alloc_mem(dev->nvkmd, &dev->vk.base, size, 0,
                                NVKMD_MEM_LOCAL, &mem);
   if (result != VK_SUCCESS)
      return result;

   struct nvkmd_mem *unref_mem;
   simple_mtx_lock(&area->mutex);
   if (bytes_per_tpc <= area->bytes_per_tpc) {
      /* We lost the race, throw away our BO */
      assert(area->bytes_per_warp >= bytes_per_warp);
      unref_mem = mem;
   } else {
      unref_mem = area->mem;
      area->mem = mem;
      area->bytes_per_warp = bytes_per_warp;
      area->bytes_per_tpc = bytes_per_tpc;
   }
   simple_mtx_unlock(&area->mutex);

   if (unref_mem)
      nvkmd_mem_unref(unref_mem);

   return VK_SUCCESS;
}

static VkResult
nvk_init_printf(struct nvk_device *dev)
{
   VkResult result;
   struct nvkmd_mem *mem;
   const uint64_t mem_size = NAK_PRINTF_BUFFER_SIZE;

   result = nvkmd_dev_alloc_mapped_mem(dev->nvkmd, &dev->vk.base,
                                       mem_size, 0 /* align_B */,
                                       NVKMD_MEM_GART | NVKMD_MEM_COHERENT,
                                       NVKMD_MEM_MAP_RDWR,
                                       &mem);

   if (result != VK_SUCCESS)
      return result;

   u_printf_init(&dev->printf, mem, mem->map);

   return VK_SUCCESS;
}

static void
nvk_destroy_printf(struct nvk_device *dev) {
   struct nvkmd_mem *mem = dev->printf.bo;
   u_printf_destroy(&dev->printf);
   nvkmd_mem_unref(mem);
}

static VkResult
nvk_device_check_status(struct vk_device *vk_dev)
{
   VkResult status = VK_SUCCESS;
   struct nvk_device *dev = container_of(vk_dev, struct nvk_device, vk);

   if (NAK_CAN_PRINTF)
      status = vk_check_printf_status(&dev->vk, &dev->printf);

   return status;
}

static VkResult
nvk_device_get_timestamp(struct vk_device *vk_dev, uint64_t *timestamp)
{
   struct nvk_device *dev = container_of(vk_dev, struct nvk_device, vk);
   *timestamp = nvkmd_dev_get_gpu_timestamp(dev->nvkmd);
   return VK_SUCCESS;
}

struct dispatch_table_builder {
   struct vk_device_dispatch_table *tables[NVK_DISPATCH_TABLE_COUNT];
   bool used[NVK_DISPATCH_TABLE_COUNT];
   bool initialized[NVK_DISPATCH_TABLE_COUNT];
};

static void
add_entrypoints(struct dispatch_table_builder *b, const struct vk_device_entrypoint_table *entrypoints,
                enum nvk_dispatch_table table)
{
   for (int32_t i = table - 1; i >= NVK_DEVICE_DISPATCH_TABLE; i--) {
      if (i == NVK_DEVICE_DISPATCH_TABLE || b->used[i]) {
         vk_device_dispatch_table_from_entrypoints(b->tables[i], entrypoints, !b->initialized[i]);
         b->initialized[i] = true;
      }
   }

   if (table < NVK_DISPATCH_TABLE_COUNT)
      b->used[table] = true;
}

static void
init_dispatch_tables(struct nvk_device *dev)
{
   struct dispatch_table_builder b = {0};
   b.tables[NVK_DEVICE_DISPATCH_TABLE] = &dev->vk.dispatch_table;

   add_entrypoints(&b, &nvk_device_entrypoints, NVK_DISPATCH_TABLE_COUNT);
   add_entrypoints(&b, &wsi_device_entrypoints, NVK_DISPATCH_TABLE_COUNT);
   add_entrypoints(&b, &vk_common_device_entrypoints, NVK_DISPATCH_TABLE_COUNT);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateDevice(VkPhysicalDevice physicalDevice,
                 const VkDeviceCreateInfo *pCreateInfo,
                 const VkAllocationCallbacks *pAllocator,
                 VkDevice *pDevice)
{
   VK_FROM_HANDLE(nvk_physical_device, pdev, physicalDevice);
   const struct nvk_instance *instance = nvk_physical_device_instance(pdev);
   VkResult result = VK_ERROR_OUT_OF_HOST_MEMORY;
   struct nvk_device *dev;

   dev = vk_zalloc2(&pdev->vk.instance->alloc, pAllocator,
                    sizeof(struct nvk_timed_device), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!dev)
      return vk_error(pdev, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = vk_device_init(&dev->vk, &pdev->vk, NULL, pCreateInfo, pAllocator);
   if (result != VK_SUCCESS)
      goto fail_alloc;

   simple_mtx_init(&dev->wsi_blit_queue_mtx, mtx_plain);
#ifdef __APPLE__
   pthread_rwlock_init(&dev->promo_rwlock, NULL);
   simple_mtx_init(&dev->vram_desc_pools_mtx, mtx_plain);
   list_inithead(&dev->vram_desc_pools);
   dev->vram_desc_dirty_total = 0;
   dev->vram_desc_flush_in_flight = 0;
   simple_mtx_init(&dev->cmd_slab_mtx, mtx_plain);
   dev->cmd_vram_slab = NULL;
   dev->cmd_gart_slab = NULL;
   dev->cmd_slab_used_B = 0;
   dev->cmd_push_gart_slab = NULL;
   dev->cmd_push_slab_used_B = 0;
   dev->cmd_upload_ro_slab = NULL;
   dev->cmd_upload_ro_used_B = 0;
   dev->cmd_push_bar1_slab = NULL;
   dev->cmd_push_host_slab = NULL;
   dev->cmd_push_bar1_used_B = 0;
   dev->cmd_upload_bar1_slab = NULL;
   dev->cmd_upload_host_slab = NULL;
   dev->cmd_upload_bar1_used_B = 0;
#endif
   dev->wsi_blit_queue = NULL;

   init_dispatch_tables(dev);

   result = vk_device_init_app_workarounds(&dev->vk, instance->drirc.debug.vk_app_layer);
   if (result != VK_SUCCESS)
      goto fail_init;

   dev->vk.shader_ops = &nvk_device_shader_ops;
   dev->vk.check_status = &nvk_device_check_status;

   uint32_t queue_count = 0;
   for (uint32_t i = 0; i < pCreateInfo->queueCreateInfoCount; i++)
      queue_count += pCreateInfo->pQueueCreateInfos[i].queueCount;

   if (queue_count > 0) {
      result = nvkmd_pdev_create_dev(pdev->nvkmd, &pdev->vk.base, &dev->nvkmd);
      if (result != VK_SUCCESS)
         goto fail_init;

      vk_device_set_drm_fd(&dev->vk, nvkmd_dev_get_drm_fd(dev->nvkmd));
      dev->vk.command_buffer_ops = &nvk_cmd_buffer_ops;

      dev->vk.get_timestamp = nvk_device_get_timestamp;
#ifdef HAVE_LIBDRM
      dev->vk.copy_sync_payloads = vk_drm_syncobj_copy_payloads;
#endif

      result = nvk_upload_queue_init(dev, &dev->upload);
      if (result != VK_SUCCESS)
         goto fail_nvkmd;

#ifdef __APPLE__
      /* Keep zero_page in pure VRAM so device init never creates a cached-GART binding. */
      result = nvkmd_dev_alloc_mem(dev->nvkmd, &pdev->vk.base,
                                   0x1000, 0, NVKMD_MEM_LOCAL,
                                   &dev->zero_page);
      if (result != VK_SUCCESS)
         goto fail_upload;

      result = nvk_upload_queue_fill(dev, &dev->upload,
                                     dev->zero_page->va->addr, 0, 0x1000);
      if (result != VK_SUCCESS)
         goto fail_zero_page;
#else
      result = nvkmd_dev_alloc_mapped_mem(dev->nvkmd, &pdev->vk.base,
                                          0x1000, 0, NVKMD_MEM_LOCAL,
                                          NVKMD_MEM_MAP_WR, &dev->zero_page);
      if (result != VK_SUCCESS)
         goto fail_upload;

      memset(dev->zero_page->map, 0, 0x1000);
      nvkmd_mem_sync_map_to_gpu(dev->zero_page, 0, 0x1000);
      nvkmd_mem_unmap(dev->zero_page, 0);
#endif

      result = nvk_descriptor_table_init(dev, &dev->images,
                                         sizeof(struct nil_descriptor),
                                         1024, 1024 * 1024);
      if (result != VK_SUCCESS)
         goto fail_zero_page;

      /* Reserve the descriptor at offset 0 to be the null descriptor */
      const struct nil_descriptor null_desc =
         nil_null_descriptor(&pdev->info, dev->zero_page->va->addr);

      ASSERTED uint32_t null_image_index;
      result = nvk_descriptor_table_add(dev, &dev->images,
                                        &null_desc, sizeof(null_desc),
                                        &null_image_index);
      assert(result == VK_SUCCESS);
      assert(null_image_index == 0);

      result = nvk_descriptor_table_init(dev, &dev->samplers,
                                         8 * 4 /* tsc entry size */,
                                         4096, 4096);
      if (result != VK_SUCCESS)
         goto fail_images;

      /* On Kepler and earlier, TXF takes a sampler but SPIR-V defines it as
       * not taking one so we need to reserve one at device create time.  If
       * we do so now then it will always have sampler index 0 so we can rely
       * on that in the compiler lowering code (similar to null descriptors).
       */
      if (pdev->info.cls_eng3d < MAXWELL_A) {
         const struct nvk_sampler_header txf_sampler =
            nvk_txf_sampler_header(pdev);

         ASSERTED uint32_t txf_sampler_index;
         result = nvk_descriptor_table_add(dev, &dev->samplers,
                                           &txf_sampler, sizeof(txf_sampler),
                                           &txf_sampler_index);
         assert(result == VK_SUCCESS);
         assert(txf_sampler_index == 0);
      }

      if (dev->vk.enabled_features.descriptorBuffer ||
          nvk_use_edb_buffer_views(pdev)) {
         result = nvk_edb_bview_cache_init(dev, &dev->edb_bview_cache);
         if (result != VK_SUCCESS)
            goto fail_samplers;
      }

      /* If we have a full BAR, go ahead and do shader uploads on the CPU.
       * Otherwise, we fall back to doing shader uploads via the upload queue.
       *
       * Also, the I-cache pre-fetches and NVIDIA has informed us
       * overallocating shaders BOs by 2K is sufficient.
       */
      enum nvkmd_mem_map_flags shader_map_flags = 0;
      if (pdev->info.bar_size_B >= pdev->info.vram_size_B)
         shader_map_flags = NVKMD_MEM_MAP_WR;
      result = nvk_heap_init(dev, &dev->shader_heap,
                             NVKMD_MEM_LOCAL, shader_map_flags,
                             2048 /* overalloc */,
                             pdev->info.cls_eng3d < VOLTA_A);
      if (result != VK_SUCCESS)
         goto fail_edb_bview_cache;

      result = nvk_heap_init(dev, &dev->event_heap,
                             NVKMD_MEM_LOCAL | NVKMD_MEM_COHERENT,
                             NVKMD_MEM_MAP_WR,
                             0 /* overalloc */, false /* contiguous */);
      if (result != VK_SUCCESS)
         goto fail_shader_heap;

      if (pdev->info.cls_eng3d < MAXWELL_B) {
         result = nvk_heap_init(dev, &dev->qmd_heap,
                                NVKMD_MEM_LOCAL, NVKMD_MEM_MAP_WR,
                                0 /* overalloc */, false /* contiguous */);
         if (result != VK_SUCCESS)
            goto fail_event_heap;
      }

      nvk_slm_area_init(&dev->slm);

      if (pdev->info.cls_eng3d >= FERMI_A &&
          pdev->info.cls_eng3d < MAXWELL_A) {
         /* max size is 256k */
         result = nvkmd_dev_alloc_mem(dev->nvkmd, &pdev->vk.base,
                                      256 * 1024, 0, NVKMD_MEM_LOCAL,
                                      &dev->vab_memory);
         if (result != VK_SUCCESS)
            goto fail_slm;
      }

      for (unsigned i = 0; i < pCreateInfo->queueCreateInfoCount; i++) {
         for (unsigned q = 0; q < pCreateInfo->pQueueCreateInfos[i].queueCount; q++) {
            result = nvk_queue_create(dev, &pCreateInfo->pQueueCreateInfos[i], q);
            if (result != VK_SUCCESS)
               goto fail_queues;
         }
      }
   }

   struct vk_pipeline_cache_create_info cache_info = {
      .weak_ref = true,
   };
   dev->vk.mem_cache = vk_pipeline_cache_create(&dev->vk, &cache_info, NULL);
   if (dev->vk.mem_cache == NULL) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_queues;
   }

   if (queue_count > 0) {
      result = nvk_device_init_meta(dev);
      if (result != VK_SUCCESS)
         goto fail_mem_cache;
   }

   if (queue_count > 0 && NAK_CAN_PRINTF) {
      result = nvk_init_printf(dev);
      if (result != VK_SUCCESS)
         goto fail_mem_cache;
   }

   dev->vk.as_build_ops = &nvk_as_build_ops;
   dev->vk.cmd_dispatch_unaligned = nvk_dispatch_unaligned;
   dev->vk.cmd_fill_buffer_addr = nvk_cmd_fill_buffer_addr;

   if (queue_count > 0) {
      result = nvk_device_init_low_latency(dev);
      if (result != VK_SUCCESS)
         goto fail_mem_cache;
   }

   nvk_timing_init(dev);
#ifdef __APPLE__
   if (queue_count > 0) {
      const char *diag = getenv("NVK_DIAG_COMPUTE");
      if (diag && diag[0] == '1') {
         if (nvkmd_dev_alloc_mapped_mem(dev->nvkmd, &dev->vk.base,
                                        64u * 64u, 0 /* align_B */,
                                        NVKMD_MEM_GART | NVKMD_MEM_COHERENT,
                                        NVKMD_MEM_MAP_RDWR,
                                        &dev->diag_as_mem) == VK_SUCCESS) {
            memset(dev->diag_as_mem->map, 0, 64u * 64u);
         }
      }
      const char *ttu_diag = getenv("NVK_DIAG_TTU_RUNTIME");
      if (ttu_diag && ttu_diag[0] == '1') {
         if (nvkmd_dev_alloc_mapped_mem(dev->nvkmd, &dev->vk.base,
                                        256u, 0 /* align_B */,
                                        NVKMD_MEM_LOCAL | NVKMD_MEM_CAN_MAP,
                                        NVKMD_MEM_MAP_RDWR,
                                        &dev->diag_ttu_mem) == VK_SUCCESS) {
            memset(dev->diag_ttu_mem->map, 0, 256u);
         }
      }
   }
#endif
   *pDevice = nvk_device_to_handle(dev);

   return VK_SUCCESS;

fail_mem_cache:
   vk_pipeline_cache_destroy(dev->vk.mem_cache, NULL);
fail_queues:
   vk_foreach_queue_safe(iter, &dev->vk) {
      struct nvk_queue *queue = container_of(iter, struct nvk_queue, vk);
      nvk_queue_destroy(dev, queue);
   }
   dev->wsi_blit_queue = NULL;
   if (dev->vab_memory)
      nvkmd_mem_unref(dev->vab_memory);
fail_slm:
   nvk_slm_area_finish(&dev->slm);
   if (pdev->info.cls_eng3d < MAXWELL_B)
      nvk_heap_finish(dev, &dev->qmd_heap);
fail_event_heap:
   nvk_heap_finish(dev, &dev->event_heap);
fail_shader_heap:
   nvk_heap_finish(dev, &dev->shader_heap);
fail_edb_bview_cache:
   nvk_edb_bview_cache_finish(dev, &dev->edb_bview_cache);
fail_samplers:
   nvk_descriptor_table_finish(dev, &dev->samplers);
fail_images:
   nvk_descriptor_table_finish(dev, &dev->images);
fail_zero_page:
   nvkmd_mem_unref(dev->zero_page);
fail_upload:
   nvk_upload_queue_finish(dev, &dev->upload);
fail_nvkmd:
   nvkmd_dev_destroy(dev->nvkmd);
fail_init:
#ifdef __APPLE__
   simple_mtx_destroy(&dev->cmd_slab_mtx);
   simple_mtx_destroy(&dev->vram_desc_pools_mtx);
   pthread_rwlock_destroy(&dev->promo_rwlock);
#endif
   simple_mtx_destroy(&dev->wsi_blit_queue_mtx);
   vk_device_finish(&dev->vk);
fail_alloc:
   vk_free(&dev->vk.alloc, dev);
   return result;
}

VKAPI_ATTR void VKAPI_CALL
nvk_DestroyDevice(VkDevice _device, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);

   if (!dev)
      return;

   vk_foreach_queue(iter, &dev->vk)
      vk_queue_stop_submit_thread(iter);

   const struct nvk_physical_device *pdev = nvk_device_physical(dev);

   if (dev->nvkmd && NAK_CAN_PRINTF)
      nvk_destroy_printf(dev);

   nvk_device_finish_low_latency(dev);

   if (dev->copy_queries)
      vk_shader_destroy(&dev->vk, &dev->copy_queries->vk, &dev->vk.alloc);

   if (dev->copy_indirect)
      vk_shader_destroy(&dev->vk, &dev->copy_indirect->vk, &dev->vk.alloc);

   if (dev->clear_r32g32b32)
      vk_shader_destroy(&dev->vk, &dev->clear_r32g32b32->vk, &dev->vk.alloc);

   if (dev->rt_indirect_prep)
      vk_shader_destroy(&dev->vk, &dev->rt_indirect_prep->vk, &dev->vk.alloc);

   if (dev->nvkmd)
      nvk_device_finish_meta(dev);

   vk_pipeline_cache_destroy(dev->vk.mem_cache, NULL);

   vk_foreach_queue_safe(iter, &dev->vk) {
      struct nvk_queue *queue = container_of(iter, struct nvk_queue, vk);
      nvk_queue_destroy(dev, queue);
   }
   dev->wsi_blit_queue = NULL;
#ifdef __APPLE__
   simple_mtx_destroy(&dev->vram_desc_pools_mtx);
   pthread_rwlock_destroy(&dev->promo_rwlock);
#endif
   simple_mtx_destroy(&dev->wsi_blit_queue_mtx);

   if (dev->vab_memory)
      nvkmd_mem_unref(dev->vab_memory);

   if (dev->nvkmd) {
      /* Idle the upload queue before we tear down heaps */
      nvk_upload_queue_sync(dev, &dev->upload);
#ifdef __APPLE__
      if (dev->cmd_vram_slab) {
         nvkmd_mem_unref(dev->cmd_vram_slab);
         dev->cmd_vram_slab = NULL;
      }
      if (dev->cmd_gart_slab) {
         nvkmd_mem_unref(dev->cmd_gart_slab);
         dev->cmd_gart_slab = NULL;
      }
      if (dev->cmd_push_gart_slab) {
         nvkmd_mem_unref(dev->cmd_push_gart_slab);
         dev->cmd_push_gart_slab = NULL;
      }
      if (dev->cmd_upload_ro_slab) {
         nvkmd_mem_unref(dev->cmd_upload_ro_slab);
         dev->cmd_upload_ro_slab = NULL;
      }
      if (dev->cmd_push_bar1_slab) {
         nvkmd_mem_unref(dev->cmd_push_bar1_slab);
         dev->cmd_push_bar1_slab = NULL;
      }
      if (dev->cmd_push_host_slab) {
         nvk_cmd_host_slab_unref(dev->cmd_push_host_slab);
         dev->cmd_push_host_slab = NULL;
      }
      if (dev->cmd_upload_bar1_slab) {
         nvkmd_mem_unref(dev->cmd_upload_bar1_slab);
         dev->cmd_upload_bar1_slab = NULL;
      }
      if (dev->cmd_upload_host_slab) {
         nvk_cmd_host_slab_unref(dev->cmd_upload_host_slab);
         dev->cmd_upload_host_slab = NULL;
      }
      simple_mtx_destroy(&dev->cmd_slab_mtx);
      if (dev->diag_as_mem) {
         nvk_as_diag_flush(dev, true);
         nvkmd_mem_unref(dev->diag_as_mem);
         dev->diag_as_mem = NULL;
      }
      if (dev->diag_ttu_mem) {
         nvk_ttu_diag_flush(dev, true);
         nvkmd_mem_unref(dev->diag_ttu_mem);
         dev->diag_ttu_mem = NULL;
      }
      nvkmd_nvgpu_diag_dump_shadow_summary();
#endif

      nvk_slm_area_finish(&dev->slm);
      if (pdev->info.cls_eng3d < MAXWELL_B)
         nvk_heap_finish(dev, &dev->qmd_heap);
      nvk_heap_finish(dev, &dev->event_heap);
      nvk_heap_finish(dev, &dev->shader_heap);
      nvk_edb_bview_cache_finish(dev, &dev->edb_bview_cache);
      nvk_descriptor_table_finish(dev, &dev->samplers);
      nvk_descriptor_table_finish(dev, &dev->images);
      nvkmd_mem_unref(dev->zero_page);
      nvk_upload_queue_finish(dev, &dev->upload);
      nvkmd_dev_destroy(dev->nvkmd);
   }

   vk_device_finish(&dev->vk);
   vk_free(&dev->vk.alloc, dev);
}

#ifdef __APPLE__
void
nvk_ttu_diag_flush(struct nvk_device *dev, bool force)
{
   if (!dev || !dev->diag_ttu_mem || !dev->diag_ttu_mem->map)
      return;
   if (!force && dev->diag_ttu_prints >= 64u)
      return;

   const volatile uint64_t *c = (const volatile uint64_t *)dev->diag_ttu_mem->map;
   uint64_t v[16];
   uint64_t tot = 0;
   for (unsigned i = 0; i < 16; i++) {
      v[i] = c[i];
      tot += v[i];
   }
   if (tot == 0 && !force)
      return;

   const uint64_t roots = v[0] + v[1];
   const uint64_t ttu_done = v[7] + v[8] + v[10];
   const double done_pct = roots ? (100.0 * (double)ttu_done / (double)roots) : 0.0;
   const double sw_per_root = roots ? ((double)v[14] / (double)roots) : 0.0;

   fprintf(stderr,
           "[ttu-rt-diag%s #%u] root_tlas=%llu root_blas=%llu "
           "fail_flags=%llu fail_mask0=%llu fail_valid=%llu fail_opaque=%llu "
           "invoked=%llu miss=%llu hit=%llu retry=%llu tmax_done=%llu "
           "fail_ok=%llu fail_prim=%llu fail_skips=%llu sw_iters=%llu "
           "ttu_done=%.2f%% sw_per_root=%.2f\n",
           force ? ":final" : "",
           dev->diag_ttu_prints++,
           (unsigned long long)v[0], (unsigned long long)v[1],
           (unsigned long long)v[2], (unsigned long long)v[3],
           (unsigned long long)v[4], (unsigned long long)v[5],
           (unsigned long long)v[6], (unsigned long long)v[7],
           (unsigned long long)v[8], (unsigned long long)v[9],
           (unsigned long long)v[10], (unsigned long long)v[11],
           (unsigned long long)v[12], (unsigned long long)v[13],
           (unsigned long long)v[14],
           done_pct, sw_per_root);
   fflush(stderr);
}
#endif

VkResult
nvk_device_ensure_slm(struct nvk_device *dev,
                      uint32_t slm_bytes_per_lane,
                      uint32_t crs_bytes_per_warp)
{
   return nvk_slm_area_ensure(dev, &dev->slm,
                              slm_bytes_per_lane,
                              crs_bytes_per_warp);
}
