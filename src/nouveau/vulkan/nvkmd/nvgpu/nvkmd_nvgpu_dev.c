/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 */

#include "nvkmd_nvgpu.h"
#include "vk_log.h"
#include <pthread.h>

/* libnvgpu_compute opens a singleton. Never hand a second, independent
 * allocator the first connection's address window. */
static pthread_mutex_t domain_lock = PTHREAD_MUTEX_INITIALIZER;
static struct nvkmd_nvgpu_domain domain;

VkResult
nvkmd_nvgpu_create_dev(struct nvkmd_pdev *_pdev,
                       struct vk_object_base *log_obj,
                       struct nvkmd_dev **dev_out)
{
   struct nvkmd_nvgpu_pdev *pdev = nvkmd_nvgpu_pdev(_pdev);

   struct nvkmd_nvgpu_dev *dev = CALLOC_STRUCT(nvkmd_nvgpu_dev);
   if (dev == NULL)
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);

   dev->base.ops = &nvkmd_nvgpu_dev_ops;
   dev->base.pdev = &pdev->base;
   dev->base.va_start = 0;
   dev->base.va_end = NVKMD_NVGPU_REPLAY_HEAP_END;

   list_inithead(&dev->base.mems);
   simple_mtx_init(&dev->base.mems_mutex, mtx_plain);

   if (nvgpu_vk_open(NULL, &dev->nvgpu) != 0) {
      simple_mtx_destroy(&dev->base.mems_mutex);
      FREE(dev);
      return vk_errorf(log_obj, VK_ERROR_INITIALIZATION_FAILED,
                       "nvgpu_vk_open() failed (check NVGPUDirect.kext & firmware)");
   }

   NVGPUVkDeviceInfo vk_info = {0};
   if (nvgpu_vk_get_info(dev->nvgpu, &vk_info) != 0)
      goto fail;

   uint64_t heap_start   = NVKMD_NVGPU_HEAP_START;
   uint64_t heap_end     = NVKMD_NVGPU_HEAP_END;
   uint64_t replay_start = NVKMD_NVGPU_REPLAY_HEAP_START;
   uint64_t replay_end   = NVKMD_NVGPU_REPLAY_HEAP_END;
   if (vk_info.client_va_size >= (4ULL << 30)) {
      /* Give 7/8 of the client's isolated VA window to the main heap (e.g. 56 GB out of 64 GB)
       * and 1/8 to replay_heap so UE5/DX12 placed & sparse heaps never exhaust VA. */
      uint64_t replay_sz = (vk_info.client_va_size / 8ULL) & ~((1ULL << 21) - 1ULL);
      heap_start   = vk_info.client_va_base;
      heap_end     = vk_info.client_va_base + vk_info.client_va_size - replay_sz;
      replay_start = heap_end;
      replay_end   = vk_info.client_va_base + vk_info.client_va_size;
   }
   uint64_t main_sz = heap_end - heap_start;
   uint64_t small_sz = (main_sz >= (16ULL << 30))
                          ? (2ULL << 30)
                          : ((main_sz / 8ULL) & ~((1ULL << 21) - 1ULL));
   uint64_t small_start = heap_start;
   uint64_t small_end = heap_start + small_sz;
   uint64_t big_start = small_end;
   pthread_mutex_lock(&domain_lock);
   if (!domain.refs) {
      domain.ctx = dev->nvgpu;
      domain.small_start = small_start;
      domain.small_end = small_end;
      domain.replay_start = replay_start;
      domain.replay_end = replay_end;
      simple_mtx_init(&domain.heap_mutex, mtx_plain);
      simple_mtx_init(&domain.va_cache_lock, mtx_plain);
      domain.va_cache_inited = false;
      domain.va_cache_lru_head = -1;
      domain.va_cache_lru_tail = -1;
      domain.va_cache_free_head = -1;
      domain.va_cache_cnt = 0;
      domain.va_cache_bytes = 0;
      domain.va_cache_seq = 0;
      domain.va_cache_hits = 0;
      domain.va_cache_misses = 0;
      domain.va_cache_evicts = 0;
      util_vma_heap_init(&domain.small_heap, small_start, small_end - small_start);
      util_vma_heap_init(&domain.heap, big_start, heap_end - big_start);
      util_vma_heap_init(&domain.replay_heap, replay_start, replay_end - replay_start);
   } else if (domain.ctx != dev->nvgpu ||
              domain.small_start != small_start ||
              domain.small_end != small_end ||
              domain.replay_start != replay_start ||
              domain.replay_end != replay_end) {
      pthread_mutex_unlock(&domain_lock);
      goto fail;
   }
   domain.refs++;
   dev->domain = &domain;
   pthread_mutex_unlock(&domain_lock);
   dev->base.va_start = small_start;
   dev->base.va_end = replay_end;
   *dev_out = &dev->base;
   return VK_SUCCESS;

fail:
   nvgpu_vk_close(dev->nvgpu);
   simple_mtx_destroy(&dev->base.mems_mutex);
   FREE(dev);
   return vk_error(log_obj, VK_ERROR_INITIALIZATION_FAILED);
}

static void
nvkmd_nvgpu_dev_destroy(struct nvkmd_dev *_dev)
{
   struct nvkmd_nvgpu_dev *dev = nvkmd_nvgpu_dev(_dev);

   nvkmd_nvgpu_diag_dump_mem("dev-destroy");

   pthread_mutex_lock(&domain_lock);
   assert(dev->domain == &domain && domain.refs);
   if (--domain.refs == 0) {
      nvkmd_nvgpu_va_cache_flush_all(dev);
      util_vma_heap_finish(&domain.small_heap);
      util_vma_heap_finish(&domain.heap);
      util_vma_heap_finish(&domain.replay_heap);
      simple_mtx_destroy(&domain.va_cache_lock);
      simple_mtx_destroy(&domain.heap_mutex);
      domain.ctx = NULL;
   }
   pthread_mutex_unlock(&domain_lock);
   simple_mtx_destroy(&dev->base.mems_mutex);

   if (dev->nvgpu) {
      nvgpu_vk_close(dev->nvgpu);
      dev->nvgpu = NULL;
   }

   FREE(dev);
}

static uint64_t
nvkmd_nvgpu_dev_get_gpu_timestamp(struct nvkmd_dev *_dev)
{
   struct nvkmd_nvgpu_dev *dev = nvkmd_nvgpu_dev(_dev);
   return nvgpu_vk_get_gpu_timestamp(dev->nvgpu);
}

static int
nvkmd_nvgpu_dev_get_drm_fd(struct nvkmd_dev *_dev)
{
   (void)_dev;
   return -1;
}

void
nvkmd_nvgpu_ring_batch_begin(struct nvkmd_dev *_dev)
{
   struct nvkmd_nvgpu_dev *dev = nvkmd_nvgpu_dev(_dev);
   if (dev && dev->nvgpu)
      nvgpu_vk_ring_batch_begin(dev->nvgpu);
}

void
nvkmd_nvgpu_ring_batch_end(struct nvkmd_dev *_dev)
{
   struct nvkmd_nvgpu_dev *dev = nvkmd_nvgpu_dev(_dev);
   if (dev && dev->nvgpu)
      nvgpu_vk_ring_batch_end(dev->nvgpu);
}

const struct nvkmd_dev_ops nvkmd_nvgpu_dev_ops = {
   .destroy = nvkmd_nvgpu_dev_destroy,
   .get_gpu_timestamp = nvkmd_nvgpu_dev_get_gpu_timestamp,
   .get_drm_fd = nvkmd_nvgpu_dev_get_drm_fd,
   .alloc_mem = nvkmd_nvgpu_alloc_mem,
   .alloc_tiled_mem = nvkmd_nvgpu_alloc_tiled_mem,
   .import_dma_buf = nvkmd_nvgpu_import_dma_buf,
   .alloc_va = nvkmd_nvgpu_alloc_va,
   .create_ctx = nvkmd_nvgpu_create_ctx,
};
