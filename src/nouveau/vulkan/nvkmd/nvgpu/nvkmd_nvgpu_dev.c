/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 */

#include "nvkmd_nvgpu.h"
#include "vk_log.h"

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

   simple_mtx_init(&dev->heap_mutex, mtx_plain);

   NVGPUVkDeviceInfo vk_info;
   memset(&vk_info, 0, sizeof(vk_info));
   nvgpu_vk_get_info(dev->nvgpu, &vk_info);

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
   dev->replay_start = replay_start;
   dev->replay_end   = replay_end;
   dev->base.va_end  = MAX2(NVKMD_NVGPU_REPLAY_HEAP_END, replay_end);

   util_vma_heap_init(&dev->heap, heap_start, heap_end - heap_start);
   util_vma_heap_init(&dev->replay_heap, replay_start, replay_end - replay_start);

   *dev_out = &dev->base;
   return VK_SUCCESS;
}

static void
nvkmd_nvgpu_dev_destroy(struct nvkmd_dev *_dev)
{
   struct nvkmd_nvgpu_dev *dev = nvkmd_nvgpu_dev(_dev);

   util_vma_heap_finish(&dev->heap);
   util_vma_heap_finish(&dev->replay_heap);
   simple_mtx_destroy(&dev->heap_mutex);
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
