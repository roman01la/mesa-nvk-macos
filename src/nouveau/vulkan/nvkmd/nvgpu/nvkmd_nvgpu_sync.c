/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 */

#include "nvkmd_nvgpu.h"
#include "nvk_device.h"

#include "util/os_time.h"
#include "vk_log.h"

#include <errno.h>

static inline NVGPUContext *
nvgpu_ctx_from_vk_device(struct vk_device *device)
{
   struct nvk_device *dev = container_of(device, struct nvk_device, vk);
   struct nvkmd_nvgpu_dev *nvdev = nvkmd_nvgpu_dev(dev->nvkmd);
   return nvdev->nvgpu;
}

static VkResult
nvkmd_nvgpu_sync_init(struct vk_device *device,
                      struct vk_sync *vk_sync,
                      uint64_t initial_value)
{
   struct nvkmd_nvgpu_sync *sync =
      container_of(vk_sync, struct nvkmd_nvgpu_sync, base);
   NVGPUContext *ctx = nvgpu_ctx_from_vk_device(device);

   if (nvgpu_vk_sem_alloc(ctx, initial_value, &sync->sem) != 0)
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   return VK_SUCCESS;
}

static void
nvkmd_nvgpu_sync_finish(struct vk_device *device,
                        struct vk_sync *vk_sync)
{
   struct nvkmd_nvgpu_sync *sync =
      container_of(vk_sync, struct nvkmd_nvgpu_sync, base);
   NVGPUContext *ctx = nvgpu_ctx_from_vk_device(device);

   nvgpu_vk_sem_free(ctx, sync->sem.id);
}

static VkResult
nvkmd_nvgpu_sync_signal(struct vk_device *device,
                        struct vk_sync *vk_sync,
                        uint64_t value)
{
   struct nvkmd_nvgpu_sync *sync =
      container_of(vk_sync, struct nvkmd_nvgpu_sync, base);
   NVGPUContext *ctx = nvgpu_ctx_from_vk_device(device);

   nvgpu_vk_sem_signal_cpu(ctx, sync->sem.id, value);
   return VK_SUCCESS;
}

static VkResult
nvkmd_nvgpu_sync_get_value(struct vk_device *device,
                           struct vk_sync *vk_sync,
                           uint64_t *value)
{
   struct nvkmd_nvgpu_sync *sync =
      container_of(vk_sync, struct nvkmd_nvgpu_sync, base);
   NVGPUContext *ctx = nvgpu_ctx_from_vk_device(device);

   *value = nvgpu_vk_sem_get(ctx, sync->sem.id);
   return VK_SUCCESS;
}

static VkResult
nvkmd_nvgpu_sync_wait_many(struct vk_device *device,
                           uint32_t wait_count,
                           const struct vk_sync_wait *waits,
                           enum vk_sync_wait_flags wait_flags,
                           uint64_t abs_timeout_ns)
{
   if (wait_count == 0)
      return VK_SUCCESS;

   NVGPUContext *ctx = nvgpu_ctx_from_vk_device(device);

   uint32_t stack_ids[16];
   uint64_t stack_vals[16];
   uint32_t *ids = stack_ids;
   uint64_t *vals = stack_vals;

   if (wait_count > ARRAY_SIZE(stack_ids)) {
      ids = malloc(wait_count * sizeof(*ids));
      vals = malloc(wait_count * sizeof(*vals));
      if (!ids || !vals) {
         free(ids);
         free(vals);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   for (uint32_t i = 0; i < wait_count; i++) {
      struct nvkmd_nvgpu_sync *sync = nvkmd_nvgpu_sync_from_vk(waits[i].sync);
      ids[i] = sync->sem.id;
      vals[i] = waits[i].wait_value;
   }

   uint64_t timeout_ns = 0;
   if (abs_timeout_ns == OS_TIMEOUT_INFINITE) {
      timeout_ns = UINT64_MAX;
   } else {
      int64_t now = os_time_get_nano();
      if ((uint64_t)now < abs_timeout_ns)
         timeout_ns = abs_timeout_ns - (uint64_t)now;
      else
         timeout_ns = 0;
   }

   const bool wait_any = (wait_flags & VK_SYNC_WAIT_ANY) != 0;
   int rc = nvgpu_vk_sem_wait(ctx, ids, vals, wait_count, wait_any, timeout_ns);

   if (ids != stack_ids) {
      free(ids);
      free(vals);
   }

   if (rc == 0)
      return VK_SUCCESS;
   if (rc == ETIMEDOUT)
      return VK_TIMEOUT;
   return vk_error(device, VK_ERROR_DEVICE_LOST);
}

struct nvkmd_nvgpu_sync *
nvkmd_nvgpu_sync_from_vk(struct vk_sync *sync)
{
   assert(sync->type->init == nvkmd_nvgpu_sync_init);
   return container_of(sync, struct nvkmd_nvgpu_sync, base);
}

struct vk_sync_type
nvkmd_nvgpu_sync_get_type(void)
{
   return (struct vk_sync_type) {
      .size = sizeof(struct nvkmd_nvgpu_sync),
      .features = VK_SYNC_FEATURE_TIMELINE |
                  VK_SYNC_FEATURE_GPU_WAIT |
                  VK_SYNC_FEATURE_CPU_WAIT |
                  VK_SYNC_FEATURE_CPU_SIGNAL |
                  VK_SYNC_FEATURE_WAIT_ANY |
                  VK_SYNC_FEATURE_WAIT_BEFORE_SIGNAL,
      .init = nvkmd_nvgpu_sync_init,
      .finish = nvkmd_nvgpu_sync_finish,
      .signal = nvkmd_nvgpu_sync_signal,
      .get_value = nvkmd_nvgpu_sync_get_value,
      .wait_many = nvkmd_nvgpu_sync_wait_many,
   };
}
