/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 */

#include "nvk_macos_host_bridge.h"

#include "nvk_descriptor_types.h"
#include "nvk_device.h"
#include "nvk_device_memory.h"
#include "nvk_image_view.h"
#include "nvk_instance.h"
#include "nvk_physical_device.h"
#include "nvk_sampler.h"
#include "nvkmd/nvgpu/nvkmd_nvgpu.h"
#include "vk_semaphore.h"

/* Must match NVGPU_VK_IRQ_EPOCH_OFFSET in nvgpu_broker_proto.h */
#define NVK_NVGPU_IRQ_EPOCH_OFFSET (1048576U - 64U)

#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <unistd.h>

#define NVK_BRIDGE_EXPORT __attribute__((visibility("default")))

NVK_BRIDGE_EXPORT int
nvk_macos_bridge_query_device(VkDevice _device,
                              struct nvk_macos_device_bridge_info *out)
{
   if (!_device || !out)
      return -EINVAL;
   VK_FROM_HANDLE(nvk_device, dev, _device);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   const struct nvk_instance *instance = nvk_physical_device_instance(pdev);

   memset(out, 0, sizeof(*out));
   out->cls_eng3d = pdev->info.cls_eng3d;
   out->min_cbuf_alignment = nvk_min_cbuf_alignment(&pdev->info);
   out->min_ssbo_alignment = nvk_min_ssbo_alignment(instance);
   out->ssbo_bounds_check_alignment = NVK_SSBO_BOUNDS_CHECK_ALIGNMENT;
   out->max_cbuf_size = NVK_MAX_CBUF_SIZE;
   out->cbuf_mode = nvk_use_bindless_cbuf_2(&pdev->info) ? 2U :
                    (nvk_use_bindless_cbuf(&pdev->info) ? 1U : 0U);
   out->sampled_desc_size = sizeof(struct nvk_sampled_image_descriptor);
   out->storage_desc_size = sizeof(struct nvk_storage_image_descriptor);
   out->buffer_desc_size = sizeof(union nvk_buffer_descriptor);
   out->as_desc_size = sizeof(uint64_t);
   out->sem_irq_epoch_offset = NVK_NVGPU_IRQ_EPOCH_OFFSET;
   out->shadow_chunk_shift = 16U;
   return 0;
}

NVK_BRIDGE_EXPORT int
nvk_macos_bridge_query_mem(VkDevice _device, VkDeviceMemory _memory,
                           struct nvk_macos_mem_bridge_info *out,
                           bool want_fd, int *out_dup_fd)
{
   if (out_dup_fd)
      *out_dup_fd = -1;
   if (!_device || !_memory || !out)
      return -EINVAL;

   VK_FROM_HANDLE(nvk_device, dev, _device);
   VK_FROM_HANDLE(nvk_device_memory, dmem, _memory);
   memset(out, 0, sizeof(*out));

   if (!dmem->mem || dmem->mem->ops != &nvkmd_nvgpu_mem_ops)
      return -ENOTSUP;

   struct nvkmd_nvgpu_dev *nvdev = nvkmd_nvgpu_dev(dev->nvkmd);
   struct nvkmd_nvgpu_mem *mem = nvkmd_nvgpu_mem(dmem->mem);
   out->size_B = mem->base.size_B;

   if (mem->is_vram_shadow && mem->shadow_shm_fd >= 0) {
      out->kind = NVK_MACOS_MEM_VRAM_SHADOW;
      out->shadow_shm_total_B = mem->shadow_shm_total_B;
      out->shadow_ext_meta_off = mem->shadow_ext_meta_off;
      out->shadow_num_chunks = mem->shadow_num_chunks;
      out->shadow_dirty_words = mem->shadow_dirty_words;
      if (want_fd && out_dup_fd) {
         int dfd = dup(mem->shadow_shm_fd);
         if (dfd < 0)
            return -errno;
         fcntl(dfd, F_SETFD, FD_CLOEXEC);
         *out_dup_fd = dfd;
      }
      return 0;
   }

   void *bar1_ptr = mem->bar1_wc_ptr ? mem->bar1_wc_ptr : mem->gart_cpu_ptr;
   if (!mem->is_vram_shadow && mem->is_bar1 && bar1_ptr) {
      uint64_t bar1_off = 0;
      int rc = nvgpu_vk_get_bar1_offset(nvdev->nvgpu, bar1_ptr, &bar1_off);
      if (rc != 0)
         return rc;
      out->kind = NVK_MACOS_MEM_BAR1;
      out->bar1_off = bar1_off;
      return 0;
   }

   if (mem->is_gart) {
      uint32_t slab_id = 0;
      uint64_t slab_off = 0, slab_size = 0;
      int rc = nvgpu_vk_export_gart_shm(nvdev->nvgpu, mem->phys_or_iova,
                                        &slab_id, &slab_off, &slab_size,
                                        want_fd ? out_dup_fd : NULL);
      if (rc != 0)
         return rc;
      out->kind = NVK_MACOS_MEM_GART;
      out->slab_id = slab_id;
      out->slab_off = slab_off;
      out->slab_size = slab_size;
      return 0;
   }

   out->kind = NVK_MACOS_MEM_DEVICE_ONLY;
   return 0;
}

NVK_BRIDGE_EXPORT int
nvk_macos_bridge_query_image_view(VkDevice _device, VkImageView _view,
                                  struct nvk_macos_iview_bridge_info *out)
{
   (void)_device;
   if (!_view || !out)
      return -EINVAL;
   VK_FROM_HANDLE(nvk_image_view, view, _view);
   memset(out, 0, sizeof(*out));
   out->plane_count = view->plane_count;
   for (uint8_t p = 0; p < view->plane_count && p < 3; p++)
      out->sampled_desc_index[p] = view->planes[p].sampled.desc_index;
   if (view->plane_count >= 1)
      out->storage_desc_index = view->planes[0].storage.desc_index;
   return 0;
}

NVK_BRIDGE_EXPORT int
nvk_macos_bridge_query_sampler(VkDevice _device, VkSampler _sampler,
                               struct nvk_macos_sampler_bridge_info *out)
{
   (void)_device;
   if (!_sampler || !out)
      return -EINVAL;
   VK_FROM_HANDLE(nvk_sampler, sampler, _sampler);
   memset(out, 0, sizeof(*out));
   out->plane_count = sampler->plane_count;
   for (uint8_t p = 0; p < sampler->plane_count && p < 3; p++)
      out->desc_index[p] = sampler->planes[p].desc_index;
   return 0;
}

NVK_BRIDGE_EXPORT int
nvk_macos_bridge_query_semaphore(VkDevice _device, VkSemaphore _sem,
                                 uint32_t *out_sem_id)
{
   if (!_device || !_sem || !out_sem_id)
      return -EINVAL;
   VK_FROM_HANDLE(nvk_device, dev, _device);
   VK_FROM_HANDLE(vk_semaphore, sem, _sem);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   struct nvkmd_nvgpu_pdev *nvpdev = nvkmd_nvgpu_pdev(pdev->nvkmd);

   if (sem->permanent.type != &nvpdev->timeline_sync_type)
      return -ENOTSUP;
   const struct nvkmd_nvgpu_sync *ns =
      container_of(&sem->permanent, const struct nvkmd_nvgpu_sync, base);
   *out_sem_id = ns->sem.id;
   return 0;
}

NVK_BRIDGE_EXPORT int
nvk_macos_bridge_dup_sem_pool(VkDevice _device, uint64_t *out_sem_size)
{
   if (!_device)
      return -EINVAL;
   VK_FROM_HANDLE(nvk_device, dev, _device);
   struct nvkmd_nvgpu_dev *nvdev = nvkmd_nvgpu_dev(dev->nvkmd);
   return nvgpu_vk_dup_sem_pool_fd(nvdev->nvgpu, out_sem_size);
}

NVK_BRIDGE_EXPORT int
nvk_macos_bridge_pack_buffer_desc(VkDevice _device, VkDescriptorType type,
                                  uint64_t address, uint64_t range,
                                  void *out_16b, uint32_t *out_size)
{
   if (!_device || !out_16b)
      return -EINVAL;
   VK_FROM_HANDLE(nvk_device, dev, _device);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   VkDeviceAddressRangeEXT ar = {
      .address = address,
      .size = address ? range : 0,
   };
   union nvk_buffer_descriptor desc;
   if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
      desc = nvk_ubo_descriptor(pdev, ar);
   else if (type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
      desc = nvk_ssbo_descriptor(pdev, ar);
   else
      return -EINVAL;
   memcpy(out_16b, &desc, sizeof(desc));
   if (out_size)
      *out_size = sizeof(desc);
   return 0;
}
