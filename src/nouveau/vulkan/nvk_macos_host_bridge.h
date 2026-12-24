/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 *
 * Exported host-bridge helpers allowing a native arm64 Vulkan daemon (nvk-vkd)
 * to share zero-copy GART/BAR1/VRAM_SHADOW memory, timeline semaphores, and
 * descriptor packing parameters with an x86_64 client thunk over POSIX shm.
 */
#ifndef NVK_MACOS_HOST_BRIDGE_H
#define NVK_MACOS_HOST_BRIDGE_H 1

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NVK_MACOS_MEM_DEVICE_ONLY 0U
#define NVK_MACOS_MEM_GART        1U
#define NVK_MACOS_MEM_BAR1        2U
#define NVK_MACOS_MEM_VRAM_SHADOW 3U

struct nvk_macos_device_bridge_info {
   uint32_t cls_eng3d;
   uint32_t min_cbuf_alignment;
   uint32_t min_ssbo_alignment;
   uint32_t ssbo_bounds_check_alignment;
   uint32_t max_cbuf_size;
   uint32_t cbuf_mode; /* 2 = Hopper/Blackwell cbuf2, 1 = Turing-Ada cbuf, 0 = addr */
   uint32_t sampled_desc_size;
   uint32_t storage_desc_size;
   uint32_t buffer_desc_size;
   uint32_t as_desc_size;
   uint32_t sem_irq_epoch_offset;
   uint32_t shadow_chunk_shift;
};

struct nvk_macos_mem_bridge_info {
   uint32_t kind; /* NVK_MACOS_MEM_* */
   uint32_t slab_id;
   uint64_t size_B;
   uint64_t slab_off;
   uint64_t slab_size;
   uint64_t bar1_off;
   uint64_t shadow_shm_total_B;
   uint64_t shadow_ext_meta_off;
   uint32_t shadow_num_chunks;
   uint32_t shadow_dirty_words;
};

struct nvk_macos_iview_bridge_info {
   uint8_t  plane_count;
   uint8_t  _pad[3];
   uint32_t sampled_desc_index[3];
   uint32_t storage_desc_index;
};

struct nvk_macos_sampler_bridge_info {
   uint8_t  plane_count;
   uint8_t  _pad[3];
   uint32_t desc_index[3];
};

int nvk_macos_bridge_query_device(VkDevice device,
                                  struct nvk_macos_device_bridge_info *out);
int nvk_macos_bridge_query_mem(VkDevice device, VkDeviceMemory memory,
                               struct nvk_macos_mem_bridge_info *out,
                               bool want_fd, int *out_dup_fd);
int nvk_macos_bridge_query_image_view(VkDevice device, VkImageView view,
                                      struct nvk_macos_iview_bridge_info *out);
int nvk_macos_bridge_query_sampler(VkDevice device, VkSampler sampler,
                                   struct nvk_macos_sampler_bridge_info *out);
int nvk_macos_bridge_query_semaphore(VkDevice device, VkSemaphore sem,
                                     uint32_t *out_sem_id);
int nvk_macos_bridge_dup_sem_pool(VkDevice device, uint64_t *out_sem_size);
int nvk_macos_bridge_pack_buffer_desc(VkDevice device, VkDescriptorType type,
                                      uint64_t address, uint64_t range,
                                      void *out_16b, uint32_t *out_size);
int nvk_macos_bridge_register_promo_table(VkDevice device,
                                          void *promo_tbl, uint32_t tbl_size);
void nvk_macos_bridge_record_bda_hint(VkDevice device, uint64_t va, uint32_t weight);

#ifdef __cplusplus
}
#endif

#endif /* NVK_MACOS_HOST_BRIDGE_H */
