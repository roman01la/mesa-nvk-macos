/* SPDX-License-Identifier: MIT */
#ifndef NVK_OMM_H
#define NVK_OMM_H

#define NVK_OMM_HEADER_SIZE 64u
#define NVK_OMM_SERIAL_HEADER_SIZE 48u
#define NVK_OMM_MAGIC 0x324d4d4fu
#define NVK_OMM_BUILD 0u
#define NVK_OMM_APPLY 1u
#define NVK_OMM_DESERIALIZE 2u

#ifndef VULKAN
struct nvk_omm_args {
   uint64_t src, dst, capacity, table, stride;
   uint32_t mode, count, geometry, index_size, base_triangle, pad;
   uint8_t driver_uuid[VK_UUID_SIZE];
   uint8_t compat_uuid[VK_UUID_SIZE];
};

void nvk_omm_dispatch(VkCommandBuffer commandBuffer, const struct nvk_omm_args *args);
#endif
#endif
