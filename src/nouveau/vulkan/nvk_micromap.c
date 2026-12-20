/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 *
 * VK_EXT_opacity_micromap implementation for Mesa NVK.
 *
 * Compact on-GPU layout stored in the backing VkBuffer:
 *   offset 0..63: header { magic="OMM2", type, total_size, data_size, tri_count, usage_count }
 *   offset 64..: canonical triangle descriptors followed by aligned payloads
 */

#include "nvk_micromap.h"

#include "nvk_buffer.h"
#include "nvk_cmd_buffer.h"
#include "nvk_device.h"
#include "nvk_entrypoints.h"
#include "nvk_query_pool.h"
#include "nvk_physical_device.h"
#include "bvh/nvk_omm.h"

#include "vk_alloc.h"
#include "util/u_math.h"

/* Bump when changing the triangle descriptor or packed payload format. */
static const uint8_t nvk_omm_version[VK_UUID_SIZE] = "NVK-OMM-v2";

struct nvk_omm_serial_header {
   uint8_t driver_uuid[VK_UUID_SIZE];
   uint8_t compat_uuid[VK_UUID_SIZE];
   uint64_t serialization_size;
   uint64_t deserialization_size;
};
static_assert(sizeof(struct nvk_omm_serial_header) == NVK_OMM_SERIAL_HEADER_SIZE,
              "serialized OMM header");

static const VkMicromapUsageEXT *
nvk_omm_usage(const VkMicromapBuildInfoEXT *info, unsigned i)
{
   return info->pUsageCounts ? &info->pUsageCounts[i] : info->ppUsageCounts[i];
}

static uint64_t
nvk_omm_block_bytes(uint32_t format, uint32_t subdivision_level)
{
   uint64_t num_microtris = 1ULL << (2U * MIN2(subdivision_level, 12U));
   uint64_t bits = (format == VK_OPACITY_MICROMAP_FORMAT_4_STATE_EXT)
                   ? (num_microtris * 2ULL)
                   : num_microtris;
   return MAX2(align64(DIV_ROUND_UP(bits, 8ULL), 8ULL), 8ULL);
}

VKAPI_ATTR void VKAPI_CALL
nvk_GetMicromapBuildSizesEXT(VkDevice _device,
                             VkAccelerationStructureBuildTypeKHR buildType,
                             const VkMicromapBuildInfoEXT *pBuildInfo,
                             VkMicromapBuildSizesInfoEXT *pSizeInfo)
{
   (void)_device;
   (void)buildType;
   uint64_t data_bytes = 0;
   uint64_t desc_bytes = 0;
   if (pBuildInfo) {
      for (uint32_t i = 0; i < pBuildInfo->usageCountsCount; i++) {
         const VkMicromapUsageEXT *u = nvk_omm_usage(pBuildInfo, i);
         data_bytes += (uint64_t)u->count * nvk_omm_block_bytes(u->format, u->subdivisionLevel);
         desc_bytes += (uint64_t)u->count * sizeof(VkMicromapTriangleEXT);
      }
   }
   uint64_t total = align64(NVK_OMM_HEADER_SIZE + data_bytes + desc_bytes, 256ULL);
   pSizeInfo->micromapSize = MAX2(total, 256ULL);
   pSizeInfo->buildScratchSize = MAX2(align64(data_bytes + 256ULL, 256ULL), 256ULL);
   pSizeInfo->discardable = VK_FALSE;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateMicromapEXT(VkDevice _device,
                      const VkMicromapCreateInfoEXT *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator,
                      VkMicromapEXT *pMicromap)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);
   VK_FROM_HANDLE(nvk_buffer, buf, pCreateInfo->buffer);

   /* The GPU allocator uses 32-bit relative offsets. */
   if (!buf || pCreateInfo->size > UINT32_MAX - NVK_OMM_SERIAL_HEADER_SIZE ||
       pCreateInfo->size < NVK_OMM_HEADER_SIZE || (pCreateInfo->size & 7))
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

   struct nvk_micromap *mm =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*mm),
                       VK_OBJECT_TYPE_MICROMAP_EXT);
   if (!mm)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   mm->type = pCreateInfo->type;
   mm->offset = pCreateInfo->offset;
   mm->size = pCreateInfo->size;
   mm->addr = buf ? (buf->vk.device_address + pCreateInfo->offset) : 0ULL;

   *pMicromap = nvk_micromap_to_handle(mm);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
nvk_DestroyMicromapEXT(VkDevice _device,
                       VkMicromapEXT micromap,
                       const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);
   VK_FROM_HANDLE(nvk_micromap, mm, micromap);
   if (!mm)
      return;
   vk_object_free(&dev->vk, pAllocator, mm);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdBuildMicromapsEXT(VkCommandBuffer commandBuffer,
                         uint32_t infoCount,
                         const VkMicromapBuildInfoEXT *pInfos)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);

   for (uint32_t i = 0; i < infoCount; i++) {
      const VkMicromapBuildInfoEXT *info = &pInfos[i];
      VK_FROM_HANDLE(nvk_micromap, dst, info->dstMicromap);
      if (!dst || dst->addr == 0)
         continue;

      uint64_t data_bytes = 0;
      uint64_t tri_count = 0;
      for (uint32_t j = 0; j < info->usageCountsCount; j++) {
         const VkMicromapUsageEXT *u = nvk_omm_usage(info, j);
         if (u->subdivisionLevel > 12) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         data_bytes += (uint64_t)u->count * nvk_omm_block_bytes(u->format, u->subdivisionLevel);
         tri_count += u->count;
         if (tri_count > UINT32_MAX || data_bytes > dst->size) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
            return;
         }
      }
      uint64_t data_start = NVK_OMM_HEADER_SIZE + tri_count * sizeof(VkMicromapTriangleEXT);
      if (data_start + data_bytes > dst->size) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }

      uint32_t hdr[16] = {
         NVK_OMM_MAGIC, (uint32_t)dst->type, dst->size, 0,
         data_bytes, 0, tri_count, info->usageCountsCount, data_start,
      };
      VkDeviceAddressRangeKHR dst_hdr = { .address = dst->addr, .size = sizeof(hdr) };
      nvk_CmdUpdateMemoryKHR(commandBuffer, &dst_hdr, 0, sizeof(hdr), hdr);

      if (tri_count) {
         const struct nvk_omm_args args = {
            .mode = NVK_OMM_BUILD,
            .src = info->data.deviceAddress,
            .dst = dst->addr,
            .capacity = dst->size,
            .table = info->triangleArray.deviceAddress,
            .stride = info->triangleArrayStride,
            .count = tri_count,
         };
         nvk_omm_dispatch(commandBuffer, &args);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdCopyMicromapEXT(VkCommandBuffer commandBuffer,
                       const VkCopyMicromapInfoEXT *pInfo)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(nvk_micromap, src, pInfo->src);
   VK_FROM_HANDLE(nvk_micromap, dst, pInfo->dst);
   if (!src || !dst)
      return;

   if (src->size > dst->size) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }
   uint64_t bytes = src->size;
   VkDeviceMemoryCopyKHR region = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_COPY_KHR,
      .srcRange = { .address = src->addr, .size = bytes },
      .dstRange = { .address = dst->addr, .size = bytes },
   };
   VkCopyDeviceMemoryInfoKHR cp = {
      .sType = VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_INFO_KHR,
      .regionCount = 1,
      .pRegions = &region,
   };
   nvk_cmd_copy_memory_ce(cmd, &cp);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdCopyMicromapToMemoryEXT(VkCommandBuffer commandBuffer,
                               const VkCopyMicromapToMemoryInfoEXT *pInfo)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(nvk_micromap, src, pInfo->src);
   if (!src || !pInfo->dst.deviceAddress)
      return;

   const struct nvk_physical_device *pdev = nvk_device_physical(nvk_cmd_buffer_device(cmd));
   struct nvk_omm_serial_header header = {
      .serialization_size = src->size + sizeof(header),
      .deserialization_size = src->size,
   };
   memcpy(header.driver_uuid, pdev->vk.properties.driverUUID, VK_UUID_SIZE);
   memcpy(header.compat_uuid, nvk_omm_version, VK_UUID_SIZE);
   VkDeviceAddressRangeKHR range = { .address = pInfo->dst.deviceAddress, .size = sizeof(header) };
   nvk_CmdUpdateMemoryKHR(commandBuffer, &range, 0, sizeof(header), &header);

   VkDeviceMemoryCopyKHR region = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_COPY_KHR,
      .srcRange = { .address = src->addr, .size = src->size },
      .dstRange = { .address = pInfo->dst.deviceAddress + sizeof(header), .size = src->size },
   };
   VkCopyDeviceMemoryInfoKHR cp = {
      .sType = VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_INFO_KHR,
      .regionCount = 1,
      .pRegions = &region,
   };
   nvk_cmd_copy_memory_ce(cmd, &cp);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdCopyMemoryToMicromapEXT(VkCommandBuffer commandBuffer,
                               const VkCopyMemoryToMicromapInfoEXT *pInfo)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(nvk_micromap, dst, pInfo->dst);
   if (!dst || !pInfo->src.deviceAddress)
      return;

   const struct nvk_physical_device *pdev = nvk_device_physical(nvk_cmd_buffer_device(cmd));
   struct nvk_omm_args args = {
      .mode = NVK_OMM_DESERIALIZE,
      .src = pInfo->src.deviceAddress,
      .dst = dst->addr,
      .capacity = dst->size,
      .count = dst->size / 4,
   };
   memcpy(args.driver_uuid, pdev->vk.properties.driverUUID, VK_UUID_SIZE);
   memcpy(args.compat_uuid, nvk_omm_version, VK_UUID_SIZE);
   nvk_omm_dispatch(commandBuffer, &args);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdWriteMicromapsPropertiesEXT(VkCommandBuffer commandBuffer,
                                   uint32_t micromapCount,
                                   const VkMicromapEXT *pMicromaps,
                                   VkQueryType queryType,
                                   VkQueryPool queryPool,
                                   uint32_t firstQuery)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(nvk_query_pool, pool, queryPool);
   if (!pool)
      return;

   for (uint32_t i = 0; i < micromapCount; i++) {
      VK_FROM_HANDLE(nvk_micromap, mm, pMicromaps[i]);
      uint64_t val = mm ? mm->size : 0ULL;
      if (queryType == VK_QUERY_TYPE_MICROMAP_SERIALIZATION_SIZE_EXT)
         val += sizeof(struct nvk_omm_serial_header);
      uint64_t qaddr = nvk_query_report_addr(pool, firstQuery + i);
      VkDeviceAddressRangeKHR dst = { .address = qaddr, .size = sizeof(uint64_t) };
      nvk_CmdUpdateMemoryKHR(commandBuffer, &dst, 0, sizeof(uint64_t), &val);
   }
   nvk_cmd_mark_queries_available(cmd, pool, firstQuery, micromapCount);
}

VKAPI_ATTR void VKAPI_CALL
nvk_GetDeviceMicromapCompatibilityEXT(VkDevice _device,
                                      const VkMicromapVersionInfoEXT *pVersionInfo,
                                      VkAccelerationStructureCompatibilityKHR *pCompatibility)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   const uint8_t *version = pVersionInfo->pVersionData;
   *pCompatibility = memcmp(version, pdev->vk.properties.driverUUID, VK_UUID_SIZE) == 0 &&
                     memcmp(version + VK_UUID_SIZE, nvk_omm_version, VK_UUID_SIZE) == 0
                   ? VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR
                   : VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR;
}

/* Host commands disabled (micromapHostCommands = false) */
VKAPI_ATTR VkResult VKAPI_CALL
nvk_BuildMicromapsEXT(VkDevice device, VkDeferredOperationKHR deferredOperation,
                      uint32_t infoCount, const VkMicromapBuildInfoEXT *pInfos)
{
   (void)device; (void)deferredOperation; (void)infoCount; (void)pInfos;
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CopyMicromapEXT(VkDevice device, VkDeferredOperationKHR deferredOperation,
                    const VkCopyMicromapInfoEXT *pInfo)
{
   (void)device; (void)deferredOperation; (void)pInfo;
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CopyMicromapToMemoryEXT(VkDevice device, VkDeferredOperationKHR deferredOperation,
                            const VkCopyMicromapToMemoryInfoEXT *pInfo)
{
   (void)device; (void)deferredOperation; (void)pInfo;
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CopyMemoryToMicromapEXT(VkDevice device, VkDeferredOperationKHR deferredOperation,
                            const VkCopyMemoryToMicromapInfoEXT *pInfo)
{
   (void)device; (void)deferredOperation; (void)pInfo;
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_WriteMicromapsPropertiesEXT(VkDevice device, uint32_t micromapCount,
                                const VkMicromapEXT *pMicromaps, VkQueryType queryType,
                                size_t dataSize, void *pData, size_t stride)
{
   (void)device; (void)micromapCount; (void)pMicromaps; (void)queryType;
   (void)dataSize; (void)pData; (void)stride;
   return VK_ERROR_FEATURE_NOT_PRESENT;
}
