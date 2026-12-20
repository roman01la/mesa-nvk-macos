/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 *
 * VK_EXT_opacity_micromap implementation for Mesa NVK.
 *
 * Compact on-GPU layout stored in the backing VkBuffer:
 *   offset 0..63: header { magic="OMM1", type, total_size, data_size, tri_count, usage_count }
 *   offset 64..:  copied packed 2-state/4-state micromap opacity bit-stream
 */

#include "nvk_micromap.h"

#include "nvk_buffer.h"
#include "nvk_cmd_buffer.h"
#include "nvk_device.h"
#include "nvk_entrypoints.h"
#include "nvk_query_pool.h"

#include "vk_alloc.h"
#include "util/u_math.h"

#define NVK_OMM_HEADER_SIZE 64U
#define NVK_OMM_MAGIC       0x314D4D4FU /* "OMM1" */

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
   if (pBuildInfo && pBuildInfo->pUsageCounts) {
      for (uint32_t i = 0; i < pBuildInfo->usageCountsCount; i++) {
         const VkMicromapUsageEXT *u = &pBuildInfo->pUsageCounts[i];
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
      uint32_t tri_count = 0;
      if (info->pUsageCounts) {
         for (uint32_t j = 0; j < info->usageCountsCount; j++) {
            const VkMicromapUsageEXT *u = &info->pUsageCounts[j];
            data_bytes += (uint64_t)u->count * nvk_omm_block_bytes(u->format, u->subdivisionLevel);
            tri_count += u->count;
         }
      }
      uint64_t avail = dst->size > NVK_OMM_HEADER_SIZE ? (dst->size - NVK_OMM_HEADER_SIZE) : 0;
      uint64_t copy_bytes = MIN2(data_bytes, avail);

      uint32_t hdr[16];
      memset(hdr, 0, sizeof(hdr));
      hdr[0] = NVK_OMM_MAGIC;
      hdr[1] = (uint32_t)dst->type;
      hdr[2] = (uint32_t)dst->size;
      hdr[3] = (uint32_t)(dst->size >> 32);
      hdr[4] = (uint32_t)copy_bytes;
      hdr[5] = (uint32_t)(copy_bytes >> 32);
      hdr[6] = tri_count;
      hdr[7] = info->usageCountsCount;
      VkDeviceAddressRangeKHR dst_hdr = { .address = dst->addr, .size = sizeof(hdr) };
      nvk_CmdUpdateMemoryKHR(commandBuffer, &dst_hdr, 0, sizeof(hdr), hdr);

      if (info->data.deviceAddress && copy_bytes > 0) {
         VkDeviceMemoryCopyKHR region = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_COPY_KHR,
            .srcRange = { .address = info->data.deviceAddress, .size = copy_bytes },
            .dstRange = { .address = dst->addr + NVK_OMM_HEADER_SIZE, .size = copy_bytes },
         };
         VkCopyDeviceMemoryInfoKHR cp = {
            .sType = VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_INFO_KHR,
            .regionCount = 1,
            .pRegions = &region,
         };
         nvk_cmd_copy_memory_ce(cmd, &cp);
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

   uint64_t bytes = MIN2(src->size, dst->size);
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

   VkDeviceMemoryCopyKHR region = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_COPY_KHR,
      .srcRange = { .address = src->addr, .size = src->size },
      .dstRange = { .address = pInfo->dst.deviceAddress, .size = src->size },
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

   VkDeviceMemoryCopyKHR region = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_COPY_KHR,
      .srcRange = { .address = pInfo->src.deviceAddress, .size = dst->size },
      .dstRange = { .address = dst->addr, .size = dst->size },
   };
   VkCopyDeviceMemoryInfoKHR cp = {
      .sType = VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_INFO_KHR,
      .regionCount = 1,
      .pRegions = &region,
   };
   nvk_cmd_copy_memory_ce(cmd, &cp);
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
   (void)queryType;
   if (!pool)
      return;

   for (uint32_t i = 0; i < micromapCount; i++) {
      VK_FROM_HANDLE(nvk_micromap, mm, pMicromaps[i]);
      uint64_t val = mm ? mm->size : 0ULL;
      uint64_t qaddr = pool->mem->va->addr + pool->reports_start +
                       (uint64_t)(firstQuery + i) * pool->query_stride;
      VkDeviceAddressRangeKHR dst = { .address = qaddr, .size = sizeof(uint64_t) };
      nvk_CmdUpdateMemoryKHR(commandBuffer, &dst, 0, sizeof(uint64_t), &val);
   }
}

VKAPI_ATTR void VKAPI_CALL
nvk_GetDeviceMicromapCompatibilityEXT(VkDevice _device,
                                      const VkMicromapVersionInfoEXT *pVersionInfo,
                                      VkAccelerationStructureCompatibilityKHR *pCompatibility)
{
   (void)_device;
   (void)pVersionInfo;
   *pCompatibility = VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR;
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
