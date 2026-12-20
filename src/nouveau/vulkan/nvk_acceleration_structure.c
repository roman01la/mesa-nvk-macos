/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 */

#include "nvk_buffer.h"
#include "nvk_cmd_buffer.h"
#include "nvk_device.h"
#include "nvk_entrypoints.h"
#include "nvk_micromap.h"
#include "nvk_physical_device.h"
#include "nvk_query_pool.h"
#include "nvk_shader.h"

#include "vk_acceleration_structure.h"
#include "vk_meta.h"
#include "vk_util.h"
#include "bvh/nvk_bvh_defines.h"

static const uint32_t nvk_bvh_encode_spv[] = {
#include "bvh/encode.spv.h"
};

#include "nvk_omm_blas_spv.h"

struct nvk_omm_blas_push {
   uint64_t bvh_addr;
   uint64_t omm_addr;
   uint64_t index_addr;
   uint32_t leaf_count;
   uint32_t geom_idx;
   uint32_t index_stride;
   uint32_t index_type;
   uint32_t base_triangle;
   uint32_t special_index;
   uint32_t pad0;
   uint32_t pad1;
};

static uint32_t
nvk_as_leaf_node_size(VkGeometryTypeKHR geometry_type)
{
   switch (geometry_type) {
   case VK_GEOMETRY_TYPE_TRIANGLES_KHR:
      return sizeof(struct nvk_bvh_triangle_node);
   case VK_GEOMETRY_TYPE_AABBS_KHR:
      return sizeof(struct nvk_bvh_aabb_node);
   case VK_GEOMETRY_TYPE_INSTANCES_KHR:
      return sizeof(struct nvk_bvh_instance_node);
   default:
      return 0;
   }
}

static VkDeviceSize
nvk_as_size_internal(VkGeometryTypeKHR geometry_type, uint32_t leaf_node_count)
{
   uint32_t internal_node_count = MAX2(leaf_node_count, 2) - 1;
   uint64_t nodes_size = (uint64_t)internal_node_count * sizeof(struct nvk_bvh_box_node);
   nodes_size += (uint64_t)leaf_node_count * nvk_as_leaf_node_size(geometry_type);
   nodes_size = ALIGN_POT(nodes_size + NVK_BVH_NODE_PREFETCH_SIZE, 64);
   return sizeof(struct nvk_bvh_header) + nodes_size;
}

static void
nvk_as_get_build_config(UNUSED VkDevice device,
                        struct vk_acceleration_structure_build_state *state)
{
   state->config.internal_type = VK_INTERNAL_BUILD_TYPE_LBVH;
   state->config.updateable = false;
   state->config.u64_keys = false;
   state->config.late_pair_compression = false;
   state->config.build_flags = 0;
}

static VkDeviceSize
nvk_as_get_size(UNUSED VkDevice device,
                const struct vk_acceleration_structure_build_state *state)
{
   return nvk_as_size_internal(vk_get_as_geometry_type(state->build_info),
                               state->leaf_node_count);
}

static void
nvk_as_init_scratch(VkCommandBuffer commandBuffer,
                    const struct vk_acceleration_structure_build_state *states,
                    uint32_t build_count)
{
   for (uint32_t i = 0; i < build_count; i++) {
      const struct vk_acceleration_structure_build_state *state = &states[i];
      if (state->config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE)
         continue;

      struct vk_ir_header header = VK_IR_HEADER_INIT;
      VkDeviceAddressRangeKHR dst = {
         .address = state->build_info->scratchData.deviceAddress + state->scratch.header_offset,
         .size = sizeof(header),
      };
      nvk_CmdUpdateMemoryKHR(commandBuffer, &dst, 0, sizeof(header), &header);
   }
}

static void
nvk_as_encode(VkCommandBuffer commandBuffer,
              struct vk_device *device,
              struct vk_meta_device *meta,
              const struct vk_acceleration_structure_build_args *args,
              struct vk_acceleration_structure_build_state *states,
              uint32_t build_count,
              UNUSED bool flushed_compute_after_init_scratch)
{
   vk_bvh_build_barrier_compute_to_compute(commandBuffer, false);

   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkResult res = vk_get_bvh_build_pipeline_layout(device, meta,
                                                   sizeof(struct nvk_bvh_encode_args),
                                                   &layout);
   if (res != VK_SUCCESS)
      return;

   VkPipeline pipeline = VK_NULL_HANDLE;
   res = vk_get_bvh_build_pipeline_spv(device, meta,
                                       VK_META_OBJECT_KEY_DRIVER_OFFSET,
                                       nvk_bvh_encode_spv, sizeof(nvk_bvh_encode_spv),
                                       sizeof(struct nvk_bvh_encode_args),
                                       args, 0, &pipeline, false);
   if (res != VK_SUCCESS)
      return;

   device->dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

   for (uint32_t i = 0; i < build_count; i++) {
      const struct vk_acceleration_structure_build_state *state = &states[i];
      VK_FROM_HANDLE(vk_acceleration_structure, dst, state->build_info->dstAccelerationStructure);
      VkGeometryTypeKHR geom_type = vk_get_as_geometry_type(state->build_info);
      uint32_t internal_count = MAX2(state->leaf_node_count, 2) - 1;
      uint32_t work_items = MAX2(MAX2(internal_count, state->leaf_node_count), 1u);

      struct nvk_bvh_encode_args encode_args = {
         .intermediate_bvh = state->build_info->scratchData.deviceAddress + state->scratch.ir_offset,
         .output_bvh = vk_acceleration_structure_get_va(dst),
         .header = state->build_info->scratchData.deviceAddress + state->scratch.header_offset,
         .output_bvh_size = (uint32_t)nvk_as_size_internal(geom_type, state->leaf_node_count),
         .leaf_node_count = state->leaf_node_count,
         .geometry_type = geom_type,
      };

      device->dispatch_table.CmdPushConstants(commandBuffer, layout,
                                              VK_SHADER_STAGE_COMPUTE_BIT,
                                              0, sizeof(encode_args), &encode_args);
      device->dispatch_table.CmdDispatch(commandBuffer, DIV_ROUND_UP(work_items, 64u), 1, 1);
   }
}

const struct vk_acceleration_structure_build_ops nvk_as_build_ops = {
   .get_build_config = nvk_as_get_build_config,
   .get_as_size = nvk_as_get_size,
   .init_scratch = nvk_as_init_scratch,
   .encode = nvk_as_encode,
};

static const struct vk_acceleration_structure_build_args nvk_as_build_args = {
   .subgroup_size = 32,
   .bvh_bounds_offset = offsetof(struct nvk_bvh_header, bounds),
   .root_flags_offset = 0,
   .morton_sort_workgroup_size = 256,
   .morton_sort_kvs_per_thread = 4,
   .propagate_cull_flags = false,
   .emit_markers = false,
   .has_update = false,
};

void
nvk_cmd_fill_buffer_addr(VkCommandBuffer commandBuffer,
                         VkDeviceAddress addr,
                         VkDeviceSize size,
                         uint32_t data)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   nvk_cmd_fill_memory_ce(cmd, addr, size, data);
}

VKAPI_ATTR void VKAPI_CALL
nvk_GetAccelerationStructureBuildSizesKHR(
    VkDevice _device,
    VkAccelerationStructureBuildTypeKHR buildType,
    const VkAccelerationStructureBuildGeometryInfoKHR *pBuildInfo,
    const uint32_t *pMaxPrimitiveCounts,
    VkAccelerationStructureBuildSizesInfoKHR *pSizeInfo)
{
   vk_get_as_build_sizes(_device, buildType, pBuildInfo, pMaxPrimitiveCounts,
                         pSizeInfo, &nvk_as_build_args);
}

static void
nvk_as_apply_omm(VkCommandBuffer commandBuffer,
                 struct nvk_device *dev,
                 uint32_t infoCount,
                 const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
                 const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos)
{
   bool any_omm = false;
   for (uint32_t i = 0; i < infoCount && !any_omm; i++) {
      const VkAccelerationStructureBuildGeometryInfoKHR *info = &pInfos[i];
      if (info->type != VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR)
         continue;
      for (uint32_t g = 0; g < info->geometryCount; g++) {
         const VkAccelerationStructureGeometryKHR *geom =
            info->ppGeometries ? info->ppGeometries[g] : &info->pGeometries[g];
         if (geom->geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR &&
             vk_find_struct_const(geom->geometry.triangles.pNext,
                                  ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_EXT)) {
            any_omm = true;
            break;
         }
      }
   }
   if (!any_omm)
      return;

   VkPipelineLayout layout = VK_NULL_HANDLE;
   if (vk_get_bvh_build_pipeline_layout(&dev->vk, &dev->meta,
                                        sizeof(struct nvk_omm_blas_push),
                                        &layout) != VK_SUCCESS)
      return;

   VkPipeline pipeline = VK_NULL_HANDLE;
   if (vk_get_bvh_build_pipeline_spv(&dev->vk, &dev->meta,
                                     VK_META_OBJECT_KEY_DRIVER_OFFSET + 1,
                                     nvk_omm_blas_spv, sizeof(nvk_omm_blas_spv),
                                     sizeof(struct nvk_omm_blas_push),
                                     &nvk_as_build_args, 0, &pipeline, false) != VK_SUCCESS)
      return;

   vk_bvh_build_barrier_compute_to_compute(commandBuffer, false);
   dev->vk.dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

   for (uint32_t i = 0; i < infoCount; i++) {
      const VkAccelerationStructureBuildGeometryInfoKHR *info = &pInfos[i];
      if (info->type != VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR)
         continue;
      VK_FROM_HANDLE(vk_acceleration_structure, dst, info->dstAccelerationStructure);
      if (!dst)
         continue;
      uint32_t total_tris = 0;
      for (uint32_t g = 0; g < info->geometryCount; g++)
         total_tris += ppBuildRangeInfos[i][g].primitiveCount;
      if (total_tris == 0)
         continue;

      for (uint32_t g = 0; g < info->geometryCount; g++) {
         const VkAccelerationStructureGeometryKHR *geom =
            info->ppGeometries ? info->ppGeometries[g] : &info->pGeometries[g];
         if (geom->geometryType != VK_GEOMETRY_TYPE_TRIANGLES_KHR)
            continue;
         const VkAccelerationStructureTrianglesOpacityMicromapEXT *omm =
            vk_find_struct_const(geom->geometry.triangles.pNext,
                                 ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_EXT);
         if (!omm)
            continue;

         VK_FROM_HANDLE(nvk_micromap, mm, omm->micromap);
         uint32_t idx_type = 0;
         if (omm->indexBuffer.deviceAddress) {
            if (omm->indexType == VK_INDEX_TYPE_UINT16)
               idx_type = 1;
            else if (omm->indexType == VK_INDEX_TYPE_UINT32)
               idx_type = 2;
         }
         struct nvk_omm_blas_push pc = {
            .bvh_addr = vk_acceleration_structure_get_va(dst),
            .omm_addr = mm ? mm->addr : 0ULL,
            .index_addr = omm->indexBuffer.deviceAddress,
            .leaf_count = total_tris,
            .geom_idx = g,
            .index_stride = (uint32_t)omm->indexStride,
            .index_type = idx_type,
            .base_triangle = omm->baseTriangle,
            .special_index = (uint32_t)VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_OPAQUE_EXT,
         };
         dev->vk.dispatch_table.CmdPushConstants(commandBuffer, layout,
                                                 VK_SHADER_STAGE_COMPUTE_BIT,
                                                 0, sizeof(pc), &pc);
         dev->vk.dispatch_table.CmdDispatch(commandBuffer,
                                            DIV_ROUND_UP(total_tris, 64u), 1, 1);
      }
   }
   vk_bvh_build_barrier_compute_to_compute(commandBuffer, false);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdBuildAccelerationStructuresKHR(
    VkCommandBuffer commandBuffer,
    uint32_t infoCount,
    const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
    const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);

   struct nvk_shader *saved_cs = cmd->state.cs.shader;
   struct nvk_root_descriptor_table saved_root;
   memcpy(&saved_root, cmd->state.cs.descriptors.root, sizeof(saved_root));

   vk_cmd_build_acceleration_structures(commandBuffer, &dev->vk, &dev->meta,
                                        infoCount, pInfos, ppBuildRangeInfos,
                                        &nvk_as_build_args);
   nvk_as_apply_omm(commandBuffer, dev, infoCount, pInfos, ppBuildRangeInfos);

   cmd->state.cs.shader = saved_cs;
   memcpy(cmd->state.cs.descriptors.root, &saved_root, sizeof(saved_root));
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdCopyAccelerationStructureKHR(
    VkCommandBuffer commandBuffer,
    const VkCopyAccelerationStructureInfoKHR *pInfo)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, src, pInfo->src);
   VK_FROM_HANDLE(vk_acceleration_structure, dst, pInfo->dst);

   uint64_t copy_size = MIN2(src->size, dst->size);
   VkDeviceMemoryCopyKHR region = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_COPY_KHR,
      .srcRange = { .address = vk_acceleration_structure_get_va(src), .size = copy_size },
      .dstRange = { .address = vk_acceleration_structure_get_va(dst), .size = copy_size },
   };
   VkCopyDeviceMemoryInfoKHR copy_info = {
      .sType = VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_INFO_KHR,
      .regionCount = 1,
      .pRegions = &region,
   };
   nvk_cmd_copy_memory_ce(cmd, &copy_info);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdWriteAccelerationStructuresPropertiesKHR(
    VkCommandBuffer commandBuffer,
    uint32_t accelerationStructureCount,
    const VkAccelerationStructureKHR *pAccelerationStructures,
    VkQueryType queryType,
    VkQueryPool queryPool,
    uint32_t firstQuery)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(nvk_query_pool, pool, queryPool);

   uint32_t field_offset = offsetof(struct nvk_bvh_header, compacted_size);
   if (queryType == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR)
      field_offset = offsetof(struct nvk_bvh_header, serialization_size);

   for (uint32_t i = 0; i < accelerationStructureCount; i++) {
      VK_FROM_HANDLE(vk_acceleration_structure, as, pAccelerationStructures[i]);
      uint64_t report_addr = pool->mem->va->addr + pool->reports_start +
                             (uint64_t)(firstQuery + i) * pool->query_stride;
      uint64_t zero = 0;
      VkDeviceAddressRangeKHR dst_zero = { .address = report_addr, .size = 8 };
      nvk_CmdUpdateMemoryKHR(commandBuffer, &dst_zero, 0, 8, &zero);

      VkDeviceMemoryCopyKHR region = {
         .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_COPY_KHR,
         .srcRange = { .address = vk_acceleration_structure_get_va(as) + field_offset, .size = 4 },
         .dstRange = { .address = report_addr, .size = 4 },
      };
      VkCopyDeviceMemoryInfoKHR copy_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_INFO_KHR,
         .regionCount = 1,
         .pRegions = &region,
      };
      nvk_cmd_copy_memory_ce(cmd, &copy_info);

      /* Mark query available */
      uint64_t avail_addr = pool->mem->va->addr + (uint64_t)(firstQuery + i) * sizeof(uint32_t);
      if (pool->layout == NVK_QUERY_POOL_LAYOUT_ALIGNED_INTERLEAVED)
         avail_addr = pool->mem->va->addr + (uint64_t)(firstQuery + i) * pool->query_stride;
      uint32_t one = 1;
      VkDeviceAddressRangeKHR dst_avail = { .address = avail_addr, .size = 4 };
      nvk_CmdUpdateMemoryKHR(commandBuffer, &dst_avail, 0, 4, &one);
   }
}

VKAPI_ATTR void VKAPI_CALL
nvk_GetDeviceAccelerationStructureCompatibilityKHR(
    VkDevice _device,
    const VkAccelerationStructureVersionInfoKHR *pVersionInfo,
    VkAccelerationStructureCompatibilityKHR *pCompatibility)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   if (memcmp(pVersionInfo->pVersionData, pdev->device_uuid, VK_UUID_SIZE) == 0)
      *pCompatibility = VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR;
   else
      *pCompatibility = VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetAccelerationStructureOpaqueCaptureDescriptorDataEXT(
    VkDevice device,
    const VkAccelerationStructureCaptureDescriptorDataInfoEXT *pInfo,
    void *pData)
{
   return VK_SUCCESS;
}
