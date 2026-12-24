/* SPDX-License-Identifier: MIT */
/* GB205 binary and native trees share the same acceleration structure.
 * Build hardware levels in breadth-first storage, parents first. */
#ifndef NVK_TTU_BUILD_H
#define NVK_TTU_BUILD_H

struct nvk_ttu_layout {
   uint32_t size, offset;
   uint32_t levels, nodes;
};

static struct nvk_ttu_layout
nvk_ttu_layout(bool enable, VkGeometryTypeKHR type, uint32_t leaves)
{
   const uint64_t base = nvk_as_size_internal(type, leaves);
   assert(base <= UINT32_MAX);
   struct nvk_ttu_layout l = { .size = (uint32_t)base };
   if (!enable || !leaves || type == VK_GEOMETRY_TYPE_AABBS_KHR)
      return l;

   const bool top = type == VK_GEOMETRY_TYPE_INSTANCES_KHR;
   const uint32_t limit = 1u << 20;
   /* Sizing for a maximum count must cover every smaller build, even
    * when the maximum itself is too large for this format. */
   const uint32_t n = MIN2(leaves, limit);
   /* A spatial cut has variable occupancy. Budget one node per four
    * triangles plus room for the root and its first fanout. For TLASes,
    * reserve n + 12 nodes so even skewed LBVH hierarchies fit easily. */
   l.nodes = top ? NVK_TTU_TLAS_NODE_CAPACITY(n) : NVK_TTU_NODE_CAPACITY(n);
   l.levels = 1;
   if (n > 12)
      l.levels = NVK_TTU_LEVELS;
   const uint32_t blob = top ? (0x680u + ALIGN_POT(n * 64u, 128u) + l.nodes * 128u) :
      0x380u + (n + l.nodes) * 128u + NVK_TTU_WRAPPER_SIZE;
   const uint32_t off = ALIGN_POT(l.size, 128u);
   assert(blob <= UINT32_MAX - off);
   l.size = off + blob;
   if (leaves <= limit)
      l.offset = off;
   return l;
}

static bool
nvk_ttu_eligible(const VkAccelerationStructureBuildGeometryInfoKHR *info)
{
   /* Opacity micromaps are applied after encode. Never publish a tree
    * which assumes opacity before the final visibility write. */
   for (uint32_t g = 0; g < info->geometryCount; ++g) {
      const VkAccelerationStructureGeometryKHR *geom =
         info->ppGeometries ? info->ppGeometries[g] : &info->pGeometries[g];
      if (geom->geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR &&
          vk_find_struct_const(geom->geometry.triangles.pNext,
                               ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_EXT))
         return false;
   }
   return true;
}

static struct nvk_ttu_layout
nvk_ttu_destination(bool enabled, const struct vk_acceleration_structure_build_state *state,
                    const struct vk_acceleration_structure *dst)
{
   const VkGeometryTypeKHR type = vk_get_as_geometry_type(state->build_info);
   struct nvk_ttu_layout l = nvk_ttu_layout(enabled, type, state->leaf_node_count);
   /* A compacted or restored AS may only fit the binary representation
    * or the smaller node reservation of an earlier encoder. */
   if (l.offset && (l.size > dst->size || !nvk_ttu_eligible(state->build_info)))
      return nvk_ttu_layout(false, type, state->leaf_node_count);

   return l;
}

static bool
nvk_ttu_coop_enabled(void)
{
   static int s_coop = -1;
   if (s_coop < 0) {
      const char *v = getenv("NVK_TTU_NO_COOP");
      s_coop = (v && v[0] == '1') ? 0 : 1;
   }
   return s_coop != 0;
}

static void
nvk_ttu_build(VkCommandBuffer cb, struct vk_device *device,
              struct vk_meta_device *meta,
              const struct vk_acceleration_structure_build_args *build,
              const struct vk_acceleration_structure_build_state *states,
              uint32_t count)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, cb);
   if (!nvk_device_physical(nvk_cmd_buffer_device(cmd))->gb205_ttu)
      return;

   const bool coop_on = nvk_ttu_coop_enabled();
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkPipeline pipeline = VK_NULL_HANDLE;
   const uint32_t size = sizeof(struct nvk_ttu_args);
   /* Batch all independent builds of a level behind a single barrier. */
   for (unsigned pass = 0; pass <= NVK_TTU_LEVELS + 1; ++pass) {
      bool first = true;
      for (uint32_t i = 0; i < count; ++i) {
         const struct vk_acceleration_structure_build_state *state = &states[i];
         const VkGeometryTypeKHR type = vk_get_as_geometry_type(state->build_info);
         VK_FROM_HANDLE(vk_acceleration_structure, dst, state->build_info->dstAccelerationStructure);
         struct nvk_ttu_layout l = nvk_ttu_destination(true, state, dst);
         const bool use_coop = coop_on && l.levels > 1u &&
                               count >= 4u &&
                               type != VK_GEOMETRY_TYPE_INSTANCES_KHR &&
                               state->leaf_node_count <= 512u;
         const bool use_top3 = coop_on && !use_coop && l.levels > 3u;
         /* Small BLASes and single-node TLASes need only pass 0; cooperative builds need pass 0 + 1;
          * TOP3 fuses levels 0..2 into pass 1 (saving 2 global barriers) while keeping full SM fanout on levels 3+. */
         const unsigned max_pass = (l.levels == 1u) ? 0u :
                                   (use_coop ? 1u :
                                    (use_top3 ? (l.levels - 1u) : (l.levels + 1u)));
         if (!l.offset || pass > max_pass)
            continue;

         if (!pipeline) {
            VkResult res = vk_get_bvh_build_pipeline_layout(device, meta, size, &layout);
            if (res == VK_SUCCESS)
               res = vk_get_bvh_build_pipeline_spv(device, meta,
                        VK_META_OBJECT_KEY_DRIVER_OFFSET + 3, nvk_bvh_ttu_spv,
                        sizeof(nvk_bvh_ttu_spv), size, build, 0, &pipeline, false);
            if (res != VK_SUCCESS) {
               vk_command_buffer_set_error(&cmd->vk, res);
               return;
            }
            device->dispatch_table.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
         }
         if (first) {
            vk_bvh_build_barrier_compute_to_compute(cb, false);
            first = false;
         }
         /* The common build reserves sort buffers for both LBVH and
          * refit. These are available after the binary encode barrier. */
         unsigned level = l.levels == 1 ? 0 :
                          (pass == 0 ? NVK_TTU_CLASSIFY :
                           (use_coop ? NVK_TTU_BUILD_ALL :
                            (use_top3 ? (pass == 1 ? NVK_TTU_BUILD_TOP3 : pass + 1) :
                             pass - 1)));
         uint32_t nodes = 1;
         if (level == NVK_TTU_CLASSIFY) {
            nodes = state->leaf_node_count - 1;
         } else if (level == NVK_TTU_BUILD_ALL || level == NVK_TTU_BUILD_TOP3) {
            nodes = 1;
         } else if (level < l.levels) {
            for (unsigned d = 0; d < level; d++)
               nodes = MIN2(nodes * 12u, l.nodes);
         }
         const struct nvk_ttu_args pc = {
            .bvh = vk_acceleration_structure_get_va(dst),
            .scratch = state->build_info->scratchData.deviceAddress +
                       state->scratch.sort_buffer_offset[0],
            .leaf_count = state->leaf_node_count,
            .is_tlas = type == VK_GEOMETRY_TYPE_INSTANCES_KHR,
            .level = level,
            .levels = l.levels,
         };
         device->dispatch_table.CmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                                0, size, &pc);
         device->dispatch_table.CmdDispatch(cb, DIV_ROUND_UP(nodes, 64), 1, 1);
      }
      if (first)
         break;
   }
}
#endif
